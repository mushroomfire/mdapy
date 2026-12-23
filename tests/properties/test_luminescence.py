# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The lineshape of a defect. Units: a molecule of two atoms in SI units by
hand. One mode: the Poisson progression at 0 K and Pekar's lines with Bessel
functions at a temperature; several modes: sums over their lines, and the
moments of the band. Overlaps of oscillators: a recursion in exact arithmetic,
the Laguerre polynomials, sums over all levels. The displacement and the forces
of a harmonic crystal give the same factors, which do not change with a common
translation, other images, another cell or order of the atoms."""

import itertools
import math
from decimal import Decimal, localcontext

import numpy as np
import pytest

from mdapy import Box, System, units
from mdapy.build import build_crystal
from mdapy.calculators import Calculator, CalculatorResult, LennardJones
from mdapy.errors import InvalidParameter
from mdapy.properties import _luminescence
from mdapy.properties._luminescence import _HBAR2, _overlaps
from mdapy.properties.defects import (
    HuangRhysResult,
    configuration_coordinate,
    configuration_displacement,
    huang_rhys,
)
from mdapy.properties.phonons import ForceConstants, Phonons, phonons
from mdapy.simulation import minimize

KT = units.BOLTZMANN


def coupling(quanta, factors):
    """Modes of given quanta (eV) and Huang-Rhys factors, on no atoms."""
    e, s = np.array(quanta, dtype=float), np.array(factors, dtype=float)
    q = np.sqrt(2 * _HBAR2 * s / e)
    return HuangRhysResult(
        energies=e,
        vectors=np.zeros((len(e), 1, 3)),
        q=q,
        partial=s,
        total=float(s.sum()),
        delta_q=float(np.linalg.norm(q)),
        relaxation_energy=float(s @ e),
        effective_energy=math.nan,
    )


def lorentzians(x, centers, weights, width):
    half = 0.5 * width
    out = np.zeros(len(x))
    for center, weight in zip(centers, weights):
        out += weight * half / math.pi / ((x - center) ** 2 + half**2)
    return out


def bessel_i(n, x):
    """The modified Bessel function of an integer order, by its series."""
    n = abs(n)
    return math.fsum(
        math.exp((2 * k + n) * math.log(x / 2) - math.lgamma(k + 1) - math.lgamma(k + n + 1))
        for k in range(200)
    )  # fmt: skip


# units ----------------------------------------------------------------------------


def molecule(distance, spring=30.0):
    """Two atoms of 12 and 16 amu in a large box, and their springs, those
    across the bond weak."""
    table = {"positions": np.array([[5, 5, 5], [5, 5, 5 + distance]], dtype=float)}
    system = System(table["positions"], Box([20, 20, 20])).with_columns(
        mass=np.array([12.0, 16.0])
    )
    k = np.diag([1.0, 2.0, spring])
    return system, np.array([[k, -k], [-k, k]])


def test_units_by_hand():
    """ħω = ħ √(k/μ) and S = μ ω d²/2ħ of a bond that grows by d, in SI."""
    ground, constants = molecule(1.2)
    result = huang_rhys(ground, constants, excited=molecule(1.3)[0])
    hbar = units.PLANCK_SI / (2 * math.pi)
    mu = 12 * 16 / 28 * units.ATOMIC_MASS_UNIT_SI
    omega = math.sqrt(30.0 * units.ELEMENTARY_CHARGE * 1e20 / mu)
    quantum = hbar * omega / units.ELEMENTARY_CHARGE
    factor = mu * omega * 0.1e-10**2 / (2 * hbar)
    assert result.energies[-1] == pytest.approx(quantum, rel=1e-12)
    assert result.partial[-1] == pytest.approx(factor, rel=1e-10)
    np.testing.assert_allclose(result.partial[:-1], 0, atol=1e-20)
    assert result.total == pytest.approx(factor, rel=1e-10)
    # the energy of the spring, and the length with the reduced mass
    assert result.relaxation_energy == pytest.approx(0.5 * 30 * 0.01, rel=1e-10)
    assert result.delta_q == pytest.approx(math.sqrt(12 * 16 / 28) * 0.1, rel=1e-10)
    assert result.effective_energy == pytest.approx(quantum, rel=1e-12)
    moved = configuration_displacement(ground, molecule(1.3)[0])
    assert moved.delta_q == pytest.approx(result.delta_q, rel=1e-12)
    # the light atom moves by 16/28 of the way, the heavy one by 12/28
    np.testing.assert_allclose(
        moved.displacement[:, 2], [-0.1 * 16 / 28, 0.1 * 12 / 28], atol=1e-14
    )
    assert moved.delta_r == pytest.approx(0.1 * math.hypot(16, 12) / 28, rel=1e-12)
    np.testing.assert_array_equal(moved.columns()["displacement"], moved.displacement)


# lineshapes in closed form -----------------------------------------------------------


@pytest.mark.parametrize("factor", [0.02, 1.0, 3.7, 12.0])
def test_one_mode_gives_the_poisson_progression(factor):
    e, line, width = 0.065, 3.0, 1e-3
    n = np.arange(80)
    weights = [math.exp(k * math.log(factor) - factor - math.lgamma(k + 1)) for k in n]
    mode = coupling([e], [factor])
    for band, sign, power in (
        (mode.luminescence(line, width=width, smearing=0), -1, 3),
        (mode.absorption(line, width=width, smearing=0), 1, 1),
    ):
        x = band.energies
        expected = lorentzians(x, line + sign * n * e, weights, width)
        np.testing.assert_allclose(
            band.spectral, expected, rtol=0, atol=1e-6 * expected.max()
        )
        assert band.debye_waller == pytest.approx(math.exp(-factor), rel=1e-12)
        # the photons: E^3 or E, normalized
        ratio = band.intensity / (band.spectral * x**power)
        np.testing.assert_allclose(ratio, ratio[0], rtol=1e-9)
        assert np.trapezoid(band.intensity, x) == pytest.approx(1, abs=1e-6)
        zero = weights[0] * line**power * ratio[0]
        assert band.zero_phonon_weight == pytest.approx(zero, rel=1e-9)


@pytest.mark.parametrize("temperature", [80.0, 300.0, 900.0])
def test_one_mode_at_a_temperature_gives_pekars_lines(temperature):
    e, s, line, width = 0.05, 2.5, 2.5, 1e-3
    n = 1 / math.expm1(e / (KT * temperature))
    orders = np.arange(-20, 60)
    weights = [
        math.exp(-s * (2 * n + 1))
        * ((n + 1) / n) ** (p / 2)
        * bessel_i(p, 2 * s * math.sqrt(n * (n + 1)))
        for p in orders
    ]
    assert math.fsum(weights) == pytest.approx(1, abs=1e-12)
    band = coupling([e], [s]).luminescence(
        line, temperature=temperature, width=width, smearing=0
    )
    expected = lorentzians(band.energies, line - orders * e, weights, width)
    np.testing.assert_allclose(
        band.spectral, expected, rtol=0, atol=1e-6 * expected.max()
    )
    assert band.debye_waller == pytest.approx(math.exp(-s * (2 * n + 1)), rel=1e-12)
    # one oscillator in the space of its levels gives the same band
    single = diagram(s, e, e).luminescence(
        line, temperature=temperature, width=width, smearing=0
    )
    np.testing.assert_allclose(
        np.interp(band.energies, single.energies, single.spectral),
        band.spectral,
        atol=3e-3 * expected.max(),
    )


def test_two_modes_give_all_pairs_of_their_lines():
    quanta, factors, line, width = (0.031, 0.083), (0.8, 1.7), 2.2, 8e-4
    centers, weights = [], []
    for m, n in itertools.product(range(25), repeat=2):
        centers.append(line - m * quanta[0] - n * quanta[1])
        weights.append(
            math.exp(-sum(factors)) * factors[0] ** m * factors[1] ** n
            / math.factorial(m) / math.factorial(n)
        )  # fmt: skip
    # a mode without coupling changes nothing
    band = coupling([*quanta, 0.1], [*factors, 0.0]).luminescence(
        line, width=width, smearing=0
    )
    expected = lorentzians(band.energies, centers, weights, width)
    np.testing.assert_allclose(
        band.spectral, expected, rtol=0, atol=1e-6 * expected.max()
    )


@pytest.mark.parametrize("temperature", [0.0, 400.0])
@pytest.mark.parametrize("smearing", [0.0, 0.006])
def test_moments_of_the_band(temperature, smearing):
    """The norm, the mean, the sum of the factors times their quanta at any
    temperature, and the variance with coth(E/2kT)."""
    rng = np.random.default_rng(5)
    quanta, factors = rng.uniform(0.03, 0.16, 12), rng.uniform(0, 0.5, 12)
    width, line = 1e-4, 2.5
    band = coupling(quanta, factors).absorption(
        line, temperature=temperature, width=width, smearing=smearing
    )
    x, step = band.energies - line, band.energies[1] - band.energies[0]
    coth = 1.0 if temperature == 0 else 1 / np.tanh(quanta / (2 * KT * temperature))
    norm = band.spectral.sum() * step
    mean = band.spectral @ x * step
    variance = band.spectral @ (x - mean) ** 2 * step
    # the tails of a Lorentzian add width / 2 pi times the window to the variance
    tails = width / (2 * math.pi) * (x[-1] - x[0])
    assert norm == pytest.approx(1, abs=4e-4)
    assert mean == pytest.approx(factors @ quanta, abs=2e-4)
    expected = (factors * coth) @ (quanta**2 + smearing**2)
    assert variance == pytest.approx(expected + tails, rel=5e-3)
    assert abs(variance - expected) < 0.02 * expected


def test_no_coupling_leaves_the_line_alone():
    band = coupling([0.05], [0.0]).luminescence(2.0, width=1e-3)
    expected = lorentzians(band.energies, [2.0], [1.0], 1e-3)
    np.testing.assert_allclose(band.spectral, expected, rtol=0, atol=0.02)
    assert band.debye_waller == 1.0
    assert band.zero_phonon_weight == pytest.approx(1, abs=5e-3)


def test_the_spectral_function():
    mode = coupling([0.05, 0.09], [1.5, 0.5])
    x = np.linspace(-0.05, 0.2, 5001)
    s = mode.spectral_function(x)
    assert np.trapezoid(s, x) == pytest.approx(2.0, rel=1e-9)
    assert np.trapezoid(s * x, x) == pytest.approx(mode.relaxation_energy, rel=1e-9)
    peak = 1.5 / (0.002 * math.sqrt(2 * math.pi))
    assert mode.spectral_function(0.05, smearing=0.002)[0] == pytest.approx(peak)
    n = 1 / np.expm1(np.array([0.05, 0.09]) / (KT * 300))
    assert mode.debye_waller() == pytest.approx(math.exp(-2))
    assert mode.debye_waller(300) == pytest.approx(math.exp(-(mode.partial @ (2 * n + 1))))  # fmt: skip


# overlaps of two oscillators ----------------------------------------------------------


def exact_overlaps(shift, initial, final, m, n):
    """The overlaps by the recursion of the ladder operators, with 120 digits,
    which its cancellations use up in double precision."""
    with localcontext() as context:
        context.prec = 120
        shift, initial, final, hbar2 = map(Decimal, (shift, initial, final, _HBAR2))
        root = (final / initial).sqrt()
        alpha, beta = (root + 1 / root) / 2, (root - 1 / root) / 2
        delta = (final / hbar2 / 2).sqrt() * shift
        o = [[Decimal(0)] * n for _ in range(m)]
        exponent = shift**2 * initial * final / (2 * hbar2 * (initial + final))
        o[0][0] = (-exponent).exp() / alpha.sqrt()
        for j in range(n - 1):
            before = beta * Decimal(j).sqrt() * o[0][j - 1] if j else 0
            o[0][j + 1] = -(before + delta * o[0][j]) / alpha / Decimal(j + 1).sqrt()
        for i in range(m - 1):
            for j in range(n):
                x = delta * (1 - beta / alpha) * o[i][j]
                x += Decimal(j).sqrt() / alpha * o[i][j - 1] if j else 0
                x += beta / alpha * Decimal(i).sqrt() * o[i - 1][j] if i else 0
                o[i + 1][j] = x / Decimal(i + 1).sqrt()
        return np.array(o, dtype=float)


@pytest.mark.parametrize(
    "factor, initial, final",
    [(3.7, 0.065, 0.061), (30, 0.03, 0.05), (20, 0.15, 0.02), (0.0, 0.03, 0.08)],
)
def test_overlaps_against_exact_arithmetic(factor, initial, final):
    shift = math.sqrt(2 * _HBAR2 * factor / final)
    expected = exact_overlaps(shift, initial, final, 60, 12)
    np.testing.assert_allclose(
        _overlaps(shift, initial, final, 60, 12), expected, rtol=0, atol=2e-13
    )
    mirrored = _overlaps(-shift, initial, final, 60, 12)
    signs = (-1.0) ** np.add.outer(np.arange(60), np.arange(12))
    np.testing.assert_allclose(mirrored, signs * expected, rtol=0, atol=2e-13)


def test_overlaps_against_numerical_integration():
    """The oscillator functions from NumPy's Hermite polynomials."""
    shift, quanta = 0.6, (0.05, 0.08)
    x = np.linspace(-6, 6, 20001)
    functions = []
    for e, x0 in zip(quanta, (shift, 0.0)):
        y = math.sqrt(e / _HBAR2) * (x - x0)
        for n in range(6):
            h = np.polynomial.hermite.hermval(y, [0] * n + [1])
            f = h * np.exp(-0.5 * y * y)
            functions.append(f / math.sqrt(np.trapezoid(f * f, x)))
    functions = np.array(functions)
    integrals = (functions[6:] @ functions[:6].T) * (x[1] - x[0])
    np.testing.assert_allclose(_overlaps(shift, *quanta, 6, 6), integrals, atol=1e-12)


def test_equal_oscillators_have_laguerre_overlaps():
    """<m|n>² = e^-S S^(m-n) n!/m! [L_n^(m-n)(S)]², Poisson from n = 0."""
    s, e = 4.2, 0.07
    o = _overlaps(math.sqrt(2 * _HBAR2 * s / e), e, e, 25, 6)
    for m, n in itertools.product(range(25), range(6)):
        low, high = min(m, n), max(m, n)
        k = high - low
        laguerre = sum(
            (-s) ** i * math.comb(high, low - i) / math.factorial(i)
            for i in range(low + 1)
        )
        weight = math.exp(-s) * s**k * math.factorial(low) / math.factorial(high)
        assert o[m, n] ** 2 == pytest.approx(weight * laguerre**2, abs=1e-13)


def test_the_levels_are_complete():
    for factor, initial, final in ((5, 0.06, 0.05), (60, 0.03, 0.06), (8, 0.1, 0.03)):
        shift = math.sqrt(2 * _HBAR2 * factor / final)
        o = _overlaps(shift, initial, final, 500, 10)
        np.testing.assert_allclose(o.T @ o, np.eye(10), atol=1e-12)
    # wells so far apart that no two levels meet
    assert not _overlaps(50.0, 0.1, 0.1, 5, 5).any()


# one configuration coordinate ----------------------------------------------------------


def diagram(factor, ground, excited, line=2.5, **options):
    """Two parabolas whose emission has a Huang-Rhys factor."""
    dq = math.sqrt(2 * _HBAR2 * factor / ground)
    x = np.linspace(-0.5, 1.5, 9) * dq
    return configuration_coordinate(
        x,
        0.5 * ground**2 / _HBAR2 * x**2 - 7.0,
        0.5 * excited**2 / _HBAR2 * (x - dq) ** 2 - 7.0 + line,
        **options,
    )


@pytest.mark.parametrize("degree", [2, 3, 4])
def test_the_diagram_of_two_parabolas(degree):
    result = diagram(3.0, 0.06, 0.05, degree=degree)
    dq = math.sqrt(2 * _HBAR2 * 3.0 / 0.06)
    assert result.ground_quantum == pytest.approx(0.06, rel=1e-8)
    assert result.excited_quantum == pytest.approx(0.05, rel=1e-8)
    assert result.ground_minimum == pytest.approx(0, abs=1e-8)
    assert result.excited_minimum == pytest.approx(dq, rel=1e-8)
    assert result.delta_q == pytest.approx(dq, rel=1e-8)
    assert result.zero_phonon_line == pytest.approx(2.5, abs=1e-10)
    assert result.huang_rhys_emission == pytest.approx(3.0, rel=1e-8)
    assert result.huang_rhys_absorption == pytest.approx(3.0 * 0.05 / 0.06, rel=1e-8)
    # the relaxation of each state is its factor times its quantum
    assert result.vertical_emission == pytest.approx(2.5 - 3 * 0.06, abs=1e-9)
    assert result.vertical_absorption == pytest.approx(2.5 + 2.5 * 0.05, abs=1e-9)
    assert result.residual < 1e-12
    assert len(result.ground_curve) == degree + 1


def test_the_minimum_of_a_parabola_fitted_by_higher_degrees():
    """The coefficients beyond the parabola are rounding, whatever their size;
    the minimum keeps its digits beside the far roots that they make."""
    rng = np.random.default_rng(3)
    x = np.linspace(-0.3, 1.0, 9)
    for degree in (3, 4, 5):
        for _ in range(100):
            at, noise = rng.uniform(0.2, 0.8), rng.normal(size=9) * 1e-14
            energies = 0.3 * (x - at) ** 2 - 7.0 + noise
            result = configuration_coordinate(x, 0.4 * x**2, energies, degree=degree)
            assert result.excited_minimum == pytest.approx(at, abs=1e-10)


def test_the_curvature_at_the_minimum_of_an_anharmonic_curve():
    x = np.linspace(-0.4, 1.0, 12)
    ground = 0.4 * x**2 + 0.1 * x**3 + 0.05 * x**4
    excited = 1.5 + 0.3 * (x - 0.5) ** 2 - 0.05 * (x - 0.5) ** 3
    result = configuration_coordinate(x, ground, excited, degree=4)
    assert result.ground_quantum == pytest.approx(math.sqrt(_HBAR2 * 0.8), rel=1e-7)
    assert result.excited_quantum == pytest.approx(math.sqrt(_HBAR2 * 0.6), rel=1e-7)
    assert result.delta_q == pytest.approx(0.5, rel=1e-7)
    assert configuration_coordinate(x, ground, excited).residual > 1e-3


@pytest.mark.parametrize("smearing", [0.0, 0.006])
def test_equal_oscillators_give_the_band_of_one_mode(smearing):
    one = diagram(3.3, 0.06, 0.06).luminescence(smearing=smearing)
    many = coupling([0.06], [3.3]).luminescence(2.5, smearing=smearing)
    np.testing.assert_allclose(
        np.interp(many.energies, one.energies, one.spectral),
        many.spectral,
        atol=3e-3 * many.spectral.max(),
    )
    assert one.zero_phonon_line == pytest.approx(2.5, abs=1e-10)
    assert one.debye_waller == pytest.approx(many.debye_waller, rel=1e-8)
    assert one.zero_phonon_weight == pytest.approx(many.zero_phonon_weight, rel=1e-3)


@pytest.mark.parametrize("temperature", [0.0, 500.0])
@pytest.mark.parametrize("kind", ["luminescence", "absorption"])
def test_the_mean_of_the_band_of_distorted_oscillators(kind, temperature):
    """The mean photon energy is that of the difference of the two parabolas
    over the oscillator the transition starts from."""
    ground, excited, width = 0.07, 0.045, 1e-4
    model = diagram(4.0, ground, excited)
    bottom = 2.5  # of the minima
    zero = bottom + 0.5 * (excited - ground)  # of the lowest levels
    band = getattr(model, kind)(zero, temperature=temperature, width=width, smearing=0)
    start, end = (excited, ground) if kind == "luminescence" else (ground, excited)
    coth = 1 if temperature == 0 else 1 / math.tanh(start / (2 * KT * temperature))
    # E²/2ħ² <x²> with <x²> = ħ²/2E coth of the start
    own = 0.25 * start * coth
    other = 0.5 * end**2 / _HBAR2 * (model.delta_q**2 + 0.5 * _HBAR2 / start * coth)
    expected = bottom + (own - other if kind == "luminescence" else other - own)
    step = band.energies[1] - band.energies[0]
    norm = band.spectral.sum() * step
    assert norm == pytest.approx(1, abs=4e-4)
    assert band.spectral @ (band.energies - zero) * step == pytest.approx(
        expected - zero, abs=2e-4
    )


# from structures and force constants -----------------------------------------------------


def crystal(seed=2):
    """A diamond cell with two elements, moved off its sites, in a box without
    right angles, and random springs between all pairs of its atoms."""
    rng = np.random.default_rng(seed)
    cell = build_crystal("diamond", 3.57, elements="C", repeat=(2, 1, 1))
    n = len(cell)
    matrix = cell.box.matrix @ (np.eye(3) + np.array([[0, 0, 0], [0.2, 0, 0], [0.1, -0.15, 0]]))  # fmt: skip
    fractional = cell.box.to_fractional(cell["positions"]) + 0.01 * rng.normal(size=(n, 3))  # fmt: skip
    elements = ["N", *["C"] * (n - 1)]
    system = System(fractional @ matrix, Box(matrix), elements=elements)
    constants = np.zeros((n, n, 3, 3))
    for i, j in itertools.combinations(range(n), 2):
        a = rng.normal(size=(3, 3))
        k = a @ a.T + 0.5 * np.eye(3)
        constants[i, j] = constants[j, i] = -k
        constants[i, i] += k
        constants[j, j] += k
    return system, constants, 0.03 * rng.normal(size=(n, 3))


def test_displacement_and_forces_are_equivalent():
    system, constants, d = crystal()
    n = len(system)
    excited = system.with_columns(positions=system["positions"] + d)
    by_shape = huang_rhys(system, constants, excited=excited)
    # of a harmonic crystal the forces of the two states differ by H d everywhere
    difference = np.einsum("ijab,jb->ia", constants, d)
    by_force = huang_rhys(system, constants, force_difference=difference)
    np.testing.assert_allclose(by_force.q, by_shape.q, atol=1e-12)
    np.testing.assert_allclose(by_force.partial, by_shape.partial, atol=1e-12)
    assert by_force.total == pytest.approx(by_shape.total, rel=1e-12)
    # the modes: 3n - 3, normalized, still under a translation, energy by the springs
    assert by_shape.energies.shape == (3 * n - 3,)
    flat = by_shape.vectors.reshape(3 * n - 3, -1)
    np.testing.assert_allclose(flat @ flat.T, np.eye(3 * n - 3), atol=1e-12)
    root = np.sqrt([14.007] + [12.011] * (n - 1))
    np.testing.assert_allclose(
        np.einsum("kia,i->ka", by_shape.vectors, root), 0, atol=1e-10
    )
    moved = configuration_displacement(system, excited)
    assert by_shape.delta_q == pytest.approx(moved.delta_q, rel=1e-12)
    elastic = 0.5 * float(np.sum(d * difference))
    assert by_shape.relaxation_energy == pytest.approx(elastic, rel=1e-12)
    # S = q · D^(1/2) q / 2ħ, by the matrix itself
    matrix = constants.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    roots = np.repeat(root, 3)
    values, vectors = np.linalg.eigh(matrix / np.outer(roots, roots))
    x = vectors.T @ (roots * moved.displacement.reshape(-1))
    total = np.sqrt(np.maximum(values, 0) * _HBAR2) @ x**2 / (2 * _HBAR2)
    assert by_shape.total == pytest.approx(total, rel=1e-6)


def test_the_path_gives_the_diagram_of_the_same_modes():
    """The quantum of the curve along the path is the mean of those of the modes
    by the squares of their displacements."""
    system, constants, d = crystal(7)
    excited = system.with_columns(positions=system["positions"] + d)
    modes = huang_rhys(system, constants, excited=excited)
    path = configuration_displacement(system, excited)
    fractions = np.linspace(-0.5, 1.5, 7)

    def energy(state, origin):
        u = state["positions"] - origin["positions"]
        return 0.5 * np.einsum("ia,ijab,jb", u, constants, u)

    states = path.along(fractions)
    assert states[0].table.columns == system.table.columns
    end = path.along([1.0])[0]
    result = configuration_coordinate(
        fractions * path.delta_q,
        [energy(s, system) for s in states],
        [2.0 + energy(s, end) for s in states],
    )
    assert result.delta_q == pytest.approx(modes.delta_q, rel=1e-8)
    assert result.ground_quantum == pytest.approx(modes.effective_energy, rel=1e-8)
    assert 2.0 - result.vertical_emission == pytest.approx(
        modes.relaxation_energy, rel=1e-8
    )
    # one oscillator of the mean square has at least the factor of the modes
    assert result.huang_rhys_emission >= modes.total


def test_translation_images_cell_and_order_change_nothing():
    system, constants, d = crystal(3)
    n, box = len(system), system.box
    excited = system.with_columns(positions=system["positions"] + d)
    reference = huang_rhys(system, constants, excited=excited)
    vectors = configuration_displacement(system, excited).displacement
    rng = np.random.default_rng(1)
    # another origin, by more than half of the box, and other images
    images = rng.integers(-2, 3, size=(n, 3)) @ box.matrix
    shifted = excited["positions"] + np.array([1.9, -2.2, 0.8]) + images
    away = excited.with_columns(positions=shifted)
    np.testing.assert_allclose(
        configuration_displacement(system, away).displacement, vectors, atol=1e-12
    )
    # another cell of the same lattice
    skew = np.array([[1, 0, 0], [1, 1, 0], [-1, 2, 1]]) @ box.matrix
    cells = [
        System(s["positions"], Box(skew), elements=list(s["element"]))
        for s in (system, away)
    ]
    np.testing.assert_allclose(
        configuration_displacement(*cells).displacement, vectors, atol=1e-12
    )
    # another order of the atoms
    order = rng.permutation(n)
    turned = [
        System(s["positions"][order], s.box, elements=list(np.array(s["element"])[order]))
        for s in (system, away)
    ]  # fmt: skip
    result = huang_rhys(turned[0], constants[order][:, order], excited=turned[1])
    np.testing.assert_allclose(result.energies, reference.energies, rtol=1e-10)
    np.testing.assert_allclose(result.partial, reference.partial, atol=1e-10)
    # a net force and a sum rule that is not quite met move no mode
    noisy = constants.copy()
    noisy[np.arange(n), np.arange(n)] += 1e-3 * np.eye(3)
    result = huang_rhys(system, noisy, excited=excited)
    assert result.total == pytest.approx(reference.total, rel=1e-3)
    force = np.einsum("ijab,jb->ia", constants, d)
    masses = np.array([14.007] + [12.011] * (n - 1))[:, None]
    result = huang_rhys(system, constants, force_difference=force + 0.1 * masses)
    assert result.total == pytest.approx(reference.total, rel=1e-10)


def test_the_forms_of_the_force_constants():
    system, constants, d = crystal(4)
    n = len(system)
    excited = system.with_columns(positions=system["positions"] + d)
    reference = huang_rhys(system, constants, excited=excited)
    masses = np.array([14.007] + [12.011] * (n - 1))
    matrix = constants.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    # in a supercell of two cells the images move alike: their force constants add
    part = np.random.default_rng(0).uniform(0.2, 0.8)
    double = np.concatenate([part * constants, (1 - part) * constants], axis=1)
    for given in (
        matrix,
        Phonons(system, np.eye(3), constants, masses),
        ForceConstants(system, 1, constants),
        ForceConstants(system, (2, 1, 1), double),
    ):
        result = huang_rhys(system, given, excited=excited)
        np.testing.assert_allclose(result.partial, reference.partial, atol=1e-11)
    phonons = Phonons(system, np.eye(3), constants, masses)
    np.testing.assert_allclose(
        units.PLANCK * phonons.frequencies([0, 0, 0])[3:], reference.energies, rtol=1e-6
    )


# errors --------------------------------------------------------------------------------


def test_errors_of_structures_and_force_constants():
    system, constants, _ = crystal()
    n = len(system)
    zero = np.zeros((n, 3))
    x = system["positions"]
    with pytest.raises(InvalidParameter, match="same atoms"):
        configuration_displacement(system, system.filter(np.arange(n) > 0))
    with pytest.raises(InvalidParameter, match="same box"):
        configuration_displacement(
            system, System(x, Box(1.01 * system.box.matrix), elements=["C"] * n)
        )
    with pytest.raises(InvalidParameter, match="order"):
        configuration_displacement(system, System(x, system.box, elements=["C"] * n))
    with pytest.raises(InvalidParameter, match="mass"):
        bare = System(x, system.box)
        configuration_displacement(bare, bare)
    with pytest.raises(InvalidParameter, match="fractions"):
        configuration_displacement(system, system).along([[0.0]])
    with pytest.raises(InvalidParameter, match="either"):
        huang_rhys(system, constants)
    with pytest.raises(InvalidParameter, match="either"):
        huang_rhys(system, constants, excited=system, force_difference=zero)
    with pytest.raises(InvalidParameter, match="force_difference"):
        huang_rhys(system, constants, force_difference=zero[1:])
    with pytest.raises(InvalidParameter, match="two atoms"):
        huang_rhys(system.filter(np.arange(n) < 1), constants[:1, :1], excited=system)
    with pytest.raises(InvalidParameter, match="not \\(3, 3\\)"):
        huang_rhys(system, np.eye(3), excited=system)
    with pytest.raises(InvalidParameter, match="finite"):
        huang_rhys(system, np.nan * constants, excited=system)
    with pytest.raises(InvalidParameter, match="not symmetric"):
        huang_rhys(system, np.triu(np.ones((3 * n, 3 * n))), excited=system)
    with pytest.raises(InvalidParameter, match="other atoms"):
        other = System(x, system.box, elements=["C"] * n)
        huang_rhys(system, ForceConstants(other, 1, constants), excited=system)
    with pytest.raises(InvalidParameter, match="45 modes .* imaginary"):
        huang_rhys(system, -constants, excited=system)
    # no displacement: no coupling, and no mode to take a mean of
    still = huang_rhys(system, constants, excited=system)
    assert still.total == pytest.approx(0, abs=1e-20)


def test_no_displacement_at_all_has_no_mean():
    system, constants, _ = crystal()
    result = huang_rhys(system, constants, force_difference=np.zeros((len(system), 3)))
    assert result.total == 0.0 and math.isnan(result.effective_energy)


def test_errors_of_lineshapes(monkeypatch):
    mode = coupling([0.05], [1.0])
    for options, match in (
        ({"width": 0.0}, "width"),
        ({"smearing": -1.0}, "smearing"),
        ({"temperature": -1.0}, "temperature"),
        ({"width": 1e-7}, "larger width"),
    ):
        with pytest.raises(InvalidParameter, match=match):
            mode.luminescence(2.0, **options)
    with pytest.raises(InvalidParameter, match="zero_phonon_line"):
        mode.absorption(0.0)
    with pytest.raises(InvalidParameter, match="smearing"):
        mode.spectral_function([0.0], smearing=0.0)
    with pytest.raises(InvalidParameter, match="too far apart"):
        diagram(590.0, 0.05, 0.05, line=60.0).luminescence()
    with pytest.raises(InvalidParameter, match="too soft"):
        diagram(1.0, 0.0005, 0.0005).luminescence(temperature=1000.0)
    monkeypatch.setattr(_luminescence, "_LEVELS", 8)
    with pytest.raises(InvalidParameter, match="too soft"):
        diagram(1.0, 0.05, 0.05).luminescence(temperature=1000.0)


def test_errors_of_the_diagram():
    x = np.linspace(0, 1, 5)
    good = (x - 0.5) ** 2
    for arguments, match in (
        ((x, good, good[1:]), "one length"),
        ((x, good, good * np.nan), "finite"),
        ((x[:2], good[:2], good[:2]), "3 coordinates"),
        ((x, good, -good), "excited state have no minimum"),
        ((x, (x - 9) ** 2, good), "ground state have no minimum"),
    ):
        with pytest.raises(InvalidParameter, match=match):
            configuration_coordinate(*arguments)
    with pytest.raises(InvalidParameter, match="degree"):
        configuration_coordinate(x, good, good, degree=1)


# a crystal that is not harmonic -----------------------------------------------------------


class Pushed(Calculator):
    """A state whose energy is that of the ground state less the work of
    constant forces: the vertical force difference is these at any structure."""

    implemented = frozenset(["energy", "forces"])

    def __init__(self, ground, forces, origin):
        self.ground, self.push, self.origin = ground, forces, origin
        self.cutoff, self.elements = ground.cutoff, ground.elements

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        result = self.ground.compute(system, ("energy", "forces"))
        moved = system.box.minimum_image(system["positions"] - self.origin)
        return CalculatorResult(
            energy=result.energy - float(np.sum(self.push * moved)),
            forces=result.forces + self.push,
            volume=result.volume,
        )


def test_the_two_routes_part_with_the_anharmonicity():
    """A vacancy in a Lennard-Jones crystal, its neighbors pushed: the two
    routes agree for a small force, and their difference grows in proportion to
    the force, as the third derivatives of the energy make it."""
    lj = LennardJones({"Ar": (0.0104, 3.4)}, 8.0)
    crystal = build_crystal("fcc", 5.26, elements="Ar", repeat=(3, 3, 3))
    away = crystal.box.minimum_image(crystal["positions"] - crystal["positions"][0])
    distance = np.linalg.norm(away, axis=1)
    keep = distance > 0.1
    start = crystal.filter(keep)
    ground = minimize(start, lj, max_force=1e-9, max_steps=5000).system
    near = distance[keep] < 3.8
    assert near.sum() == 12
    push = np.where(near[:, None], away[keep] / distance[keep][:, None], 0.0)
    push -= push.mean(axis=0)
    constants = phonons(ground, lj, supercell=1, displacement=1e-3)
    parted = []
    for strength in (1e-3, 2e-3):
        state = Pushed(lj, strength * push, ground["positions"])
        excited = minimize(ground, state, max_force=1e-9, max_steps=5000).system
        by_shape = huang_rhys(ground, constants, excited=excited)
        difference = state.compute(excited).forces - lj.compute(excited).forces
        by_force = huang_rhys(ground, constants, force_difference=difference)
        parted.append(by_shape.total / by_force.total - 1)
        # the energy that the ground state gives up between the two structures
        fall = lj.compute(excited).energy - lj.compute(ground).energy
        assert by_shape.relaxation_energy == pytest.approx(fall, rel=0.05)
    assert 1e-4 < abs(parted[0]) < 0.05
    assert parted[1] / parted[0] == pytest.approx(2, rel=0.1)
