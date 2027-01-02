# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The energy of measured scattering: its structure factor against the sum over
all pairs in NumPy and the Debye method of TotalScattering, its G(r) against the
transform of that, the smoothing of the data against an analytic curve, the
forces and the virial against finite differences and, with the difference from
the data held, against a tabulated pair potential in LAMMPS, and the ensemble of
a dynamics with it against the moves of hybrid reverse Monte Carlo in NumPy."""

import importlib.util
import warnings

import numpy as np
import pytest
from mdapy._core import calculators as native

from mdapy import Box, System
from mdapy.analysis import TotalScattering
from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import (
    EAM,
    LAMMPS,
    NEP,
    LennardJones,
    MeasuredScattering,
    Overlay,
    ScatteringData,
)
from mdapy.calculators._scattering import _smoothed
from mdapy.calculators.testing import check_calculator
from mdapy.core.threads import get_num_threads, set_num_threads
from mdapy.elements import neutron_scattering_lengths, xray_form_factors
from mdapy.errors import CalculationFailed, InvalidParameter, MissingProperty
from mdapy.simulation import MolecularDynamics
from mdapy.units import BOLTZMANN

# the curves of atoms at random change from their first point on
pytestmark = pytest.mark.filterwarnings("ignore:.*begins where")

TRICLINIC = np.array([[12.5, 1.0, 0.5], [-3.0, 13.0, 1.0], [2.0, -2.5, 13.5]])


def sample(matrix=TRICLINIC, atoms=60, seed=1, elements=("Zr", "Cu", "Al")):
    """Atoms at random in a box, some of them outside it."""
    rng = np.random.default_rng(seed)
    positions = rng.uniform(-0.3, 1.2, (atoms, 3)) @ matrix + [1.0, -2.0, 0.3]
    return System(
        box=Box(matrix, origin=[1.0, -2.0, 0.3]),
        positions=positions,
        elements=rng.choice(elements, atoms),
    )


def alloy(seed=3):
    crystal = random_alloy(
        build_crystal("fcc", 3.7, elements="Cu", repeat=(4, 4, 4)),
        {"Cu": 0.5, "Zr": 0.4, "Al": 0.1},
        seed=seed,
    )
    rng = np.random.default_rng(seed)
    return crystal.with_columns(
        positions=crystal["positions"] + rng.normal(0.0, 0.15, (len(crystal), 3))
    )


def weights_of(system, q, radiation):
    names, species = np.unique(system["element"].astype(str), return_inverse=True)
    if radiation == "xray":
        return names, species, np.array([xray_form_factors([e], q)[0] for e in names])
    lengths = neutron_scattering_lengths(names)
    return names, species, np.repeat(lengths[:, None], len(q), axis=1)


def pairs_of(system, cutoff):
    """The atoms, the distance and the vector of each pair closer than cutoff,
    once, in NumPy."""
    i, j = np.triu_indices(len(system), 1)
    d = system["positions"][j] - system["positions"][i]
    shifts = np.stack(np.meshgrid(*[[-2, -1, 0, 1, 2]] * 3), -1).reshape(-1, 3)
    d = d[:, None] + (shifts @ system.box.matrix)[None]
    r = np.linalg.norm(d, axis=2)
    pair, image = np.nonzero(r < cutoff)
    return i[pair], j[pair], r[pair, image], d[pair, image]


def uniform_part(q, cutoff):
    """4 π times the integral of r² sin(qr)/(qr) sinc(r/R) to R, in closed form."""
    k = np.pi / cutoff
    both = np.sin((q - k) * cutoff) / (q - k) - np.sin((q + k) * cutoff) / (q + k)
    return 4 * np.pi * cutoff / (np.pi * q) * 0.5 * both


def brute_force(system, q, radiation, cutoff):
    _, species, w = weights_of(system, q, radiation)
    i, j, r, _ = pairs_of(system, cutoff)
    each = np.sinc(np.outer(q, r) / np.pi) * np.sinc(r / cutoff)
    total = 2 * np.sum(w[species[i]].T * w[species[j]].T * each, axis=1)
    mean = w[species].mean(axis=0)
    n = len(system)
    return 1 + total / (n * mean**2) - n / system.box.volume * uniform_part(q, cutoff)


def near(system, radiation, cutoff, *, shift=0.02, q=None, **options):
    """Data like the scattering of a system, a little off."""
    q = np.arange(0.5, 12.0, 0.08) if q is None else q
    s = brute_force(system, q, radiation, cutoff)
    return ScatteringData(
        q, s + shift * np.sin(2.3 * q), radiation=radiation, error=0.02, **options
    )


@pytest.mark.parametrize("radiation", ["xray", "neutron"])
@pytest.mark.parametrize("matrix", [TRICLINIC, np.diag([12.0, 13.0, 15.0])])
def test_the_structure_factor_is_the_sum_over_all_pairs(radiation, matrix):
    system = sample(matrix)
    fit = MeasuredScattering(near(system, radiation, 5.5), 0.01, 5.5).compare(system)
    curve = fit.sets[0]
    exact = brute_force(system, curve.q, radiation, 5.5)
    np.testing.assert_allclose(curve.model, exact, atol=2e-5)
    assert 0.0 < 11.94 - 2 * np.pi / 5.5 - curve.q[-1] < 0.08
    assert curve.r is None


def test_as_the_debye_method_of_total_scattering():
    system = alloy()
    for radiation in ("xray", "neutron"):
        total = TotalScattering(radiation, 14.0, 280, method="debye", cutoff=7.0)
        result = total.compute(system)
        keep = result.q > 0.3
        data = ScatteringData(
            result.q[keep], result.s[keep], radiation=radiation, error=0.02
        )
        curve = MeasuredScattering(data, 0.01, 7.0).compare(system).sets[0]
        expected = result.s[np.isin(result.q, curve.q)]
        # its bins of 0.01 Å share nothing
        np.testing.assert_allclose(curve.model, expected, atol=1.5e-3)


@pytest.mark.parametrize("lorch", [False, True])
def test_the_pair_distribution_function_is_the_transform(lorch):
    system = alloy()
    total = TotalScattering("xray", 16.0, 800, method="debye", cutoff=7.0)
    result = total.compute(system)
    r = np.arange(1.5, 7.0, 0.02)
    g = result.transform(r, q_range=(0.81, 15.01), lorch=lorch)
    data = ScatteringData.from_pdf(
        r, g, radiation="xray", q_range=(0.8, 15.02), lorch=lorch, error=0.05
    )
    curve = MeasuredScattering(data, 0.01, 7.0).compare(system).sets[0]
    assert curve.q is None
    assert curve.r[-1] <= 6.0 < curve.r[-1] + 0.021
    # The window of the Debye method weakens what lies at r by sinc(r / 7); the
    # G(r) of the calculator is not weakened: its peaks, against those of the
    # same pairs counted fully.
    loose = TotalScattering("xray", 16.0, 800, method="debye", cutoff=7.0)
    i, j, distance, _ = pairs_of(system, 7.0)
    q = loose.compute(system).q
    _, species, w = weights_of(system, q, "xray")
    fade = np.cos(0.5 * np.pi * np.clip(distance - 6.0, 0, 1)) ** 2
    weight = w[species[i]].T * w[species[j]].T * fade
    s = 2 * (weight * np.sinc(np.outer(q, distance) / np.pi)).sum(1)
    s /= len(system) * w[species].mean(axis=0) ** 2
    x = np.linspace(0, 7.0, 7001)
    fade = np.cos(0.5 * np.pi * np.clip(x - 6.0, 0, 1)) ** 2
    shell = 4 * np.pi * x**2 * fade * np.sinc(np.outer(q, x) / np.pi)
    s -= len(system) / system.box.volume * np.trapezoid(shell, x, axis=1)
    keep = (q > 0.8) & (q < 15.02)
    damping = np.sinc(q / 15.02) if lorch else np.ones_like(q)
    expected = (
        2 / np.pi * np.sin(np.outer(curve.r, q[keep]))
        @ (q * s * damping)[keep] * (q[1] - q[0])
    )  # fmt: skip
    assert np.ptp(expected) > 3.0
    np.testing.assert_allclose(curve.model, expected, atol=2e-3)


def test_the_damping_of_the_instrument():
    """exp(−(r q_damp)²/2) on the pairs of the model: as a structure factor
    and as a G(r) of a narrow step of q, damped by it at each distance."""
    system = alloy()
    r = np.arange(1.5, 6.0, 0.02)
    for q_damp in (0.0, 0.1):
        data = ScatteringData.from_pdf(
            r, 0 * r, radiation="neutron", q_range=(0.0, 40.0), lorch=True, error=1.0,
            q_damp=q_damp,
        )  # fmt: skip
        model = MeasuredScattering(data, 0.01, 7.0).compare(system).sets[0].model
        if q_damp == 0.0:
            plain = model
    # the damping hardly changes over the width of the resolution, 0.1 Å
    np.testing.assert_allclose(model, plain * np.exp(-0.5 * (r * 0.1) ** 2), atol=0.03)
    assert abs(model - plain).max() > 0.3


def test_the_smoothing_of_an_analytic_shell():
    """S(q) of a Gaussian of G(r) at r0: smoothed, it is the transform of the
    Gaussian times the window, known by quadrature."""
    q = np.arange(0.05, 30.0, 0.05)
    width, place = 0.12, 4.0
    s = 1 + np.sqrt(2 * np.pi) * width * np.exp(-0.5 * (q * width) ** 2) * np.sin(
        q * place
    ) / q  # fmt: skip
    r = np.linspace(0, 9.0, 9001)
    shell = np.exp(-0.5 * ((r - place) / width) ** 2) * np.sinc(r / 9.0)
    exact = 1 + np.trapezoid(shell * np.sin(np.outer(q, r)), r, axis=1) / q
    smooth = _smoothed(q, s, 9.0)
    inside = q <= q[-1] - 2 * np.pi / 9.0
    np.testing.assert_allclose(smooth[inside], exact[inside], atol=2e-3)
    assert abs(s - exact).max() > 0.05


def test_what_lies_below_data_that_begin_in_a_peak_is_left_out():
    """The curve of a glass with its first peak at 2.65 1/Å, from 0.5, 1.5 and
    2.0 1/Å on."""
    q = np.arange(0.5, 14.0, 0.05)
    s = 1 + 2.6 * np.exp(-0.5 * ((q - 2.65) / 0.25) ** 2) - np.exp(
        -((q / 2.2) ** 8)
    )  # fmt: skip
    whole = _smoothed(q, s, 15.0)
    step = 2 * np.pi / 15.0
    for start, left_out in ((0.5, False), (1.5, False), (2.0, True), (2.4, True)):
        keep = q > start - 1e-9
        data = ScatteringData(q[keep], s[keep], radiation="xray", error=0.01)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            calculator = MeasuredScattering(data, 0.01)
        assert len(caught) == (1 if left_out else 0), start
        system = build_crystal("fcc", 3.7, elements="Cu", repeat=(9, 9, 9))
        curve = calculator.compare(system).sets[0]
        assert curve.q[0] >= start + (step if left_out else 0) - 1e-9
        assert curve.q[0] < start + (step if left_out else 0) + 0.06
        assert curve.q[-1] <= q[-1] - step + 1e-9
        error = abs(curve.smoothed - whole[np.isin(q, curve.q)]).max()
        assert error < 0.015, start


SETS = {
    "xray": {},
    "scale": {"scale": True},
    "offset": {"offset": True},
    "both": {"scale": True, "offset": True},
    "damped": {"q_damp": 0.15},
}


@pytest.mark.parametrize("name", SETS)
def test_forces_and_virial_against_finite_differences(name):
    """The energy has a kink where a pair crosses the cutoff, so the steps of
    the strain are small."""
    system = sample()
    data = near(system, "xray", 5.5, shift=0.1, **SETS[name])
    check_calculator(
        MeasuredScattering(data, 0.02, 5.5),
        system,
        displacement=1e-5,
        rtol=3e-6,
        atol=5e-6,
    )


def test_forces_of_several_curves_and_a_pair_distribution_function():
    system = sample(np.diag([12.0, 13.0, 14.0]))
    r = np.arange(1.0, 4.5, 0.05)
    blank = ScatteringData.from_pdf(
        r, 0 * r, radiation="xray", q_range=(0.8, 15.0), lorch=True, error=0.1
    )
    g = MeasuredScattering(blank, 1.0, 5.5).compare(system).sets[0].model
    pdf = ScatteringData.from_pdf(
        r, 0.9 * g + 0.2 * np.sin(3 * r), radiation="xray", q_range=(0.8, 15.0),
        lorch=True, error=0.1, scale=True,
    )  # fmt: skip
    sets = [
        near(system, "xray", 5.5, scale=True, offset=True, shift=0.1),
        near(system, "neutron", 5.5, weights={"Cu": -3.0, "Zr": 9.0}, offset=True),
        pdf,
    ]
    check_calculator(
        MeasuredScattering(sets, 0.02, 5.5), system, displacement=1e-5, rtol=3e-6,
        atol=5e-6,
    )  # fmt: skip


@pytest.mark.filterwarnings("ignore:the fitted scale")
def test_scale_and_offset_as_least_squares():
    system = sample()
    q = np.arange(0.5, 12.0, 0.08)
    error = 0.01 + 0.002 * q
    s = 0.97 * brute_force(system, q, "xray", 5.5) + 0.04 + 0.02 * np.sin(5 * q)
    for scale, offset in ((True, True), (True, False), (False, True)):
        data = ScatteringData(
            q, s, radiation="xray", error=error, scale=scale, offset=offset
        )
        plain = ScatteringData(q, s, radiation="xray", error=error)
        raw = MeasuredScattering(plain, 0.3, 5.5).compare(system).sets[0]
        fit = MeasuredScattering(data, 0.3, 5.5).compare(system)
        curve = fit.sets[0]
        w = 1 / error[np.isin(q, raw.q)]
        rows = [raw.model * w] * scale + [w] * offset
        target = (raw.smoothed - (0 if scale else raw.model)) * w
        found, left, *_ = np.linalg.lstsq(np.array(rows).T, target, rcond=None)
        values = list(found)
        assert curve.scale == pytest.approx(values.pop(0) if scale else 1.0, rel=1e-9)
        assert curve.offset == pytest.approx(
            values.pop(0) if offset else 0.0, abs=1e-10
        )
        assert curve.misfit == pytest.approx(left[0] / len(raw.q), rel=1e-9)
        assert fit.energies[0] == pytest.approx(
            0.5 * 0.3 * len(system) * curve.misfit, rel=1e-12
        )
        np.testing.assert_allclose(
            curve.model, curve.scale * raw.model + curve.offset, rtol=1e-12
        )


def test_the_mean_over_the_curves_is_over_all_their_points():
    """A curve in two halves with the same errors costs what it costs whole,
    and a curve given twice what it costs once; a longer curve counts more."""
    system = sample()
    r = np.arange(1.0, 4.5, 0.05)
    options = {"radiation": "xray", "q_range": (0.8, 15.0), "error": 0.1}
    whole = ScatteringData.from_pdf(r, np.sin(3 * r), **options)
    halves = [
        ScatteringData.from_pdf(r[part], np.sin(3 * r[part]), **options)
        for part in (slice(None, 30), slice(30, None))
    ]
    one = MeasuredScattering(whole, 0.02, 5.5)
    two = MeasuredScattering(halves, 0.02, 5.5)
    a, b = one.compute(system), two.compute(system)
    assert b.energy == pytest.approx(a.energy, rel=1e-12)
    np.testing.assert_allclose(b.forces, a.forces, atol=1e-10)
    np.testing.assert_allclose(b.virial, a.virial, atol=1e-9)
    fit = two.compare(system)
    counts = [30, len(r) - 30]
    mean = np.dot(counts, [c.misfit for c in fit.sets]) / len(r)
    assert fit.misfit == pytest.approx(mean, rel=1e-12)
    assert a.energy == pytest.approx(0.5 * 0.02 * len(system) * mean, rel=1e-12)
    s = near(system, "neutron", 5.5)
    assert MeasuredScattering([s, s], 0.02, 5.5).compute(system).energy == (
        pytest.approx(
            MeasuredScattering(s, 0.02, 5.5).compute(system).energy, rel=1e-12
        )
    )


def test_the_same_bits_for_any_threads_and_order():
    system = alloy()
    data = [near(system, "xray", 7.0, scale=True), near(system, "neutron", 7.0)]
    calculator = MeasuredScattering(data, 0.05, 7.0)
    before = get_num_threads()
    try:
        set_num_threads(1)
        first = calculator.compute(system, ("energy", "forces", "virial"))
        for threads in (2, 3, 7):
            set_num_threads(threads)
            again = calculator.compute(system, ("energy", "forces", "virial"))
            assert again.energy == first.energy
            np.testing.assert_array_equal(again.forces, first.forces)
            np.testing.assert_array_equal(again.virial, first.virial)
    finally:
        set_num_threads(before)
    order = np.random.default_rng(0).permutation(len(system))
    mixed = System(
        box=system.box,
        positions=system["positions"][order],
        elements=system["element"][order],
    )
    other = calculator.compute(mixed)
    np.testing.assert_array_equal(other.forces, first.forces[order])
    # what goes from one atom to another is the same whole number
    assert abs(first.forces.sum(axis=0)).max() < 1e-11


def test_whole_numbers_do_not_overflow():
    """The digits go down as the pairs may be more: of a crowd of atoms at one
    place, every pair in one interval."""
    n = 3000
    positions = np.full((n, 3), 5.0)
    pairs = native.scattering_pairs(
        positions,
        np.zeros(n, dtype=np.int32),
        1,
        20.0 * np.eye(3),
        np.zeros(3),
        5.0,
        50,
    )
    exact = n * (n - 1) // 2
    assert exact <= pairs.most_pairs <= n * n
    counts, unit = pairs.histogram()
    assert counts.min() >= 0
    np.testing.assert_allclose(counts[0, :3] * unit, exact * np.array([1, 4, 1]) / 6)
    assert counts.sum() * unit == pytest.approx(exact, rel=1e-10)
    # 2^62 holds every sum: as many pairs as there can be, each below 2/3
    bits = -np.log2(unit)
    assert bits == np.floor(bits)
    assert pairs.most_pairs * 2.0**bits < 2.0**62
    # the forces of enormous slopes as well
    positions[1::2, 0] += 0.05
    pairs = native.scattering_pairs(
        positions,
        np.zeros(n, dtype=np.int32),
        1,
        20.0 * np.eye(3),
        np.zeros(3),
        5.0,
        50,
    )
    splines = np.zeros((1, 53))
    splines[0, :] = 1e6 * np.arange(53)
    forces, virial = pairs.forces(splines, n)
    np.testing.assert_allclose(forces[::2, 0], 1e7 * n / 2, rtol=1e-9)
    np.testing.assert_allclose(forces[1::2, 0], -1e7 * n / 2, rtol=1e-9)
    assert virial[0, 0] == pytest.approx(-1e7 * 0.05 * (n / 2) ** 2, rel=1e-9)


def has_table():
    if importlib.util.find_spec("lammps") is None:
        return False
    import lammps

    lmp = lammps.lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
    try:
        return lmp.has_style("pair", "table")
    finally:
        lmp.close()


@pytest.mark.skipif(not has_table(), reason="needs LAMMPS")
def test_as_a_tabulated_pair_potential_of_lammps(tmp_path):
    """With the difference from the data held, the term is a pair potential and
    a pressure: that potential by its formula, in LAMMPS."""
    system, cutoff, weight = alloy(), 7.0, 0.05
    radiations = ("xray", "neutron")
    calculator = MeasuredScattering(
        [near(system, k, cutoff, shift=0.1) for k in radiations], weight, cutoff
    )
    result = calculator.compute(system, ("energy", "forces", "virial"))
    fit = calculator.compare(system)
    points = sum(len(c.q) for c in fit.sets)
    n = len(system)
    r = np.linspace(0.5, cutoff, 6001)
    start, end = r[[0, -1]].tolist()
    names = ["Al", "Cu", "Zr"]
    energy = {}
    pressure = 0.0
    for curve, radiation in zip(fit.sets, radiations):
        slope = weight * n / points * (curve.model - curve.smoothed) / 0.02**2
        found, species, w = weights_of(system, curve.q, radiation)
        assert list(found) == names
        mean = w[species].mean(axis=0)
        kernel = np.sinc(np.outer(curve.q, r) / np.pi) * np.sinc(r / cutoff)
        for a in range(3):
            for b in range(a, 3):
                u = (slope * 2 * w[a] * w[b] / (n * mean**2)) @ kernel
                energy[a, b] = energy.get((a, b), 0.0) + u
        pressure -= slope @ uniform_part(curve.q, cutoff) * n / system.box.volume
    path = tmp_path / "pairs.table"
    with open(path, "w") as file:
        for (a, b), u in energy.items():
            file.write(f"\nP{a}{b}\nN {len(r)} R {start!r} {end!r}\n\n")
            slopes = -np.gradient(u, r, edge_order=2)
            for k, row in enumerate(zip(r.tolist(), u.tolist(), slopes.tolist())):
                file.write(f"{k + 1} {row[0]!r} {row[1]!r} {row[2]!r}\n")
    commands = [f"pair_style table spline {len(r)}"] + [
        f"pair_coeff {a + 1} {b + 1} {path} P{a}{b} {cutoff!r}" for a, b in energy
    ]
    lammps = LAMMPS("\n".join(commands), names)
    other = lammps.compute(system, ("energy", "forces", "virial"))
    assert abs(result.forces).max() > 0.05
    np.testing.assert_allclose(
        result.forces, other.forces, atol=2e-5 * abs(result.forces).max()
    )
    scale = abs(result.virial).max()
    np.testing.assert_allclose(
        result.virial, other.virial + pressure * np.eye(3), atol=3e-5 * scale
    )


# -- with a potential in molecular dynamics -----------------------------


def liquid():
    """A few atoms that repel each other, and data of another such liquid."""
    rng = np.random.default_rng(5)
    grid = np.stack(np.meshgrid(*[np.arange(3)] * 3), -1).reshape(-1, 3)[:20]
    positions = (grid + 0.5) * 3.0 + rng.normal(0, 0.2, (20, 3))
    system = System(box=Box(9.0 * np.eye(3)), positions=positions, elements=["Ar"] * 20)
    q = np.arange(0.8, 12.0, 0.1)
    s = 1 + 1.1 * np.exp(-0.5 * ((q - 2.4) / 0.35) ** 2) - np.exp(-0.5 * q**2)
    return system, ScatteringData(q, s, radiation="neutron", error=0.04)


def test_the_ensemble_is_that_of_hybrid_reverse_monte_carlo():
    """Moves of single atoms in NumPy, accepted by the energy over kT and half
    of chi², each with its own sum over the pairs, against a dynamics with the
    weight kT M / N."""
    system, data = liquid()
    cutoff, kt = 4.4, BOLTZMANN * 600.0
    n, length = len(system), 9.0
    epsilon, sigma, reach = 0.02, 2.7, 4.4
    probe = MeasuredScattering(data, 1.0, cutoff).compare(system).sets[0]
    q, target, points = probe.q, probe.smoothed, len(probe.q)
    flat = 1 - n / length**3 * uniform_part(q, cutoff)
    # the curve of one pair at each distance, and its energy
    table_r = np.linspace(0, cutoff, 4401)
    table = np.sinc(np.outer(table_r, q) / np.pi) * np.sinc(table_r / cutoff)[:, None]
    table *= 2 / n

    def parts(x, k):
        d = np.delete(x, k, axis=0) - x[k]
        r = np.sqrt(((d - length * np.round(d / length)) ** 2).sum(1))
        r = r[r < cutoff]
        t = (sigma / r) ** 6
        shifted = (sigma / reach) ** 6
        energy = 4 * epsilon * (t * (t - 1) - shifted * (shifted - 1)).sum()
        return table[np.rint(r * 1000).astype(int)].sum(0), energy

    rng = np.random.default_rng(2)
    x = np.array(system["positions"])
    s = flat + sum(parts(x, k)[0] for k in range(n)) / 2
    energy = sum(parts(x, k)[1] for k in range(n)) / 2
    chi2 = (((s - target) / 0.04) ** 2).sum()
    moves, rows = 40000, []
    for move in range(moves):
        k = int(rng.integers(n))
        old = parts(x, k)
        before = x[k].copy()
        x[k] += rng.uniform(-0.45, 0.45, 3)
        new = parts(x, k)
        trial = s + new[0] - old[0]
        chi2_trial = (((trial - target) / 0.04) ** 2).sum()
        cost = (new[1] - old[1]) / kt + 0.5 * (chi2_trial - chi2)
        if cost <= 0 or rng.random() < np.exp(-cost):
            s, chi2, energy = trial, chi2_trial, energy + new[1] - old[1]
        else:
            x[k] = before
        if move >= moves // 10 and move % 10 == 0:
            rows.append((energy, chi2 / points))

    def mean(values):
        blocks = np.array(values)[: len(values) // 10 * 10].reshape(10, -1, 2).mean(1)
        return blocks.mean(0), blocks.std(0, ddof=1) / np.sqrt(10)

    potential = LennardJones((epsilon, sigma), reach, shift=True)
    measured = MeasuredScattering(data, kt * points / n, cutoff)
    md = MolecularDynamics(system, Overlay([potential, measured]), timestep=0.005)
    md.velocities(600.0, seed=3)
    options = {"ensemble": "nvt", "temperature": 600.0, "thermostat": "langevin"}
    md.run(2000, seed=1, thermostat_damping=0.2, **options)
    found = []
    for frame in md.iterate(
        20000, save_every=10, thermo=10, seed=1, thermostat_damping=0.2, **options
    ):
        misfit, part = measured._misfits(frame)
        found.append((md._latest["potential_energy"] - part, misfit[0]))
    (a, da), (b, db) = mean(rows), mean(found)
    # the data matter: the start is far from them
    assert probe.misfit > 1.3 * a[1]
    assert np.all(np.abs(a - b) < 5 * np.hypot(da, db)), (a, da, b, db)
    # sharp enough to tell; the error of ten blocks scatters by a quarter itself
    assert np.all(np.hypot(da, db) < [0.03, 0.1]), (da, db)


def test_the_energy_is_kept_to_the_square_of_the_time_step():
    """Of four atoms close together: no pair crosses a cutoff, where the
    forces jump."""
    _, data = liquid()
    place = 3.0 + 1.95 * np.array([[0, 0, 0], [1, 1, 0], [1, 0, 1], [0, 1, 1]])
    system = System(box=Box(9.0 * np.eye(3)), positions=place, elements=["Ar"] * 4)
    parts = [LennardJones((0.02, 2.7), 4.4, shift=True)]
    parts.append(MeasuredScattering(data, 0.02, 4.4))
    drifts = []
    for timestep in (0.004, 0.002):
        md = MolecularDynamics(system, Overlay(parts), timestep=timestep)
        md.velocities(300.0, seed=3)
        md.run(round(0.4 / timestep), thermo=1)
        total = md.thermo["total_energy"].to_numpy()
        drifts.append(np.std(total))
    assert 3.0 < drifts[0] / drifts[1] < 5.0
    assert drifts[1] < 1e-3


@pytest.mark.parametrize("potential", ["EAM", "NEP"])
def test_beside_a_potential_of_many_bodies(potential, tmp_path):
    """In an Overlay the forces and virials are the sums of both, and a run
    keeps the sum of the energies."""
    from .eam_files import alloy as compressed
    from .nep_files import write_nep

    if potential == "EAM":
        system, model = alloy(), EAM.zhou(["Cu", "Zr", "Al"])
    else:
        system = compressed(seed=3, jitter=0.1, a=3.6)
        model = NEP(write_nep(tmp_path / "nep.txt", zbl="universal"))
    cutoff = 0.49 * system.box.thickness.min()
    measured = MeasuredScattering(near(system, "xray", cutoff), 0.05, cutoff)
    both = Overlay([model, measured])
    names = ("energy", "forces", "virial")
    parts = [p.compute(system, names) for p in (model, measured)]
    found = both.compute(system, names)
    assert np.abs(parts[1].forces).max() > 0.01
    for name in names:
        np.testing.assert_allclose(
            getattr(found, name),
            getattr(parts[0], name) + getattr(parts[1], name),
            rtol=1e-10,
            atol=1e-10,
        )
    md = MolecularDynamics(system, both, timestep=0.0005)
    md.velocities(100.0, seed=1)
    md.run(100, thermo=10)
    total = md.thermo["total_energy"].to_numpy()
    kinetic = md.thermo["kinetic_energy"].to_numpy()
    assert np.ptp(total) < 0.02 * max(np.ptp(kinetic), 0.1)


def test_a_barostat_gets_the_pressure_of_the_data():
    """The pressure of the thermodynamic state is that of both parts, and the
    barostat brings it to the one asked for."""
    system = alloy()
    data = near(system, "xray", 5.5, shift=0.1)
    measured = MeasuredScattering(data, 0.3, 5.5)
    potential = LennardJones((0.1, 2.55), 5.0, shift=True)
    md = MolecularDynamics(system, Overlay([potential, measured]), timestep=0.002)
    md.velocities(300.0, seed=1)
    md.run(1)
    row, now = md._latest, md.system
    virials = [
        np.trace(p.compute(now, ("virial",)).virial) for p in (potential, measured)
    ]
    kinetic = 2 * row["kinetic_energy"]
    gpa = 160.2176634
    assert row["pressure"] == pytest.approx(
        gpa * (kinetic + sum(virials)) / (3 * now.box.volume), rel=1e-9
    )
    assert abs(virials[1]) > 1.0
    md.run(1500, ensemble="npt", temperature=300.0, pressure=2.0)
    late = md.thermo["pressure"].to_numpy()[-8:]
    assert late.mean() == pytest.approx(2.0, abs=1.0)


# -- what is refused ----------------------------------------------------


def test_data_are_checked():
    q = np.arange(0.5, 10.0, 0.05)
    s = np.ones_like(q)
    options = {"radiation": "xray", "error": 0.01}
    for x, y, more, message in (
        (q, s[:-1], {}, "two arrays of one length"),
        (q[:9], s[:9], {}, "10 points at least"),
        (q, s * np.nan, {}, "finite"),
        (q - 0.5, s, {}, "positive and increasing"),
        (q[::-1], s, {}, "positive and increasing"),
        (q, s, {"error": [0.1, 0.2]}, "error must be one number"),
        (q, s, {"error": 0.0}, "error must be positive"),
        (q, "text", {}, "must be numbers"),
        (q, s, {"radiation": "electron"}, "radiation must be one of"),
        (q * 10, s, {}, "75.40"),
        (q, s, {"q_damp": -1.0}, "q_damp"),
    ):
        with pytest.raises(InvalidParameter, match=message):
            ScatteringData(x, y, **{**options, **more})
    for q_range in ((5.0, 2.0), 3.0, (-1.0, 2.0), ("a", "b")):
        with pytest.raises(InvalidParameter, match="q_range"):
            ScatteringData.from_pdf(q, s, q_range=q_range, **options)
    data = ScatteringData(q, s, **options)
    assert repr(data) == "ScatteringData(S(q), xray, 190 points, 0.5 to 9.95 1/Å)"
    assert len(data) == 190
    with pytest.raises(ValueError, match="read-only"):
        data.y[0] = 2.0


def test_the_calculator_refuses_what_it_cannot_do():
    q = np.arange(0.5, 12.0, 0.08)
    data = ScatteringData(q, np.ones_like(q), radiation="xray", error=0.01)
    for given in (3, [data, 3], []):
        with pytest.raises(InvalidParameter, match="data"):
            MeasuredScattering(given, 0.01)
    for weight in (-1.0, np.nan, "a", True):
        with pytest.raises(InvalidParameter, match="weight"):
            MeasuredScattering(data, weight)
    with pytest.raises(InvalidParameter, match="cutoff"):
        MeasuredScattering(data, 0.01, 0.0)
    wide = ScatteringData(q[::4], np.ones(len(q[::4])), radiation="xray", error=0.01)
    with pytest.raises(InvalidParameter, match="apart"):
        MeasuredScattering(wide, 0.01)
    short = ScatteringData(q[:12], np.ones(12), radiation="xray", error=0.01)
    with pytest.raises(InvalidParameter, match="can be compared"):
        MeasuredScattering(short, 0.01)
    calculator = MeasuredScattering(data, 0.01, 5.5)
    assert repr(calculator) == (
        "MeasuredScattering([ScatteringData(S(q), xray, 144 points, 0.5 to 11.94 "
        "1/Å)], weight=0.01, cutoff=5.5)"
    )
    system = sample()
    with pytest.raises(InvalidParameter, match="periodic"):
        calculator.compute(
            System(
                box=Box(system.box.matrix, pbc=(True, True, False)),
                positions=system["positions"],
                elements=["Cu"] * len(system),
            )
        )
    with pytest.raises(InvalidParameter, match="twice the"):
        calculator.compute(sample(10.9 * np.eye(3)))
    with pytest.raises(MissingProperty, match="element"):
        calculator.compute(System(box=system.box, positions=system["positions"]))
    with pytest.raises(InvalidParameter, match="without atoms"):
        calculator.compute(
            System(box=system.box, positions=np.zeros((0, 3)), elements=[])
        )
    with pytest.raises(InvalidParameter, match="does not compute"):
        calculator.compute(system, ("atomic_energies",))
    for frames in ([], [3]):
        with pytest.raises(InvalidParameter, match="several"):
            calculator.compare(frames)
    with pytest.raises(InvalidParameter, match="LAMMPS engine"):
        MolecularDynamics(system, calculator, engine="lammps")


def test_weights_of_zero_mean_and_scales_far_off():
    system = sample().with_columns(element=np.array(["Zr", "Cu"] * 30))
    data = near(system, "neutron", 5.5, weights={"Zr": 1.5, "Cu": -1.5})
    with pytest.raises(InvalidParameter, match="mean weight"):
        MeasuredScattering(data, 0.01, 5.5).compute(system)
    q = np.arange(0.5, 12.0, 0.08)
    s = brute_force(system, q, "xray", 5.5)
    for factor in (0.9, -0.5):
        data = ScatteringData(
            q, 1 - factor + factor * s, radiation="xray", error=0.01, scale=True,
            offset=True,
        )  # fmt: skip
        calculator = MeasuredScattering(data, 0.01, 5.5)
        if factor > 0:
            with pytest.warns(UserWarning, match="fitted scale"):
                fit = calculator.compare(system)
            assert 0.5 < fit.sets[0].scale < 0.95
        else:
            with pytest.raises(CalculationFailed, match="nothing in common"):
                calculator.compute(system)


def test_the_mean_and_the_scatter_of_frames():
    systems = [sample(seed=k) for k in range(3)]
    calculator = MeasuredScattering(near(systems[0], "xray", 5.5), 0.01, 5.5)
    each = [calculator.compare(s) for s in systems]
    both = calculator.compare(iter(systems))
    curves = np.array([c.sets[0].model for c in each])
    np.testing.assert_allclose(both.sets[0].model, curves.mean(0), rtol=1e-12)
    np.testing.assert_allclose(both.sets[0].scatter, curves.std(0), atol=1e-12)
    np.testing.assert_allclose(both.energies, [c.energies[0] for c in each])
    left = (both.sets[0].model - both.sets[0].smoothed) / 0.02
    assert both.misfit == pytest.approx(np.mean(left**2), rel=1e-12)
    assert not each[0].sets[0].scatter.any()


# -- on the GPU, by the stand-in; tests/cuda has the kernels themselves --


@pytest.fixture
def device(monkeypatch):
    from mdapy.calculators import _gpu

    from .gpu_stand_in import stand_in

    module = stand_in()
    monkeypatch.setattr(_gpu, "cuda", lambda: module)
    return module


def test_on_the_gpu_as_on_the_processor(device):
    system = sample(seed=7)
    data = [near(system, r, 5.5) for r in ("xray", "neutron")]
    here = MeasuredScattering(data, 0.05, 5.5)
    there = MeasuredScattering(data, 0.05, 5.5, device="cuda")
    assert (there.device, there.precision) == ("cuda", "mixed")
    assert repr(there).endswith("cutoff=5.5, device='cuda', precision='mixed')")
    names = ("energy", "forces", "virial")
    a, b = here.compute(system, names), there.compute(system, names)
    for name in names:
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), rtol=1e-11,
                                   atol=1e-11)  # fmt: skip
    np.testing.assert_allclose(here._misfits(system)[0], there._misfits(system)[0])
    curves = [c.compare([system, sample(seed=8)]).sets[1].model for c in (here, there)]
    np.testing.assert_allclose(*curves, rtol=1e-11)
    double = there._in_double()
    assert double.precision == "double" and double._in_double() is double
    assert there._in_double() is double
    with pytest.raises(InvalidParameter, match="less than twice"):
        MeasuredScattering(data, 0.05, 15.0, device="cuda").compute(system)
    with pytest.raises(InvalidParameter, match="scattering length"):
        there.compute(system.with_columns(element=["Tc"] * len(system)))


def test_beside_a_potential_on_the_gpu(device):
    """The species are those of the potential, in its order."""
    system = alloy()
    data = near(system, "xray", 5.5)
    names = ("energy", "forces", "virial")

    def both(device, *more):
        # elements in another order than the atomic numbers, one without atoms
        potential = EAM.zhou(["Zr", "Fe", "Al", "Cu"], device=device)
        measured = MeasuredScattering(data, 0.05, 5.5, device=device)
        return Overlay([*more, measured, potential])

    here, there = both("cpu"), both("cuda")
    a, b = here.compute(system, names), there.compute(system, names)
    for name in names:
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), rtol=1e-9,
                                   atol=1e-9)  # fmt: skip
    found = []
    for calculator in (here, there):
        md = MolecularDynamics(system, calculator, timestep=0.001)
        md.velocities(300.0, seed=1)
        md.run(5)
        found.append(md.system["positions"])
    np.testing.assert_allclose(*found, atol=1e-9)
    assert there._in_double().precision == "double"
    # two curves alone, by the atomic numbers
    alone = Overlay([there.calculators[0]] * 2).compute(system, names)
    once = there.calculators[0].compute(system, names)
    np.testing.assert_allclose(alone.forces, 2 * once.forces, atol=1e-12)
    nameless = LennardJones((0.1, 2.55), 5.0, device="cuda")
    with pytest.raises(InvalidParameter, match="names its elements"):
        Overlay([nameless, there.calculators[0]])
    with pytest.raises(InvalidParameter, match="all be on the processor or all"):
        Overlay([EAM.zhou(["Cu"]), there.calculators[0]])
    neutron = near(system, "neutron", 5.5)
    lacking = Overlay(
        [
            LennardJones({e: (0.1, 2.55) for e in ("Cu", "Tc")}, 5.0, device="cuda"),
            MeasuredScattering(neutron, 0.05, 5.5, device="cuda"),
        ]
    )
    with pytest.raises(InvalidParameter, match="no weight"):
        lacking.compute(system.with_columns(element=["Tc"] * len(system)))


@pytest.mark.parametrize("where", ["cpu", "cuda"])
def test_several_processes_are_refused(device, where):
    from mdapy.simulation._domain import _reach

    measured = MeasuredScattering(near(alloy(), "xray", 5.5), 0.05, 5.5, device=where)
    both = Overlay([EAM.zhou(["Zr", "Cu", "Al"], device=where), measured])
    for calculator in (measured, both):
        with pytest.raises(InvalidParameter, match="does not split measured"):
            _reach(calculator)
