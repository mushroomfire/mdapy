# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The solver of the orbital-free DFT, on the processor and on the GPU: the
energies of a density against sums written here with NumPy, the potential, the
forces and the strain derivatives against differences of energies, electrons at
a temperature against the free electron gas, and the same bits at each run."""

import functools
import math

import numpy as np
import pytest
from mdapy._core import orbital_free as processor

from mdapy import get_num_threads, set_num_threads
from mdapy.calculators._dft import ewald, radial
from mdapy.calculators._dft.psp8 import read_pseudopotential
from mdapy.calculators._orbital_free import carter, gas

from dft import gpu
from dft import orbital_free_ions as ions

GRADIENT, WANG_TETER, CARTER, LKT, EXTENDED = 0, 1, 2, 3, 4
KAPPA = 1 / (2 * (4 / 3) ** (1 / 3) - 1)  # of the extended Wang and Teter
THOMAS_FERMI = 0.3 * (3 * math.pi**2) ** (2 / 3)
PARTS = ("gradient", "local", "nonlocal", "external", "hartree")
# four atoms off their sites in an oblique cell, bohr
CELL = np.array([[7.8, 0.3, -0.1], [0.5, 7.7, 0.25], [-0.2, 0.45, 8.0]])
PLACES = np.array(
    [[0.01, 0.97, 0.02], [0.03, 0.52, 0.49], [0.48, 0.0, 0.53], [0.51, 0.47, 0.99]]
)
KINDS = [0, 0, 1, 0]
ELECTRONS = 11.0


@pytest.fixture(params=["processor", "gpu"])
def native(request):
    return processor if request.param == "processor" else gpu.device()


@functools.cache
def species():
    """The two ions as the solver takes them."""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as folder:
        read = [read_pseudopotential(p) for p in ions.write(Path(folder)).values()]
    return [
        (radial.local_table(p, 4000, 1.0).tolist(), p.valence, radial.alpha(p, 1.0))
        for p in read
    ]


def make(native, kinetic, grid=(18, 18, 18), functional="lda_pw", kt=0.0, weight=1.0,
         reference=0.0, cell=CELL, most=0.0):  # fmt: skip
    of = carter if kinetic == CARTER else gas
    used = kt > 0 or kinetic == CARTER
    solver = native.OrbitalFree(
        grid=list(grid), kinetic=kinetic, functional=functional, species=species(), kt=kt,
        weight=weight, reference=reference, table=of.table().ravel().tolist() if used else [],
        table_first=of.FIRST, table_step=of.STEP, most=most,
    )  # fmt: skip
    place(solver, cell, PLACES, kt)
    return solver


def place(solver, cell, places, kt=0.0):
    density = ELECTRONS / abs(np.linalg.det(cell))
    solver.place(cell, places, KINDS, gas.response(density, kt))


def ground(solver, order=0):
    out = solver.minimize(order, 1e-14, 200, None)
    assert out["converged"]
    return out


def some_phi(grid, cell=CELL, seed=0):
    """The root of a density of the electrons, smooth and far from uniform."""
    rng = np.random.default_rng(seed)
    x = np.stack(np.meshgrid(*[np.arange(n) / n for n in grid], indexing="ij"), -1)
    phi = np.ones(grid)
    for m in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, -1), (2, 0, 1)):
        phi += 0.12 * np.cos(2 * math.pi * (x @ np.array(m) + rng.random()))
    volume = abs(np.linalg.det(cell))
    return phi * math.sqrt(ELECTRONS / ((phi**2).mean() * volume))


def waves(grid, cell):
    """The waves of the whole box, with those at its ends, and which of them
    a first derivative keeps."""
    m = [np.fft.fftfreq(n, 1 / n) for n in grid]
    inside = [2 * np.abs(k) != n for k, n in zip(m, grid)]
    b = 2 * math.pi * np.linalg.inv(cell).T
    m = np.stack(np.meshgrid(*m, indexing="ij"), -1)
    keep = np.logical_and.reduce(np.meshgrid(*inside, indexing="ij"))
    return m, m @ b, keep


def lindhard(eta):
    with np.errstate(divide="ignore", invalid="ignore"):
        f = 0.5 + (1 - eta**2) / (4 * eta) * np.log(np.abs((1 + eta) / (1 - eta)))
    return np.where(eta < 1e-6, 1.0, f)


def carter_kernel(eta):
    """w over C by its integral, term by term of a fine sum."""
    decay, wave = (10 - 2.7) / 2, math.sqrt(20 - ((10 - 2.7) / 2) ** 2)
    x, weight = np.polynomial.legendre.leggauss(200)
    out = np.zeros(len(eta))
    for k, e in enumerate(eta):
        middle = min(max(-math.log(e), 0.0), 12.0)  # where the argument of G is 1
        for low, high in ((0.0, middle), (middle, 12.0)):
            u = 0.5 * (low + high) + 0.5 * (high - low) * x
            y = e * np.exp(u)
            closed = np.minimum(y, 40)
            g = 1 / lindhard(closed) - 3 * closed**2 - 1
            g = np.where(y > 40, -1.6 - 24 / 175 / y**2, g)  # two terms of its series
            f = np.exp(-decay * u) * np.sin(wave * u) * g
            out[k] += 0.5 * (high - low) * (weight * f).sum()
    return 20 / wave * out


def exact_carter(phi, cell, nodes=16):
    """The nonlocal energy of Wang, Govind and Carter with the wave vector of
    each pair of points, 2 kF = (kF(r)^gamma / 2 + kF(r')^gamma / 2)^(1 / gamma)
    2, by a sum over all pairs: the kernel between two points is interpolated by
    polynomials between its values at some wave vectors."""
    grid, volume, gamma = phi.shape, abs(np.linalg.det(cell)), 2.7
    n = (phi**2).ravel()
    q = np.sqrt((waves(grid, cell)[1] ** 2).sum(-1)).ravel()
    k = (3 * math.pi**2 * n) ** (gamma / 3)
    pairs = np.log(0.5 * (k[:, None] + k)) / gamma
    low, high = pairs.min() - 1e-9, pairs.max() + 1e-9
    angle = math.pi * (np.arange(nodes) + 0.5) / nodes
    level = 0.5 * (low + high) + 0.5 * (high - low) * np.cos(angle)
    index = np.stack(np.unravel_index(np.arange(n.size), grid), -1)
    apart = (index[:, None] - index) % np.array(grid)
    apart = np.ravel_multi_index(tuple(np.moveaxis(apart, -1, 0)), grid)
    distinct, back = np.unique(q[1:].round(12), return_inverse=True)
    above = below = 0.0
    for j in range(nodes):
        w = np.append(0.0, carter_kernel(distinct / (2 * math.exp(level[j])))[back])
        between = np.fft.ifftn(w.reshape(grid)).real.ravel() * n.size / volume
        share = (-1) ** j * math.sin(angle[j]) / (pairs - level[j])
        above = above + share * between[apart]
        below = below + share
    a, b = n ** ((5 + math.sqrt(5)) / 6), n ** ((5 - math.sqrt(5)) / 6)
    return THOMAS_FERMI * a @ (above / below) @ b * (volume / n.size) ** 2


def references(phi, cell, kinetic, weight=1.0, reference=None):
    """The parts of the energy of a density by their definitions."""
    grid, volume = phi.shape, abs(np.linalg.det(cell))
    m, g, keep = waves(grid, cell)
    g2 = (g**2).sum(-1)
    n = phi**2
    element = volume / n.size
    phi_g, n_g = np.fft.fftn(phi) / n.size, np.fft.fftn(n) / n.size
    out = {"gradient": 0.5 * weight * volume * (g2 * np.abs(phi_g) ** 2).sum()}
    out["local"] = THOMAS_FERMI * (n ** (5 / 3)).sum() * element
    if kinetic == LKT:
        slopes = [
            np.fft.ifftn(1j * g[..., k] * keep * phi_g).real * n.size for k in range(3)
        ]
        s = 2 * np.sqrt(sum(d * d for d in slopes)) / phi
        s /= 2 * (3 * math.pi**2 * n) ** (1 / 3)
        out["local"] = (THOMAS_FERMI * n ** (5 / 3) / np.cosh(1.3 * s)).sum() * element
    out["nonlocal"] = 0.0
    if kinetic == EXTENDED:
        reference = (n ** (KAPPA + 1)).sum() / (n**KAPPA).sum()
    if kinetic in (WANG_TETER, EXTENDED):
        kf = (3 * math.pi**2 * (reference or ELECTRONS / volume)) ** (1 / 3)
        eta = np.sqrt(g2) / (2 * kf)
        kernel = 1 / lindhard(eta) - 3 * eta**2 - 1
        root = np.fft.fftn(n ** (5 / 6)) / n.size
        out["nonlocal"] = (
            0.8 * THOMAS_FERMI * volume * (kernel * np.abs(root) ** 2).sum()
        )
    with np.errstate(divide="ignore"):
        coulomb = np.where(g2 > 1e-12, 4 * math.pi / g2, 0.0)
    out["hartree"] = 0.5 * volume * (coulomb * np.abs(n_g) ** 2).sum()
    external = 0.0
    for kind, element_name in enumerate(ions.IONS):
        where = PLACES[np.array(KINDS) == kind]
        s = np.exp(-2j * math.pi * (m @ where.T)).sum(-1)
        v = ions.transform(element_name, np.sqrt(g2))
        external += (s * v * n_g.conj()).sum().real
    out["external"] = external
    return out


@pytest.mark.parametrize("grid", [(16, 18, 20), (14, 15, 21), (25, 24, 27)])
@pytest.mark.parametrize(
    "kinetic, weight, reference",
    [(GRADIENT, 0.2, 0.0), (WANG_TETER, 1.0, 0.0), (WANG_TETER, 1.0, 0.03), (LKT, 1.0, 0.0),
     (EXTENDED, 1.0, 0.0)],
)  # fmt: skip
def test_energies_of_a_density(native, grid, kinetic, weight, reference):
    """Each part against its sum over the grid and all its waves, on grids of
    even and odd numbers of points; the ions against Ewald's sums over the
    waves one by one, through B-splines."""
    solver = make(native, kinetic, grid, weight=weight, reference=reference)
    phi = some_phi(grid)
    solver.set(phi)
    parts, _ = solver.evaluate(list(grid))
    expected = references(phi, CELL, kinetic, weight, reference)
    for name in PARTS:
        tolerance = 2e-6 if name == "external" else 1e-9
        assert parts[name] == pytest.approx(expected[name], abs=tolerance), name
    charges = np.array([ions.IONS[e][0] for e in ions.IONS])[KINDS]
    assert parts["ions"] == pytest.approx(
        ewald.ewald(CELL, PLACES @ CELL, charges), abs=2e-6
    )
    np.testing.assert_allclose(solver.density(list(grid)), phi**2, rtol=1e-14)


CASES = {
    "wang-teter": dict(kinetic=WANG_TETER),
    "given-reference": dict(kinetic=WANG_TETER, reference=0.03),
    "wang-teter-pbe": dict(kinetic=WANG_TETER, functional="pbe_pw"),
    "extended": dict(kinetic=EXTENDED),
    "extended-pbe": dict(kinetic=EXTENDED, functional="pbe_pw"),
    "carter": dict(kinetic=CARTER),
    "carter-given-reference-pbe": dict(
        kinetic=CARTER, reference=0.03, functional="pbe_pw"
    ),
    "thomas-fermi": dict(kinetic=GRADIENT, weight=0.2),
    "lkt": dict(kinetic=LKT),
    "lkt-pbe": dict(kinetic=LKT, functional="pbe_pw"),
    "hot-gradient": dict(kinetic=GRADIENT, weight=1 / 9, kt=0.1),
    "hot-lkt": dict(kinetic=LKT, kt=0.1),
    "hot-lkt-kdt16": dict(kinetic=LKT, kt=0.5, functional="kdt16"),
    "hot-gradient-gdsmfb": dict(kinetic=GRADIENT, kt=0.02, functional="lda_gdsmfb"),
}


def strained(k, size):
    e = np.zeros((3, 3))
    i, j = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))[k]
    e[i, j] += 0.5 * size
    e[j, i] += 0.5 * size
    return CELL @ (np.eye(3) + e)


@pytest.mark.parametrize("name", CASES)
def test_derivatives(native, name):
    """H phi, the forces and the six strain derivatives are those of the
    energy. No wave of these cells is near 2 kF, where the kernel of Wang and
    Teter has a second derivative without bound and differences are poor."""
    given = CASES[name]
    kt, grid = given.get("kt", 0.0), (18, 18, 18)
    solver = make(native, grid=grid, **given)

    phi = some_phi(grid)
    rng = np.random.default_rng(1)
    change = 0.1 * phi * rng.normal(size=grid)
    change -= phi * (change * phi).sum() / (phi**2).sum()
    solver.set(phi)
    element = abs(np.linalg.det(CELL)) / phi.size
    slope = 2 * element * (solver.evaluate(list(grid))[1] * change).sum()

    def energy_of(x):
        solver.set(phi + x * change)
        return solver.evaluate(list(grid))[0]["energy"]

    h = 1e-3
    wide, near = (energy_of(2 * h) - energy_of(-2 * h), energy_of(h) - energy_of(-h))
    assert slope == pytest.approx((8 * near - wide) / (12 * h), rel=3e-8, abs=1e-9)

    ground(solver)
    forces, strain = solver.forces(), np.array(solver.strain())
    inverse = np.linalg.inv(CELL)

    def energy(cell, places):
        place(solver, cell, places, kt)
        return ground(solver, 1)["energy"]

    solver.keep()
    step = 1e-3
    for atom, axis in ((0, 0), (1, 1), (2, 2)):
        move = np.zeros((4, 3))
        move[atom] = step * inverse[axis]
        by_difference = -(energy(CELL, PLACES + move) - energy(CELL, PLACES - move))
        assert forces[atom, axis] == pytest.approx(by_difference / 2 / step, abs=1e-7)
    for k in range(6):
        up, down = (energy(strained(k, x), PLACES) for x in (step, -step))
        assert strain[k] == pytest.approx(
            (up - down) / 2 / step, rel=2e-6, abs=3e-6 if kt < 0.3 else 1e-5
        )


@pytest.mark.parametrize("kinetic", [GRADIENT, WANG_TETER, CARTER, EXTENDED])
def test_the_response_of_the_uniform_gas(native, kinetic):
    """A small wave in the uniform density: the kinetic energy to second order is
    that of Lindhard's response for Wang and Teter at each wave length, below
    and above 2 kF, and 3 eta^2 + 1 of the Thomas-Fermi one with the von
    Weizsaecker term."""
    cell = np.diag([9.0, 9.0, 9.0])
    density = ELECTRONS / 9.0**3
    kf = (3 * math.pi**2 * density) ** (1 / 3)
    solver = make(native, kinetic, (24, 24, 24), cell=cell)
    x = np.arange(24) / 24
    size = 1e-3
    for m in (1, 2, 3, 5):
        wave = np.cos(2 * math.pi * m * x)[:, None, None] * np.ones((24, 24, 24))

        def kinetic_energy(epsilon):
            solver.set(np.sqrt(density * (1 + epsilon * wave)))
            parts, _ = solver.evaluate([24, 24, 24])
            return parts["gradient"] + parts["local"] + parts["nonlocal"]

        second = (
            kinetic_energy(size) + kinetic_energy(-size) - 2 * kinetic_energy(0.0)
        ) / size**2
        eta = 2 * math.pi * m / 9.0 / (2 * kf)
        inverse = 1 / lindhard(eta) if kinetic != GRADIENT else 1 + 3 * eta**2
        exact = 9.0**3 * density**2 / 2 * math.pi**2 / kf * inverse
        assert second == pytest.approx(float(exact), rel=2e-6)


def kinetic_energy_of(solver, grid):
    parts, h = solver.evaluate(list(grid))
    return parts["gradient"] + parts["local"] + parts["nonlocal"], parts, h


def test_the_reference_density_of_the_density(native):
    """Extended Wang and Teter: a uniform density is its own reference density
    and has the energy of Thomas and Fermi, with a term of the reference density
    in the potential that vanishes; a density shrunk by a factor has the square of
    it times the kinetic energy, which Wang and Teter at a given one do not
    have; and the reference density of the minimum is that of its density."""
    grid = (18, 18, 18)
    solver = make(native, EXTENDED, grid)
    volume = abs(np.linalg.det(CELL))
    density = ELECTRONS / volume
    solver.set(np.full(grid, math.sqrt(density)))
    energy, parts, _ = kinetic_energy_of(solver, grid)
    assert energy == pytest.approx(
        THOMAS_FERMI * density ** (5 / 3) * volume, rel=1e-12
    )
    assert abs(parts["nonlocal"]) < 1e-12 * energy

    for kinetic, same in ((EXTENDED, True), (WANG_TETER, False)):
        energies = []
        for factor in (1.0, 0.7):
            cell = CELL * factor
            solver = make(
                native, kinetic, grid, cell=cell, reference=0.0 if same else 0.03
            )
            solver.set(some_phi(grid, cell))
            energies.append(factor**2 * kinetic_energy_of(solver, grid)[0])
        different = abs(energies[1] / energies[0] - 1)
        assert different < 1e-12 if same else different > 1e-3

    solver = make(native, EXTENDED, grid)
    out = ground(solver)
    n = solver.density(list(grid))
    expected = (n ** (KAPPA + 1)).sum() / (n**KAPPA).sum()
    assert out["reference"] == pytest.approx(expected, rel=1e-12)
    assert expected > 1.05 * density


@functools.cache
def small_wave(size):
    """The root of a density with a wave of a size, and its exact energy."""
    uniform = math.sqrt(ELECTRONS / abs(np.linalg.det(CELL)))
    phi = 1 + size * (some_phi((16, 16, 16))[::2, ::2, ::2] / uniform - 1)
    phi *= uniform / math.sqrt((phi**2).mean())
    return phi, exact_carter(phi, CELL)


def test_the_expansion_of_carter(native):
    """The nonlocal energy against the sum over pairs of points with the kernel
    at the density of each pair: the expansion about the mean density leaves
    out the third order, so that half the wave gives an eighth of the
    difference."""
    grid = (8, 8, 8)
    solver = make(native, CARTER, grid)
    off = []
    for size in (0.2, 0.1):
        phi, exact = small_wave(size)
        solver.set(phi)
        energy = solver.evaluate(list(grid))[0]["nonlocal"]
        off.append(energy - exact)
    assert abs(off[1]) < 1e-3 * abs(energy)
    assert off[0] / off[1] == pytest.approx(8, rel=0.1)


def fermi_integrals(x):
    """I_1/2 and I_3/2 by a fine sum in the root of the energy."""
    du = math.sqrt(max(x, 0.0) + 60.0) / 100_000
    u = (np.arange(100_000) + 0.5) * du
    f = 1 / (1 + np.exp(np.minimum(u * u - x, 700.0)))
    return 2 * du * (f * u * u).sum(), 2 * du * (f * u**4).sum()


@pytest.mark.parametrize("kt", [1e-4, 1.4e-3, 0.02, 0.5, 20.0, 1e4])
@pytest.mark.parametrize("kinetic", [GRADIENT, LKT])
def test_the_uniform_gas_at_a_temperature(native, kinetic, kt):
    """The free energy and the entropy of free electrons, from the degenerate
    series over the table to the classical one: the ends of t = kT / e_F of
    6.7e-3 and 2.2e4 lie between."""
    cell = np.diag([9.0, 9.0, 9.0])
    volume, density = 9.0**3, ELECTRONS / 9.0**3
    solver = make(native, kinetic, (12, 12, 12), kt=kt, cell=cell)
    solver.set(np.full((12, 12, 12), math.sqrt(density)))
    parts, h = solver.evaluate([12, 12, 12])
    # the level of density by bisection
    target = density * math.pi**2 / math.sqrt(2) / kt**1.5
    low, high = -60.0, 1e5
    for _ in range(200):
        x = 0.5 * (low + high)
        low, high = (x, high) if fermi_integrals(x)[0] < target else (low, x)
    half, three = fermi_integrals(x)
    pressure = math.sqrt(2) / math.pi**2 * kt**2.5 * 2 / 3 * three
    free = (density * x * kt - pressure) * volume
    entropy = -(2.5 * pressure - density * x * kt) * volume  # -T S = F - E
    assert parts["local"] == pytest.approx(free, rel=1e-7)
    assert parts["entropy_term"] == pytest.approx(
        entropy, rel=1e-5, abs=1e-7 * abs(free)
    )
    assert abs(parts["gradient"]) < 1e-10 * abs(free)


def test_the_table_of_the_gas():
    """The series of both ends join the table, the slopes are those of the
    values, and the gradient coefficient goes from 1 to 3."""
    rows = gas.table()
    assert rows.shape == (gas.POINTS, 8) and not rows.flags.writeable
    middle = slice(2, -2)
    for value, slope in ((0, 1), (2, 3), (4, 5), (5, 6)):
        y = rows[:, value]
        d = (8 * (y[3:-1] - y[1:-3]) - (y[4:] - y[:-4])) / (12 * gas.STEP)
        scale = np.abs(rows[middle, slope]).max()
        np.testing.assert_allclose(d, rows[middle, slope], atol=1e-9 * scale)
    u = math.exp(2 * gas.FIRST)
    assert rows[0, 0] == pytest.approx(1 - 5 * math.pi**2 / 12 * u, abs=3 * u * u)
    assert rows[0, 4] == pytest.approx(1 + math.pi**2 / 3 * u, abs=30 * u * u)
    assert rows[-1, 4] == pytest.approx(3.0, abs=1e-5)
    # Joule's law at high temperature: the response of a classical gas, kT / n
    assert gas.response(0.01, 0.0) == 0.0
    fermi = 0.5 * (3 * math.pi**2 * 0.01) ** (2 / 3)
    assert gas.response(0.01, 50.0) == pytest.approx(
        50.0 / 0.01 - 2 / 3 * fermi / 0.01, rel=1e-4
    )


@pytest.mark.parametrize("kinetic", [GRADIENT, LKT])
def test_the_entropy(native, kinetic):
    """-T S is T dF/dT, of the ground state at each temperature too."""
    free = {}
    for kt in (0.0999, 0.1, 0.1001):
        out = ground(make(native, kinetic, kt=kt, functional="lda_gdsmfb"))
        free[kt] = out["energy"], out["entropy_term"]
    slope = 0.1 * (free[0.1001][0] - free[0.0999][0]) / 0.0002
    assert free[0.1][1] == pytest.approx(slope, rel=1e-6)


@pytest.mark.parametrize("kinetic", [LKT, CARTER, EXTENDED])
def test_the_same_bits(native, kinetic):
    """Two solvers give the same numbers to the last bit, from the atoms and
    from the last densities, and for any number of threads."""
    out = []
    before = get_num_threads()
    for threads in (1, 1, 3):
        set_num_threads(threads)
        solver = make(native, kinetic, functional="pbe_pw")
        first = solver.minimize(0, 1e-10, 200, None)
        solver.keep()
        place(solver, CELL, PLACES + 1e-3)
        second = solver.minimize(1, 1e-10, 200, None)
        out.append((first, second, solver.forces().tobytes(), solver.strain()))
    set_num_threads(before)
    assert out[0] == out[1] == out[2]


@pytest.mark.parametrize("name", CASES)
def test_the_gpu_and_the_processor(name):
    device = gpu.device()
    given = CASES[name]
    values = []
    for where in (processor, device):
        solver = make(where, **given)
        out = ground(solver)
        values.append((out["energy"], solver.forces(), solver.strain()))
    (e, f, s), (e2, f2, s2) = values
    assert e == pytest.approx(e2, abs=1e-11 * max(1, abs(e)))
    np.testing.assert_allclose(f, f2, atol=1e-7)
    np.testing.assert_allclose(s, s2, atol=1e-7)


@pytest.mark.parametrize(
    "message, change",
    [
        ("of the ground state", dict(kinetic=WANG_TETER, kt=0.1)),
        ("of the ground state", dict(kinetic=EXTENDED, kt=0.1)),
        ("takes one", dict(kinetic=LKT, functional="kdt16")),
        ("2, 3, 5 and 7", dict(kinetic=LKT, grid=(22, 18, 18))),
    ],
)
def test_arguments(native, message, change):
    with pytest.raises(ValueError, match=message):
        make(native, **change)


def test_places(native):
    solver = make(native, WANG_TETER)
    with pytest.raises(ValueError, match="volume zero"):
        solver.place(np.ones((3, 3)), PLACES, KINDS, 0.0)
    with pytest.raises(ValueError, match="unknown species"):
        solver.place(CELL, PLACES, [0, 0, 2, 0], 0.0)
    with pytest.raises(ValueError, match="positions"):
        solver.place(CELL, PLACES[:3], KINDS, 0.0)
    with pytest.raises(RuntimeError, match="no phi was kept"):
        solver.minimize(1, 1e-7, 10, None)
