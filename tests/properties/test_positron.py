# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The lifetime of positrons: the state in potentials whose states are known, the
functionals against their formulas, radial states by another method, symmetries,
and published lifetimes of the same method."""

import math
import warnings

import numpy as np
import pytest

import mdapy as mp
from mdapy import _core
from mdapy.errors import CalculationFailed, Cancelled, InvalidParameter
from mdapy.properties import _positron
from mdapy.properties.defects import positron_lifetime, positron_trapping

BOHR = 0.529177210544
FORMS = {"bn": 0, "ap": 1, "qmc": 2}
FCC = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
BCC = np.array([[0, 0, 0], [0.5, 0.5, 0.5]])
DIAMOND = np.concatenate([FCC, FCC + 0.25])


def crystal(element, base, a, repeats=1, without=()):
    """A cubic crystal with some of its atoms left out."""
    cells = np.stack(np.meshgrid(*[np.arange(repeats)] * 3, indexing="ij"), axis=-1)
    x = (cells.reshape(-1, 1, 3) + base).reshape(-1, 3) * a
    return mp.System(np.delete(x, list(without), axis=0), a * repeats, elements=element)


# ----- the functionals, written down once more -----


def enhancement(form, rs, screening=1.0):
    """The formulas of Boronski and Nieminen (1986), of Arponen and Pajanne as
    fitted by Barbiellini et al. (1995), and of Drummond et al. (2011)."""
    if form == "bn":
        return (
            1
            + 1.23 * rs
            + 0.8295 * rs**1.5
            - 1.26 * rs**2
            + 0.3286 * rs**2.5
            + screening * rs**3 / 6
        )
    if form == "ap":
        return 1 + 1.23 * rs - 0.0742 * rs**2 + rs**3 / 6
    return (
        1
        + 1.23 * rs
        - 3.38208 * rs**1.5
        + 8.6957 * rs**2
        - 7.37037 * rs ** (7 / 3)
        + 1.75648 * rs ** (8 / 3)
        + 0.173694 * rs**3
    )


def correlation(form, rs):
    """In hartree, for rs from 0.56 to 8 where the formula has branches."""
    if form == "qmc":
        a, b, c = -0.260361, -0.261762, 0.00375534
        d, e, f = -0.262005, 0.113718, 0.0270912
        return (a / rs + b + c * rs + d * f * rs**2) / (1 + e * rs + f * rs**2)
    return 0.5 * (-13.15111 / (rs + 2.5) ** 2 + 2.8655 / (rs + 2.5) - 0.6298)


def as_seen(form, alpha, n, slope):
    """The potential of correlation and the enhancement with the gradient."""
    rs = (3 / (4 * np.pi * n)) ** (1 / 3)
    wave2 = 4 * (3 * np.pi**2 * n) ** (1 / 3) / np.pi
    e = alpha * slope**2 / (n**2 * wave2)
    gamma = 1 + (enhancement(form, rs) - 1) * np.exp(-e)
    return correlation(form, rs) * np.exp(-e / 3), gamma


def state(cell, counts, density, potential, reach, form="bn", **options):
    """The kernel with one atom in the middle of a cell, without its images: its
    density and its potential (functions of the distance)."""
    points = 4000
    step = math.sqrt(reach * 1.01) / (points - 2)
    i = np.arange(points)
    r = np.maximum((i * step) ** 2, 1e-12)

    def column(f):
        h = 1e-4
        up, down = (np.maximum(((i + s) * step) ** 2, 1e-12) for s in (h, -h))
        return f(r), (f(up) - f(down)) / (2 * h)

    n, dn = column(density)
    v, dv = column(lambda r: r * potential(r))
    given = dict(
        counts=np.array(counts, dtype=np.int32),
        cell=np.array(cell, dtype=float),
        positions=0.5 * np.array(cell, dtype=float).sum(0)[None],
        kinds=np.zeros(1, dtype=np.int32),
        tables=np.stack([n, dn, 0.25 * n, 0.25 * dn, v, dv], axis=1)[None],
        step=step,
        cutoffs=np.array([float(reach)]),
        form=FORMS[form],
        gradient=0.0,
        screening=1.0,
        nearest=1e-5,
        center=np.zeros(3),
        radius=0.0,
        images=False,
        tolerance=1e-7,
        steps=1000,
        single=False,
    )
    out = _core.analysis.positron_state(**(given | options))
    assert out[-1]
    return out


SKEWED = np.array([[9.0, 0, 0], [1.5, 8.0, 0], [-1.0, 2.0, 10.0]])


@pytest.mark.parametrize("form", list(FORMS))
@pytest.mark.parametrize("rs", [0.6, 1.5, 2.07, 4.0, 7.5])
def test_electrons_of_one_density(form, rs):
    """The state is constant, its energy that of the correlation, and the rate
    that of the enhanced density."""
    n = 3 / (4 * math.pi * rs**3)
    density, shares, energy, *_ = state(
        SKEWED, (12, 16, 20), lambda r: 0 * r + n, lambda r: 0 * r + 0.3, 30, form
    )
    volume = abs(np.linalg.det(SKEWED))
    np.testing.assert_allclose(density, 1 / volume, rtol=1e-8)
    assert energy == pytest.approx(0.3 + correlation(form, rs), abs=1e-10)
    assert shares[0, 0] == pytest.approx(n * enhancement(form, rs), rel=1e-10)
    assert shares[0, 1] == pytest.approx(0.25 * shares[0, 0], rel=1e-10)


@pytest.mark.parametrize(
    "form, low, high",
    # the ends of the ranges of the potential of Boronski and Nieminen in rs
    [("bn", 0.302, 4e-3), ("bn", 0.56, 1.1e-3), ("bn", 8.0, 1e-3)],
)
def test_potential_nearly_goes_on_at_the_ends_of_its_ranges(form, low, high):
    energies = [
        state(
            4 * np.eye(3),
            (8, 8, 8),
            lambda r, rs=rs: 0 * r + 3 / (4 * math.pi * rs**3),
            lambda r: 0 * r,
            30,
            form,
        )[2]
        for rs in (low * (1 - 1e-9), low * (1 + 1e-9))
    ]
    assert abs(energies[1] - energies[0]) < high


def test_screening_of_a_semiconductor():
    n, rs = 3 / (4 * math.pi * 27), 3.0
    shares = [
        state(4 * np.eye(3), (8, 8, 8), lambda r: 0 * r + n, lambda r: 0 * r, 30,
              screening=s)[1][0, 0]
        for s in (1.0, 1 - 1 / 11.9)
    ]  # fmt: skip
    assert shares[1] / n == pytest.approx(enhancement("bn", rs, 1 - 1 / 11.9))
    assert shares[0] - shares[1] == pytest.approx(n * rs**3 / 6 / 11.9)


@pytest.mark.parametrize("single, close", [(False, 1e-7), (True, 1e-5)])
@pytest.mark.parametrize("cell", [12 * np.eye(3), 1.3 * SKEWED])
def test_harmonic_well(cell, single, close):
    """The ground state of an isotropic oscillator is a Gaussian."""
    omega, n = 1.0, 1e-3
    counts = (40, 40, 48)
    density, _, energy, residual, steps, _ = state(
        cell,
        counts,
        lambda r: 0 * r + n,
        lambda r: 0.5 * omega**2 * r**2,
        30,
        "qmc",
        single=single,
        tolerance=1e-5 if single else 1e-8,
    )
    rs = (3 / (4 * math.pi * n)) ** (1 / 3)
    assert energy == pytest.approx(1.5 * omega + correlation("qmc", rs), abs=close)
    f = np.stack(np.meshgrid(*[np.arange(c) / c for c in counts], indexing="ij"), -1)
    r2 = (((f - 0.5) @ cell) ** 2).sum(-1)
    exact = (omega / math.pi) ** 1.5 * np.exp(-omega * r2)
    np.testing.assert_allclose(density, exact, atol=2e-5 if single else 1e-6)
    assert steps < 80 and residual < 2e-5


@pytest.mark.parametrize("form, alpha", [("bn", 0.0), ("ap", 0.22), ("qmc", 0.063)])
def test_radial_states_by_another_method(form, alpha):
    """An atom-like density with its gradient, in a well: against the radial
    equation in a basis of sinc functions."""

    def n(r):
        return 0.02 + 0.15 * np.exp(-(r**2) / 4)

    def slope(r):
        return -0.075 * r * np.exp(-(r**2) / 4)

    def v(r):
        return 0.4 * r**2 + 0.8 * np.exp(-(r**2))

    h = 0.05
    i = np.arange(1, 201)
    r = i * h
    apart, both = np.subtract.outer(i, i), np.add.outer(i, i)
    with np.errstate(divide="ignore"):
        kinetic = np.where(apart % 2, -1.0, 1.0) * (1 / apart**2 - 1 / both**2) / h**2
    np.fill_diagonal(kinetic, (math.pi**2 / 6 - 1 / (4 * i**2)) / h**2)
    potential, gamma = as_seen(form, alpha, n(r), slope(r))
    energies, vectors = np.linalg.eigh(kinetic + np.diag(v(r) + potential))
    rate = (vectors[:, 0] ** 2 * n(r) * gamma).sum()
    _, shares, energy, *_ = state(
        11 * np.eye(3), (60, 60, 60), n, v, 30, form, gradient=alpha
    )
    assert energy == pytest.approx(energies[0], abs=2e-6)
    assert shares[0, 0] == pytest.approx(rate, rel=2e-6)


def test_small_grids():
    """A grid too small for a coarser one, and one of the least points."""
    for counts in ((4, 4, 4), (12, 12, 12)):
        out = state(3 * np.eye(3), counts, lambda r: 0 * r + 0.01, lambda r: 0 * r, 30)
        np.testing.assert_allclose(out[0], 1 / 27, rtol=1e-10)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"counts": np.array([8, 7, 8], dtype=np.int32)}, "the grid"),
        ({"cell": np.zeros((3, 3))}, "without volume"),
        ({"kinds": np.ones(1, dtype=np.int32)}, "the kind"),
        ({"kinds": np.zeros(2, dtype=np.int32)}, "the numbers"),
        ({"cutoffs": np.array([50.0])}, "beyond the table"),
    ],
)
def test_kernel_refuses(changes, message):
    with pytest.raises(ValueError, match=message):
        given = {"cell": 4 * np.eye(3), "counts": (8, 8, 8)} | changes
        state(
            density=lambda r: 0 * r + 0.01, potential=lambda r: 0 * r, reach=30, **given
        )


# ----- crystals -----

# Campillo Robles, Ogando and Plazaola, J. Phys.: Condens. Matter 19, 176222
# (2007): lifetimes in ps by superposed atoms with the functionals bn, ap-gga and
# ap, of the perfect crystal
PUBLISHED = {
    "Al": (FCC, 4.05, (168, 160, 148)),
    "Cu": (FCC, 3.61, (108, 130, 100)),
    "Fe": (BCC, 2.87, (102, 112, 94)),
    "W": (BCC, 3.16, (102, 108, 94)),
}


@pytest.mark.parametrize("element", list(PUBLISHED))
def test_published_crystals(element):
    base, a, expected = PUBLISHED[element]
    system = crystal(element, base, a)
    for functional, lifetime in zip(("bn", "ap-gga", "ap"), expected):
        ours = positron_lifetime(system, functional=functional)
        assert ours.lifetime == pytest.approx(lifetime, abs=1.6)


def test_published_silicon():
    system = crystal("Si", DIAMOND, 5.43)
    ours = positron_lifetime(system, functional="bn", high_frequency_dielectric=11.9)
    assert ours.lifetime == pytest.approx(218, abs=0.7)
    metal = positron_lifetime(system, functional="bn")
    assert metal.lifetime < ours.lifetime - 2


def test_published_vacancy():
    """The vacancy of aluminium without relaxation, 244 ps in cells of 256
    sites; and the same when the positron is held in a sphere around it."""
    system = crystal("Al", FCC, 4.05, 4, without=[0])
    whole = positron_lifetime(system, functional="bn")
    assert whole.lifetime == pytest.approx(244, abs=0.7)
    # over the corner of the box
    held = positron_lifetime(system, functional="bn", region=((16.2, 0, 0), 7.0))
    assert held.lifetime == pytest.approx(whole.lifetime, abs=0.3)
    np.testing.assert_allclose(held.atoms, whole.atoms, atol=2e-3)
    assert held.density.integral() == pytest.approx(1)
    np.testing.assert_allclose(held.density.box.origin, [8.7, -7.5, -7.5])
    # the positron is in the vacancy, which its twelve neighbours share
    order = np.argsort(whole.atoms)[::-1]
    near = np.linalg.norm((system["positions"][order[:12]] + 8.1) % 16.2 - 8.1, axis=1)
    np.testing.assert_allclose(near, 4.05 / math.sqrt(2))
    middle = whole.density.values
    assert middle[0, 0, 0] == middle.max()


def test_result():
    system = mp.System(
        np.array([[0, 0, 0], [0.5, 0.5, 0.5]]) * 2.88, 2.88, elements=["Ni", "Al"]
    )
    ours = positron_lifetime(system)
    assert ours.functional == "qmc-gga"
    assert ours.rate == pytest.approx(1000 / ours.lifetime)
    assert list(ours.elements) == ["Al", "Ni"]
    assert sum(ours.elements.values()) == pytest.approx(1)
    assert ours.atoms.sum() == pytest.approx(1)
    assert ours.atoms[0] == ours.elements["Ni"]
    assert 0.05 < ours.core < 0.3
    assert ours.density.integral() == pytest.approx(1)
    assert ours.density.unit == "1/Å³"
    assert not ours.atoms.flags.writeable
    more = system.with_columns(ours)
    np.testing.assert_array_equal(more["annihilation"], ours.atoms)
    text = repr(ours)
    assert "qmc-gga" in text and "Ni" in text and "core" in text


def test_invariances():
    """Moved, wrapped otherwise, in another order, repeated and turned."""
    rng = np.random.default_rng(3)
    x = FCC * 4.05 + rng.normal(0, 0.1, (4, 3))
    system = mp.System(x, 4.05, elements=["Al", "Al", "Cu", "Al"])
    options = {"precision": "double", "spacing": 0.2}
    ours = positron_lifetime(system, **options)

    def same(other, order=slice(None), close=1e-3):
        result = positron_lifetime(other, **options)
        assert result.lifetime == pytest.approx(ours.lifetime, abs=close)
        assert result.energy == pytest.approx(ours.energy, abs=close)
        np.testing.assert_allclose(result.atoms, ours.atoms[order], atol=1e-4)

    box = system.box
    elements = np.asarray(system["element"], dtype=str)
    # by points of the grid, and by any vector
    step = 4.05 / ours.density.values.shape[0]
    same(mp.System(x + [step, -2 * step, 0], box, elements=list(elements)), close=1e-3)
    same(mp.System(x + [0.07, 0.31, 0.12], box, elements=list(elements)), close=0.03)
    same(mp.System(x + [[4.05, 0, 0]] * 4, box, elements=list(elements)), close=1e-3)
    order = [2, 0, 3, 1]
    same(mp.System(x[order], box, elements=list(elements[order])), order)
    turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    turn *= np.sign(np.linalg.det(turn))
    same(mp.System(x @ turn, box.matrix @ turn, elements=list(elements)), close=1e-3)
    twice = mp.System(
        np.concatenate([x, x + [4.05, 0, 0]]),
        [8.1, 4.05, 4.05],
        elements=[*elements, *elements],
    )
    result = positron_lifetime(twice, **options)
    assert result.lifetime == pytest.approx(ours.lifetime, abs=1e-3)
    np.testing.assert_allclose(result.atoms[:4], 0.5 * ours.atoms, atol=1e-5)
    # another cell of the same crystal
    skew = np.array([[4.05, 0, 0], [4.05, 4.05, 0], [0, 0, 4.05]])
    same(mp.System(x, skew, elements=list(elements)), close=0.03)


def test_precision_and_threads():
    system = crystal("Al", FCC, 4.05, 2, without=[0])
    double = positron_lifetime(system, precision="double")
    mixed = positron_lifetime(system)
    assert mixed.lifetime == pytest.approx(double.lifetime, abs=1e-3)
    before = mp.get_num_threads()
    try:
        mp.set_num_threads(1)
        one = positron_lifetime(system)
        mp.set_num_threads(3)
        three = positron_lifetime(system)
    finally:
        mp.set_num_threads(before)
    assert one.lifetime == three.lifetime
    np.testing.assert_array_equal(one.density.values, three.density.values)


def test_grid_converges():
    system = crystal("Fe", BCC, 2.87)
    fine = positron_lifetime(system, spacing=0.1).lifetime
    for spacing in (0.25, 0.2, 0.15):
        ours = positron_lifetime(system, spacing=spacing)
        assert ours.lifetime == pytest.approx(fine, abs=0.05)


def test_two_traps():
    """The whole box gives the deepest trap, a region the one asked for."""
    a = 4.05
    # a vacancy, and two of them side by side (0 with its neighbour)
    whole = crystal("Al", FCC, a, 4)
    x = whole["positions"]
    middle = int(np.argmin(np.linalg.norm(x - 2 * a, axis=1)))
    system = crystal("Al", FCC, a, 4, without=[0, 1, middle])
    deepest = positron_lifetime(system)
    pair = positron_lifetime(system, region=(x[1] / 2, 6.0))
    single = positron_lifetime(system, region=(x[middle], 6.0))
    alone = positron_lifetime(crystal("Al", FCC, a, 4, without=[0]))
    assert deepest.lifetime == pytest.approx(pair.lifetime, abs=1.5)
    assert single.lifetime == pytest.approx(alone.lifetime, abs=1.5)
    assert deepest.lifetime > single.lifetime + 5


def test_cluster_in_a_region():
    """Without a periodic box the positron needs a region."""
    whole = crystal("Al", FCC, 4.05, 5)
    cluster = mp.System(whole["positions"], mp.Box(20.25, pbc=False), elements="Al")
    with pytest.raises(InvalidParameter, match="region"):
        positron_lifetime(cluster)
    held = positron_lifetime(cluster, region=((10.0, 10.0, 10.0), 4.0))
    bulk = positron_lifetime(whole)
    assert held.lifetime == pytest.approx(bulk.lifetime, rel=0.05)


def test_vacuum_warns_and_voids_do_not():
    slab = crystal("Al", FCC, 4.05, 2)
    slab = mp.System(slab["positions"], [8.1, 8.1, 28.0], elements="Al")
    with pytest.warns(UserWarning, match="vacuum"):
        positron_lifetime(slab)
    # a void as wide as the gap, with atoms on all sides
    x = crystal("Al", FCC, 4.05, 5)["positions"]
    away = np.linalg.norm(x - 10.125, axis=1) > 5.5
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        void = positron_lifetime(mp.System(x[away], 20.25, elements="Al"))
        assert void.lifetime > 300
        # a gap in which the positron is not
        thin = mp.System(slab["positions"], [8.1, 8.1, 28.0], elements="Al")
        assert not _positron._in_vacuum(
            thin,
            _positron.VolumetricField(
                np.exp(-((np.arange(56) - 8.0) ** 2) / 8) * np.ones((4, 4, 1)),
                thin.box,
                "1/Å³",
            ),
        )


def test_progress_and_cancel():
    system = crystal("Al", FCC, 4.05)
    seen = []
    positron_lifetime(system, progress=lambda done, most: seen.append((done, most)))
    assert [d for d, _ in seen] == list(range(1, len(seen) + 1))
    assert {m for _, m in seen} == {1000}
    token = mp.CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        positron_lifetime(system, cancel=token)

    def stop(done, most):
        raise RuntimeError("enough")

    with pytest.raises(RuntimeError, match="enough"):
        positron_lifetime(system, progress=stop)


def test_call_of_the_gpu(monkeypatch):
    """What the GPU part is given, played by the processor."""

    class Played:
        @staticmethod
        def positron_state(**arguments):
            return _core.analysis.positron_state(**arguments)

    monkeypatch.setattr(_positron._gpu, "cuda", lambda: Played)
    system = crystal("Al", FCC, 4.05)
    ours = positron_lifetime(system, device="cuda")
    assert ours.lifetime == positron_lifetime(system).lifetime
    seen = []
    positron_lifetime(system, device="cuda", progress=lambda *at: seen.append(at))
    assert seen
    token = mp.CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        positron_lifetime(system, device="cuda", cancel=token)


def test_not_converged(monkeypatch):
    monkeypatch.setattr(_positron, "_STEPS", 2)
    monkeypatch.setattr(_positron, "_TOLERANCE", 1e-9)
    monkeypatch.setattr(_positron, "_ROUNDING", 0.0)
    with pytest.raises(CalculationFailed, match="did not converge"):
        positron_lifetime(crystal("Al", FCC, 4.05, 2, without=[0]))


@pytest.mark.parametrize(
    "options, message",
    [
        ({"functional": "lda"}, "functional is one of"),
        ({"device": "tpu"}, "device is one of"),
        ({"precision": "single"}, "precision is one of"),
        ({"spacing": 0}, "spacing must be positive"),
        ({"spacing": True}, "spacing must be positive"),
        ({"high_frequency_dielectric": 12}, "takes no high_frequency_dielectric"),
        ({"functional": "bn", "high_frequency_dielectric": 0.5}, "at least 1"),
        ({"functional": "bn", "high_frequency_dielectric": "a"}, "must be positive"),
        ({"region": 3}, "region is a point"),
        ({"region": ((0, 0), 3)}, "region is a point"),
        ({"region": ((0, 0, math.nan), 3)}, "region is a point"),
        ({"region": ((0, 0, 0), -1)}, "the radius of region"),
    ],
)
def test_refuses(options, message):
    with pytest.raises(InvalidParameter, match=message):
        positron_lifetime(crystal("Al", FCC, 4.05), **options)


def test_refuses_systems():
    with pytest.raises(InvalidParameter, match="column element"):
        positron_lifetime(mp.System(np.zeros((1, 3)), 4.0))
    with pytest.raises(InvalidParameter, match="no atoms"):
        positron_lifetime(mp.System(np.zeros((0, 3)), 4.0, elements=[]))
    with pytest.raises(InvalidParameter, match="end at Lr"):
        positron_lifetime(mp.System(np.zeros((1, 3)), 4.0, elements="Rf"))
    far = mp.System(np.zeros((1, 3)), mp.Box(4.0, pbc=False), elements="Al")
    with pytest.raises(InvalidParameter, match="no atoms in or near"):
        positron_lifetime(far, region=((50, 0, 0), 3))


# ----- trapping -----


def test_trapping_solves_its_equations():
    """The spectrum against the rate equations, stepped through time."""
    bulk, traps, rates = 160.0, np.array([245.0, 400.0]), np.array([3.0, 0.5])
    ours = positron_trapping(bulk, traps, rates)
    assert ours.intensities.sum() == pytest.approx(1)
    matrix = np.zeros((3, 3))
    matrix[0, 0] = -(1 / bulk + rates.sum() / 1000)
    matrix[1:, 0] = rates / 1000
    matrix[[1, 2], [1, 2]] = -1 / traps
    values, vectors = np.linalg.eig(matrix)
    start = np.linalg.solve(vectors, [1.0, 0, 0])
    for t in (0.0, 50.0, 300.0, 1500.0):
        alive = (vectors @ (start * np.exp(values * t))).sum()
        spectrum = (ours.intensities * np.exp(-t / ours.lifetimes)).sum()
        assert spectrum == pytest.approx(alive, rel=1e-12)
    assert ours.mean == pytest.approx((ours.intensities * ours.lifetimes).sum())
    # the integral of what each trap annihilates
    lost = -np.linalg.solve(matrix, [1.0, 0, 0])
    np.testing.assert_allclose(ours.trapped, lost[1:] / traps)
    assert "mean" in repr(ours)


def test_trapping_limits():
    none = positron_trapping(160, 245, 0)
    assert none.mean == pytest.approx(160)
    np.testing.assert_allclose(none.lifetimes, [160, 245])
    np.testing.assert_allclose(none.intensities, [1, 0])
    full = positron_trapping(160, [245], [1e9])
    assert full.mean == pytest.approx(245, rel=1e-6)
    assert full.trapped[0] == pytest.approx(1)


@pytest.mark.parametrize(
    "arguments, message",
    [
        ((0, [245], [1]), "bulk must be positive"),
        ((160, [-1], [1]), "positive lifetimes"),
        ((160, [245], [1, 2]), "as many rates"),
        ((160, [245], [-1]), "rates are 0 or more"),
        ((200, [100], [5]), "first component"),
    ],
)
def test_trapping_refuses(arguments, message):
    with pytest.raises(InvalidParameter, match=message):
        positron_trapping(*arguments)
