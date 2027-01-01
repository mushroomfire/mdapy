# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Atom probe tomography against the fields of charged conductors in closed form,
dense NumPy solutions, Coulomb orbits, and ideal projections."""

import math

import numpy as np
import pytest

import mdapy
from mdapy import Box, System
from mdapy.analysis import atom_probe
from mdapy.analysis.atom_probe import DetectorHits, Lateral, RollUp
from mdapy.build import build_crystal
from mdapy.calculators import _gpu
from mdapy.errors import CalculationFailed, Cancelled, InvalidParameter

A = 4.05  # Å
NEAREST = A / math.sqrt(2)
SELF = 3.921034 / math.sqrt(math.sqrt(3) / 2 * NEAREST**2)


def piece(inside, reach, a=A, structure="fcc", noise=0.0, **kw):
    """The atoms of a crystal for which inside(positions) holds, as a tip."""
    crystal = build_crystal(structure, a, elements=kw.pop("elements", "Al"))
    n = math.ceil(reach / a) + 1
    crystal = mdapy.transform.replicate(crystal, 2 * n)
    p = crystal["positions"] - n * a
    keep = np.flatnonzero(inside(p))
    p = p[keep] + noise * np.random.default_rng(5).normal(size=(len(keep), 3))
    return System(p, Box.enclosing(p), elements=crystal["element"][keep], **kw)


def ball(cells, **kw):
    r = cells * A + 1e-6
    return piece(lambda p: np.linalg.norm(p, axis=1) < r, r, **kw)


def none_fixed(tip):
    return np.zeros(len(tip), dtype=bool)


def distances(a, b):
    d = a[:, None] - b[None]
    r = np.linalg.norm(d, axis=2)
    return d, np.where(r == 0, np.inf, r)


def dense(p, alive, full=12):
    """The surface atoms, their charges at the potential 1, their normals and the
    fields above them, from NumPy alone."""
    own = np.flatnonzero(alive)
    x = p[own]
    _, r = distances(x, x)
    on = np.flatnonzero((r < 1.3 * NEAREST).sum(1) < full)
    around = r[on] < 2.55 * NEAREST
    normal = x[on] * around.sum(1)[:, None] - around @ x
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    x = x[on]
    d, r = distances(x, x)
    q = np.linalg.solve(1 / r + SELF * np.eye(len(x)), np.ones(len(x)))
    field = np.einsum("ij,ijk->ik", q / r**3, d)
    return own[on], q, normal, 2 * (field * normal).sum(1)


def fly(x, q, start, velocity, far):
    """The direction at the end of a flight, by the classical Runge-Kutta method
    with steps in proportion to the distance from the charges."""

    def rate(s):
        d = s[:3] - x
        r = np.linalg.norm(d, axis=1)
        return np.concatenate([s[3:], (q / r**3) @ d]), r.min()

    s = np.concatenate([start, velocity])
    while np.linalg.norm(s[:3] - start) < far:
        k1, near = rate(s)
        h = 0.02 * min(
            near / max(np.linalg.norm(s[3:]), 1e-12),
            math.sqrt(near / np.linalg.norm(k1[3:])),
        )
        k2 = rate(s + 0.5 * h * k1)[0]
        k3 = rate(s + 0.5 * h * k2)[0]
        k4 = rate(s + h * k3)[0]
        s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return s[3:] / np.linalg.norm(s[3:])


# ---- the charges -----------------------------------------------------------------


def test_potential_and_field_of_a_spheroid():
    """The charges against the field of a conducting prolate spheroid."""
    c, b = 14 * A, 6 * A
    tip = piece(lambda p: (p[:, :2] ** 2).sum(1) / b**2 + p[:, 2] ** 2 / c**2 < 1, c)
    atoms, q, _, field = dense(tip["positions"], np.ones(len(tip), bool))
    left = atom_probe.evaporate(
        tip, 1.0, 0, shank=None, fixed=none_fixed(tip)
    ).remaining
    np.testing.assert_array_equal(
        np.flatnonzero(np.isfinite(left["surface_field"])), atoms
    )
    np.testing.assert_allclose(
        left["surface_field"][atoms], field / field.max(), rtol=1e-6, atol=1e-6
    )
    x = tip["positions"][atoms]
    rng = np.random.default_rng(1)
    u = rng.normal(size=(50, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    # one potential inside
    inside = 0.75 * u * (b, b, c)
    np.testing.assert_allclose((q / distances(inside, x)[1]).sum(1), 1, atol=2e-3)
    # outside, that of confocal spheroids; the capacity from the total charge
    grown = 2.0 * b
    outside = u * (b + grown, b + grown, c + grown)
    half = math.sqrt(c**2 - b**2)
    s = np.linalg.norm(outside - (0, 0, half), axis=1)
    s = 0.5 * (s + np.linalg.norm(outside + (0, 0, half), axis=1))
    exact = q.sum() / (2 * half) * np.log((s + half) / (s - half))
    np.testing.assert_allclose((q / distances(outside, x)[1]).sum(1), exact, rtol=3e-3)
    capacity = 2 * half / math.log((c + half) / (c - half))
    assert q.sum() == pytest.approx(capacity, rel=0.05)


def test_charges_of_robins_equation():
    """On a ball, where Robin's equation gives one potential inside, the iteration of
    Rolland et al. (2015) gives the same pattern of fields and the same force on all
    charges together.

    The plain mean over the atoms is 5 % larger with Robin's charges at every size. That
    is the roughness of a crystal surface: the lower atoms of a step carry more of the
    charge there, and the factor falls to 1.0005 when the atoms are moved to one height.
    The rest of the pattern differs by 2.8 % for the same reason (0.5 % at one height).
    Weighted with the charges, the mean is the force, which the potential and the
    total charge fix: that ratio is 1.0045 here, and nears 1 as the ball grows.
    """
    tip = ball(6)
    p = tip["positions"]
    atoms, charges, normal, field = dense(p, np.ones(len(p), bool))
    d, r = distances(p[atoms], p[atoms])
    kernel = np.einsum("ik,ijk->ij", normal, d) / r**3 / (2 * math.pi)
    q = np.ones(len(atoms)) / len(atoms)
    for _ in range(100):
        new = kernel @ q
        q = new / new.sum()
    robin = 4 * math.pi * (kernel @ q)
    robin /= (q / distances(np.zeros((1, 3)), p[atoms])[1]).sum()
    left = atom_probe.evaporate(
        tip, 1.0, 0, shank=None, fixed=none_fixed(tip)
    ).remaining
    mine = left["surface_field"][atoms] * field.max()
    assert np.corrcoef(robin, mine)[0, 1] > 0.998
    scale = (robin @ mine) / (mine @ mine)
    assert np.sqrt(np.mean((robin / scale - mine) ** 2)) < 0.035 * mine.mean()
    force = np.average(mine, weights=charges)
    assert np.average(robin, weights=q) == pytest.approx(force, rel=0.007)


def test_field_has_the_symmetry_of_the_crystal():
    tip = atom_probe.cut_tip(
        build_crystal("fcc", A, elements="Al"), (0, 0, 1), 24, 40, center=(0, 0, 0)
    )
    left = atom_probe.evaporate(tip, {"Al": 1.9}, 0).remaining
    p, f = left["positions"], left["surface_field"]
    places = {tuple(k): v for k, v in zip(np.round(p, 2) + 0.0, f)}
    turned = np.array([places[tuple(k)] for k in np.round(p[:, [1, 0, 2]], 2) + 0.0])
    # the rings of the shank have no fourfold axis: compare the cap
    cap = np.isfinite(f) & (p[:, 2] > -24)
    np.testing.assert_allclose(turned[cap], f[cap], rtol=1e-3)


# ---- the order -------------------------------------------------------------------


def test_steps_against_dense_solutions():
    """Every atom that leaves has the largest ratio of the dense solution, within
    what the local solution leaves out."""
    tip = ball(4, noise=0.04, elements="Al")
    p = tip["positions"]
    fields = np.random.default_rng(2).choice([1.8, 2.0], len(p))
    hits = atom_probe.evaporate(tip, fields, 40, shank=None, fixed=none_fixed(tip))
    assert len(hits) == 40 and len(set(hits.atom)) == 40
    alive = np.ones(len(p), bool)
    for i, atom in enumerate(hits.atom):
        atoms, _, _, f = dense(p, alive)
        ratio = f / fields[atoms]
        chosen = ratio[atoms == atom]
        assert chosen.size == 1 and chosen[0] > 0.99 * ratio.max()
        assert 1e-3 / hits.voltage[i] == pytest.approx(ratio.max(), rel=0.01)
        alive[atom] = False


@pytest.mark.parametrize("shank", [None, 40.0])
def test_surface_after_losses_is_that_of_the_rest(shank):
    """The charges, normals and new surface atoms after many losses are those of
    the tip that is left, seen for the first time."""
    tip = atom_probe.cut_tip(
        build_crystal("fcc", A, elements="Al"), (1, 1, 1), 20, 45, shank_angle=2
    )
    fixed = tip["positions"][:, 2] < -30
    options = dict(shank=shank, coordination=12)
    left = atom_probe.evaporate(tip, {"Al": 1.9}, 700, fixed=fixed, **options).remaining
    assert len(left) == len(tip) - 700
    again = atom_probe.evaporate(
        left, {"Al": 1.9}, 0, fixed=fixed[left["atom"]], **options
    ).remaining
    a, b = left["surface_field"], again["surface_field"]
    np.testing.assert_array_equal(np.isfinite(a), np.isfinite(b))
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


def test_order_by_rates():
    """The chance of an atom to leave first is that of its rate."""
    tip = ball(2, noise=0.05)
    p = tip["positions"]
    atoms, _, _, f = dense(p, np.ones(len(p), bool))
    temperature, barrier = 1000.0, 1.0
    chance = np.exp(-barrier / (8.617333262e-5 * temperature) * (1 - f / f.max()))
    chance /= chance.sum()
    mean = chance @ f
    spread = math.sqrt(chance @ (f - mean) ** 2)
    of = np.zeros(len(p))
    of[atoms] = f
    draws = 800
    first = [
        atom_probe.evaporate(
            tip, 1.0, 1, shank=None, fixed=none_fixed(tip), seed=s,
            temperature=temperature, barrier=barrier, coordination=12,
        ).atom[0]
        for s in range(draws)
    ]  # fmt: skip
    assert of[first].mean() == pytest.approx(mean, abs=4 * spread / math.sqrt(draws))
    assert of[first].std() == pytest.approx(spread, rel=0.15)
    # the likeliest atom as often as it should
    top = int(np.argmax(chance))
    expected = draws * chance[top]
    assert abs(first.count(atoms[top]) - expected) < 4 * math.sqrt(expected)


def test_lower_field_leaves_first():
    tip = ball(4)
    p = tip["positions"]
    elements = np.where(p[:, 0] > 0, "Zr", "Al")
    tip = System(p, tip.box, elements=elements)
    hits = atom_probe.evaporate(
        tip, {"Al": 3.0, "Zr": 1.5}, 60, shank=None, fixed=none_fixed(tip)
    )
    assert (hits.element == "Zr").all()
    np.testing.assert_array_equal(elements[hits.atom], hits.element)
    np.testing.assert_array_equal(p[hits.atom], hits.site)


def test_bcc_and_holes():
    """In bcc the second shell counts; the walls of a hole inside carry nothing."""
    a = 3.165
    full = piece(lambda p: np.linalg.norm(p, axis=1) < 5.01 * a, 6 * a, a, "bcc")
    whole = atom_probe.evaporate(full, 5.7, 0, shank=None, fixed=none_fixed(full))
    keep = np.linalg.norm(full["positions"], axis=1) > 0.1
    holed = full.gather(np.flatnonzero(keep))
    hollow = atom_probe.evaporate(holed, 5.7, 0, shank=None, fixed=none_fixed(holed))
    f = whole.remaining["surface_field"]
    np.testing.assert_allclose(
        hollow.remaining["surface_field"], f[keep], rtol=1e-6, atol=1e-7
    )
    shell = np.linalg.norm(full["positions"][np.isfinite(f)], axis=1)
    assert shell.min() > 3.4 * a


# ---- the flight ------------------------------------------------------------------

PAIR = 2.5  # Å
CHARGE = PAIR * math.sqrt(math.sqrt(3) / 2) / 3.921034  # of a lone atom


def pair_angle(energy):
    """The angle to the bond at which an atom leaves the other of a pair, with a
    part `energy` of the energy z e V across the bond: a Coulomb orbit from its
    nearest point."""
    total = CHARGE / PAIR + energy
    return math.acos(1 / math.sqrt(1 + 4 * total * energy * (PAIR / CHARGE) ** 2))


@pytest.mark.parametrize("energy", [1e-4, 1e-2, 0.2])
def test_flight_is_a_coulomb_orbit(energy):
    pair = System([[0, 0, 0], [0, 0, PAIR]], elements="Al")
    angles = set()
    for seed in range(3):
        hits = atom_probe.evaporate(
            pair, 1.9, 5, shank=None, fixed=[True, False], seed=seed, half_angle=80,
            emission=Lateral(2000 * energy * 3), voltage=2.0, charge_states=3,
            coordination=12,
        )  # fmt: skip
        assert len(hits) == 1 and hits.atom[0] == 1  # no other may leave
        x, y, z = hits.direction[0]
        assert math.acos(z) == pytest.approx(pair_angle(energy), rel=2e-3)
        assert hits.x[0] == pytest.approx(100 * x / z)
        angles.add(round(math.atan2(y, x), 6))
    assert len(angles) == 3


def test_energies_of_the_emission():
    """A normal distribution without its part below 0."""
    pair = System([[0, 0, 0], [0, 0, PAIR]], elements="Al")
    energies = []
    for seed in range(1500):
        hits = atom_probe.evaporate(
            pair, 1.9, 1, shank=None, fixed=[True, False], seed=seed,
            emission=Lateral(10.0, 10.0), voltage=1.0, coordination=12,
        )  # fmt: skip
        z = hits.direction[0, 2]
        # the orbit backwards: tan^2 = 4 (u + e) e / u^2 with u = CHARGE / PAIR
        u = CHARGE / PAIR
        t = u**2 * (1 / z**2 - 1) / 4
        energies.append(1000 * (math.sqrt(u**2 / 4 + t) - u / 2))
    # phi(1) / Phi(1)
    m = math.exp(-0.5) / math.sqrt(2 * math.pi) / (0.5 * (1 + math.erf(math.sqrt(0.5))))
    mean, spread = 10 * (1 + m), 10 * math.sqrt(1 - m - m**2)
    assert np.mean(energies) == pytest.approx(mean, abs=4 * spread / math.sqrt(1500))
    assert np.std(energies) == pytest.approx(spread, rel=0.08)


@pytest.mark.parametrize("emission", [None, RollUp(), RollUp(0.5)])
def test_flight_from_a_ball(emission):
    """The first ion against a NumPy integration in the field of dense charges."""
    tip = ball(3, noise=0.05)
    p = tip["positions"]
    alive = np.ones(len(p), bool)
    atoms, q, normal, f = dense(p, alive)
    hits = atom_probe.evaporate(
        tip, 1.9, 1, shank=None, fixed=none_fixed(tip), emission=emission, voltage=1.0
    )
    k = int(np.argmax(f))
    atom, n = atoms[k], normal[k]
    assert hits.atom[0] == atom
    start, velocity = p[atom], np.zeros(3)
    if emission is not None:
        near = np.linalg.norm(p[atoms] - start, axis=1)
        near = np.flatnonzero((near > 0) & (near < 1.3 * NEAREST))
        onto = p[atoms[near[np.argmax(q[near])]]]
        step = float(np.median(np.sort(distances(p, p)[1], axis=1)[:, 0]))
        along = onto - start - ((onto - start) @ n) * n
        start = onto + step * n
        velocity = along / np.linalg.norm(along)
        velocity *= math.sqrt(2 * emission.mean / 1000)
    alive[atom] = False
    atoms, q, _, _ = dense(p, alive)
    direction = fly(p[atoms], q, start, velocity, 40 * 6 * A)
    turned = np.linalg.norm(np.cross(direction, hits.direction[0]))
    assert math.degrees(turned) < 0.05


def test_ions_that_fall_back_warn(monkeypatch):
    real = mdapy._core.analysis.field_evaporation

    def falls(**kw):
        out = list(real(**kw))
        out[1] = out[1].copy()
        out[1][3:6] = np.nan
        return tuple(out)

    tip = ball(2)
    monkeypatch.setattr(mdapy._core.analysis, "field_evaporation", falls)
    with pytest.warns(UserWarning, match="1 of 4 ions fell back onto the tip"):
        hits = atom_probe.evaporate(tip, 1.9, 4, shank=None, fixed=none_fixed(tip))
    assert not hits.detected[1] and np.isnan(hits.x[1])


# ---- the map ---------------------------------------------------------------------


def test_map_shows_the_poles():
    """Hardly any ion comes from the poles of the large terraces: along [012],
    001 and both 111 lie where the crystal has them, with one compression."""
    tip = atom_probe.cut_tip(
        build_crystal("fcc", A, elements="Al"), (0, 1, 2), 45, 75, shank_angle=1.5
    )
    hits = atom_probe.evaporate(tip, {"Al": 1.9}, 8000)
    d = hits.direction[(np.arange(len(hits)) > 1500) & hits.detected]
    axes = np.array([[1, 0, 0], [0, 2, -1], [0, 1, 2]]) / [[1], [5**0.5], [5**0.5]]
    edge = (d[:, 2] > math.cos(math.radians(43))).sum()

    def density(hkl, width=4.0):
        """In a cone around a pole, over the mean of the map."""
        x, y, z = axes @ hkl / np.linalg.norm(hkl)
        pole = np.array([x, y, z + 0.2])
        near = (d @ pole > math.cos(math.radians(width)) * np.linalg.norm(pole)).sum()
        area = (1 - math.cos(math.radians(width))) / (1 - math.cos(math.radians(43)))
        return near / (edge * area)

    for hkl in ((0, 0, 1), (1, 1, 1), (-1, 1, 1)):
        assert density(hkl) < 0.35
    assert density((0, 1, 2)) > 1
    # the crystal has a mirror plane across [100]
    left, right = (d[:, 0] < -0.01).sum(), (d[:, 0] > 0.01).sum()
    assert abs(left - right) < 0.03 * len(d)


# ---- what evaporate takes --------------------------------------------------------


def test_the_same_for_any_threads():
    tip = atom_probe.cut_tip(
        build_crystal("fcc", A, elements="Al"), (0, 1, 1), 15, 35, shank_angle=1
    )
    runs = []
    for threads in (1, 3):
        with mdapy.num_threads(threads):
            runs.append(
                atom_probe.evaporate(
                    tip, 1.9, 150, emission=Lateral(0.3, 0.1), temperature=80, seed=3
                )
            )
    np.testing.assert_array_equal(runs[0].atom, runs[1].atom)
    np.testing.assert_array_equal(runs[0].direction, runs[1].direction)
    np.testing.assert_array_equal(runs[0].voltage, runs[1].voltage)


def test_progress_and_cancel():
    tip = ball(3)
    seen = []
    atom_probe.evaporate(
        tip, 1.9, 130, shank=None, progress=lambda done, most: seen.append((done, most))
    )
    assert seen[-1] == (130, 130) and (64, 130) in seen
    token = mdapy.CancelToken()

    def stop(done, most):
        token.cancel()

    with pytest.raises(Cancelled):
        atom_probe.evaporate(tip, 1.9, 200, shank=None, progress=stop, cancel=token)


def test_device(monkeypatch):
    """What the GPU part is given, with the kernel of the processor in its place."""
    tip = ball(2, noise=0.05)
    options = dict(shank=None, fixed=none_fixed(tip))
    here = atom_probe.evaporate(tip, 1.9, 70, **options)
    monkeypatch.setattr(_gpu, "cuda", lambda: mdapy._core.analysis)
    options["device"] = "cuda"
    np.testing.assert_array_equal(
        atom_probe.evaporate(tip, 1.9, 70, **options).atom, here.atom
    )
    seen = []
    atom_probe.evaporate(tip, 1.9, 70, progress=lambda *a: seen.append(a), **options)
    assert seen == [(64, 70), (70, 70)]
    token = mdapy.CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        atom_probe.evaporate(tip, 1.9, 70, cancel=token, **options)


def test_used_up_tip():
    tip = atom_probe.cut_tip(
        build_crystal("fcc", A, elements="Al"), (0, 0, 1), 10, 26, shank_angle=5
    )
    with pytest.warns(UserWarning, match="the tip is used up"):
        hits = atom_probe.evaporate(tip, 1.9, 10**6)
    stays = tip["positions"][:, 2] < tip["positions"][:, 2].min() + 5.66 * NEAREST
    assert len(hits.remaining) == stays.sum()
    assert len(hits) == len(tip) - stays.sum()
    assert np.isnan(hits.remaining["surface_field"]).any()


def test_what_evaporate_refuses():
    crystal = build_crystal("fcc", A, elements="Al", repeat=6)
    tip = ball(3)
    n = len(tip)

    def refuses(match, tip=tip, fields=1.9, count=1, **kw):
        kw.setdefault("shank", None)
        with pytest.raises(InvalidParameter, match=match):
            atom_probe.evaporate(tip, fields, count, **kw)

    refuses("not periodic", tip=crystal)
    refuses("two atoms", tip=System([[0, 0, 0]], elements="Al"))
    refuses("no value for Al", fields={"Cu": 3.0})
    refuses("needs the elements", tip=System(tip["positions"]), fields={"Al": 1.9})
    refuses("must be positive", fields=np.ones(n - 1))
    refuses("must be positive", fields=-1.0)
    refuses("must be positive", fields="Al")
    refuses("charge_states", charge_states=0)
    refuses("count must be an integer", count=1.5)
    refuses("device is one of cpu, cuda", device="gpu")
    refuses("count must be at least 0", count=-1)
    refuses("seed", seed=-1)
    refuses("emission is", emission=0.3)
    refuses("voltage must be", voltage=0)
    refuses("temperature", temperature=-1)
    refuses("barrier", barrier=0)
    refuses("half_angle", half_angle=90)
    refuses("flight_length", flight_length=math.inf)
    refuses("cutoff", cutoff=0)
    refuses("coordination", coordination=0)
    refuses("fixed is a mask", fixed=[1, 2])
    refuses("all are fixed", fixed=np.ones(n, bool))
    refuses("give the shank_angle", shank=60)
    refuses("shank must be", shank=0, shank_angle=1)
    refuses("shank_angle must be", shank=60, shank_angle=50)
    p = tip["positions"]
    refuses(
        "no atom is at the surface",
        tip=System(p[:1] + [[0, 0, 0], [0, 0, 2.5]]),
        fixed=[True, False],
    )
    refuses("not one piece: ", tip=System(np.concatenate([p, p + [30, 0, 0]])))
    with pytest.raises(InvalidParameter, match="mean must be"):
        Lateral(-0.1)
    with pytest.raises(InvalidParameter, match="spread must be"):
        RollUp(0.1, -1)
    # atoms almost on top of each other
    close = np.concatenate([p, p[:20] + 0.3])
    with pytest.raises(CalculationFailed, match="did not converge"):
        atom_probe.evaporate(
            System(close), 1.9, 5, shank=None, fixed=np.zeros(len(close), bool)
        )


# ---- the tip ---------------------------------------------------------------------


def test_cut_tip():
    crystal = build_crystal("fcc", A, elements="Al")
    tip = atom_probe.cut_tip(crystal, (0, 1, 2), 30, 70, shank_angle=5)
    p = tip["positions"]
    across = np.hypot(p[:, 0], p[:, 1])
    slope = math.tan(math.radians(5))
    volume = 2 / 3 * math.pi * 30**3
    r = 30 + 40 * slope
    volume += math.pi * 40 / 3 * (30**2 + 30 * r + r**2)
    assert len(tip) == pytest.approx(volume / (A**3 / 4), rel=0.01)
    assert -1.5 < p[:, 2].max() <= 1e-6 and -70 <= p[:, 2].min() < -68.5
    assert np.hypot(across, p[:, 2] + 30)[p[:, 2] > -30].max() < 30.001
    assert not tip.box.pbc.any() and tip.info["shank_angle"] == 5
    # [012] is along z: planes A / (2 sqrt(5)) apart, and x is along [100]
    planes = p[:, 2] / (A / (2 * math.sqrt(5)))
    planes -= planes[0]
    np.testing.assert_allclose(planes, np.round(planes), atol=1e-6)
    rows = 2 * p[:, 0] / A
    np.testing.assert_allclose(rows - rows[0], np.round(rows - rows[0]), atol=1e-6)


def test_cut_tip_around_a_center():
    """The center given becomes that of the hemisphere."""
    crystal = build_crystal("fcc", A, elements="Al", repeat=(20, 20, 20))
    p = crystal["positions"]
    middle = np.array([10.0, 10, 10]) * A
    inside = np.linalg.norm(p - middle, axis=1) < 8
    marked = System(p, crystal.box, elements=np.where(inside, "Sc", "Al"))
    tip = atom_probe.cut_tip(marked, (1, 1, 1), 20, 40, center=middle)
    sc = tip["positions"][tip["element"] == "Sc"]
    assert len(sc) == inside.sum()
    np.testing.assert_allclose(sc.mean(0), [0, 0, -20], atol=1e-6)


def test_what_cut_tip_refuses():
    crystal = build_crystal("fcc", A, elements="Al")
    for match, args, kw in (
        ("radius", ((0, 0, 1), 0, 10), {}),
        ("length", ((0, 0, 1), 20, 10), {}),
        ("shank_angle", ((0, 0, 1), 20, 30), {"shank_angle": 45}),
        ("direction", ((0, 0, 0), 20, 30), {}),
        ("center", ((0, 0, 1), 20, 30), {"center": (0, 0)}),
    ):
        with pytest.raises(InvalidParameter, match=match):
            atom_probe.cut_tip(crystal, *args, **kw)
    alone = System([[0, 0, 0.0]], Box(50, pbc=False), elements="Al")
    with pytest.raises(InvalidParameter, match="no atoms"):
        atom_probe.cut_tip(alone, (0, 0, 1), 5, 40, center=(4.9, 4.9, 4.9))


# ---- hits ------------------------------------------------------------------------


def test_detector_hits():
    hits = DetectorHits(
        [0, 30.0, np.nan], [0, 40.0, 0], flight_length=50, element=["Al"] * 3
    )
    assert len(hits) == 3
    assert hits.detected.tolist() == [True, True, False]
    np.testing.assert_allclose(
        hits.direction[1], [0.424264, 0.565685, 0.707107], atol=1e-6
    )
    assert repr(hits) == "DetectorHits(3 ions, 2 detected: Al 2)"
    counts, edges = hits.map(4, width=100)
    assert counts.sum() == 2 and counts[2, 2] == 1 and counts[3, 3] == 1
    np.testing.assert_allclose(edges, [-50, -25, 0, 25, 50])
    counts, edges = hits.map(2)
    assert counts.sum() == 2 and edges[-1] == 40
    some = hits[hits.detected]
    assert (
        len(some) == 2
        and some.flight_length == 50
        and some.element.tolist() == ["Al"] * 2
    )
    assert not hits.x.flags.writeable
    assert repr(DetectorHits([], [])) == "DetectorHits(0 ions, 0 detected)"


def test_what_detector_hits_refuse():
    for match, kw in (
        ("as many of each", dict(x=[1], y=[1, 2])),
        ("voltage has the shape", dict(x=[1], y=[1], voltage=[1, 2])),
        ("voltage must be positive", dict(x=[1], y=[1], voltage=[0])),
        ("flight_length", dict(x=[1], y=[1], flight_length=0)),
    ):
        with pytest.raises(InvalidParameter, match=match):
            DetectorHits(**kw)
    hits = DetectorHits([1], [1])
    with pytest.raises(InvalidParameter, match="a mask"):
        hits[0]
    with pytest.raises(InvalidParameter, match="bins"):
        hits.map(0)
    with pytest.raises(InvalidParameter, match="width"):
        hits.map(2, width=-1)
    with pytest.raises(InvalidParameter, match="no ion was detected"):
        DetectorHits([], []).map()


# ---- the volume from the hits ----------------------------------------------------

RADIUS, COMPRESSION, VIEW = 250.0, 1.6, math.radians(32)


def projected(growth, elements="Al"):
    """Atoms in the order in which a spherical cap that moves down, its radius
    growing with its depth, passes them, and their hits by an ideal projection:
    the atoms, the hits and the radius at each."""
    a, deep = 5.0, 60.0
    n = math.ceil((RADIUS + 2 * deep) * math.sin(VIEW) / a) + 1
    layers = math.ceil((deep + 80) / a)
    crystal = build_crystal("fcc", a, elements="Al", repeat=(2 * n, 2 * n, layers))
    p = crystal["positions"] - np.array([n * a, n * a, layers * a - 0.3])
    rho = np.hypot(p[:, 0], p[:, 1])
    p, rho = p[rho < 0.9 * RADIUS], rho[rho < 0.9 * RADIUS]
    h = -p[:, 2]
    for _ in range(80):
        r = RADIUS + growth * h
        h = -p[:, 2] - (r - np.sqrt(np.maximum(r * r - rho**2, 0)))
    r = RADIUS + growth * h
    keep = (h > 0) & (h < deep) & (rho < r * math.sin(VIEW))
    p, rho, r, h = p[keep], rho[keep], r[keep], h[keep]
    order = np.argsort(h, kind="stable")
    p, rho, r = p[order], rho[order], r[order]
    theta = np.arcsin(rho / r)
    tangent = np.sin(theta) / (COMPRESSION - 1 + np.cos(theta))
    scale = 80.0 * tangent / np.maximum(rho, 1e-12)
    hits = DetectorHits(
        scale * p[:, 0], scale * p[:, 1], flight_length=80.0,
        element=np.full(len(p), elements), voltage=r * 3.0 * 2.0 / 1000,
    )  # fmt: skip
    return p, hits, a**3 / 4


EDGE = math.degrees(math.atan(math.sin(VIEW) / (COMPRESSION - 1 + math.cos(VIEW))))


@pytest.mark.parametrize("angle", [0.0, 6.0])
def test_ideal_projection_comes_back(angle):
    s = math.sin(math.radians(angle))
    p, hits, volume = projected(s / (1 - s))
    options = dict(compression=COMPRESSION, half_angle=EDGE)
    for how in (
        dict(radius=RADIUS, shank_angle=angle),
        dict(field_factor=3.0, evaporation_field=2.0),
    ):
        back = atom_probe.reconstruct(
            hits, atomic_volume={"Al": volume}, **how, **options
        )
        off = back["positions"] - p
        assert np.abs(off[:, :2]).max() < 0.05
        assert np.sqrt((off[:, 2] ** 2).mean()) < 0.1
    assert set(back.table.columns) == {"positions", "element", "voltage"}
    # half of the ions, twice the volume each
    some = hits[np.random.default_rng(0).random(len(hits)) < 0.5]
    half = atom_probe.reconstruct(
        some, atomic_volume=volume, radius=RADIUS, shank_angle=angle, efficiency=0.5,
        **options,
    )  # fmt: skip
    assert np.ptp(half["positions"][:, 2]) == pytest.approx(np.ptp(p[:, 2]), rel=0.02)


def test_forms_agree_near_the_axis():
    p, hits, volume = projected(0.0)
    near = hits[np.hypot(hits.x, hits.y) < 0.05 * 80]
    options = dict(atomic_volume=volume, compression=COMPRESSION, radius=RADIUS)
    wide = atom_probe.reconstruct(near, **options)["positions"]
    small = atom_probe.reconstruct(near, form="small-angle", **options)["positions"]
    np.testing.assert_allclose(small, wide, rtol=5e-3, atol=0.02)


def test_simulated_tip_comes_back():
    """The places of the atoms of a simulated tip, within some Å."""
    tip = atom_probe.cut_tip(
        build_crystal("fcc", A, elements="Al"), (0, 1, 2), 45, 75, shank_angle=1.5
    )
    hits = atom_probe.evaporate(tip, {"Al": 1.9}, 6000, half_angle=35)
    back = atom_probe.reconstruct(
        hits, atomic_volume=A**3 / 4, compression=1.25, radius=50, half_angle=35
    )
    site = hits.site[hits.detected]
    np.testing.assert_array_equal(back["atom"], hits.atom[hits.detected])
    off = back["positions"] - site
    off -= off.mean(0)
    assert np.sqrt((off[:, :2] ** 2).mean()) < 3.5
    assert np.sqrt((off[:, 2] ** 2).mean()) < 2.0


def test_what_reconstruct_refuses():
    hits = DetectorHits([0.0, 30], [0.0, 0], flight_length=50)
    good = dict(atomic_volume=16.0, compression=1.5, radius=100)

    def refuses(match, hits=hits, **kw):
        with pytest.raises(InvalidParameter, match=match):
            atom_probe.reconstruct(hits, **{**good, **kw})

    refuses("no ion was detected", hits=DetectorHits([], []))
    refuses("compression", compression=2.5)
    refuses("compression", compression=0.9)
    refuses("efficiency", efficiency=0)
    refuses("form is one of", form="cone")
    refuses("give radius", radius=None)
    refuses("give radius", field_factor=3.0)
    refuses(
        "give radius", radius=None, field_factor=3, evaporation_field=2, shank_angle=1
    )
    refuses("go together", radius=None, field_factor=3)
    refuses("needs the voltages", radius=None, field_factor=3, evaporation_field=2)
    refuses("1 ions are outside half_angle", half_angle=20)
    refuses("on the axis", hits=DetectorHits([0], [0]))
    refuses("small-angle form", compression=1.9, form="small-angle")
    refuses("beyond the side", compression=2, half_angle=50)
    refuses("grows faster", compression=1.6, half_angle=50, shank_angle=44)
    refuses("needs the elements", atomic_volume={"Al": 16})
    one = atom_probe.reconstruct(DetectorHits([0], [0]), half_angle=10, **good)
    assert one["positions"][0, 0] == 0 and one.table.columns == ["positions"]


# ---- loss and noise --------------------------------------------------------------


def test_degrade():
    crystal = build_crystal("fcc", A, elements="Al", repeat=20)
    axis = np.array([1, 1, 1]) / math.sqrt(3)
    worse = atom_probe.degrade(
        crystal, efficiency=0.57, lateral=2.5, depth=0.8, direction=(1, 1, 1), seed=4
    )
    n = len(crystal)
    assert len(worse) == pytest.approx(0.57 * n, abs=5 * math.sqrt(n * 0.25))
    move = worse["positions"] - crystal["positions"][worse["atom"]]
    side = 20 * A
    assert worse["positions"].min() >= 0 and worse["positions"].max() < side
    move -= side * np.round(move / side)
    along = move @ axis
    across = move - np.outer(along, axis)
    assert along.std() == pytest.approx(0.8, rel=0.03)
    assert np.sqrt((across**2).sum(1).mean() / 2) == pytest.approx(2.5, rel=0.03)
    same = atom_probe.degrade(crystal.with_columns(image=np.zeros((n, 3), np.int32)))
    np.testing.assert_allclose(same["positions"], crystal["positions"], atol=1e-12)
    assert "image" not in same.table.columns
    for match, kw in (
        ("efficiency", {"efficiency": 1.2}),
        ("lateral", {"lateral": -1}),
        ("depth", {"depth": math.nan}),
        ("direction", {"direction": (0, 0, 0)}),
    ):
        with pytest.raises(InvalidParameter, match=match):
            atom_probe.degrade(crystal, **kw)


def test_loss_keeps_the_order_and_noise_dilutes_it():
    """Of the neighbors within the first shell, loss alone changes neither kind
    more than the other; the noise of an instrument makes an ordered alloy look
    several times less ordered."""
    crystal = build_crystal("l1_2", A, elements=("Al", "Cu"), repeat=16)
    # half of the order: a random half of the sites is given at random
    rng = np.random.default_rng(3)
    kind = np.array(crystal["element"])
    mixed = rng.random(len(kind)) < 0.5
    kind[mixed] = rng.permutation(kind[mixed])
    alloy = System(crystal["positions"], crystal.box, elements=kind)

    def order(system):
        near = mdapy.neighbor.NeighborList.build(system, 1.2 * NEAREST)
        cu = system["element"] == "Cu"
        return 1 - cu[near.j[cu[near.i]]].mean() / cu.mean()

    true = order(alloy)
    lost = order(atom_probe.degrade(alloy, efficiency=0.57, seed=1))
    noisy = order(atom_probe.degrade(alloy, efficiency=0.57, lateral=2.5, depth=1.0))
    assert true > 0.2
    assert lost == pytest.approx(true, abs=0.03)
    assert noisy < 0.4 * true
