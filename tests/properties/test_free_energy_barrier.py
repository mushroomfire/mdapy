# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The free energy along a path and the rate of its event: a curved valley of
three coordinates of other masses, whose planes and rates are integrals done on
a grid, along its bottom and along a path beside it; the tube as a wall, which
leaves the distribution in it alone; the density at a plane from the forces; the
jump of a vacancy in cold tungsten against harmonic transition state theory; a
path turned round, cut by the box or strained into another; one process and
three; the log, the warnings and the errors."""

import io
import math
import warnings

import numpy as np
import pytest
from simulation import processes

import mdapy as mp
from mdapy import units
from mdapy.build import add_vacancies, build_crystal
from mdapy.calculators import EAM, Calculator, CalculatorResult
from mdapy.core.threads import CancelToken
from mdapy.errors import CalculationFailed, Cancelled, InvalidParameter
from mdapy.properties import _free_energy_barrier as module
from mdapy.properties.transport import (
    FreeEnergyBarrier,
    free_energy_barrier,
    vineyard_rate,
)
from mdapy.simulation import minimize, neb
from mdapy.simulation._tube import _dot, _Tube

KB = units.BOLTZMANN
MVV = units.AMU_A2_PER_PS2_TO_EV
SITES = np.array([[5.0, 5.0, 5.0], [10.0, 10.0, 10.0], [15.0, 15.0, 15.0]])
MASSES = np.array([20.0, 60.0, 35.0])
EB, BEND, K, KZ0, KZ1 = 0.30, 0.45, 4.0, 2.0, 5.0


def energy(a, b, c):
    """A double well along a, whose valley bends in b and is narrower in c at
    the top."""
    w = b - BEND * (a * a - 1)
    stiff = KZ0 + KZ1 * np.exp(-3 * a * a)
    return EB * (a * a - 1) ** 2 + 0.5 * K * w * w + 0.5 * stiff * c * c


class Valley(Calculator):
    """energy of x of the first atom, y of the second and z of the third."""

    implemented = frozenset({"energy", "forces"})
    cutoff = 0.0
    slope = 0.0  # eV/Å more, along x of the first atom

    def compute(self, system, properties=None, *, neighbors=None, cancel=None):
        a, b, c = np.diag(system["positions"] - SITES)
        w, e = b - BEND * (a * a - 1), KZ1 * math.exp(-3 * a * a)
        f = np.zeros((3, 3))
        f[0, 0] = -4 * EB * a * (a * a - 1) + 2 * BEND * a * K * w + 3 * a * e * c * c
        f[0, 0] -= self.slope
        f[1, 1], f[2, 2] = -K * w, -(KZ0 + e) * c
        return CalculatorResult(
            energy=float(energy(a, b, c)) + self.slope * a, forces=f
        )


def valley(rows, **columns):
    """Images at rows of (a, b, c)."""
    columns = {"mass": MASSES, "movable": np.eye(3, dtype=bool), **columns}
    return [
        mp.System(SITES + np.diag(r), box=20.0).with_columns(**columns) for r in rows
    ]


T = np.linspace(-1.0, 1.0, 21)
BOTTOM = np.stack([T, BEND * (T * T - 1), 0 * T], axis=1)
# beside the valley: bent otherwise, shifted, and winding along c
BESIDE = np.stack(
    [T - 0.05, 0.7 * ((T - 0.05) ** 2 - 1) + 0.06, 0.05 * np.sin(3 * T)], axis=1
)


def plane_integral(path, s, kt):
    """The integral of exp(-V/kT) over the plane of s, on a grid."""
    x, n, _ = (np.diag(q - o) for q, o in zip(path(s), (SITES, 0, 0)))
    p = np.cross(n, [0.0, 0.0, 1.0])
    p /= np.linalg.norm(p)
    q = np.cross(n, p)
    u = np.linspace(-3.0, 3.0, 801)
    a, b = np.meshgrid(u, u, indexing="ij")
    at = x + a[..., None] * p + b[..., None] * q
    return np.exp(-energy(*np.moveaxis(at, -1, 0)) / kt).sum() * (u[1] - u[0]) ** 2


def population(x, n, kt):
    """The integral of exp(-V/kT) over the side of a plane with the first state."""
    a, b, c = np.meshgrid(
        np.linspace(-2.2, 2.2, 221),
        np.linspace(-2.5, 3.5, 201),
        np.linspace(-1.6, 1.6, 101),
        indexing="ij",
    )
    inside = (a - x[0]) * n[0] + (b - x[1]) * n[1] + (c - x[2]) * n[2] < 0
    return (np.exp(-energy(a, b, c) / kt) * inside).sum() * 0.02 * 0.03 * 0.032


@pytest.fixture(scope="module", params=["bottom", "beside"])
def curved(request):
    rows = BOTTOM if request.param == "bottom" else BESIDE
    result = free_energy_barrier(
        valley(rows),
        Valley(),
        1000.0,
        planes=9,
        time=16.0,
        tube=3.0,
        recrossing=40,
        timestep=0.004,
    )
    path = module._Path(np.stack([s["positions"] for s in valley(rows)]))
    return result, path


def test_the_planes_of_a_curved_valley(curved):
    result, path = curved
    kt = KB * 1000.0
    h, off = 1e-3, []
    for s, g, error in zip(result.planes, result.mean_force, result.mean_force_error):
        s = min(max(s, h), path.length - h)
        ratio = plane_integral(path, s + h, kt) / plane_integral(path, s - h, kt)
        # by symmetry there is no force at all at the top of the valley
        off.append((g + kt * math.log(ratio) / (2 * h)) / math.hypot(error, 1e-5))
    assert np.abs(off).max() < 4.0
    assert np.mean(np.square(off)) < 2.5
    assert result.distances[-1] == pytest.approx(path.length)


def test_the_profile_and_the_rate_of_a_curved_valley(curved):
    result, path = curved
    kt = KB * 1000.0
    z = [plane_integral(path, s, kt) for s in result.distances]
    exact = -kt * np.log(np.array(z) / z[0])
    off = np.abs(result.free_energy - exact)[1:] / result.free_energy_error[1:]
    assert off.max() < 4.0
    k = int(np.argmin(np.abs(result.distances - result.top)))
    assert result.barrier == result.free_energy[k]
    x, n, _ = path(result.top)
    x, n = np.diag(x - SITES), np.diag(n)
    side = population(x, n, kt)
    assert abs(result.start_density - z[0] / side) < 4 * result.start_density_error
    rate = math.sqrt(kt * (n * n / MASSES).sum() / MVV / (2 * math.pi)) * z[k] / side
    spread = math.hypot(
        result.barrier_error / kt, result.start_density_error / result.start_density
    )
    assert result.transition_state_rate * 1e-12 == pytest.approx(rate, rel=4 * spread)
    assert spread < 0.1
    # three coordinates pass the top once, nearly always
    assert result.transmission > 0.9
    assert result.rate == pytest.approx(
        result.transition_state_rate * result.transmission
    )
    assert result.rate_error > result.rate * spread * 0.999
    assert (result.refused == 0.0).all()


@pytest.fixture
def brief(monkeypatch):
    """Parts that take little time, for what does not depend on them."""
    monkeypatch.setattr(module, "_WARM", 0.1)
    monkeypatch.setattr(module, "_FREE", 1)
    monkeypatch.setattr(module, "_BETWEEN", 0.05)


def test_without_recrossing_the_rate_is_that_of_the_crossings(brief):
    result = free_energy_barrier(
        valley(BOTTOM), Valley(), 300.0, planes=5, time=8.0, tube=3.0, recrossing=0
    )
    assert isinstance(result, FreeEnergyBarrier)
    assert result.transmission is None and result.transmission_error is None
    assert result.rate == result.transition_state_rate


# -- the tube -------------------------------------------------------------------


class Nothing(Calculator):
    """No forces."""

    implemented = frozenset({"energy", "forces"})
    cutoff = 0.0

    def compute(self, system, properties=None, *, neighbors=None, cancel=None):
        return CalculatorResult(energy=0.0, forces=np.zeros((len(system), 3)))


def tube_of(calculator, system, masses, place, **options):
    options = dict(movable=None, normal=None, radius=1.0, temperature=300.0,
                   timestep=0.01, friction=5.0, seed=3) | options  # fmt: skip
    return _Tube(calculator, system.table, system.box, masses, place, **options)


def test_the_wall_leaves_a_ball_evenly_filled():
    # one atom that moves without forces: every place in the ball as likely
    place = np.array([[5.0, 5.0, 5.0], [9.0, 9.0, 9.0]])
    movable = np.array([[True] * 3, [False] * 3])
    system = mp.System(place, box=12.0)
    tube = tube_of(Nothing(), system, np.full(2, 10.0), place, movable=movable)
    u = []
    for _ in range(20000):
        tube.advance(2)
        u.append(tube.positions[0] - place[0])
    u = np.array(u)
    r = np.sqrt((u * u).sum(axis=1))
    assert tube.refused > 2000 and r.max() <= 1.0
    # the cube of the distance is even between 0 and 1
    means = (r**3).reshape(40, -1).mean(axis=1)
    assert abs(means.mean() - 0.5) < 4 * means.std(ddof=1) / math.sqrt(40)
    squares = (r**2).reshape(40, -1).mean(axis=1)
    assert abs(squares.mean() - 0.6) < 4 * squares.std(ddof=1) / math.sqrt(40)
    assert (tube.positions[1] == place[1]).all()


def test_the_plane_and_the_center_are_kept():
    crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=2)
    rng = np.random.default_rng(1)
    place = np.array(crystal["positions"])
    masses = rng.uniform(20.0, 200.0, len(place))
    normal = rng.normal(size=place.shape)
    normal -= normal.mean(axis=0)
    normal /= np.sqrt(_dot(normal, normal))
    tube = tube_of(EAM.zhou(["Cu"]), crystal, masses, place, normal=normal,
                   timestep=0.002, temperature=600.0)  # fmt: skip
    tube.advance(1000)
    u = tube.positions - place
    assert np.abs(u).max() > 0.05
    assert abs(_dot(u, normal)) < 1e-10
    assert np.abs(masses @ u).max() / masses.sum() < 1e-10
    v = tube.velocities
    assert abs(_dot(v, normal)) < 1e-10
    # the temperature of the directions that are left
    squares = []
    for _ in range(300):
        tube.advance(10)
        squares.append(np.einsum("i,ij,ij->", masses, tube.velocities, tube.velocities))
    kt = np.mean(squares) * MVV / (3 * len(place) - 4)
    assert kt == pytest.approx(KB * 600.0, rel=0.05)
    crossing = tube.crossing(np.random.default_rng(0))
    assert _dot(crossing, normal) > 0


def test_the_density_at_a_plane_from_the_forces():
    # a Gaussian, whose slope is known: unbiased whatever the width
    rng = np.random.default_rng(5)
    kt, k = 0.05, 2.0
    q = rng.normal(0.02, math.sqrt(kt / k), 400000)
    exact = math.exp(-0.5 * k * 0.02**2 / kt) / math.sqrt(2 * math.pi * kt / k)
    for width in (0.05, 0.16, 0.5):
        found = module._density(q, k * (q - 0.02), kt, width)
        error = found.std() / math.sqrt(len(q))
        assert abs(found.mean() - exact) < 4 * error
        assert error < 0.01 * exact


# -- the jump of a vacancy ------------------------------------------------------


@pytest.fixture(scope="module")
def jump():
    """The band of a vacancy in copper of 107 atoms, and its potential."""
    eam = EAM.zhou(["Cu"])
    crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=3)
    positions = crystal["positions"]
    near = np.linalg.norm(positions - positions[0] - [0.0, 1.8, 1.8], axis=1).argmin()
    jumped = positions.copy()
    jumped[near] = positions[0]
    ends = [
        minimize(add_vacancies(s, atoms=[0]), eam, max_force=1e-5).system
        for s in (crystal, crystal.with_columns(positions=jumped))
    ]
    return neb(*ends, eam, images=7, max_force=1e-3), eam


@pytest.fixture(scope="module")
def cold(jump):
    band, eam = jump
    return free_energy_barrier(band, eam, 100.0, planes=9, time=8.0, recrossing=6)


def test_a_cold_vacancy_jumps_at_the_rate_of_its_vibrations(jump, cold):
    band, eam = jump
    # the forces of this potential jump at its cutoff, next to the fifth shell
    # of copper: displacements as large as those of the atoms at 100 K
    harmonic = vineyard_rate(
        band.images[0], band.images[band.highest], eam, displacement=0.05
    )
    factor = math.exp(band.barrier / (KB * 100.0)) * 1e-12
    ours = cold.transition_state_rate * factor
    error = ours * math.hypot(
        cold.barrier_error / (KB * 100.0), cold.start_density_error / cold.start_density
    )
    assert error < 0.3 * ours
    assert abs(ours - harmonic.prefactor) < 3 * error + 0.1 * harmonic.prefactor
    assert cold.transmission > 0.8
    assert cold.energy.max() == pytest.approx(band.barrier, abs=0.002)
    assert cold.tube == pytest.approx(0.5 * 3.615 / math.sqrt(2), rel=0.05)


def test_the_two_ends_are_alike(cold):
    assert abs(cold.free_energy[-1]) < 4 * cold.free_energy_error[-1]
    assert cold.top == pytest.approx(cold.distances[-1] / 2, rel=0.1)


def test_the_path_in_a_box(jump):
    band, _ = jump
    images = list(band.images)
    first, x = module._in_box(images, None, False)
    np.testing.assert_allclose(x[0], images[0]["positions"], atol=1e-12)
    np.testing.assert_allclose(x.mean(axis=1), x[:1].mean(axis=1).repeat(9, 0))
    # atoms cut by the box and put back in
    rng = np.random.default_rng(2)
    cut = [images[0]] + [
        image.with_columns(
            positions=image["positions"]
            + rng.integers(-1, 2, (107, 3)) @ image.box.matrix
        )
        for image in images[1:]
    ]
    np.testing.assert_allclose(module._in_box(cut, None, False)[1], x, atol=1e-10)
    # strained into a box: each image by the same factor
    box = mp.Box(1.01 * images[0].box.matrix)
    first, wide = module._in_box(images, box, False)
    np.testing.assert_allclose(wide, 1.01 * x, atol=1e-10)
    np.testing.assert_allclose(first["positions"], wide[0])
    assert first.box == box


def test_processes_share_the_planes(monkeypatch, brief):
    options = dict(planes=5, time=8.0, tube=3.0, recrossing=12, seed=4)
    logs = [io.StringIO() for _ in range(4)]
    seen = []
    alone = free_energy_barrier(
        valley(BOTTOM), Valley(), 900.0, **options, log=logs[3],
        progress=lambda done, total: seen.append((done, total)),
    )  # fmt: skip
    assert seen[-1] == (8 * 6 + 12,) * 2 and len(seen) == seen[-1][1]
    shared = processes.run(
        3, lambda rank: free_energy_barrier(valley(BOTTOM), Valley(), 900.0, **options,
                                            log=logs[rank], comm=processes.world()),
        monkeypatch,
    )  # fmt: skip
    for result in shared:
        assert result.rate == alone.rate
        np.testing.assert_array_equal(result.mean_force, alone.mean_force)
    assert logs[1].getvalue() == ""
    for log in (logs[0], logs[3]):
        rows = np.loadtxt(io.StringIO(log.getvalue()))
        np.testing.assert_allclose(rows[:, 1], alone.mean_force, atol=1e-5)
        assert "transmission" in log.getvalue() and "rate" in log.getvalue()


# -- what makes a result doubtful ------------------------------------------------


def doubts(**changes):
    """The warnings of a result with these changes."""
    zero = np.zeros(5)
    values = dict(
        temperature=300.0, barrier=0.5, barrier_error=0.01, rate=1.0, rate_error=0.1,
        transition_state_rate=1.0, transmission=0.9, transmission_error=0.01, top=1.0,
        start_density=1.0, start_density_error=0.1, distances=zero, free_energy=zero,
        free_energy_error=zero, energy=zero, planes=zero, mean_force=zero,
        mean_force_error=zero, refused=zero, tube=1.5,
    )  # fmt: skip
    extra = {k: changes.pop(k) for k in ("slow", "free", "lost") if k in changes}
    work = object.__new__(module._Work)
    work.kt, work.radius = KB * 300.0, 1.5
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        work._warn(
            FreeEnergyBarrier(**(values | changes)),
            extra.get("slow", 1.0), extra.get("free", 0.0), extra.get("lost", 0), 100,
        )  # fmt: skip
    return [str(w.message) for w in caught]


def test_the_warnings():
    assert doubts() == []
    assert "out of the tube" in doubts(refused=np.full(5, 0.2))[0]
    assert "out of the tube" in doubts(free=0.2)[0]
    assert "change slowly" in doubts(slow=2.0)[0]
    assert "hardly rest" in doubts(barrier=0.03)[0]
    assert "20 % of the crossings" in doubts(transmission=0.2)[0]
    assert "neither state" in doubts(lost=10)[0]
    assert len(doubts(lost=10, transmission=0.1)) == 1
    assert doubts(transmission=None) == []


def test_no_barrier_and_no_way_between_the_states(monkeypatch, brief):
    options = dict(planes=5, time=8.0, tube=3.0, recrossing=2)
    steep = Valley()
    steep.slope = -1.5
    with pytest.raises(CalculationFailed, match="at an end of the path"):
        free_energy_barrier(valley(BOTTOM), steep, 300.0, **options)
    monkeypatch.setattr(
        module._Work, "_crossings", lambda self, s, count, seed: [0] * count
    )
    with pytest.raises(CalculationFailed, match="joins the two states"):
        free_energy_barrier(valley(BOTTOM), Valley(), 300.0, **options)


def test_trajectories_that_end_nowhere(monkeypatch):
    monkeypatch.setattr(module, "_LIMIT", 0.004)
    path = np.stack([s["positions"] for s in valley(BOTTOM)])
    work = module._Work(
        Valley(), valley(BOTTOM)[0], path, MASSES, np.eye(3, dtype=bool), 300.0, 3.0,
        0.002, 8.0, 0, None, None, None,
    )  # fmt: skip
    assert set(work._crossings(0.5 * work.path.length, 5, 1)) == {-1}


def test_cancelled():
    token = CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        free_energy_barrier(valley(BOTTOM), Valley(), 300.0, tube=1.0, cancel=token)


class OnlyEnergy(Valley):
    implemented = frozenset({"energy"})


@pytest.mark.parametrize(
    "changes, match",
    [
        (dict(temperature=0.0), "temperature must be positive"),
        (dict(time=-1.0), "time must be positive"),
        (dict(time=5.0), "8 ps or more"),
        (dict(timestep=math.nan), "timestep must be positive"),
        (dict(tube=0.0), "tube must be positive"),
        (dict(planes=3), "planes must be an integer of 5"),
        (dict(recrossing=1.5), "recrossing must be an integer"),
        (dict(calculator=OnlyEnergy()), "does not compute"),
        (dict(calculator=None), "does not compute"),
        (dict(box=mp.Box(20.0, pbc=(True, True, False))), "box must be"),
        (dict(box=20.0), "box must be"),
        (dict(path=valley(BOTTOM)[:2]), "3 or more"),
        (dict(path=7), "3 or more"),
        (dict(path=[valley(BOTTOM)[0]] * 3), "are the same"),
    ],
)
def test_refused(changes, match):
    options = dict(path=valley(BOTTOM), calculator=Valley(), temperature=300.0,
                   tube=1.0) | changes  # fmt: skip
    with pytest.raises(InvalidParameter, match=match):
        free_energy_barrier(**options)


class Moments(Valley):
    """Gives the fields of moments too."""

    implemented = frozenset({"energy", "forces", "mforces"})


def test_refused_calculators(monkeypatch):
    with pytest.raises(InvalidParameter, match="magnetic moments"):
        free_energy_barrier(valley(BOTTOM), Moments(), 300.0)

    class Shared(Valley):  # a LAMMPS that computes on all processes
        _mpi, comm = True, None

    monkeypatch.setattr(module, "LAMMPS", Shared)
    with pytest.raises(InvalidParameter, match="COMM_SELF"):
        processes.run(
            2,
            lambda rank: free_energy_barrier(valley(BOTTOM), Shared(), 300.0),
            monkeypatch,
        )


def test_images_that_do_not_fit():
    images = valley(BOTTOM)

    def refused(match, changed, calculator=Valley()):
        with pytest.raises(InvalidParameter, match=match):
            free_energy_barrier(changed, calculator, 300.0)

    other = images[1].with_columns(element=["Cu", "Ni", "Cu"])
    named = images[0].with_columns(element=["Cu", "Cu", "Ni"])
    refused("same atoms", [named, other, images[2]])
    refused("same box", [images[0], images[1].with_box(mp.Box(21.0)), images[2]])
    held = np.zeros((3, 3), dtype=bool)
    refused("holds move", valley(BOTTOM, movable=held))
    free = np.ones((3, 3), dtype=bool)
    wire = [s.with_box(mp.Box(20.0, pbc=(True, False, False)))
            for s in valley(BOTTOM, movable=free)]  # fmt: skip
    refused("turn as a whole", wire)
    bare = [mp.System(s["positions"], box=20.0) for s in images]
    refused("mass", bare)


def test_the_shortest_distance():
    crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=2)
    assert module._shortest(crystal) == pytest.approx(3.615 / math.sqrt(2))
    far = mp.System([[0.0, 0.0, 0.0], [20.0, 20.0, 20.0]], box=40.0)
    with pytest.raises(InvalidParameter, match="give tube"):
        module._shortest(far)


# -- against LAMMPS ---------------------------------------------------------------


def test_the_mean_force_is_that_of_fix_pafi(jump, tmp_path):
    lammps = pytest.importorskip("lammps")
    band, eam = jump
    x = module._in_box(list(band.images), None, False)[1]
    n = x.shape[1]
    work = module._Work(
        eam, band.images[0], x, np.full(n, 63.546), None, 300.0, 1.5, 0.002, 12.0, 0,
        None, None, None,
    )  # fmt: skip
    eam.write(tmp_path / "Cu.eam.alloy")
    side = float(band.images[0].box.matrix[0, 0])
    for s in (0.3 * work.path.length, 0.4 * work.path.length):
        lines = [f"path\n\n{n} atoms\n1 atom types\n"]
        lines += [f"0 {side!r} {c}lo {c}hi" for c in "xyz"] + ["\nAtoms\n"]
        columns = np.concatenate(work.path(s), axis=1).tolist()
        lines += [
            f"{i + 1} 1 " + " ".join(map(repr, c[:3])) for i, c in enumerate(columns)
        ]
        lines += ["\nPafiPath\n"]
        lines += [f"{i + 1} " + " ".join(map(repr, c)) for i, c in enumerate(columns)]
        (tmp_path / "path.data").write_text("\n".join(lines) + "\n")
        names = " ".join(f"d_{d}{c}" for d in ("n", "dn", "ddn") for c in "xyz")
        lmp = lammps.lammps(cmdargs=["-screen", "none", "-log", "none"])
        try:
            if not lmp.has_style("fix", "pafi"):
                pytest.skip("needs the EXTRA-FIX package of LAMMPS")
            lmp.commands_string(f"""units metal
atom_modify map array sort 0 0.0
fix pa all property/atom {names}
read_data {tmp_path}/path.data fix pa NULL PafiPath
pair_style eam/alloy
pair_coeff * * {tmp_path}/Cu.eam.alloy Cu
mass 1 63.546
timestep 0.002
compute pa all property/atom {names}
run 0
velocity all create 300.0 4321 mom yes
fix hp all pafi pa 300.0 0.1 4321 overdamped no com yes
run 500
fix af all ave/time 1 500 500 f_hp[1]""")
            theirs = []
            for _ in range(12):
                lmp.command("run 500")
                theirs.append(-lmp.extract_fix("af", 0, 0))
        finally:
            lmp.close()
        ours = work._plane(s, 7)
        error = math.hypot(ours["error"], np.std(theirs, ddof=1) / math.sqrt(12))
        assert error < 0.02
        assert abs(np.mean(theirs) - ours["mean"]) < 4 * error
