# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The nudged elastic band: the saddle point of an analytic surface, the
symmetry of a vacancy hop, the curvatures at its saddle, ASE's band on the
same potential, shifts of whole images and forces alike on all atoms, which
change no band, and its options and errors; with the boxes changing, the
saddle of the path of Bain against a scan and its curvatures, the limit of a
fixed box, turned boxes, and a vacancy hop under pressure."""

import dataclasses
import io
import time
from functools import cache

import numpy as np
import polars as pl
import pytest

from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import EAM, Overlay, Springs
from mdapy.calculators._base import Calculator, CalculatorResult
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import CalculationFailed, InvalidParameter, MissingProperty
from mdapy.simulation import NEBResult, minimize, neb
from mdapy.simulation._neb import _idpp

# The surface of Müller and Brown (1979), in eV / 100 over x and y in Å.
_A = np.array([-200.0, -100.0, -170.0, 15.0]) / 100
_a = np.array([-1.0, -1.0, -6.5, 0.7])
_b = np.array([0.0, 0.0, 11.0, 0.6])
_c = np.array([-10.0, -10.0, -6.5, 0.7])
_X = np.array([1.0, 0.0, -0.5, -1.0])
_Y = np.array([0.0, 0.5, 1.5, 1.0])


def muller_brown(x: float, y: float) -> tuple[float, np.ndarray]:
    """The energy and its gradient at (x, y)."""
    dx, dy = x - _X, y - _Y
    terms = _A * np.exp(_a * dx**2 + _b * dx * dy + _c * dy**2)
    gx = (terms * (2 * _a * dx + _b * dy)).sum()
    gy = (terms * (_b * dx + 2 * _c * dy)).sum()
    return float(terms.sum()), np.array([gx, gy])


class MullerBrown(Calculator):
    """One atom on the surface of Müller and Brown, free along z."""

    cutoff = 0.0
    implemented = frozenset({"energy", "forces"})

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        x, y, _ = system["positions"][0]
        energy, gradient = muller_brown(x, y)
        forces = np.array([[-gradient[0], -gradient[1], 0.0]])
        return CalculatorResult(energy=energy, forces=forces)


class Failing(Calculator):
    """Gives a force that is not finite."""

    cutoff = 0.0
    implemented = frozenset({"energy", "forces"})

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        return CalculatorResult(energy=0.0, forces=np.full((len(system), 3), np.nan))


class Energies(Calculator):
    """Computes energies only."""

    cutoff = 0.0
    implemented = frozenset({"energy"})

    def compute(self, system, properties=("energy",), *, neighbors=None):
        return CalculatorResult(energy=0.0)


def atom(x: float, y: float) -> System:
    table = pl.DataFrame(
        {"element": ["Cu"], "positions": [[x, y, 0.0]]},
        schema={"element": pl.String, "positions": pl.Array(pl.Float64, 3)},
    )
    return System(table=table, box=Box(np.eye(3) * 20.0, pbc=False))


def minimum(x: float, y: float) -> System:
    return minimize(atom(x, y), MullerBrown(), max_force=1e-10, max_steps=10000).system


def newton(point: np.ndarray) -> np.ndarray:
    """The stationary point of the surface nearest a point, by Newton's
    method with the Hessian of finite differences."""
    for _ in range(50):
        g = muller_brown(*point)[1]
        h = np.empty((2, 2))
        for k in range(2):
            e = np.zeros(2)
            e[k] = 1e-6
            h[:, k] = (
                muller_brown(*(point + e))[1] - muller_brown(*(point - e))[1]
            ) / 2e-6
        point = point - np.linalg.solve(h, g)
    return point, h


def test_the_climbing_image_finds_the_saddle_point_of_an_analytic_surface():
    initial, final = minimum(0.62, 0.03), minimum(-0.05, 0.47)
    result = neb(
        initial, final, MullerBrown(), images=7, spring=0.5, max_force=1e-8,
        max_steps=20000,
    )  # fmt: skip
    assert isinstance(result, NEBResult) and result.converged
    saddle = result.images[result.highest]["positions"][0, :2]
    exact, hessian = newton(saddle)
    np.testing.assert_allclose(saddle, exact, atol=1e-7)
    np.testing.assert_allclose(exact, [0.212, 0.293], atol=1e-3)  # Müller and Brown
    curvatures = np.linalg.eigvalsh(hessian)
    assert curvatures[0] < 0 < curvatures[1]  # a saddle point of first order
    np.testing.assert_allclose(
        result.barrier, muller_brown(*exact)[0] - result.energies[0], atol=1e-12
    )
    assert result.highest not in (0, len(result.images) - 1)


def test_without_climbing_the_highest_image_is_below_the_saddle():
    initial, final = minimum(0.62, 0.03), minimum(-0.05, 0.47)
    climbing = neb(
        initial, final, MullerBrown(), images=4, max_force=1e-6, max_steps=20000
    )
    plain = neb(
        initial, final, MullerBrown(), images=4, climb=False, max_force=1e-6,
        max_steps=20000,
    )  # fmt: skip
    assert plain.converged and plain.barrier < climbing.barrier - 1e-4
    # the cubic between the images comes closer to the saddle
    _, energies = plain.profile(2000)
    fitted = energies.max() - plain.energies[0]
    assert abs(fitted - climbing.barrier) < abs(plain.barrier - climbing.barrier)


@cache
def vacancy_hop(repeat: int = 3) -> tuple[System, System]:
    """A vacancy in copper with Zhou's EAM, and its neighbor hopped into it."""
    eam = EAM.zhou(["Cu"])
    a = 3.615
    crystal = build_crystal("fcc", a, elements="Cu", repeat=(repeat,) * 3)
    x = crystal["positions"]
    hop = int(np.argmin(np.linalg.norm(x - [a / 2, a / 2, 0.0], axis=1)))
    keep = np.ones(len(crystal), bool)
    keep[0] = False
    moved = x.copy()
    moved[hop] = x[0]
    initial = minimize(crystal.filter(keep), eam, max_force=1e-6).system
    final = crystal.with_columns(positions=moved).filter(keep)
    return initial, minimize(final, eam, max_force=1e-6).system


def test_a_vacancy_hop_is_symmetric_and_its_saddle_is_the_middle():
    initial, final = vacancy_hop()
    eam = EAM.zhou(["Cu"])
    result = neb(initial, final, eam, images=5, max_force=1e-5, max_steps=5000)
    assert result.converged and result.steps > 0 and result.highest == 3
    energies = result.energies - result.energies[0]
    np.testing.assert_allclose(energies, energies[::-1], atol=1e-8)
    assert 0.5 < result.barrier < 0.6
    # the hopping atom halfway, with the atoms around it symmetric
    x = [image["positions"] for image in result.images]
    hop = int(np.argmax(np.abs(x[-1] - x[0]).sum(axis=1)))
    np.testing.assert_allclose(x[3][hop], 0.5 * (x[0][hop] + x[-1][hop]), atol=1e-4)
    np.testing.assert_allclose(result.distances[0], 0.0)
    assert np.all(np.diff(result.distances) > 0)
    np.testing.assert_allclose(
        result.distances, result.distances[-1] - result.distances[::-1], atol=1e-6
    )
    # each image keeps the forces and the energy of the potential
    for image, energy in zip(result.images, result.energies):
        computed = eam.compute(image)
        np.testing.assert_allclose(image["forces"], computed.forces, atol=1e-10)
        assert (
            image.info["energy"] == pytest.approx(energy, abs=1e-10) == computed.energy
        )


def test_the_saddle_of_a_vacancy_hop_has_one_negative_curvature():
    initial, final = vacancy_hop()
    eam = EAM.zhou(["Cu"])
    result = neb(initial, final, eam, images=3, max_force=1e-6, max_steps=5000)
    saddle = result.images[result.highest]
    x = saddle["positions"]
    h, n = 1e-4, x.size
    hessian = np.empty((n, n))
    for k in range(n):
        step = np.zeros(n)
        step[k] = h
        up = eam.compute(
            saddle.with_columns(positions=x + step.reshape(x.shape))
        ).forces
        down = eam.compute(
            saddle.with_columns(positions=x - step.reshape(x.shape))
        ).forces
        hessian[:, k] = -(up - down).ravel() / (2 * h)
    curvatures = np.linalg.eigvalsh(0.5 * (hessian + hessian.T))
    # one negative, three zero for the translations, the rest positive
    assert curvatures[0] < -0.1
    np.testing.assert_allclose(curvatures[1:4], 0.0, atol=1e-4)
    assert curvatures[4] > 1e-3


def test_ase_finds_the_same_band():
    ase_neb = pytest.importorskip("ase.mep").NEB
    from ase.constraints import FixAtoms
    from ase.optimize import FIRE

    from mdapy.interop import to_ase, to_ase_calculator

    initial, final = vacancy_hop()
    eam = EAM.zhou(["Cu"])
    box = initial.box
    x = initial["positions"]
    hop = int(
        np.argmax(np.linalg.norm(box.minimum_image(final["positions"] - x), axis=1))
    )
    far = int(np.argmax(np.linalg.norm(box.minimum_image(x - x[hop]), axis=1)))

    def theirs(last, held):
        band = [to_ase(initial)] + [to_ase(initial) for _ in range(3)] + [to_ase(last)]
        for image in band:
            image.calc = to_ase_calculator(eam)
            if held:
                image.set_constraint(FixAtoms([far]))
        ase = ase_neb(band, k=1.0, climb=True, method="improvedtangent")
        ase.interpolate(mic=True, apply_constraint=False)
        assert FIRE(ase, logfile=None).run(fmax=1e-6, steps=20000)
        energies = np.array([image.get_potential_energy() for image in band])
        return energies, [image.get_positions() for image in band]

    def steps(images, positions):
        # each from ours to theirs, to the nearest image across the box
        return [
            box.minimum_image(p - i["positions"]) for i, p in zip(images, positions)
        ]

    # ASE counts the shifts of whole images: with an atom held at its place
    # in the initial state, which makes them cost energy, the bands are the
    # same image by image
    movable = np.ones((len(initial), 3), dtype=bool)
    movable[far] = False
    y = final["positions"].copy()
    y[far] = x[far]
    pinned = minimize(
        final.with_columns(positions=y, movable=movable), eam, max_force=1e-6
    ).system
    ours = neb(
        initial.with_columns(movable=movable), pinned, eam, images=3, spring=1.0,
        max_force=1e-6, max_steps=5000,
    )  # fmt: skip
    energies, positions = theirs(pinned, held=True)
    np.testing.assert_allclose(ours.energies, energies, atol=1e-5)
    assert ours.barrier == pytest.approx(energies.max() - energies[0], abs=1e-8)
    assert max(np.abs(d).max() for d in steps(ours.images, positions)) < 1e-4
    # all atoms free: the same saddle, but for a shift of the whole image
    ours = neb(
        initial, final, eam, images=3, spring=1.0, max_force=1e-6, max_steps=5000
    )
    energies, positions = theirs(final, held=False)
    assert ours.highest == int(np.argmax(energies)) == 2
    assert ours.barrier == pytest.approx(energies.max() - energies[0], abs=1e-8)
    d = steps(ours.images, positions)[2]
    assert np.abs(d - d.mean(axis=0)).max() < 1e-4


def test_the_band_backwards_is_the_band_reversed():
    initial, final = vacancy_hop()
    eam = EAM.zhou(["Cu"])
    # an odd number of images: with an even one the two in the middle are as
    # high, and the first of them climbs
    forth = neb(initial, final, eam, images=3, max_force=1e-6, max_steps=5000)
    back = neb(final, initial, eam, images=3, max_force=1e-6, max_steps=5000)
    np.testing.assert_allclose(back.energies, forth.energies[::-1], atol=1e-6)
    np.testing.assert_allclose(back.distances[-1], forth.distances[-1], atol=1e-5)


def test_one_calculator_for_each_image_gives_the_same_band():
    initial, final = vacancy_hop()
    one = neb(initial, final, EAM.zhou(["Cu"]), images=4, max_force=1e-4)
    each = neb(
        initial, final, [EAM.zhou(["Cu"]) for _ in range(4)], images=4, max_force=1e-4
    )
    assert each.steps == one.steps
    np.testing.assert_allclose(each.energies, one.energies, rtol=0, atol=1e-10)
    for a, b in zip(each.images, one.images):
        np.testing.assert_allclose(a["positions"], b["positions"], rtol=0, atol=1e-10)
    # images that share a calculator compute one after another
    shared = EAM.zhou(["Cu"])
    pairs = neb(
        initial,
        final,
        [shared, shared, EAM.zhou(["Cu"]), shared],
        images=4,
        max_force=1e-4,
    )
    np.testing.assert_allclose(pairs.energies, one.energies, rtol=0, atol=1e-10)


class Slow(Calculator):
    """A calculator that takes its time, as a program running elsewhere
    does, and notes when it computes: long enough that threads started
    together on a busy machine still overlap."""

    cutoff = EAM.zhou(["Cu"]).cutoff
    implemented = frozenset({"energy", "forces"})

    def __init__(self, times):
        self.eam = EAM.zhou(["Cu"])
        self.times = times

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        start = time.perf_counter()
        time.sleep(0.25)
        result = self.eam.compute(system, properties, neighbors=neighbors)
        self.times.append((start, time.perf_counter()))
        return result


def test_calculators_of_their_own_compute_at_the_same_time():
    initial, final = vacancy_hop()
    times = [[] for _ in range(3)]
    neb(initial, final, [Slow(t) for t in times], images=3, max_steps=2)
    # the first and the last computed the two states first; then, in each
    # evaluation of the band, the three computed together
    times[0], times[-1] = times[0][1:], times[-1][1:]
    assert len({len(t) for t in times}) == 1 and len(times[0]) >= 3
    for k in range(len(times[0])):
        starts = [t[k][0] for t in times]
        ends = [t[k][1] for t in times]
        assert max(starts) < min(ends)
    shared = []
    one = Slow(shared)
    neb(initial, final, one, images=3, max_steps=2)
    # one calculator for all: one after another
    spans = sorted(shared)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))


def test_a_band_starts_from_the_images_given():
    initial, final = vacancy_hop()
    eam = EAM.zhou(["Cu"])
    done = neb(initial, final, eam, images=3, max_force=1e-4)
    again = neb(initial, final, eam, images=done.images[1:-1], max_force=1e-4)
    assert again.converged and again.steps == 0
    np.testing.assert_allclose(again.energies, done.energies)
    # images given across the periodic boundary are taken back to the band
    box = initial.box.matrix
    shifted = [
        image.with_columns(positions=image["positions"] + box[0])
        for image in done.images[1:-1]
    ]
    np.testing.assert_allclose(
        neb(initial, final, eam, images=shifted, max_force=1e-4).energies, done.energies
    )


def test_the_final_state_across_the_periodic_boundary():
    initial, final = vacancy_hop()
    eam = EAM.zhou(["Cu"])
    x = final["positions"]
    wrapped = final.with_columns(positions=x + final.box.matrix[1] * (x[:, 1:2] < 1.0))
    a = neb(initial, final, eam, images=3, max_force=1e-4)
    b = neb(initial, wrapped, eam, images=3, max_force=1e-4)
    np.testing.assert_allclose(b.energies, a.energies, atol=1e-10)
    np.testing.assert_allclose(b.distances, a.distances, atol=1e-10)


@pytest.mark.parametrize("cell", [None, "axes"])
def test_shifts_of_whole_images_change_no_band(cell):
    # a shift of all the atoms of an image changes no energy and no force:
    # images given shifted, each its own way, and a final state shifted give
    # the band of the states as they are
    if cell is None:
        initial, final = vacancy_hop()
        calculator, boxes = EAM.zhou(["Cu"]), {}
        options = {"max_force": 1e-4}
    else:
        initial, final = bain(10.0)[:2]
        calculator, boxes = EAM.zhou(["W"]), {"cell": cell, "pressure": 10.0}
        options = {"max_force": 1e-6, "max_stress": 1e-6, "max_steps": 5000}
    done = neb(initial, final, calculator, images=3, **boxes, **options)
    start = neb(initial, final, calculator, images=3, max_steps=0, **boxes)
    shifts = ([0.3, 0.2, 0.1], [-0.2, 0.4, 0.0], [0.1, -0.1, 0.5])
    shifted = [
        image.with_columns(positions=image["positions"] + shift)
        for image, shift in zip(start.images[1:-1], shifts)
    ]
    moved = final.with_columns(positions=final["positions"] + [0.4, -0.3, 0.2])
    for band in (
        neb(initial, final, calculator, images=shifted, **boxes, **options),
        neb(initial, moved, calculator, images=3, **boxes, **options),
    ):
        assert band.converged and band.barrier == pytest.approx(done.barrier, abs=1e-8)
        np.testing.assert_allclose(band.energies, done.energies, rtol=0, atol=1e-8)
        np.testing.assert_allclose(band.distances, done.distances, rtol=0, atol=1e-8)


class Pushed(Calculator):
    """Zhou's EAM of Cu with the same force added on every atom, which no
    energy gives, as rounding may add."""

    cutoff = EAM.zhou(["Cu"]).cutoff
    elements = ("Cu",)
    implemented = frozenset({"energy", "forces"})

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        result = EAM.zhou(["Cu"]).compute(system, ("energy", "forces"))
        forces = result.forces + [0.01, -0.02, 0.005]
        return CalculatorResult(energy=result.energy, forces=forces)


def test_a_force_on_all_atoms_alike_moves_no_band():
    initial, final = vacancy_hop()
    plain = neb(initial, final, EAM.zhou(["Cu"]), images=3, max_force=1e-4)
    pushed = neb(initial, final, Pushed(), images=3, max_force=1e-4)
    assert pushed.converged and pushed.steps == plain.steps
    np.testing.assert_allclose(pushed.energies, plain.energies, rtol=0, atol=1e-10)
    for a, b in zip(pushed.images, plain.images):
        np.testing.assert_allclose(a["positions"], b["positions"], rtol=0, atol=1e-10)


def test_atoms_tied_to_places_keep_the_shifts_of_their_images():
    # springs tie each atom to its site: a shift of all the atoms costs
    # energy, and the band counts it
    initial, _ = vacancy_hop()
    final = initial.with_columns(positions=initial["positions"] + [0.3, 0.0, 0.0])
    springs = Springs(initial["positions"], 1.0)
    length = 0.3 * np.sqrt(len(initial))
    for calculator in (springs, Overlay([EAM.zhou(["Cu"]), springs])):
        result = neb(initial, final, calculator, images=3, max_steps=0)
        np.testing.assert_allclose(
            result.distances, np.linspace(0.0, length, 5), rtol=0, atol=1e-12
        )


@pytest.mark.parametrize("interpolation", ["linear", "idpp"])
def test_atoms_held_still(interpolation):
    initial, final = vacancy_hop()
    eam = EAM.zhou(["Cu"])
    x = initial["positions"]
    far = np.linalg.norm(x - x.mean(axis=0), axis=1) > 3.0
    movable = np.repeat(~far[:, None], 3, axis=1)
    held = initial.with_columns(movable=movable)
    result = neb(
        held, final, eam, images=3, interpolation=interpolation, max_force=1e-4
    )
    assert result.converged and far.sum() > 10
    start = neb(held, final, eam, images=3, max_steps=0)
    for before, after in zip(start.images, result.images):
        np.testing.assert_array_equal(after["positions"][far], before["positions"][far])


def test_idpp_keeps_the_distances_of_the_states():
    initial, final = vacancy_hop()
    eam = EAM.zhou(["Cu"])
    start = neb(initial, final, eam, images=3, max_steps=0)
    band = np.stack([image["positions"] for image in start.images])
    relaxed = _idpp(band, initial, 1.0, None)
    np.testing.assert_array_equal(relaxed[0], band[0])
    np.testing.assert_array_equal(relaxed[-1], band[-1])
    assert not np.allclose(relaxed, band)
    linear = neb(initial, final, eam, images=3, max_force=1e-5, max_steps=5000)
    idpp = neb(
        initial,
        final,
        eam,
        images=3,
        interpolation="idpp",
        max_force=1e-5,
        max_steps=5000,
    )
    assert idpp.barrier == pytest.approx(linear.barrier, abs=1e-6)


def test_idpp_of_a_dimer_that_turns():
    # a dimer turning by 90 degrees: the straight line squeezes it, the
    # pair potential keeps its length
    table = pl.DataFrame(
        {
            "element": ["Cu", "Cu"],
            "positions": [[10.0, 10.0, 10.0], [12.2, 10.0, 10.0]],
        },
        schema={"element": pl.String, "positions": pl.Array(pl.Float64, 3)},
    )
    first = System(table=table, box=Box(np.eye(3) * 20.0, pbc=False))
    last = first["positions"] + [[0.0, 0.0, 0.0], [-2.2, 2.2, 0.0]]
    band = np.stack([first["positions"], 0.5 * (first["positions"] + last), last])
    turned = _idpp(band, first, 1.0, None)
    length = np.linalg.norm(turned[1][1] - turned[1][0])
    assert np.linalg.norm(band[1][1] - band[1][0]) < 1.6 < 2.1 < length < 2.3


def test_a_log_a_callback_and_max_steps():
    initial, final = vacancy_hop()
    eam = EAM.zhou(["Cu"])
    stream = io.StringIO()
    result = neb(initial, final, eam, images=3, max_force=1e-4, log=stream, log_every=5)
    text = stream.getvalue()
    assert "nudged elastic band" in text and "converged after" in text
    rows = np.loadtxt(io.StringIO(text), ndmin=2)
    assert rows[-1, 0] == result.steps and rows[-1, 3] == result.highest
    assert rows[-1, 2] == pytest.approx(result.barrier, abs=1e-7)
    seen = []

    def stop(step, images, energies, max_force):
        seen.append((step, len(images), energies.shape, max_force))
        return step == 3

    stopped = neb(initial, final, eam, images=3, callback=stop, log=io.StringIO())
    assert stopped.steps == 3 and not stopped.converged
    assert seen[-1][:3] == (3, 5, (5,))
    none = neb(initial, final, eam, images=3, max_steps=0)
    assert none.steps == 0 and not none.converged and none.max_force > 0.1
    stream = io.StringIO()
    neb(initial, final, eam, images=3, max_steps=2, log=stream)
    assert "reached max_steps after 2 steps" in stream.getvalue()


def test_profile_passes_through_the_images():
    initial, final = vacancy_hop()
    result = neb(initial, final, EAM.zhou(["Cu"]), images=3, max_force=1e-4)
    distances, energies = result.profile(points=201)
    assert distances.shape == energies.shape == (201,)
    assert distances[0] == 0.0 and distances[-1] == pytest.approx(result.distances[-1])
    np.testing.assert_allclose(energies[[0, -1]], result.energies[[0, -1]], atol=1e-12)
    np.testing.assert_allclose(energies.max(), result.energies.max(), atol=1e-3)
    # a result made without the slopes takes them from its images, along the
    # steps of their atoms with the shifts of the whole images in them
    made = dataclasses.replace(result, _slopes=None)
    np.testing.assert_allclose(made.profile(201)[1], energies, rtol=0, atol=1e-3)
    for points in (1, 2.5, True):
        with pytest.raises(InvalidParameter, match="points"):
            result.profile(points)


def test_invalid_states_and_options():
    initial, final = vacancy_hop()
    eam = EAM.zhou(["Cu"])
    with pytest.raises(InvalidParameter, match="same atoms"):
        neb(initial, final.filter(np.arange(len(final)) > 0), eam)
    with pytest.raises(InvalidParameter, match="same box"):
        neb(initial, final.with_box(Box(final.box.matrix * 1.01)), eam)
    with pytest.raises(InvalidParameter, match="element"):
        neb(initial, final.with_columns(element=["Ni"] * len(final)), eam)
    for bad in (
        {"images": 0},
        {"images": True},
        {"images": []},
        {"images": [1, 2]},
        {"interpolation": "spline"},
        {"spring": 0.0},
        {"max_force": -1.0},
        {"max_steps": -1},
        {"max_step": 0.0},
        {"timestep": 0.0},
        {"log_every": 0},
    ):
        with pytest.raises(InvalidParameter):
            neb(initial, final, eam, **bad)
    with pytest.raises(InvalidParameter, match="one for each"):
        neb(initial, final, [eam, eam], images=3)
    with pytest.raises(InvalidParameter, match="one for each"):
        neb(initial, final, [eam, eam, "eam"], images=3)
    with pytest.raises(InvalidParameter, match="energies and forces"):
        neb(initial, final, Energies(), images=3)
    with pytest.raises(CalculationFailed, match="not finite"):
        neb(initial, final, Failing(), images=3)
    with pytest.raises(CalculationFailed, match="not finite"):
        neb(initial, final, [eam, Failing(), eam], images=3)
    with pytest.raises(MissingProperty):
        bare = initial.with_columns(positions=initial["positions"])
        neb(
            System(table=bare.table.drop("element"), box=bare.box),
            final,
            MullerBrown(),
            images=1,
        )


def test_the_images_shared_among_processes(monkeypatch, tmp_path):
    """Under MPI each process computes its images, every process holds the
    band: the path of one process, to the last bit."""
    from simulation import processes

    initial, final = vacancy_hop()
    alone = neb(initial, final, EAM.zhou(["Cu"]), images=5, max_force=1e-3)
    for size in (2, 3, 7):  # of seven, two compute no image
        split = processes.run(
            size,
            lambda rank: neb(initial, final, EAM.zhou(["Cu"]), images=5, max_force=1e-3,
                             log=tmp_path / f"neb{rank}.log"),
            monkeypatch,
        )  # fmt: skip
        for result in split:
            assert result.steps == alone.steps and result.converged
            np.testing.assert_array_equal(result.energies, alone.energies)
            for a, b in zip(result.images, alone.images):
                np.testing.assert_array_equal(a["positions"], b["positions"])
        # the main process writes the log
        assert f"{size} processes" in (tmp_path / "neb0.log").read_text()
        assert not (tmp_path / "neb1.log").exists()

    # the callback of one process stops them all
    def stopped(rank):
        def stop(step, band, energies, largest):
            return rank == 1 and step == 3

        return neb(initial, final, EAM.zhou(["Cu"]), images=3, callback=stop).steps

    assert processes.run(2, stopped, monkeypatch) == [3, 3]


def bct(a: float, c: float) -> System:
    """Two atoms of W in a body-centered tetragonal box: bcc at c = a, fcc
    at c = √2 a, the two ends of the path of Bain."""
    table = pl.DataFrame(
        {"element": ["W", "W"], "positions": [[0.0, 0.0, 0.0], [a / 2, a / 2, c / 2]]},
        schema={"element": pl.String, "positions": pl.Array(pl.Float64, 3)},
    )
    return System(table=table, box=Box(np.diag([a, a, c])))


def enthalpy(system: System, pressure: float) -> float:
    energy = EAM.zhou(["W"]).compute(system, ("energy",)).energy
    return energy + pressure * units.GPA_TO_EV_PER_A3 * system.box.volume


def golden(f, a: float, b: float, tol: float) -> tuple[float, float]:
    """The point of the least value of f on [a, b], by golden sections."""
    g = (5**0.5 - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return (a + b) / 2, f((a + b) / 2)


@cache
def bain(pressure: float) -> tuple[System, System, float, float]:
    """bcc and fcc W of Zhou's EAM, each relaxed at a pressure in GPa, and
    the saddle of the path of Bain between them from a scan: along c/a, the
    least enthalpy over a, whose highest is the saddle, its c/a and its
    enthalpy above bcc."""
    eam = EAM.zhou(["W"])
    ends = [
        minimize(bct(a, c), eam, cell="axes", pressure=pressure, max_force=1e-10,
                 max_stress=1e-8, max_steps=5000).system
        for a, c in ((3.16, 3.16), (2.8, 2.8 * 2**0.5))
    ]  # fmt: skip

    def least(ratio: float) -> float:
        return golden(lambda a: enthalpy(bct(a, ratio * a), pressure), 2.5, 3.6, 1e-10)[
            1
        ]

    ratio, top = golden(lambda q: -least(q), 1.1, 1.4, 1e-9)
    return ends[0], ends[1], ratio, -top - enthalpy(ends[0], pressure)


@pytest.mark.parametrize("cell, images", [("axes", 3), ("full", 7)])
def test_changing_boxes_climb_to_the_saddle_of_the_path_of_bain(cell, images):
    bcc, fcc, ratio, barrier = bain(10.0)
    result = neb(
        bcc, fcc, EAM.zhou(["W"]), images=images, cell=cell, pressure=10.0,
        max_force=1e-8, max_stress=1e-7, max_steps=5000,
    )  # fmt: skip
    assert result.converged and result.max_stress < 1e-7
    assert result.highest not in (0, images + 1)
    assert result.barrier == pytest.approx(barrier, abs=1e-9)
    assert 1.25 < ratio < 1.35  # at 0 GPa near 1.23
    saddle = result.images[result.highest].box.matrix
    np.testing.assert_allclose(saddle, np.diag(np.diag(saddle)), atol=1e-12)
    a, b, c = np.diag(saddle)
    assert a == pytest.approx(b, rel=1e-12) and c / a == pytest.approx(ratio, abs=1e-6)
    # the enthalpies, the ends and their boxes kept
    for image, h in zip(result.images, result.energies):
        assert "virial" in image.info
        assert h == pytest.approx(enthalpy(image, 10.0), abs=1e-10)
    np.testing.assert_array_equal(result.images[0].box.matrix, bcc.box.matrix)
    np.testing.assert_allclose(result.images[-1].box.matrix, fcc.box.matrix, atol=1e-12)
    # the cubic through the images, with the slopes of the enthalpy, peaks at
    # the climbing image
    distances, profile = result.profile(2001)
    assert profile.max() == pytest.approx(result.energies.max(), abs=1e-4)
    assert np.all(np.diff(result.distances) > 0)


def test_the_saddle_of_the_path_of_bain_has_one_negative_curvature():
    bcc, fcc, _, _ = bain(10.0)
    result = neb(
        bcc, fcc, EAM.zhou(["W"]), images=3, cell="full", pressure=10.0,
        max_force=1e-8, max_stress=1e-7, max_steps=5000,
    )  # fmt: skip
    saddle = result.images[result.highest]
    box, x = saddle.box.matrix, saddle["positions"]

    def at(v: np.ndarray) -> float:
        # the enthalpy at six strains and the displacements of the atoms
        e = v[:6]
        strain = np.eye(3) + np.array(
            [[e[0], e[5], e[4]], [e[5], e[1], e[3]], [e[4], e[3], e[2]]]
        )
        moved = saddle.with_box(Box(box @ strain))
        return enthalpy(
            moved.with_columns(positions=x @ strain + v[6:].reshape(-1, 3)), 10.0
        )

    h, n = 1e-4, 6 + x.size
    hessian = np.empty((n, n))
    for i in range(n):
        for j in range(i, n):
            corners = []
            for a, b in ((h, h), (h, -h), (-h, h), (-h, -h)):
                v = np.zeros(n)
                v[i] += a
                v[j] += b
                corners.append(at(v))
            hessian[i, j] = hessian[j, i] = (
                corners[0] - corners[1] - corners[2] + corners[3]
            ) / (4 * h * h)
    curvatures = np.linalg.eigvalsh(hessian)
    # one negative, three zero for the translations, the rest positive
    assert curvatures[0] < -1.0
    np.testing.assert_allclose(curvatures[1:4], 0.0, atol=1e-3)
    assert curvatures[4] > 1.0


def test_a_box_held_by_open_boundaries_gives_the_band_of_a_fixed_box():
    # with no periodic direction no strain is allowed: the band of the
    # fixed box, its energies raised by the pressure times the volume
    initial, final = vacancy_hop()
    eam = EAM.zhou(["Cu"])
    initial, final = (
        s.with_box(Box(s.box.matrix, origin=s.box.origin, pbc=False))
        for s in (initial, final)
    )
    fixed = neb(initial, final, eam, images=3, max_steps=40)
    held = neb(initial, final, eam, images=3, max_steps=40, cell="full", pressure=5.0)
    assert held.steps == fixed.steps == 40 and held.max_stress == 0.0
    work = 5.0 * units.GPA_TO_EV_PER_A3 * initial.box.volume
    np.testing.assert_allclose(held.energies - work, fixed.energies, rtol=0, atol=1e-9)
    np.testing.assert_allclose(held.distances, fixed.distances, rtol=0, atol=1e-9)
    for a, b in zip(held.images, fixed.images):
        np.testing.assert_allclose(a["positions"], b["positions"], rtol=0, atol=1e-9)
        np.testing.assert_array_equal(a.box.matrix, b.box.matrix)


def test_a_turned_final_box_is_turned_back():
    bcc, fcc, _, barrier = bain(10.0)
    angle, axis = 0.7, np.array([1.0, 2.0, 2.0]) / 3.0
    k = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    turn = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k
    turned = fcc.with_box(Box(fcc.box.matrix @ turn)).with_columns(
        # and moved by a box vector
        positions=(fcc["positions"] + fcc.box.matrix[1]) @ turn
    )
    result = neb(
        bcc, turned, EAM.zhou(["W"]), images=3, cell="axes", pressure=10.0,
        max_force=1e-8, max_stress=1e-7, max_steps=5000,
    )  # fmt: skip
    assert result.converged and result.barrier == pytest.approx(barrier, abs=1e-9)
    np.testing.assert_allclose(result.images[-1].box.matrix, fcc.box.matrix, atol=1e-12)
    # a mirror image is no strain
    mirrored = fcc.with_box(Box(fcc.box.matrix @ np.diag([1.0, 1.0, -1.0])))
    with pytest.raises(InvalidParameter, match="strain"):
        neb(bcc, mirrored, EAM.zhou(["W"]), cell="full")


@cache
def vacancy_hop_under_pressure() -> tuple[System, System]:
    eam = EAM.zhou(["Cu"])
    return tuple(
        minimize(s, eam, cell="full", pressure=2.0, max_force=1e-6,
                 max_stress=1e-6, max_steps=5000).system
        for s in vacancy_hop()
    )  # fmt: skip


def test_a_vacancy_hops_with_its_box_free():
    initial, final = vacancy_hop_under_pressure()
    eam = EAM.zhou(["Cu"])
    stream = io.StringIO()
    result = neb(
        initial, final, eam, images=3, cell="full", pressure=2.0, max_force=1e-4,
        max_stress=1e-4, max_steps=5000, log=stream, log_every=7,
    )  # fmt: skip
    assert result.converged and result.highest == 2
    # the climbing image stands still: no force on its atoms, the stress
    # the pressure
    saddle = result.images[2]
    assert np.abs(saddle["forces"]).max() < 1e-3
    stress = -saddle.info["virial"] / saddle.box.volume * units.EV_PER_A3_TO_GPA
    np.testing.assert_allclose(stress, -2.0 * np.eye(3), atol=1e-3)
    # the boxes change along the band, a little
    volumes = [image.box.volume for image in result.images]
    assert volumes[2] > volumes[0] + 1.0 and max(volumes) - min(volumes) < 10.0
    # the box relaxes the strain of the saddle, a tetragonal one of 1 %
    # along z for the hop in the x y plane: a lower barrier than in the box
    # of the states
    fixed = neb(initial, final, eam, images=3, max_force=1e-4, max_steps=5000)
    assert fixed.barrier - 0.05 < result.barrier < fixed.barrier - 0.02
    text = stream.getvalue()
    assert "the boxes change (full) at 2.0 GPa" in text and "converged after" in text
    rows = np.loadtxt(io.StringIO(text), ndmin=2)
    assert rows[-1, 0] == result.steps
    assert rows[-1, 4] == pytest.approx(result.max_stress, abs=1e-6)
    # a band started from its own images is done
    again = neb(
        initial, final, eam, images=result.images[1:-1], cell="full", pressure=2.0,
        max_force=1e-4, max_stress=1e-4,
    )  # fmt: skip
    assert again.converged and again.steps == 0
    np.testing.assert_allclose(again.energies, result.energies, atol=1e-10)


def test_atoms_held_still_in_changing_boxes():
    initial, final = vacancy_hop_under_pressure()
    eam = EAM.zhou(["Cu"])
    x = initial["positions"]
    far = np.linalg.norm(x - x.mean(axis=0), axis=1) > 3.0
    held = initial.with_columns(movable=np.repeat(~far[:, None], 3, axis=1))
    result = neb(
        held, final, eam, images=3, cell="full", pressure=2.0,
        interpolation="idpp", max_steps=30,
    )  # fmt: skip
    start = neb(held, final, eam, images=3, cell="full", pressure=2.0, max_steps=0)
    assert far.sum() > 10 and result.steps == 30
    for before, after in zip(start.images, result.images):
        # still in the initial box, and so in the fractions of their own
        fractions = [
            (s["positions"][far] - s.box.origin) @ np.linalg.inv(s.box.matrix)
            for s in (before, after)
        ]
        np.testing.assert_allclose(fractions[1], fractions[0], rtol=0, atol=1e-12)


def test_invalid_options_of_changing_boxes():
    bcc, fcc, _, _ = bain(10.0)
    eam = EAM.zhou(["W"])
    with pytest.raises(InvalidParameter, match="cell"):
        neb(bcc, fcc, eam, cell="shear")
    with pytest.raises(InvalidParameter, match="max_stress"):
        neb(bcc, fcc, eam, cell="axes", max_stress=0.0)
    # bcc into fcc is no strain of one factor
    with pytest.raises(InvalidParameter, match="strain"):
        neb(bcc, fcc, eam, cell="isotropic")
    # a sheared image is no strain along the axes
    sheared = Box(bcc.box.matrix + [[0.0, 0.1, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    with pytest.raises(InvalidParameter, match="strain"):
        neb(bcc, fcc, eam, images=[bcc.with_box(sheared)], cell="axes")
    with pytest.raises(InvalidParameter, match="periodic"):
        neb(bcc, fcc.with_box(Box(fcc.box.matrix, pbc=[1, 1, 0])), eam, cell="axes")
    with pytest.raises(InvalidParameter, match="virials"):
        neb(minimum(0.62, 0.03), minimum(-0.05, 0.47), MullerBrown(), cell="full")
    # without cell, max_stress is not looked at
    assert neb(bcc, bcc, eam, images=1, max_stress=0.0).converged


def test_changing_boxes_shared_among_processes(monkeypatch):
    from simulation import processes

    bcc, fcc, _, _ = bain(10.0)
    options = dict(images=5, cell="axes", pressure=10.0, max_force=1e-6,
                   max_stress=1e-5)  # fmt: skip
    alone = neb(bcc, fcc, EAM.zhou(["W"]), **options)
    for size in (2, 3):
        split = processes.run(
            size, lambda rank: neb(bcc, fcc, EAM.zhou(["W"]), **options), monkeypatch
        )
        for result in split:
            assert result.steps == alone.steps and result.converged
            np.testing.assert_array_equal(result.energies, alone.energies)
            for a, b in zip(result.images, alone.images):
                np.testing.assert_array_equal(a.box.matrix, b.box.matrix)
