# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Ranges of ions: single collisions and the spectrum of recoils against the
scattering integral, the displacements and the images by what they do to head-on
collisions, the balance of the energy, ranges and losses in closed form, crystals
described in several ways, voids and films in vacuum, layers, threads, and the errors."""

import io
import math
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import _gpu
from mdapy.errors import Cancelled, InvalidParameter, MissingProperty
from mdapy.simulation import _ion_ranges as inside
from mdapy.simulation.controls import ElectronicStopping
from mdapy.simulation.ion_ranges import Layer, debye_displacement, ion_ranges
from simulation.ion_scattering import Zbl

SI = 28.085
NONE = {"Si": (np.array([1.0, 1e7]), np.zeros(2))}
LS = "lindhard-scharff"
NO_FORCE = {("Si", "Si"): (np.linspace(0.01, 4.0, 400), np.zeros(400))}


def silicon(repeat=(1, 1, 1)):
    return build_crystal("diamond", 5.431, elements="Si", repeat=repeat)


def system(positions, cell, element="Si", pbc=(True, True, True)):
    table = np.asarray(positions, float)
    made = mdapy.System(table, mdapy.Box(np.asarray(cell, float), pbc=pbc))
    return made.with_columns(element=[element] * len(positions))


def one_atom():
    """An atom in the middle of a wide cell, and one far from it that makes the film
    high enough."""
    return system([[20.0, 20.0, 0.0], [0.0, 0.0, 5.0]], np.diag([40.0, 40.0, 30.0]),
                  pbc=(True, True, False))  # fmt: skip


def kernel(target, *, ion="Si", stopping=NONE, displacements=None, local=None,
           repulsion=None, most=1e5, seed=1):  # fmt: skip
    mass = float(mdapy.elements.atomic_masses([ion])[0])
    return inside._Target(
        inside._layers(target), ion, mass, most, stopping, displacements, local,
        repulsion, seed, None,
    )  # fmt: skip


def shoot(made, positions, directions, energy, *, threshold=0.0, seed=1):
    """The ends of ions from places and along directions of our own: (C, 11), the
    fates, the recoils (R, 7) and their origins."""
    positions = np.atleast_2d(np.asarray(positions, float))
    directions = np.broadcast_to(np.asarray(directions, float), positions.shape).copy()
    return made.kernel.run(
        seed=seed, first=0, positions=positions, directions=directions,
        energies=np.full(len(positions), float(energy)), threshold=threshold,
    )[:4]  # fmt: skip


@pytest.mark.parametrize("energy", [1e3, 1e4, 1e5])
def test_one_collision(energy):
    zbl = Zbl(14, 14)
    made = kernel(one_atom())
    assert made.cutoff == pytest.approx(zbl.cutoff, abs=2e-3)
    impacts = np.array([0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 1.5])
    starts = np.column_stack(
        [20 + impacts, np.full(8, 20.0), np.full(8, -made.cutoff - 0.01)]
    )
    ends, fate, recoils, origins = shoot(made, starts, [0, 0, 1], energy)
    for k, impact in enumerate(impacts):
        hit = recoils[(origins[:, 0] == k) & (origins[:, 2] == 0)]
        theta = zbl.angle(energy, 1.0, impact)
        transfer = zbl.transfer(energy, 1.0, impact)
        assert hit[0, 6] == pytest.approx(transfer, rel=4.5e-3)
        # equal masses: the ion leaves at half the angle, the atom across it
        if transfer < 0.999 * energy:
            across = math.hypot(*ends[k, 3:5])
            assert math.atan2(across, ends[k, 5]) == pytest.approx(
                theta / 2, rel=2.5e-3
            )
            assert ends[k, 3] > 0 or impact == 0
            assert ends[k, 3:6] @ hit[0, 3:6] == pytest.approx(0.0, abs=2e-3)
    assert ends[:, 10].max() < 1e-4


def test_light_ion_turns_back():
    zbl = Zbl(1, 14)
    made = kernel(one_atom(), ion="H", stopping={"H": NONE["Si"]})
    ends, fate, recoils, _ = shoot(made, [[20.0, 20.0, -3.9]], [0, 0, 1], 5e3)
    ratio = SI / 1.008
    assert fate[0] == 1 and ends[0, 5] == pytest.approx(-1.0)
    assert recoils[0, 6] == pytest.approx(zbl.transfer(5e3, ratio, 0.0), rel=1e-3)
    assert ends[0, 6] + recoils[0, 6] == pytest.approx(5e3, rel=1e-5)


def test_an_atom_runs_into_an_ion_at_rest():
    # the ion H grazes an atom, turns at a heavy one, and stops at a third, which takes
    # its energy, in the way of the first, which then hits it; the displacements
    # of Au far away only make the list of the atoms wider
    def fly(hydrogen, heavy=()):
        places = np.array([*hydrogen, *heavy, [0.0, 0.0, 0.0], [0.0, 0.0, 39.0]])
        kinds = ["H"] * len(hydrogen) + ["W"] * len(heavy) + ["Au"] * 2
        box = mdapy.Box(np.diag([60.0, 60.0, 40.0]), pbc=(True, True, False))
        made = kernel(
            mdapy.System(places, box).with_columns(element=kinds), ion="H",
            stopping={name: NONE["Si"] for name in ("H", "W", "Au")},
            displacements={"H": 0.0, "W": 0.0, "Au": 1.0},
        )  # fmt: skip
        ends, _, recoils, _ = shoot(made, [29.995, 30.0, -3.0], [0.0, 0.0, 1.0], 1e4)
        return ends[0], recoils

    first = [30.0, 30.0, 20.0]
    after, recoils = fly([first])
    way = recoils[0, 3:6]
    heavy = (
        after[:3]
        + after[3:6] * (23.5 - after[2]) / after[5]
        + [-0.0230938608, 0.0, 0.0]
    )
    turned, _ = fly([first], [heavy])
    lines = np.array([turned[[3, 5]], -way[[0, 2]]]).T
    along = np.linalg.solve(lines, (np.array(first) - turned[:3])[[0, 2]])[0]
    side = np.array([-turned[5], 0.0, turned[3]])
    third = turned[:3] + along * turned[3:6] - 1e-5 * side
    ion, _ = fly([first, third], [heavy])
    assert ion[10] < 1e-4
    assert ion[6] > 50.0  # from 0.4 before


def test_recoil_spectrum_of_a_thin_film():
    # random places, so that the film is seen as a number of atoms per area
    rng = np.random.default_rng(3)
    places = rng.random((3200, 3)) * 40
    places[:, 2] = (np.arange(3200) + 0.5) / 80  # as many in every slice
    atoms = system(places, np.eye(3) * 40)
    film = Layer(atoms, thickness=10.0, shift_images=True)
    ions, energy = 60_000, 1e5
    result = ion_ranges(film, "Si", energy, ions, stopping=NONE, displacements=None,
                        recoil_threshold=10.0, seed=5)  # fmt: skip
    assert result.transmitted > 0.999
    zbl, areal = Zbl(14, 14), 3200 / 40**3 * 10
    got = result.recoils["energy"].to_numpy()
    for least in (10.0, 100.0, 1000.0):
        expected = areal * math.pi * zbl.impact(energy, 1.0, least) ** 2
        mean = (got > least).sum() / ions
        # 3200 places are a sample as well: shifted for each ion, so every ion counts
        assert mean == pytest.approx(expected, abs=4 * math.sqrt(expected / ions))


def test_isotropic_displacements():
    # of beams at the site, the part closer than p is 1 - exp(-p^2 / 2u^2)
    u, ions = 0.1, 20_000
    made = kernel(one_atom(), displacements={"Si": u})
    starts = np.tile([20.0, 20.0, -4.5], (ions, 1))
    _, _, recoils, origins = shoot(made, starts, [0, 0, 1], 1e4)
    got = recoils[origins[:, 2] == 0, 6]
    zbl = Zbl(14, 14)
    for p in (0.05, 0.1, 0.2):
        expected = 1 - math.exp(-0.5 * (p / u) ** 2)
        part = (got > zbl.transfer(1e4, 1.0, p)).mean()
        error = math.sqrt(expected * (1 - expected) / ions)
        assert part == pytest.approx(expected, abs=4 * error + 2e-3)


def test_displacements_along_one_axis():
    # a box turned about z: along its first vector the atoms move, across they do not
    c, s = math.cos(0.4), math.sin(0.4)
    turn = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    base = one_atom()
    turned = system(base["positions"] @ turn, base.box.matrix @ turn,
                    pbc=(True, True, False))  # fmt: skip
    tensor = 0.01 * np.outer(turn[0], turn[0])
    made = kernel(turned, displacements={"Si": tensor})
    starts = np.tile([20.0, 20.0, -4.5], (500, 1))
    _, _, recoils, origins = shoot(made, starts, [0, 0, 1], 1e4)
    hit = recoils[origins[:, 2] == 0]
    assert np.abs(hit[:, 4]).max() < 1e-4
    assert np.abs(hit[:, 3]).mean() > 0.1


def test_frames_are_met_equally():
    other = one_atom().with_columns(
        positions=np.array([[20.0, 20.3, 0.0], [0.0, 0.0, 5.0]])
    )
    made = kernel(Layer([one_atom(), other]))
    starts = np.tile([20.0, 20.0, -4.5], (2000, 1))
    _, _, recoils, origins = shoot(made, starts, [0, 0, 1], 1e4)
    head_on = (recoils[origins[:, 2] == 0, 6] > 9e3).mean()
    assert head_on == pytest.approx(0.5, abs=4 * 0.5 / math.sqrt(2000))


def test_frames_of_a_film_keep_their_shapes():
    # the atoms at the surface moved outwards in one frame, which is higher
    cell = np.diag([10.0, 10.0, 30.0])
    flat = [[5.0, 5.0, 0.0], [5.0, 5.0, 4.0]]
    high = [[5.0, 5.0, 0.0], [5.0, 5.0, 4.5]]
    film = [system(places, cell, pbc=(True, True, False)) for places in (flat, high)]
    result = ion_ranges(film, "Si", 1e5, 20_000, stopping=NONE, displacements=None,
                        recoil_threshold=0.1, seed=2)  # fmt: skip
    assert result.thickness == pytest.approx(4.5)
    below = result.recoils.filter(pl.col("atom") == 1)["depth"].to_numpy()
    assert np.allclose(np.unique(below.round(6)), [4.0, 4.5])
    assert (below < 4.2).mean() == pytest.approx(0.5, abs=0.055)


def test_images_shifted_sideways():
    # a cubic lattice of one atom: without shift a beam at the atom always hits it
    atoms = system([[2.5, 2.5, 2.5]], np.eye(3) * 5.0)
    starts = np.tile([2.5, 2.5, -4.5], (20_000, 1))
    near = Zbl(14, 14).transfer(1e5, 1.0, 0.5)
    for shifted, expected in ((False, 1.0), (True, math.pi * 0.25 / 25)):
        layer = Layer(atoms, thickness=5.0, shift_images=shifted)
        _, _, recoils, _ = shoot(kernel(layer), starts, [0, 0, 1], 1e5)
        part = (recoils[:, 6] > near).sum() / len(starts)
        error = math.sqrt(expected / len(starts))
        assert part == pytest.approx(expected, abs=4 * error * shifted + 1e-9)


@pytest.mark.parametrize(
    "crystal, element, energy, u",
    [(("diamond", 5.431), "Si", 1e4, 0.079), (("bcc", 3.16), "W", 5e4, 0.05)],
)
@pytest.mark.parametrize("direction", [(0, 0), (20, 20)])
def test_energy_is_kept(crystal, element, energy, u, direction):
    atoms = build_crystal(*crystal, elements=element)
    result = ion_ranges(atoms, element, energy, 300, stopping=LS,
                        displacements={element: u}, direction=direction)  # fmt: skip
    assert result.mean_violation < 1e-4
    assert result.worst_violation < 5e-3
    ions = result.ions
    total = ions["energy"] + ions["electronic"] + ions["nuclear"]
    assert np.allclose(total, energy, rtol=5e-3)
    # the profile holds the same energy
    profile = result.profile(40)
    width = profile["depth"][1] - profile["depth"][0]
    for column in ("electronic", "nuclear"):
        assert profile[column].sum() * width == pytest.approx(ions[column].mean())
    assert profile["stopped"].sum() * width == pytest.approx(
        1 - result.reflected, rel=1e-9
    )


def test_range_without_collisions():
    # S grows as the velocity: the path is 2 E / S(E), of which the ion leaves out the
    # part below 5 eV but for the last 0.5 Å
    table = {"Si": (np.array([2e4, 3e4]), np.array([8.0, 8.0]))}
    result = ion_ranges(silicon(), "Si", 1e4, 20, stopping=table, displacements=None,
                        repulsion=NO_FORCE)  # fmt: skip
    power = 8.0 * math.sqrt(0.5)
    path = 2e4 / power * (1 - math.sqrt(5 / 1e4)) + 0.5
    assert np.allclose(result.ions["depth"], path, atol=0.5)
    assert result.ions["nuclear"].max() == 0
    assert np.allclose(result.ions["x"], 0) and np.allclose(result.ions["y"], 0)


def test_lindhard_scharff():
    # 8 pi e^2 a0 n Z1^(7/6) Z2 / (Z1^(2/3) + Z2^(2/3))^(3/2) v / v0, by hand
    density, e = 8 / 5.431**3, 1e4
    velocity = math.sqrt(2 * e / (10.81 * 1.0364270e-4)) / 21876.913
    both = (5 ** (2 / 3) + 14 ** (2 / 3)) ** 1.5
    power = 8 * math.pi * 14.399645 * 0.529177 * density * 5 ** (7 / 6) * 14 / both
    film = Layer(silicon(), thickness=5.431)
    result = ion_ranges(film, "B", e, 4, stopping=LS, displacements=None,
                        repulsion={("Si", "B"): NO_FORCE["Si", "Si"]})  # fmt: skip
    lost = result.ions["electronic"].to_numpy()
    k = power * velocity / math.sqrt(e)  # S = k sqrt(E)
    exact = e - (math.sqrt(e) - 0.5 * k * 5.431) ** 2
    assert np.allclose(lost, exact, rtol=0.04)  # steps of 0.2 Å at the faces
    assert result.transmitted == 1.0


def test_local_stopping_keeps_the_mean():
    # straight lines across a film of crystal, in no channel
    film = Layer(silicon(), thickness=54.31)
    flat = {"Si": (np.array([1.0, 1e7]), np.full(2, 5.0))}
    lost = []
    for local in (None, 2 / 3, ([0.01, 0.1, 1.0, 10.0], [0.2, 0.7, 2.0, 3.0])):
        result = ion_ranges(film, "Si", 1e6, 1500, stopping=flat, displacements=None,
                            repulsion=NO_FORCE, direction=(35, 17), local=local)  # fmt: skip
        each = result.ions["electronic"].to_numpy()
        lost.append((each.mean(), each.std() / math.sqrt(len(each))))
    expected = 5.0 * 54.31 / math.cos(math.radians(35))
    assert lost[0][0] == pytest.approx(expected, rel=5e-3)
    for mean, error in lost[1:]:
        # the mean of the factor itself is known to half a percent
        assert mean == pytest.approx(expected, abs=4 * error + 0.01 * expected)
        assert error > 0
    # down the middle of a channel of <110> less is lost
    along = build_crystal("diamond", 5.431, elements="Si",
                          orientation=[[0, 0, 1], [1, -1, 0], [1, 1, 0]])  # fmt: skip
    made = kernel(Layer(along, thickness=50.0), stopping=flat, local=2 / 3,
                  repulsion=NO_FORCE, most=1e6)  # fmt: skip
    grid = np.stack(np.meshgrid(*[np.linspace(0, 5.4, 12)] * 2), -1).reshape(-1, 2)
    ends, *_ = shoot(made, np.column_stack([grid, np.full(len(grid), -1.0)]),
                     [0, 0, 1], 1e6)  # fmt: skip
    assert ends[:, 7].min() < 0.35 * 250 < 2 * 250 < ends[:, 7].max()


def test_nothing_is_lost_in_a_void():
    flat = {"Si": (np.array([1.0, 1e7]), np.full(2, 5.0))}
    options = dict(stopping=flat, repulsion=NO_FORCE)
    crystal = silicon((2, 2, 4))
    positions = crystal["positions"]
    # the crystal open by 30 Å in its middle
    opened = positions + np.array([0, 0, 30.0]) * (positions[:, 2:] > 10.8)
    void = system(opened, crystal.box.matrix + np.diag([0, 0, 30.0]))
    for local in (None, 2 / 3):
        lost = []
        for atoms, height in ((crystal, 21.724), (void, 51.724)):
            made = kernel(Layer(atoms, thickness=height), local=local, **options)
            starts = np.column_stack(
                [np.random.default_rng(2).random((400, 2)) * 10.862, np.full(400, -1.0)]
            )
            ends, fate, *_ = shoot(made, starts, [0, 0, 1], 1e5)
            assert (fate == 2).all()
            lost.append(ends[:, 7].mean())
        # the electrons of both faces reach up to 4 Å into the void less the half
        # distance of two planes that the crystal has anyway
        extra = 2 * 4.0 * 5.0
        assert 0 <= lost[1] - lost[0] < extra
    # a film whose box has vacuum is the same film
    matrix = crystal.box.matrix
    tight = system(positions, matrix, pbc=(True, True, False))
    wide = system(positions + [0, 0, 11.0], matrix + np.diag([0, 0, 40.0]),
                  pbc=(True, True, False))  # fmt: skip
    results = [
        ion_ranges(film, "Si", 1e4, 200, stopping=LS, displacements={"Si": 0.08},
                   local=0.5)
        for film in (tight, wide)
    ]  # fmt: skip
    for column in ("depth", "electronic", "nuclear"):
        assert np.allclose(results[0].ions[column], results[1].ions[column], rtol=1e-6)


def test_one_crystal_described_in_several_ways():
    c, s = math.cos(0.7), math.sin(0.7)
    turn = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    once = silicon()
    turned = system(once["positions"] @ turn, once.box.matrix @ turn)
    sheared = system(
        once["positions"], once.box.matrix @ np.eye(3) + np.array([[0, 0, 0]] * 2 + [[5.431, 0, 0]])
    )  # fmt: skip
    high = silicon((1, 1, 3))
    targets = [
        once,
        silicon((2, 3, 2)),
        turned,
        sheared,
    ]
    # films, as in a thick crystal chaos makes the rounding grow
    targets = [Layer(atoms, thickness=10.862) for atoms in targets]
    targets.append([Layer(once, thickness=5.431), Layer(high, thickness=5.431)])
    rng = np.random.default_rng(8)
    starts = np.column_stack([rng.random((30, 2)) * 5.431, np.full(30, -4.0)])
    beam = np.array([0.2, 0.1, 1.0]) / math.sqrt(1.05)
    ends = [
        shoot(kernel(t, stopping=LS), starts, beam, 3e3, threshold=20.0)
        for t in targets
    ]
    for other in ends[1:]:
        assert np.allclose(other[0], ends[0][0], rtol=1e-6, atol=1e-6)
        assert (other[1] == ends[0][1]).all()
        assert np.allclose(other[2], ends[0][2], rtol=1e-6, atol=1e-6)


def test_layers_have_their_own_stopping():
    flat = {"Si": (np.array([1.0, 1e7]), np.full(2, 5.0))}
    more = {"Si": (np.array([1.0, 1e7]), np.full(2, 20.0))}
    stack = [Layer(silicon(), 20.0), Layer(silicon(), 10.0, stopping=more)]
    result = ion_ranges(stack, "Si", 1e5, 50, stopping=flat, displacements=None,
                        repulsion=NO_FORCE)  # fmt: skip
    assert result.thickness == 30.0
    assert result.ions["electronic"].mean() == pytest.approx(300.0, rel=0.02)
    profile = result.profile([0.0, 20.0, 30.0])
    assert profile["electronic"].to_numpy() == pytest.approx([5.0, 20.0], rel=0.02)
    # two elements, each with its displacement; the recoils name the layer
    both = build_crystal("zincblende", 4.36, elements=["Si", "C"])
    stack = [Layer(both, 8.72, displacements={"Si": 0.05, "C": 0.06}), Layer(silicon())]
    result = ion_ranges(stack, "N", 2e3, 200, stopping=LS, displacements={"Si": 0.08})
    recoils = result.recoils
    assert set(recoils.filter(pl.col("layer") == 0)["element"]) == {"Si", "C"}
    assert set(recoils.filter(pl.col("layer") == 1)["element"]) == {"Si"}
    assert recoils.filter(pl.col("layer") == 0)["depth"].max() < 8.72
    assert recoils["energy"].min() >= 10.0
    assert recoils["direction"].to_numpy().shape == (len(recoils), 3)


def test_results_do_not_depend_on_threads_or_batches(monkeypatch):
    def run():
        log = io.StringIO()
        made = ion_ranges(silicon(), "B", 2e3, 300, stopping=LS, local=0.5,
                          displacements={"Si": 0.08}, direction=(7, 30),
                          divergence=1.0, log=log, seed=4)  # fmt: skip
        return made, np.loadtxt(io.StringIO(log.getvalue()), ndmin=2)

    with mdapy.num_threads(1):
        one, rows = run()
    monkeypatch.setattr(inside, "_BATCH", 90)
    with mdapy.num_threads(4):
        four, more = run()
    assert one.ions.equals(four.ions) and one.recoils.equals(four.recoils)
    assert np.allclose(one.losses, four.losses, rtol=1e-12)
    assert len(rows) == 1 and len(more) == 4
    assert rows[-1, :5] == pytest.approx(more[-1, :5])
    assert rows[-1, :4] == pytest.approx(
        [300, one.mean_depth, one.mean_depth_error, one.reflected], abs=0.02
    )
    assert one.lateral_straggle > 0 and len(one) == 300
    assert one.mean_depth_error > 0


def test_deep_ions_join_their_bins():
    table = {"H": (np.array([1e5, 1e6]), np.array([10.0, 10.0]))}
    options = dict(stopping=table, displacements=None,
                   repulsion={("H", "Si"): NO_FORCE["Si", "Si"]})  # fmt: skip
    # 2e5 / (10 / sqrt(10)) ... each ten times the energy of the other, 14 and 44 µm
    short = ion_ranges(silicon(), "H", 1e3, 4, **options)
    deep = ion_ranges(silicon(), "H", 1e4, 4, **options)
    assert deep.loss_width > 1 and deep.losses.shape[1] <= 4096
    assert deep.losses[:, :, 0].sum() == pytest.approx(deep.ions["electronic"].sum())
    sums, width = inside._join(
        short.losses, short.loss_width, deep.losses, deep.loss_width
    )
    assert width == deep.loss_width
    assert sums.sum() == pytest.approx(short.losses.sum() + deep.losses.sum())


def test_profile_errors_and_few_ions():
    result = ion_ranges(silicon(), "Si", 2e3, 1, stopping=LS, displacements=None)
    assert math.isnan(result.straggle) and math.isnan(result.lateral_straggle)
    assert np.isnan(result.profile(5)["nuclear_error"].to_numpy()).all()
    thin = ion_ranges(Layer(silicon(), 3.0), "Si", 1e5, 5, stopping=LS, displacements=None)  # fmt: skip
    assert thin.transmitted == 1.0
    assert math.isnan(thin.mean_depth) and math.isnan(thin.mean_depth_error)
    for bins in (0, 2.5, [1.0], [1.0, 0.0]):
        with pytest.raises(InvalidParameter):
            result.profile(bins)
    # the errors of the mean losses, against those of the ions themselves
    many = ion_ranges(silicon(), "Si", 2e3, 3200, stopping=LS, displacements=None)
    everywhere = many.profile([0.0, 1000.0])
    nuclear = many.ions["nuclear"].to_numpy()
    expected = nuclear.std() / math.sqrt(3200) / 1000
    assert everywhere["nuclear_error"][0] == pytest.approx(expected, rel=0.5)


def test_a_direction_of_each_ion():
    angles = np.array([[0.0, 0.0], [20.0, 30.0], [40.0, 90.0]])
    options = dict(stopping=NONE, displacements=None, repulsion=NO_FORCE)
    film = Layer(silicon(), thickness=20.0)
    each = ion_ranges(film, "Si", 1e4, 3, direction=angles, **options).ions
    for k, angle in enumerate(angles):
        alone = ion_ranges(film, "Si", 1e4, 3, direction=angle, **options).ions
        assert each["direction"][k].to_list() == alone["direction"][k].to_list()
        tilt, twist = np.radians(angle)
        across = [math.sin(tilt) * math.cos(twist), math.sin(tilt) * math.sin(twist)]
        assert each["direction"][k].to_list() == pytest.approx(
            [*across, math.cos(tilt)], abs=1e-12
        )


def test_device(monkeypatch, tmp_path):
    options = dict(stopping=LS, displacements=None, seed=3)
    if _gpu.module() is None:
        with pytest.raises(InvalidParameter, match="no GPU part"):
            ion_ranges(silicon(), "Si", 2e3, 10, device="cuda", **options)
    here = ion_ranges(silicon(), "Si", 2e3, 30, **options)
    # the kernel of the processor stands in for that of the GPU
    about = {
        "name": "a GPU", "memory": 2**34, "compute_capability": (7, 0),
        "multiprocessors": 80,
    }  # fmt: skip
    part = SimpleNamespace(
        IonTarget=mdapy._core.ions.Target, device_properties=lambda: about
    )
    monkeypatch.setattr(_gpu, "cuda", lambda: part)
    log = tmp_path / "log"
    there = ion_ranges(silicon(), "Si", 2e3, 30, device="cuda", log=log, **options)
    assert there.ions.equals(here.ions) and "a GPU, 16.0 GB" in log.read_text()


def test_repulsion_as_coefficients_and_as_a_table():
    zbl = Zbl(5, 14)
    r = np.linspace(0.005, 4.0, 3000)
    a = (0.16, 0.46, 0.38)
    b = (31.0, 8.8, 3.6)
    energy = 70 * 14.399645 / r * sum(w * np.exp(-k * r) for w, k in zip(a, b))
    starts = np.column_stack(
        [20 + np.linspace(0, 1.5, 20), np.full(20, 20.0), np.full(20, -4.5)]
    )
    got = [
        shoot(kernel(one_atom(), ion="B", stopping={"B": NONE["Si"]}, repulsion=given),
              starts, [0, 0, 1], 1e4)[0][:, 6]
        for given in ({("B", "Si"): (a, b)}, {("Si", "B"): (r, energy)},
                      {("Si", "B"): (r, zbl.raw(r)[0])}, None)
    ]  # fmt: skip
    assert np.allclose(got[0], got[1], rtol=1e-5)
    assert np.allclose(got[2], got[3], rtol=1e-5)
    assert np.abs(got[0] - got[2]).max() > 10.0


def test_debye_displacement():
    # the limits: 3 hbar^2 T / (M k theta^2) at high temperature, and at 0 K
    # 3 hbar^2 / (4 M k theta); 0.079 Å of silicon is published
    hbar2 = (6.582119569e-4) ** 2
    k, mass = 8.617333e-5, SI * 1.0364270e-4
    zero = math.sqrt(3 * hbar2 / (4 * mass * k * 519))
    assert debye_displacement("Si", 519, 0) == pytest.approx(zero, rel=1e-6)
    assert debye_displacement("Si", 519, 1.0) == pytest.approx(zero, rel=1e-4)
    hot = math.sqrt(3 * hbar2 * 1e5 / (mass * k * 519**2))
    assert debye_displacement("Si", 519, 1e5) == pytest.approx(hot, rel=1e-4)
    assert debye_displacement("Si", 519, 300) == pytest.approx(0.079, abs=5e-4)
    for bad in (("Si", 0, 300), ("Si", 519, -1), ("Qq", 519, 300)):
        with pytest.raises(InvalidParameter):
            debye_displacement(*bad)


def test_tables_of_electronic_stopping():
    grid = np.linspace(500, 5000, 10)
    values = 2.0 + grid / 1000
    table = ElectronicStopping({"Si": (grid, values), "B": (grid, values)})
    a = ion_ranges(silicon(), "Si", [2e3] * 20, 20, stopping=table, displacements=None)
    b = ion_ranges(silicon(), "Si", 2e3, 20, displacements=None,
                   stopping={"Si": (grid, values)})  # fmt: skip
    assert a.ions.equals(b.ions)


def test_isotope_and_low_energy():
    with pytest.warns(UserWarning, match="set_pka"):
        light = ion_ranges(silicon(), "H", 500.0, 300, stopping=LS, displacements=None)
    with pytest.warns(UserWarning):
        heavy = ion_ranges(silicon(), "H", 500.0, 300, stopping=LS, displacements=None,
                           mass=3.016)  # fmt: skip
    # slower at the same energy, it loses less to the electrons on its way
    assert heavy.mean_depth > light.mean_depth + 4 * heavy.mean_depth_error


def test_progress_and_cancel(tmp_path):
    seen = []
    ion_ranges(silicon(), "Si", 2e3, 50, stopping=LS, displacements=None,
               progress=lambda *a: seen.append(a), log=tmp_path / "log")  # fmt: skip
    assert seen[-1] == (50, 50)
    assert "ranges of 50 ions of Si" in (tmp_path / "log").read_text()
    token = mdapy.CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        ion_ranges(silicon(), "Si", 2e3, 50, stopping=LS, displacements=None, cancel=token)  # fmt: skip


def test_where_a_crystal_begins():
    d = 0.25
    assert inside._cut(np.arange(4) * d) == pytest.approx(-d / 2)
    assert inside._cut((np.arange(4) + 0.5) * d) == pytest.approx(0.0)
    assert inside._cut(np.array([0.9, 0.95])) == pytest.approx(0.425)
    shaken = np.arange(4) * d + np.random.default_rng(0).normal(scale=0.02, size=4)
    assert inside._cut(shaken) == pytest.approx(-d / 2, abs=0.05)


BAD = [
    (dict(target="Si"), "target must"),
    (dict(target=[]), "target must"),
    (dict(target=[silicon(), 3]), "target must"),
    (dict(target=[Layer(silicon()), Layer(silicon())]), "thickness"),
    (dict(target=[Layer(silicon(), 1.0)] * 17), "16 layers"),
    (dict(target=[silicon(), silicon((2, 1, 1))]), "same box"),
    (dict(target=system([[0, 0, 1]], np.eye(3) * 5, pbc=(1, 1, 0))), "single plane"),
    (dict(ion="Qq"), "chemical symbol"),
    (dict(count=0), "count"),
    (dict(count=2.5), "count"),
    (dict(seed=-1), "seed"),
    (dict(energy=-1.0), "energy must"),
    (dict(energy=[1e3, 1e3]), "energy must"),
    (dict(stopping="srim"), "lindhard"),
    (dict(stopping=LS, energy=1e8), "give a table"),
    (dict(stopping={"B": NONE["Si"]}), "no table for Si"),
    (dict(stopping={"Si": (np.array([1.0, 1e3]), np.ones(2))}), "ends at"),
    (dict(displacements=0.1), "map each element"),
    (dict(displacements={"C": 0.1}), "no value for Si"),
    (dict(displacements={"Si": -0.1}), "at least 0"),
    (dict(displacements={"Si": np.ones((2, 2))}), "symmetric"),
    (dict(displacements={"Si": -np.eye(3)}), "not positive"),
    (dict(direction=(90, 0)), "tilt"),
    (dict(direction=3), "tilt"),
    (dict(direction=(89, 0), divergence=5.0, count=100), "fly away"),
    (dict(local="x"), "local"),
    (dict(local=([1.0, 2.0], [1.0])), "local"),
    (dict(local=([2.0, 1.0], [1.0, 1.0])), "rising"),
    (dict(repulsion=3), "repulsion must"),
    (dict(repulsion={("B", "Si"): ((1, 0, 0), (1, 1, 1))}), "does not occur"),
    (dict(repulsion={("Si", "Si"): ((1, 1, 0), (1, 1, 1))}), "add up to 1"),
    (dict(repulsion={("Si", "Si"): ([2, 1, 3, 4], [1, 1, 1, 1])}), "rising"),
    (dict(repulsion={("Si", "Si"): ((1, 0), (1, 1))}), "3 or more"),
    (dict(mass=0), "mass"),
]


@pytest.mark.parametrize("change, match", BAD)
def test_errors(change, match):
    options = dict(target=silicon(), ion="Si", energy=2e3, count=3, stopping=LS,
                   displacements=None)  # fmt: skip
    with pytest.raises(InvalidParameter, match=match):
        ion_ranges(**{**options, **change})


def test_errors_of_layers():
    open_side = system([[0, 0, 0], [0, 0, 2.0]], np.eye(3) * 5, pbc=(1, 0, 1))
    film = system([[0, 0, 0], [0, 0, 2.0]], np.eye(3) * 5, pbc=(1, 1, 0))
    for options, match in [
        (dict(atoms=3), "System"),
        (dict(atoms=open_side), "first two"),
        (dict(atoms=[silicon(), film]), "differ"),
        (dict(atoms=film, thickness=3.0), "third"),
        (dict(atoms=film, shift_images=True), "third"),
        (dict(atoms=silicon(), thickness=-1), "thickness"),
        (dict(atoms=silicon().filter(np.zeros(8, bool))), "needs atoms"),
    ]:
        with pytest.raises(InvalidParameter, match=match):
            Layer(**options)
    with pytest.raises(MissingProperty, match="element"):
        Layer(mdapy.System(np.zeros((1, 3)), mdapy.Box(np.eye(3) * 5)))
    dense = system(np.random.default_rng(1).random((800, 3)) * 5, np.eye(3) * 5)
    with pytest.raises(InvalidParameter, match="too many atoms"):
        ion_ranges(dense, "Si", 2e3, 1, stopping=NONE, displacements=None)


def test_a_left_handed_box():
    once = silicon()
    swapped = system(once["positions"][:, [1, 0, 2]], once.box.matrix[[1, 0, 2]])
    result = ion_ranges(swapped, "Si", 2e3, 2000, stopping=LS, displacements=None)
    # its surface is the other way round, which (001) of silicon does not tell
    other = ion_ranges(once, "Si", 2e3, 2000, stopping=LS, displacements=None)
    error = math.hypot(result.mean_depth_error, other.mean_depth_error)
    assert result.mean_depth == pytest.approx(other.mean_depth, abs=4 * error)
