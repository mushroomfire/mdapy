# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The search for the structure of a grain boundary with annealing: the bicrystals it
builds from the atoms near one boundary, the energies and atoms it counts, and what the
molecular dynamics finds that the relaxation of its start does not."""

import numpy as np
import pytest

from mdapy import units
from mdapy.build import GrainBoundary, TwinBoundary, build_bicrystal, build_crystal
from mdapy.calculators import EAM
from mdapy.core.threads import CancelToken
from mdapy.errors import CalculationFailed, Cancelled, InvalidParameter
from mdapy.properties import _grain_boundary, _grain_boundary_search
from mdapy.properties._grain_boundary import _central, _Search
from mdapy.properties._grain_boundary_search import _Annealer, _Core
from mdapy.properties.defects import grain_boundary_energy, grain_boundary_search
from mdapy.simulation import minimize
from mdapy.transform import replicate

KITES = GrainBoundary((0, 0, 1), 5, (3, 1, 0))


def relaxed(structure, element, calculator, a, **options):
    return minimize(
        build_crystal(structure, a, elements=element, **options),
        calculator,
        cell="axes",
        max_stress=1e-6,
    ).system


@pytest.fixture(scope="module")
def copper():
    calculator = EAM.zhou(["Cu"])
    return calculator, relaxed("fcc", "Cu", calculator, 3.615)


@pytest.fixture(scope="module")
def magnesium():
    calculator = EAM.zhou(["Mg"])
    return calculator, relaxed("hcp", "Mg", calculator, 3.2, c=5.2)


@pytest.fixture(scope="module")
def found(copper):
    """A short search in cells of one and two periods."""
    calculator, unit = copper
    calls = []
    result = grain_boundary_search(
        unit,
        KITES,
        calculator,
        temperature=(500, 900),
        starts=8,
        repeats=[(1, 1), (2, 1)],
        steps=500,
        thickness=20,
        region=8,
        progress=lambda *done: calls.append(done),
    )
    return result, calls


def annealer(unit, boundary, calculator, repeat=(1, 1), thickness=20.0):
    geometry = _central(unit, boundary, repeat, upright=True)
    search = _Search(unit, calculator, 10000)
    return _Annealer(geometry, search, calculator, thickness, 8.0, (0.0, 1.0))


def plain(cell, translation=(0.0, 0.0), cuts=(0, 0)):
    """The atoms near the boundary of two perfect grains."""
    geometry = cell.geometry
    (x, site, grain), box, center = geometry.stacked(20.0, translation, cuts)
    near, _ = geometry.split(x, box, center, 8.0)
    plane = 2 * center[2] - box.matrix[2, 2]
    return _Core(
        x[near] - [0, 0, plane],
        site[near],
        grain[near],
        np.asarray(translation),
        cuts,
        np.zeros(3),
    )


# ----- the bicrystal of the atoms near one boundary ----------------------------


@pytest.mark.parametrize("thickness", [20.0, 40.0])
def test_the_bicrystal_of_perfect_grains(copper, thickness):
    """That of build_bicrystal, whatever the thickness."""
    calculator, unit = copper
    cell = annealer(unit, KITES, calculator)
    built = cell.system(plain(cell, (1.1, 0.7)), thickness)
    other = build_bicrystal(unit, KITES, thickness=thickness, translation=(1.1, 0.7))
    assert len(built) == len(other)
    assert np.array_equal(np.sort(built["grain"]), np.sort(other["grain"]))
    np.testing.assert_allclose(built.box.matrix, other.box.matrix, atol=1e-10)
    # the same atoms, in another order
    apart = built["positions"][:, None] - other["positions"]
    apart = np.linalg.norm(
        built.box.minimum_image(apart.reshape(-1, 3)).reshape(apart.shape), axis=2
    )
    assert apart.min(axis=1).max() < 1e-9 and apart.min(axis=0).max() < 1e-9


@pytest.mark.parametrize("repeat", [(1, 1), (3, 2), (7, 4), (3, 3)])
def test_the_cells_are_upright(copper, repeat):
    """The second period of (210) is at half a period of the first: cells of an even
    number of them are rectangles, those of the literature, with the same atoms."""
    boundary = GrainBoundary((0, 0, 1), 5, (2, 1, 0))
    unit = copper[1]
    plain = _central(unit, boundary, repeat)
    upright = _central(unit, boundary, repeat, upright=True)
    a = unit.box.matrix[0, 0]
    offset = 0 if repeat[1] % 2 == 0 else a / 2
    assert abs(upright.cell[1, 0]) == pytest.approx(offset, abs=1e-9)
    assert upright.cell[1, 1] == pytest.approx(repeat[1] * np.sqrt(5) / 2 * a)
    # the two cells differ by whole periods, and hold as many atoms
    periods = (plain.cell[1, 0] - upright.cell[1, 0]) / a
    assert periods == pytest.approx(round(periods), abs=1e-9)
    assert upright.layer == plain.layer == repeat[0] * repeat[1]


def test_both_boundaries_are_alike(copper):
    """Whatever the atoms near the first boundary and the shift of the second grain, the
    inversion of either grain maps the bicrystal on itself, and the grains are perfect
    beyond them, in one piece."""
    calculator, unit = copper
    cell = annealer(unit, KITES, calculator, (2, 1))
    rng = np.random.default_rng(5)
    core, _ = cell.start(rng)
    shaken = _Core(
        core.positions + rng.normal(0, 0.2, core.positions.shape),
        core.sites,
        core.grains,
        core.translation,
        core.cuts,
        np.array([0.4, -0.3, 0.5]),
    )
    system = cell.system(shaken, 24.0)
    x, grain = system["positions"], np.asarray(system["grain"])
    for g in (0, 1):
        # the inversion center of a grain: the middle of its two outermost atoms
        inner = x[grain == g]
        count = len(core.positions)
        near = slice(len(x) - 2 * count, len(x) - count)
        center = (x[near] + x[len(x) - count :])[grain[near] == 1].mean(axis=0) / 2
        center = center if g else center - system.box.matrix[2] / 2
        apart = (2 * center - inner)[:, None] - inner
        apart = system.box.minimum_image(apart.reshape(-1, 3)).reshape(apart.shape)
        assert np.linalg.norm(apart, axis=2).min(axis=1).max() < 1e-9
    assert np.ptp(x[grain == 0, 2]) < 26 and np.ptp(x[grain == 1, 2]) < 26


def test_a_twin_from_either_cut(magnesium):
    """In a hexagonal crystal with two cuts, half a lattice plane taken off a grain is
    the other cut: the same bicrystal, of the same number of atoms beyond planes."""
    calculator, unit = magnesium
    cell = annealer(unit, TwinBoundary((1, 0, -1, 1)), calculator)
    geometry = cell.geometry
    assert geometry.layer == 2 and len(cell.cuts) == 4
    assert [geometry.surplus(cut) for cut in cell.cuts] == [0, -1, 1, 0]
    lower = geometry.grains[0]
    step = (lower.cuts[1] - lower.cuts[0]) % lower.spacing
    # the first grain up to its second cut, less the atoms above its first
    full = plain(cell, cuts=(1, 0))
    top = full.positions[full.grains == 0, 2].max()
    kept = (full.grains == 1) | (full.positions[:, 2] < top - 1e-3)
    assert (~kept).sum() == 1 and 0 < step < lower.spacing
    fewer = _Core(
        full.positions[kept],
        full.sites[kept],
        full.grains[kept],
        full.translation,
        full.cuts,
        full.shift,
    )
    # the heights are measured from the cut
    a = np.sort(fewer.positions[fewer.grains == 0, 2])
    one = plain(cell, cuts=(0, 0))
    b = np.sort(one.positions[one.grains == 0, 2])
    count = min(len(a), len(b))
    np.testing.assert_allclose(np.diff(a[-count:]), np.diff(b[-count:]), atol=1e-9)
    assert (geometry.surplus((1, 0)) - 1) % geometry.layer == geometry.surplus((0, 0))


# ----- the search --------------------------------------------------------------


def test_the_energies(copper, found):
    """Each structure holds its energy and excess volume, by the definition, and as many
    atoms as it says; a larger cell of it has the same energy."""
    calculator, unit = copper
    result, _ = found
    bulk = calculator.compute(unit).energy / 4
    for one in (result.lowest, *result.structures):
        system = one.system
        a, b = system.box.matrix[:2]
        area = 2 * np.linalg.norm(np.cross(a, b))
        assert area == pytest.approx(
            2 * np.prod(one.repeat) * unit.box.matrix[0, 0] ** 2 * np.sqrt(2.5)
        )
        now = calculator.compute(system)
        energy = (now.energy - len(system) * bulk) / area * units.EV_PER_A2_TO_J_PER_M2
        assert energy == pytest.approx(one.energy, abs=1e-8)
        assert np.linalg.norm(now.forces, axis=1).max() < 1.1e-3
        volume = (system.box.volume - len(system) * unit.box.volume / 4) / area
        assert volume == pytest.approx(one.excess_volume, abs=1e-9)
        # one atom in a plane of each period
        plane = np.prod(one.repeat)
        assert len(system) / 2 % plane / plane == pytest.approx(one.excess_atoms)
    wide = calculator.compute(replicate(result.lowest.system, (2, 2, 1))).energy
    assert wide == pytest.approx(
        4 * calculator.compute(result.lowest.system).energy, rel=1e-12
    )


def test_the_results(found):
    result, calls = found
    assert calls == [(k, 8) for k in range(1, 9)]
    energies = [one.energy for one in result.structures]
    assert energies == sorted(energies)
    every = np.concatenate([result.relaxed_energies, result.annealed_energies])
    assert min(energies) == pytest.approx(np.nanmin(every), abs=2e-4)
    assert len(energies) <= np.isfinite(every).sum()
    assert result.converged and abs(result.thickness_change) < 5e-3
    assert result.lowest.energy == pytest.approx(
        energies[0] + result.thickness_change, abs=1e-3
    )
    assert len(result.lowest.system) > 1.8 * len(result.structures[0].system) or (
        result.lowest.repeat != result.structures[0].repeat
    )
    assert result.repeats.shape == (8, 2)
    assert {tuple(r) for r in result.repeats.tolist()} == {(1, 1), (2, 1)}
    assert (result.temperatures >= 500).all() and (result.temperatures <= 900).all()
    assert set(result.excess_atoms) <= {0.0, 0.5}
    assert {one.annealed for one in result.structures} == {True, False}
    assert not result.annealed_energies.flags.writeable


def test_the_seed(copper, found):
    """The same starts whatever their number; others with another seed."""
    calculator, unit = copper
    options = dict(
        temperature=(500, 900),
        starts=3,
        repeats=[(1, 1), (2, 1)],
        steps=500,
        thickness=20,
        region=8,
    )
    again = grain_boundary_search(unit, KITES, calculator, **options)
    result, _ = found
    for name in (
        "repeats",
        "excess_atoms",
        "temperatures",
        "relaxed_energies",
        "annealed_energies",
    ):
        np.testing.assert_array_equal(getattr(again, name), getattr(result, name)[:3])
    other = grain_boundary_search(unit, KITES, calculator, seed=2, **options)
    assert not np.array_equal(other.temperatures, again.temperatures)


def test_the_lowest_of_one_period(copper):
    """In the smallest cell the starts lead to the boundary of the systematic search."""
    calculator, unit = copper
    systematic = grain_boundary_energy(unit, KITES, calculator, thickness=20)
    result = grain_boundary_search(
        unit,
        KITES,
        calculator,
        temperature=600,
        starts=12,
        repeats=[(1, 1)],
        steps=500,
        thickness=20,
        region=8,
    )
    assert result.lowest.energy == pytest.approx(systematic.energy, abs=1e-4)
    assert result.lowest.excess_volume == pytest.approx(
        systematic.excess_volume, abs=2e-3
    )
    assert (result.temperatures == 600).all()


def test_the_annealing_finds_a_lower_structure(copper):
    """Sigma 5 (210) with two thirds of a plane more atoms in a cell of 3 by 2 periods:
    the annealing leads to a structure lower than the kites of the search at 0 K, to which
    neither start relaxes directly."""
    calculator, unit = copper
    boundary = GrainBoundary((0, 0, 1), 5, (2, 1, 0))
    kites = grain_boundary_energy(unit, boundary, calculator, thickness=20)
    result = grain_boundary_search(
        unit,
        boundary,
        calculator,
        temperature=(600, 900),
        starts=2,
        repeats=[(3, 2)],
        excess_atoms=(0.6, 0.7),
        steps=4000,
        thickness=20,
        region=8,
        seed=4,
    )
    np.testing.assert_allclose(result.excess_atoms, 2 / 3)
    assert result.relaxed_energies.min() > kites.energy + 0.01
    assert result.annealed_energies.min() < kites.energy - 0.001
    assert result.lowest.annealed and result.converged
    assert result.lowest.energy < kites.energy - 0.001


def test_the_second_grain_moves_as_one_body(copper):
    """Pulled 0.4 Å away, the second grain comes back in the dynamics to where the
    boundary holds it, and the atoms beyond the region keep their places in the grains."""
    calculator, unit = copper
    cell = annealer(unit, KITES, calculator)
    rng = np.random.default_rng(3)
    energy, volume, core, _ = min(
        (cell.relaxed(cell.start(rng)[0], 1e-3) for _ in range(8)), key=lambda r: r[0]
    )
    away = np.array([0.0, 0.0, 0.4])
    upper = core.grains == 1
    pulled = _Core(
        core.positions + np.outer(upper, away),
        core.sites,
        core.grains,
        core.translation,
        core.cuts,
        core.shift + away,
    )
    after = cell.annealed(pulled, 20.0, 2000, 0.002, 1, None)
    assert abs(after.shift - core.shift).max() < 0.1
    again = cell.relaxed(after, 1e-3)
    assert again[0] == pytest.approx(energy, abs=1e-5)
    assert again[1] == pytest.approx(volume, abs=1e-3)
    # in the cell twice as thick too
    assert len(cell.system(after, 40.0)) > 1.9 * len(cell.system(after, 20.0))


def test_a_compound():
    """Ordered Ni3Al: no atoms are removed, and the composition stays."""
    calculator = EAM.zhou(["Ni", "Al"])
    unit = minimize(
        build_crystal("l1_2", 3.55, elements=("Ni", "Al")),
        calculator,
        cell="isotropic",
        max_stress=1e-6,
    ).system
    result = grain_boundary_search(
        unit,
        GrainBoundary((0, 0, 1), 5, (2, 1, 0)),
        calculator,
        temperature=700,
        starts=3,
        repeats=[(1, 1)],
        steps=300,
        thickness=20,
        region=8,
        max_steps=3000,
    )
    names = result.lowest.system.table["element"].to_list()
    assert names.count("Ni") == 3 * names.count("Al")
    assert 0.3 < result.lowest.energy < 2.0


def test_a_twin(magnesium):
    calculator, unit = magnesium
    boundary = TwinBoundary((1, 0, -1, 1))
    result = grain_boundary_search(
        unit,
        boundary,
        calculator,
        temperature=300,
        starts=12,
        repeats=[(1, 1)],
        steps=300,
        thickness=20,
        region=8,
        seed=3,
    )
    assert set(result.excess_atoms) == {0.0, 0.5}
    systematic = grain_boundary_energy(
        unit, boundary, calculator, thickness=20, spacing=1.5
    )
    assert result.lowest.energy == pytest.approx(systematic.energy, abs=1e-3)
    # what relaxed to one structure from either cut has one number of atoms
    for one in result.structures:
        for other in result.structures:
            if one.energy == pytest.approx(
                other.energy, abs=1e-5
            ) and one.excess_volume == pytest.approx(other.excess_volume, abs=1e-4):
                assert one.excess_atoms == other.excess_atoms


# ----- failures ----------------------------------------------------------------


def test_starts_that_fail(copper, monkeypatch):
    calculator, unit = copper
    options = dict(
        temperature=300, starts=2, repeats=[(1, 1)], steps=20, thickness=20, region=8
    )

    def fails(*_, **__):
        raise CalculationFailed("the forces are not finite")

    # the dynamics alone: the starts relaxed before it are left
    with monkeypatch.context() as patch:
        patch.setattr(_grain_boundary_search.MolecularDynamics, "run", fails)
        result = grain_boundary_search(unit, KITES, calculator, **options)
    assert np.isnan(result.annealed_energies).all()
    assert np.isfinite(result.relaxed_energies).any()
    assert not any(one.annealed for one in result.structures)
    # grains swept by a boundary, and a relaxation that fails
    for name, value in (("_whole", lambda *_: False), ("_Search", None)):
        with monkeypatch.context() as patch:
            if value is None:
                patch.setattr(_grain_boundary._Search, "relaxed", fails)
            else:
                patch.setattr(_grain_boundary_search, name, value)
            with pytest.raises(CalculationFailed, match="no start of the search"):
                grain_boundary_search(unit, KITES, calculator, **options)


def test_cancelled(copper):
    calculator, unit = copper
    token = CancelToken()
    options = dict(
        temperature=300, starts=5, repeats=[(1, 1)], steps=20, thickness=20, region=8
    )
    done = []

    def progress(k, _):
        done.append(k)
        token.cancel()

    with pytest.raises(Cancelled):
        grain_boundary_search(
            unit, KITES, calculator, progress=progress, cancel=token, **options
        )
    assert done == [1]


@pytest.mark.parametrize(
    "change, message",
    [
        ({"starts": 0}, "starts must be a positive integer"),
        ({"steps": 1.5}, "steps must be a positive integer"),
        ({"seed": True}, "seed must be a positive integer"),
        ({"timestep": 0.0}, "timestep must be positive"),
        ({"thickness": -1.0}, "thickness must be positive"),
        ({"region": 11.0}, "at most half the thickness"),
        ({"temperature": 0.0}, "temperature must be positive"),
        ({"temperature": (300, 400, 500)}, "temperature must be positive"),
        ({"temperature": (400, 300)}, "temperature must be positive"),
        ({"excess_atoms": 1.2}, "excess_atoms must be from 0 to 1"),
        ({"excess_atoms": 0.5, "repeats": [(2, 1), (3, 1)]}, "a plane has 3"),
        (
            {
                "excess_atoms": 0.0,
                "crystal": build_crystal("l1_2", 3.6, elements=("Ni", "Al")),
                "boundary": GrainBoundary((0, 0, 1), 5, (2, 1, 0)),
            },
            "crystals of one kind",
        ),
        ({"repeats": []}, "at least one pair"),
        ({"repeats": [(0, 1)]}, "repeat must be two positive integers"),
        (
            {"crystal": build_crystal("zincblende", 5.0, elements=("Ni", "Al"))},
            "no inversion center",
        ),
        (
            {
                "crystal": build_crystal("cscl", 2.9, elements=("Ni", "Al")),
                "boundary": GrainBoundary((0, 0, 1), 5, (1, 0, 0)),
            },
            "the composition of the grains",
        ),
    ],
)
@pytest.mark.filterwarnings("ignore:the stress of the crystal")
def test_what_is_refused(change, message):
    arguments = {
        "crystal": build_crystal("fcc", 3.52, elements="Ni"),
        "boundary": KITES,
        "temperature": 500.0,
        "thickness": 20.0,
        "region": 8.0,
    }
    with pytest.raises(InvalidParameter, match=message):
        grain_boundary_search(
            **{**arguments, **change}, calculator=EAM.zhou(["Ni", "Al"])
        )
