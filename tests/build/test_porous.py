# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Nanoporous structures cut out by a random field or a periodic surface."""

from statistics import NormalDist

import numpy as np
import pytest

import mdapy as mp
from mdapy.analysis import ClusterAnalysis, isosurface
from mdapy.build import build_crystal, build_porous
from mdapy.build._porous import _random_field, _waves
from mdapy.errors import InvalidParameter

TRICLINIC = np.array([[120.0, 0, 0], [25, 110, 0], [-15, 20, 100]])


def grid(count):
    """Fractional coordinates of the centers of count cells along each box vector."""
    axis = (np.arange(count) + 0.5) / count
    return np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(
        -1, 3
    )


def field(box, wavelength, count, seed):
    rng = np.random.default_rng(seed)
    waves = _waves(box, wavelength, rng)
    phases = rng.uniform(0, 2 * np.pi, len(waves))
    return waves, phases, _random_field(grid(count), waves, phases)


@pytest.fixture(scope="module")
def gold():
    return build_crystal("fcc", 4.08, elements="Au", repeat=(30, 30, 30))


@pytest.mark.parametrize("matrix", [np.diag([100.0, 100, 100]), TRICLINIC])
def test_field_is_periodic_with_one_length_mean_zero_and_unit_variance(matrix):
    box = mp.Box(matrix)
    waves, phases, values = field(box, 30.0, 40, 3)
    assert values.mean() == pytest.approx(0, abs=1e-12)
    assert values.var() == pytest.approx(1, abs=1e-12)
    # the same a box vector away
    some = np.random.default_rng(0).random((50, 3))
    np.testing.assert_allclose(
        _random_field(some + [1, -2, 3], waves, phases),
        _random_field(some, waves, phases),
        atol=1e-9,
    )
    # the spectrum lies on the wave vectors near 2 pi / wavelength only
    power = np.abs(np.fft.fftn(values.reshape(40, 40, 40))) ** 2
    n = np.stack(np.meshgrid(*[np.fft.fftfreq(40, 1 / 40)] * 3, indexing="ij"), -1)
    length = np.linalg.norm(n @ box.inverse.T, axis=-1) * 30.0
    assert power[np.abs(length - 1) > 0.1].sum() < 1e-20 * power.sum()
    assert (power > 1e-6 * power.max()).sum() == 2 * len(waves)


def test_every_wave_of_the_shell_is_found_and_their_number_is_bounded():
    box = mp.Box(TRICLINIC)
    waves = _waves(box, 25.0, np.random.default_rng(0))
    # brute force over a large range of n
    axis = np.arange(-12, 13)
    n = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    k = 2 * np.pi * n @ box.inverse.T
    near = np.abs(np.linalg.norm(k, axis=1) * 25.0 / (2 * np.pi) - 1) <= 0.1
    assert 2 * len(waves) == near.sum()
    both = {tuple(v) for v in waves} | {tuple(-v) for v in waves}
    assert both == {tuple(v) for v in n[near]}
    assert len(_waves(box, 10.0, np.random.default_rng(0))) == 256


def test_level_of_a_fraction_follows_the_error_function():
    _, _, values = field(mp.Box(200.0), 30.0, 64, 1)
    for fraction in (0.1, 0.3, 0.5, 0.8):
        level = NormalDist().inv_cdf(fraction)
        assert (values < level).mean() == pytest.approx(fraction, abs=0.01)


def test_surface_area_per_volume_of_the_level_set():
    # Rice: S / V = (2 / pi) sqrt(<k^2> / 3) exp(-level^2 / 2) for a Gaussian field
    box = mp.Box(200.0)
    waves, _, values = field(box, 40.0, 100, 5)
    k2 = np.mean(np.sum((2 * np.pi * waves @ box.inverse.T) ** 2, axis=1))
    for level in (-1.0, 0.0, 1.0):
        area = isosurface(values.reshape(100, 100, 100), box, level).area
        expected = 2 / np.pi * np.sqrt(k2 / 3) * np.exp(-(level**2) / 2)
        assert area / box.volume == pytest.approx(expected, rel=0.04)


@pytest.mark.parametrize("surface", ["random", "gyroid", "schwarz_p", "schwarz_d"])
@pytest.mark.parametrize("fraction", [0.2, 0.5, 0.73])
def test_fraction_of_atoms_is_exact(gold, surface, fraction):
    porous = build_porous(gold, fraction, 40.0, surface=surface, seed=2)
    assert len(porous) == int(np.floor(fraction * len(gold) + 0.5))
    np.testing.assert_array_equal(porous.box.matrix, gold.box.matrix)


def test_the_seed_decides_the_structure(gold):
    one = build_porous(gold, 0.4, 40.0, seed=7)
    np.testing.assert_array_equal(
        one["positions"], build_porous(gold, 0.4, 40.0, seed=7)["positions"]
    )
    other = build_porous(gold, 0.4, 40.0, seed=8)
    assert not np.array_equal(one["positions"], other["positions"])


@pytest.mark.parametrize("surface", ["random", "gyroid", "schwarz_p", "schwarz_d"])
def test_at_half_both_solid_and_void_are_one_connected_piece(gold, surface):
    porous = build_porous(gold, 0.5, 50.0, surface=surface, seed=1)
    solid = np.isin(
        np.round(gold["positions"] / 2.04).astype(int) @ [1, 1000, 1000000],
        np.round(porous["positions"] / 2.04).astype(int) @ [1, 1000, 1000000],
    )
    neighbors = []
    for part in (porous, gold.filter(~solid)):
        found = ClusterAnalysis(cutoff=3.2).compute(part)
        assert found.sizes[0] > 0.99 * len(part)
        assert found.spanning[0]
        pairs = mp.NeighborList.build(part, cutoff=3.2)
        neighbors.append(len(pairs.i) / len(part))
    # solid and void are statistically alike: as many atoms at their surfaces
    assert neighbors[0] == pytest.approx(neighbors[1], rel=0.02)


def test_molecules_stay_whole(gold):
    # two atoms to a molecule, some split by the faces of the box
    shifted = gold.with_columns(
        positions=gold["positions"] - 1.0, molecule=np.arange(len(gold)) // 2 + 1
    )
    shifted = shifted.with_columns(positions=gold.box.wrap(shifted["positions"])[0])
    porous = build_porous(shifted, 0.3, 40.0, seed=1)
    sizes = np.bincount(porous["molecule"])
    assert set(sizes[sizes > 0]) == {2}
    assert abs(len(porous) - 0.3 * len(gold)) <= 1


def test_topology_of_the_atoms_kept_stays(gold):
    pairs = np.arange(len(gold) // 2 * 2).reshape(-1, 2)
    bonded = gold.with_topology(mp.Topology(bonds=pairs))
    porous = build_porous(bonded, 0.5, 40.0, seed=1)
    # the atoms kept are told by their positions
    kept = np.isin(np.arange(len(gold)), np.unique(
        mp.NeighborList.build(
            mp.System(np.vstack([porous["positions"], gold["positions"]]), gold.box),
            cutoff=0.1,
        ).i
    ) - len(porous))  # fmt: skip
    assert len(porous.topology.bonds) == kept[pairs].all(axis=1).sum()


@pytest.mark.parametrize(
    "change, message",
    [
        ({"solid_fraction": 0.0}, "solid_fraction"),
        ({"solid_fraction": 1.0}, "solid_fraction"),
        ({"wavelength": 3.0}, "twice the distance"),
        ({"wavelength": 100.0}, "wave vectors"),
        ({"surface": "torus"}, "surface must be"),
    ],
)
def test_errors(gold, change, message):
    arguments = {"solid_fraction": 0.5, "wavelength": 40.0} | change
    with pytest.raises(InvalidParameter, match=message):
        build_porous(gold, **arguments)


def test_a_box_that_is_not_periodic_is_refused(gold):
    free = gold.with_box(mp.Box(gold.box.matrix, pbc=(True, True, False)))
    with pytest.raises(InvalidParameter, match="periodic"):
        build_porous(free, 0.5, 40.0)
