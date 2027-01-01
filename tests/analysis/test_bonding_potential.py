# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The bonding potential of a crystal: its structure factors and the shares of its
atoms against Gaussian charges, whose transforms are known, and the sites that the
atoms of a sample take."""

import numpy as np
import pytest

import mdapy as mp
from mdapy.analysis.microscopy import BondingPotential
from mdapy.analysis.microscopy._bonding import _Crystal
from mdapy.analysis.microscopy._specimen import _View
from mdapy.build import build_crystal
from mdapy.elements import electron_form_factors
from mdapy.errors import InvalidParameter, MissingProperty
from mdapy.properties.electronic import VolumetricField, read_volumetric, write_cube
from mdapy.transform import replicate

#: 1 / (2 π² a0) in Å, of Mott and Bethe
MOTT = 1 / (2 * np.pi**2 * 0.529177210903)
WIDTH = 0.42  # Å


def charges_field(cell, places, charges, counts):
    """Gaussians of some electrons at places (P, 3) in Å, by their series."""
    waves = [np.fft.fftfreq(n, 1 / n) for n in counts]
    m = np.stack(np.meshgrid(*waves, indexing="ij"), -1)
    g = m @ np.linalg.inv(cell).T
    series = np.exp(-2 * np.pi**2 * WIDTH**2 * np.square(g).sum(-1)) * np.einsum(
        "p,...p->...", charges, np.exp(-2j * np.pi * (g @ np.transpose(places)))
    )
    series /= abs(np.linalg.det(cell))
    return np.fft.ifftn(series, norm="forward").real


def transform(places, charges, k):
    """The electrons at the waves k (K, 3)."""
    return np.exp(-2 * np.pi**2 * WIDTH**2 * np.square(k).sum(-1)) * (
        np.exp(-2j * np.pi * (k @ np.transpose(places))) @ charges
    )


def rocksalt():
    return build_crystal("rocksalt", 4.2, elements=["Mg", "O"])


def rocksalt_change(system):
    """Places and charges: from each Mg to its O, and bonds along x alone, which make
    the shares not round."""
    positions = np.asarray(system["positions"])
    metal = system["element"] == "Mg"
    places = [positions, positions[~metal] + [1.05, 0, 0]]
    charges = [np.where(metal, -0.4, 0.3), np.full((~metal).sum(), 0.1)]
    return np.concatenate(places), np.concatenate(charges)


def bonding_of(system, places, charges, counts=(36, 36, 36), **options):
    field = VolumetricField(
        values=charges_field(system.box.matrix, places, charges, counts),
        box=mp.Box(system.box.matrix, origin=system.box.origin, pbc=True),
        unit="e/Å^3",
    )
    return BondingPotential(system, field, **options)


@pytest.fixture(scope="module")
def magnesia():
    crystal = rocksalt()
    return bonding_of(crystal, *rocksalt_change(crystal))


def with_atoms(system, keep):
    return mp.System(table=system.table.filter(keep), box=system.box)


def shaken(system, sigma, scale=(1, 1, 1), shift=(0, 0, 0), pbc=True, seed=3):
    """A sample stretched, moved and with vibrations."""
    stretch = np.diag(np.asarray(scale, dtype=float))
    noise = np.random.default_rng(seed).normal(0, sigma, (len(system), 3))
    return mp.System(
        np.asarray(system["positions"]) @ stretch + shift + noise,
        mp.Box(system.box.matrix @ stretch, pbc=pbc),
        elements=system["element"].tolist(),
    )


def sites(bonding, sample, zone=(0, 0, 1)):
    return _Crystal(bonding, _View.of([sample], zone), sample).sites(sample)


def test_structure_factors(magnesia):
    crystal = magnesia.system
    indices = [(1, 1, 1), (2, 0, 0), (-3, 1, 1), (1, 0, 0)]
    atoms, whole = magnesia.structure_factors(indices)
    k = np.array(indices) / 4.2
    length = np.linalg.norm(k, axis=1)
    factors = electron_form_factors(
        ["Mg", "O"], 2 * np.pi * length, parametrization="lobato"
    )
    which = (crystal["element"] == "O").astype(int)
    turns = np.exp(-2j * np.pi * (k @ np.asarray(crystal["positions"]).T))
    np.testing.assert_allclose(
        atoms, (turns * factors[which].T).sum(axis=1), rtol=1e-12, atol=1e-12
    )
    change = -MOTT * transform(*rocksalt_change(crystal), k) / length**2
    np.testing.assert_allclose(whole - atoms, change, atol=1e-9)
    assert abs(atoms[3]) < 1e-12


def test_structure_factors_of_an_origin():
    """A box that does not start at zero."""
    crystal = rocksalt()
    moved = mp.System(
        np.asarray(crystal["positions"]) + [1.0, -2.0, 0.5],
        mp.Box(crystal.box.matrix, origin=[1.0, -2.0, 0.5]),
        elements=crystal["element"].tolist(),
    )
    places, charges = rocksalt_change(crystal)
    field = charges_field(crystal.box.matrix, places, charges, (30, 30, 30))
    found = BondingPotential(
        moved, VolumetricField(values=field, box=moved.box, unit="e/Å^3")
    ).structure_factors([(1, 1, 1)])
    expected = bonding_of(crystal, places, charges).structure_factors([(1, 1, 1)])
    np.testing.assert_allclose(found, expected, atol=1e-9)


@pytest.mark.parametrize("orientation", [None, [[1, -1, 0], [1, 1, -2], [1, 1, 1]]])
def test_shares_add_up(orientation):
    """Turned with the crystal, the shares of the atoms at rest are the whole change
    at every wave across the beam, each about its own atom."""
    crystal = rocksalt()
    places, charges = rocksalt_change(crystal)
    bonding = bonding_of(crystal, places, charges, orientation=orientation)
    turn = np.eye(3)
    if orientation is not None:
        turn = np.array(orientation, dtype=float)
        turn /= np.linalg.norm(turn, axis=1)[:, None]
    zone = np.array([0.0, 0.0, 1.0])
    axes = np.array([[0.6, 0.8, 0.0], [-0.8, 0.6, 0.0]])
    m = np.stack(np.meshgrid(*[range(-10, 11)] * 3, indexing="ij"), -1).reshape(-1, 3)
    k = m / 4.2 @ turn.T
    length = np.linalg.norm(k, axis=1)
    k = k[(np.abs(k @ zone) < 1e-9) & (length > 0) & (length < 2.9)]
    assert len(k) > 100
    across = k @ axes.T
    at = np.asarray(crystal["positions"]) @ turn.T
    # the points of a grid of waves that hold those of the crystal
    found = np.array([
        bonding._factors(x[None], y[None], axes)[:, 0, 0] for x, y in across[::7]
    ])  # fmt: skip
    total = (found * np.exp(-2j * np.pi * (k[::7] @ at.T))).sum(axis=1)
    expected = -MOTT * transform(places @ turn.T, charges, k[::7])
    expected /= np.square(k[::7]).sum(axis=1)
    np.testing.assert_allclose(total, expected, atol=3e-6)
    # a real density: the factor of a wave and of the opposite one are conjugate
    kx, ky = np.array([0.0, 0.3, -0.3]), np.array([0.2, -0.2, 3.1])
    factors = bonding._factors(kx, ky, axes)
    np.testing.assert_allclose(factors[:, 0, 1], factors[:, 1, 2].conj(), atol=1e-12)
    assert not factors[:, 2].any() and factors[:, 0].all()


def test_share_of_one_atom():
    """An atom far from any other has all of the change around it."""
    atom = mp.System(
        [[4.0, 5.0, 6.0]], mp.Box(np.diag([11.0, 12.0, 11.5])), elements="Si"
    )
    places = np.array([[4.0, 5.0, 6.0], [4.5, 5.3, 5.8]])
    charges = np.array([-0.5, 0.5])
    bonding = bonding_of(atom, places, charges, (96, 100, 96))
    kx, ky = np.array([0.0, 0.21, 1.3, -0.77]), np.array([0.13, -0.9, 2.0])
    found = bonding._factors(kx, ky, np.eye(3)[:2])[0]
    k = np.stack(np.broadcast_arrays(kx, ky[:, None], 0.0), -1)
    expected = -MOTT * transform(places - places[0], charges, k)
    np.testing.assert_allclose(found, expected / np.square(k).sum(-1), atol=2e-5)


def test_a_cube_keeps_it(magnesia, tmp_path):
    """Written and read again, the structure factors are those of before."""
    write_cube(tmp_path / "bonding.cube", magnesia.system, magnesia.density)
    system, fields = read_volumetric(tmp_path / "bonding.cube")
    again = BondingPotential(system, fields["field"])
    for a, b in zip(
        again.structure_factors([(1, 1, 1), (2, 2, 0)]),
        magnesia.structure_factors([(1, 1, 1), (2, 2, 0)]),
    ):
        np.testing.assert_allclose(a, b, atol=2e-5)


def kinds(bonding, found):
    """The places of the sites in a cell of two atoms: Mg at 0, O at half an edge."""
    return bonding.system["element"][found]


@pytest.mark.parametrize(
    "scale, pbc",
    [
        ((1, 1, 1), True),
        ((1.012, 1.012, 1.012), True),
        ((1.01, 1.01, 0.985), True),
        ((1.01, 1.01, 0.985), (True, True, False)),
    ],
)
def test_sites(magnesia, scale, pbc):
    ideal = replicate(magnesia.system, (4, 3, 30))
    sample = shaken(ideal, 0.08, scale, (3.3, 1.0, 7.0), pbc)
    found = sites(magnesia, sample)
    # the cell holds its crystal four times: two sites are enough
    assert len(set(found.tolist())) == 2
    assert (kinds(magnesia, found) == sample["element"]).all()
    # along another side of the box
    if pbc is True:
        assert (np.bincount(sites(magnesia, sample, (1, 0, 0))) != 0).sum() == 2


def test_sites_of_a_cell_without_symmetry():
    """Four atoms of silicon as one cell, each a site: the order of the sample."""
    crystal = mp.System(
        [[0.2, 0.1, 0.3], [2.6, 0.4, 1.9], [0.5, 2.7, 2.2], [2.9, 3.0, 4.4]],
        mp.Box([[5.0, 0, 0], [0, 5.4, 0], [0.7, 0.3, 6.1]]),
        elements=["Si", "Si", "Si", "C"],
    )
    places = np.asarray(crystal["positions"])
    bonding = bonding_of(crystal, places, np.array([0.1, 0.2, -0.1, -0.2]))
    sample = replicate(crystal, (6, 5, 4))
    moved = shaken(sample, 0.05, shift=(10.0, -4.0, 2.0))
    order = np.random.default_rng(1).permutation(len(sample))
    shuffled = mp.System(
        moved["positions"][order], moved.box, elements=moved["element"][order].tolist()
    )
    # where the atoms of the sample at rest lie in the cell
    inside = np.asarray(sample["positions"])[:, None] - places
    inside = inside @ np.linalg.inv(crystal.box.matrix)
    expected = np.abs(inside - np.rint(inside)).max(axis=2).argmin(axis=1)
    found = sites(bonding, moved)
    np.testing.assert_array_equal(found, expected)
    np.testing.assert_array_equal(sites(bonding, shuffled), found[order])


def test_a_cell_that_only_looks_repeated():
    """Atoms of a shorter period with a density that has not it keep their sites."""
    crystal = replicate(build_crystal("sc", 3.0, elements="Po"), (2, 1, 1))
    places = np.asarray(crystal["positions"])
    plain = bonding_of(
        crystal, np.vstack([places, places + [0.5, 0, 0]]), [-1, -1, 1, 1]
    )
    waves = bonding_of(crystal, places, [0.1, -0.1])
    sample = replicate(crystal, (2, 3, 3))
    assert len(set(sites(plain, sample).tolist())) == 1
    assert len(set(sites(waves, sample).tolist())) == 2


def test_orientation(magnesia):
    orientation = [[1, -1, 0], [1, 1, -2], [1, 1, 1]]
    block = replicate(
        build_crystal("rocksalt", 4.2, elements=["Mg", "O"], orientation=orientation),
        (3, 1, 2),
    )
    turned = bonding_of(
        magnesia.system, *rocksalt_change(magnesia.system), orientation=orientation
    )
    assert turned.orientation == ((1, -1, 0), (1, 1, -2), (1, 1, 1))
    found = sites(turned, shaken(block, 0.05))
    assert (kinds(turned, found) == block["element"]).all()
    with pytest.raises(InvalidParameter, match="whole cells.*orientation="):
        sites(magnesia, block)


def test_refused_samples(magnesia):
    sample = replicate(magnesia.system, (3, 3, 3))
    keep = np.ones(len(sample), dtype=bool)
    keep[50] = False
    with pytest.raises(InvalidParameter, match="26.875 times its atoms"):
        sites(magnesia, with_atoms(sample, keep))
    matrix = sample.box.matrix.copy()
    matrix[0] *= 2.5 / 3
    cut = mp.System(sample["positions"], mp.Box(matrix), elements="Mg")
    with pytest.raises(InvalidParameter, match=r"\[\[2.5, 0.0, 0.0\]"):
        sites(magnesia, cut)
    # open along the beam, where the box says nothing of the number of atoms
    free = mp.System(
        sample["positions"],
        mp.Box(sample.box.matrix, pbc=(True, True, False)),
        elements=sample["element"].tolist(),
    )
    assert len(sites(magnesia, free)) == len(sample)
    with pytest.raises(InvalidParameter, match="in each layer"):
        sites(magnesia, with_atoms(free, keep))
    only = with_atoms(free, free["element"] == "O")
    with pytest.raises(InvalidParameter, match="has no Mg of the crystal"):
        sites(magnesia, only)
    assert len(sites(magnesia, with_atoms(free, np.zeros(len(free), bool)))) == 0
    # an atom far from any site, and one element for another
    away = np.array(sample["positions"])
    away[7] += [1.05, 1.05, 0]
    moved = mp.System(away, sample.box, elements=sample["element"].tolist())
    with pytest.raises(InvalidParameter, match="1 atoms of the sample lie more than"):
        sites(magnesia, moved)
    with pytest.raises(InvalidParameter, match="has no Ca, Ni"):
        sites(magnesia, mp.System(away[:2], sample.box, elements=["Ni", "Ca"]))


def test_refused(magnesia):
    crystal, field = magnesia.system, magnesia.density
    with pytest.raises(InvalidParameter, match="a System and a VolumetricField"):
        BondingPotential(crystal, field.values)
    with pytest.raises(MissingProperty, match="element"):
        BondingPotential(mp.System(crystal["positions"], crystal.box), field)
    with pytest.raises(InvalidParameter, match="box of the system"):
        BondingPotential(replicate(crystal, (2, 1, 1)), field)
    with pytest.raises(InvalidParameter, match="in e/Å"):
        BondingPotential(
            crystal, VolumetricField(values=field.values, box=field.box, unit="eV")
        )
    with pytest.raises(InvalidParameter, match="its integral is 7.4"):
        BondingPotential(
            crystal,
            VolumetricField(values=field.values + 0.1, box=field.box, unit="e/Å^3"),
        )
    with pytest.raises(InvalidParameter, match="right-handed"):
        BondingPotential(crystal, field, orientation=[[1, 0, 0], [0, 1, 0], [0, 0, -1]])
    for indices, text in (
        ([(1, 0)], "integers"),
        ([(0.5, 0, 0)], "integers"),
        ([(1, 1, 1), (0, 0, 0)], "mean potential"),
        ([(18, 0, 0)], "beyond the waves"),
    ):
        with pytest.raises(InvalidParameter, match=text):
            magnesia.structure_factors(indices)
