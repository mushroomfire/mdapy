# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import pytest

import mdapy
from mdapy.errors import InvalidParameter, MissingProperty
from mdapy.interop import from_pymatgen, to_pymatgen

pytest.importorskip("pymatgen.core")
from pymatgen.core import Lattice, Molecule, Species, Structure  # noqa: E402
from pymatgen.io.vasp import Poscar  # noqa: E402


def alloy(seed=0, pbc=True):
    rng = np.random.default_rng(seed)
    matrix = np.array([[7.0, 0.0, 0.0], [1.0, 7.5, 0.0], [0.5, 0.8, 8.0]])
    origin = np.array([1.0, -2.0, 0.5])
    n = 12
    system = mdapy.System(
        rng.random((n, 3)) @ matrix + origin,
        mdapy.Box(matrix, origin=origin, pbc=pbc),
        elements=["Cu", "Ni", "Al"] * 4,
    )
    return system.with_columns(
        velocities=rng.normal(size=(n, 3)),
        # none, x, x and y, or all: as many lattice vectors span the same
        movable=np.arange(3) < rng.integers(0, 4, (n, 1)),
        charge=rng.normal(size=n),
    ).with_info(energy=-12.5, config_type="random")


def test_round_trip():
    system = alloy(pbc=[True, True, False])
    structure = to_pymatgen(system)
    assert structure.lattice.pbc == (True, True, False)
    back = from_pymatgen(structure)
    assert back.box.pbc.tolist() == [True, True, False]
    np.testing.assert_allclose(back.box.matrix, system.box.matrix)
    # pymatgen has no origin: the positions start from the corner of the box
    np.testing.assert_allclose(
        back["positions"], system["positions"] - system.box.origin, atol=1e-12
    )
    assert back.table["element"].to_list() == system.table["element"].to_list()
    for name in ("velocities", "movable", "charge"):
        np.testing.assert_allclose(
            back.table[name].to_numpy(), system.table[name].to_numpy(), err_msg=name
        )
    assert dict(back.info) == dict(system.info)


def test_velocities_in_the_units_of_pymatgen():
    system = alloy()
    structure = to_pymatgen(system)
    np.testing.assert_allclose(
        structure.site_properties["velocities"],
        system.table["velocities"].to_numpy() / 1000,  # Å/ps to Å/fs
    )
    np.testing.assert_array_equal(
        structure.site_properties["selective_dynamics"],
        system.table["movable"].to_numpy(),
    )


def test_selective_dynamics_is_of_the_lattice_vectors(tmp_path):
    """The same movable whether MDAPY reads a POSCAR or pymatgen does for it."""
    box = mdapy.Box([[0.0, 0, 4], [5, 0, 0], [1, 6, 0]])  # a along z
    movable = [[False, False, True], [True, True, False]]
    slab = mdapy.System([[0.5, 1, 1], [2, 3, 3]], box, elements="Cu")
    slab = slab.with_columns(movable=movable)
    structure = to_pymatgen(slab)
    flags = np.array(structure.site_properties["selective_dynamics"]).tolist()
    assert flags == [[True, False, False], [False, True, True]]
    assert from_pymatgen(structure)["movable"].tolist() == movable
    mdapy.io.write(tmp_path / "POSCAR", slab)
    theirs = Structure.from_file(tmp_path / "POSCAR")
    assert from_pymatgen(theirs)["movable"].tolist() == movable
    water = Molecule(["H", "H"], [[0, 0, 0], [0.74, 0, 0]])
    water.add_site_property("selective_dynamics", flags)
    assert from_pymatgen(water)["movable"].tolist() == flags  # without a lattice


def test_pymatgen_writes_what_mdapy_reads(tmp_path):
    system = alloy(seed=1)
    Poscar(to_pymatgen(system)).write_file(tmp_path / "POSCAR")
    read = mdapy.io.read(tmp_path / "POSCAR")
    np.testing.assert_allclose(
        read["positions"], system["positions"] - system.box.origin, atol=1e-6
    )
    assert read.table["element"].to_list() == system.table["element"].to_list()
    np.testing.assert_array_equal(
        read.table["movable"].to_numpy(), system.table["movable"].to_numpy()
    )
    np.testing.assert_allclose(
        read.table["velocities"].to_numpy(),
        system.table["velocities"].to_numpy(),
        atol=1e-6,
    )


def test_mdapy_writes_what_pymatgen_reads(tmp_path):
    system = alloy(seed=2)
    mdapy.io.write(tmp_path / "POSCAR", system)
    # a POSCAR holds the atoms of each element together
    elements = system.table["element"].to_list()
    system = system.gather(
        np.argsort([elements.index(e) for e in elements], kind="stable")
    )
    structure = Structure.from_file(tmp_path / "POSCAR")
    back = from_pymatgen(structure)
    np.testing.assert_allclose(back.box.matrix, system.box.matrix, atol=1e-10)
    np.testing.assert_allclose(
        back["positions"], system["positions"] - system.box.origin, atol=1e-8
    )
    assert back.table["element"].to_list() == system.table["element"].to_list()
    np.testing.assert_array_equal(
        back.table["movable"].to_numpy(), system.table["movable"].to_numpy()
    )


def test_a_molecule():
    water = Molecule(["O", "H", "H"], [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    system = from_pymatgen(water)
    assert not system.box.pbc.any()
    assert system.table["element"].to_list() == ["O", "H", "H"]
    np.testing.assert_allclose(system["positions"], water.cart_coords)


def test_errors():
    with pytest.raises(MissingProperty, match="element"):
        to_pymatgen(mdapy.System([[0.0, 0.0, 0.0]], mdapy.Box(3.0)))
    disordered = Structure(Lattice.cubic(3.6), [{"Cu": 0.5, "Ni": 0.5}], [[0, 0, 0]])
    with pytest.raises(InvalidParameter, match="more than one element"):
        from_pymatgen(disordered)


def test_only_numeric_columns_become_site_properties():
    plain = mdapy.System([[0.0, 0, 0], [1.8, 1.8, 0]], mdapy.Box(3.6), elements="Cu")
    structure = to_pymatgen(plain.with_columns(type_label=["a", "b"]))
    assert structure.site_properties == {}
    structure.add_site_property("label", ["x", "y"])
    structure.add_site_property("magmom", [0.5, -0.5])
    back = from_pymatgen(structure)
    assert back.table.columns == ["positions", "element", "magmom", "magmoms"]


def pair(species, **properties):
    return Structure(
        Lattice.cubic(3), species, [[0, 0, 0], [0.5] * 3], site_properties=properties
    )


def test_moments():
    """The column magmoms, from the site property or the spins."""
    along_z = [[0, 0, 5.0], [0, 0, -4.0]]
    system = from_pymatgen(pair(["Fe", "Fe"], magmom=[5.0, -4.0]))
    np.testing.assert_array_equal(system["magmoms"], along_z)
    np.testing.assert_array_equal(system["magmom"], [5.0, -4.0])
    spins = [Species("Fe", 3, spin=5), Species("Fe", 2, spin=-4)]
    np.testing.assert_array_equal(from_pymatgen(pair(spins))["magmoms"], along_z)
    oxide = from_pymatgen(pair([Species("Fe", 2, spin=4), Species("O", -2)]))
    np.testing.assert_array_equal(oxide["magmoms"], [[0, 0, 4.0], [0, 0, 0]])
    vectors = [[1.0, 2.0, 3.0], [0.0, 1.0, 0.0]]
    given = from_pymatgen(pair(spins, magmoms=vectors, magmom=[1.0, 1.0]))
    np.testing.assert_array_equal(given["magmoms"], vectors)
    assert "magmoms" not in from_pymatgen(pair(["Fe", "Fe"])).table.columns


@pytest.mark.parametrize("values", [[1.0, None], [[0, 0, 1.0], None]])
def test_a_property_of_some_sites_is_left_out_with_a_warning(values):
    with pytest.warns(UserWarning, match="site property 'magmom' .* left out"):
        system = from_pymatgen(pair(["Fe", "Fe"], magmom=values))
    assert system.table.columns == ["positions", "element"]


def test_heavy_hydrogen_keeps_its_mass():
    system = from_pymatgen(pair(["D", "O"]))
    assert system["element"].tolist() == ["H", "O"]
    np.testing.assert_allclose(system["mass"], [2.01355, 15.999], atol=1e-3)
    ions = from_pymatgen(pair([Species("D", 1), "H"]))
    np.testing.assert_allclose(ions["mass"], [2.01355, 1.008], atol=1e-3)
    given = from_pymatgen(pair(["D", "O"], mass=[2.0, 16.0]))
    np.testing.assert_array_equal(given["mass"], [2.0, 16.0])
