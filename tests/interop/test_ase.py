# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import pytest

import mdapy
from mdapy.errors import InvalidParameter
from mdapy.interop import from_ase, to_ase

ase = pytest.importorskip("ase")
from ase.calculators.singlepoint import SinglePointCalculator  # noqa: E402
from ase.constraints import FixAtoms, FixBondLength, FixCartesian  # noqa: E402

# ASE itself sets array shapes, which NumPy 2.5 deprecates.


def sample():
    rng = np.random.default_rng(0)
    box = mdapy.Box(
        [[8.0, 0, 0], [1.0, 7.0, 0], [0.5, -0.5, 9.0]],
        origin=[1.0, 2.0, -3.0],
        pbc=(True, False, True),
    )
    n = 6
    return (
        mdapy.System(
            rng.uniform(0, 5, size=(n, 3)),
            box,
            elements=["Cu", "Ni", "O", "H", "Cu", "Ni"],
        )
        .with_columns(
            mass=rng.uniform(1, 60, n),
            velocities=rng.normal(size=(n, 3)),
            charge=rng.normal(size=n),
            movable=np.array([[True] * 3, [False] * 3, [True, False, True]] * 2),
            forces=rng.normal(size=(n, 3)),
            weight=rng.uniform(size=n),
            flags=rng.integers(0, 5, size=(n, 3)).astype(np.int32),
            type_label=["a", "b", "c", "d", "e", "f"],
        )
        .with_info(energy=-12.5, stress=np.diag([1.0, 2.0, 3.0]) + 0.5, label="sample")
    )


def test_round_trip():
    system = sample()
    atoms = to_ase(system)
    back = from_ase(atoms)
    for name in ("positions", "mass", "velocities", "charge", "forces", "weight"):
        np.testing.assert_allclose(
            back.table[name].to_numpy(), system.table[name].to_numpy(), rtol=1e-14
        )
    np.testing.assert_array_equal(
        back.table["movable"].to_numpy(), system.table["movable"].to_numpy()
    )
    np.testing.assert_array_equal(
        back.table["flags"].to_numpy(), system.table["flags"].to_numpy()
    )
    assert back.table["element"].to_list() == system.table["element"].to_list()
    np.testing.assert_array_equal(back.box.matrix, system.box.matrix)
    np.testing.assert_array_equal(back.box.origin, system.box.origin)
    np.testing.assert_array_equal(back.box.pbc, system.box.pbc)
    assert back.info["energy"] == -12.5 and back.info["label"] == "sample"
    np.testing.assert_allclose(back.info["stress"], system.info["stress"], rtol=1e-14)
    assert "type_label" not in back.table.columns  # strings stay behind


def test_what_ase_sees():
    system = sample()
    atoms = to_ase(system)
    assert atoms.get_chemical_symbols() == ["Cu", "Ni", "O", "H", "Cu", "Ni"]
    # ASE velocities are in Å per its unit of time, sqrt(amu Å^2 / eV)
    unit = np.sqrt(mdapy.units.AMU_A2_PER_PS2_TO_EV)
    np.testing.assert_allclose(
        atoms.get_velocities(), system.table["velocities"].to_numpy() * unit
    )
    kinetic = (
        0.5
        * np.sum(
            system.table["mass"].to_numpy()[:, None]
            * system.table["velocities"].to_numpy() ** 2
        )
        * mdapy.units.AMU_A2_PER_PS2_TO_EV
    )
    assert atoms.get_kinetic_energy() == pytest.approx(kinetic, rel=1e-13)
    assert atoms.get_potential_energy() == -12.5
    # ASE stress in eV/Å^3, Voigt order xx yy zz yz xz xy
    np.testing.assert_allclose(
        atoms.get_stress() * mdapy.units.EV_PER_A3_TO_GPA,
        [1.5, 2.5, 3.5, 0.5, 0.5, 0.5],
    )
    fixed = atoms.constraints[0]
    assert isinstance(fixed, FixAtoms) and list(fixed.index) == [1, 4]
    np.testing.assert_allclose(atoms.get_celldisp().ravel(), [1.0, 2.0, -3.0])
    assert atoms.info["label"] == "sample" and "energy" not in atoms.info


def test_virial_becomes_stress():
    system = sample().with_info(stress=None, virial=np.eye(3) * 2.0)
    atoms = to_ase(system)
    np.testing.assert_allclose(
        atoms.get_stress()[:3], -2.0 / system.box.volume, rtol=1e-14
    )


def test_atoms_made_by_ase():
    atoms = ase.Atoms(
        "Cu2", positions=[[0, 0, 0], [1.8, 1.8, 0]], cell=[3.6] * 3, pbc=True
    )
    system = from_ase(atoms)
    assert system.table.columns == ["positions", "element"]
    assert system.info == {}
    atoms.set_constraint([FixCartesian(0, mask=[True, False, True]), FixAtoms([1])])
    atoms.calc = SinglePointCalculator(atoms, energy=1.0, stress=np.eye(3) * 0.01)
    system = from_ase(atoms)
    np.testing.assert_array_equal(
        system.table["movable"].to_numpy(), [[False, True, False], [False] * 3]
    )
    np.testing.assert_allclose(
        system.info["stress"], np.eye(3) * 0.01 * mdapy.units.EV_PER_A3_TO_GPA
    )
    plain = mdapy.System([[0.0, 0, 0]], mdapy.Box(3.0))
    assert to_ase(plain).get_chemical_symbols() == ["X"]
    atoms.set_constraint(FixBondLength(0, 1))
    with pytest.raises(InvalidParameter, match="FixBondLengths has no equivalent"):
        from_ase(atoms)


def test_atoms_without_a_full_cell():
    """A molecule, an empty Atoms, a slab and a wire whose open directions
    have cell vectors of zero: open boxes that hold the atoms."""
    import ase
    import ase.build

    molecule = from_ase(ase.build.molecule("H2O"))
    assert molecule.box.pbc.tolist() == [False] * 3
    fractions = molecule.box.to_fractional(molecule["positions"])
    assert np.all((fractions > 0) & (fractions < 1))
    assert len(from_ase(ase.Atoms())) == 0
    slab = from_ase(ase.build.fcc111("Cu", (2, 2, 3)))
    assert slab.box.pbc.tolist() == [True, True, False]
    np.testing.assert_allclose(
        slab.box.matrix[:2], ase.build.fcc111("Cu", (2, 2, 3)).cell[:2]
    )
    np.testing.assert_allclose(
        slab.box.matrix[2], [0.0, 0.0, 2 * 2.0842344697034 + 2.0]
    )
    z = slab.box.to_fractional(slab["positions"])[:, 2]
    assert z.min() > 0 and z.max() < 1
    wire = ase.Atoms(
        "Cu2",
        positions=[[0, 0, 0], [0, 0, 2.5]],
        cell=[0, 0, 2.5],
        pbc=[False, False, True],
    )
    line = from_ase(wire)
    assert line.box.pbc.tolist() == [False, False, True]
    assert np.linalg.det(line.box.matrix) > 0
    with pytest.raises(InvalidParameter, match="periodic along a cell vector of zero"):
        from_ase(ase.Atoms("Cu", pbc=True))


def test_results_that_are_no_longer_those_of_the_atoms():
    """Only the results that belong to the atoms as they are now, as ASE
    judges them, and nothing of the calculator changes by asking."""
    from ase.build import bulk
    from ase.calculators.emt import EMT

    atoms = bulk("Cu", cubic=True)
    atoms.rattle(0.05, seed=1)
    atoms.calc = EMT()
    energy, forces = atoms.get_potential_energy(), atoms.get_forces()
    fresh = from_ase(atoms)
    assert fresh.info["energy"] == energy
    np.testing.assert_array_equal(fresh["forces"], forces)
    moved = atoms.copy()
    moved.calc = atoms.calc  # shared by two structures
    moved.rattle(0.3, seed=2)
    for stale in (moved, bulk("Cu", cubic=True)):
        stale.calc = atoms.calc
        system = from_ase(stale)
        assert system.info == {} and "forces" not in system.table.columns
    assert from_ase(atoms).info["energy"] == energy  # the results are still there
    atoms.calc = EMT()  # nothing computed yet
    assert from_ase(atoms).info == {}


def test_results_of_calculators_that_are_not_ase_s_own():
    """The least that ASE asks of a calculator: calculation_required."""

    class Bare:
        def __init__(self, atoms, results):
            self.of, self.results = atoms.copy(), results

        def calculation_required(self, atoms, properties):
            return atoms != self.of or not set(properties) <= set(self.results)

    atoms = ase.Atoms("Cu2", positions=[[0, 0, 0], [0, 0, 2.5]], cell=[9] * 3)
    atoms.calc = Bare(atoms, {"energy": 2.0, "stress": None})
    assert from_ase(atoms).info == {"energy": 2.0}
    atoms.positions[0] = 1.0
    assert from_ase(atoms).info == {}
    atoms.calc = object()  # of no results at all
    assert from_ase(atoms).info == {}


def test_the_energy_that_the_forces_derive_from():
    atoms = ase.Atoms("Cu2", positions=[[0, 0, 0], [0, 0, 2.5]], cell=[9] * 3)
    given = {"energy": 1.0, "free_energy": 0.9}
    atoms.calc = SinglePointCalculator(atoms, **given)
    assert from_ase(atoms).info["energy"] == 1.0
    atoms.calc = SinglePointCalculator(atoms, **given, forces=np.zeros((2, 3)))
    assert from_ase(atoms).info["energy"] == 0.9
    atoms.calc = SinglePointCalculator(atoms, energy=1.0, forces=np.zeros((2, 3)))
    assert from_ase(atoms).info["energy"] == 1.0


def test_moments():
    """The column magmoms of MDAPY's magnetic models: the moments given as an
    array of that name, else those of the calculator, else the initial ones."""
    from mdapy.calculators import SpinHamiltonian

    atoms = ase.Atoms("Fe2", positions=[[0, 0, 0], [0, 0, 2.5]], cell=[9] * 3, pbc=True)
    assert "magmoms" not in from_ase(atoms).table.columns
    atoms.set_initial_magnetic_moments([2.0, -1.0])
    system = from_ase(atoms)
    np.testing.assert_array_equal(system["magmoms"], [[0, 0, 2.0], [0, 0, -1.0]])
    np.testing.assert_array_equal(system["initial_magmoms"], [2.0, -1.0])
    model = SpinHamiltonian((0.02, 0.1, 2.5), 3.5)
    turned = system.with_columns(magmoms=[[0, 0, 2.0], [0, 0, 1.0]])
    assert model.compute(system).energy != model.compute(turned).energy
    atoms.calc = SinglePointCalculator(atoms, magmoms=[2.2, -1.1])
    np.testing.assert_array_equal(
        from_ase(atoms)["magmoms"], [[0, 0, 2.2], [0, 0, -1.1]]
    )
    vectors = np.arange(6.0).reshape(2, 3)
    atoms.set_initial_magnetic_moments(None)
    atoms.set_initial_magnetic_moments(vectors)  # the results are of others now
    np.testing.assert_array_equal(from_ase(atoms)["magmoms"], vectors)
    atoms.set_array("magmoms", 2 * vectors)
    np.testing.assert_array_equal(from_ase(atoms)["magmoms"], 2 * vectors)
    atoms.calc = SinglePointCalculator(atoms, magmoms=[2.2, -1.1])
    np.testing.assert_array_equal(  # calculated from the array: newer
        from_ase(atoms)["magmoms"], [[0, 0, 2.2], [0, 0, -1.1]]
    )


@pytest.mark.parametrize(
    "moments, initial",
    [
        ([[0, 0, 2.0], [0, 0, -1.0]], [2.0, -1.0]),
        ([[0, 0, 2.0], [0, 0.5, -1.0]], [[0, 0, 2.0], [0, 0.5, -1.0]]),
        ([2.0, -1.0], [2.0, -1.0]),
    ],
)
def test_moments_become_the_initial_ones_of_ase(moments, initial):
    system = mdapy.System([[0.0, 0, 0], [0, 0, 2.5]], mdapy.Box(9.0), elements="Fe")
    assert not to_ase(system).has("initial_magmoms")
    system = system.with_columns(magmoms=moments)
    atoms = to_ase(system)
    np.testing.assert_array_equal(atoms.get_initial_magnetic_moments(), initial)
    back = from_ase(atoms)
    assert back.table.columns == system.table.columns
    np.testing.assert_array_equal(back["magmoms"], moments)
    # moments of the system win over initial ones it still holds, of any shape
    atoms = to_ase(system.with_columns(initial_magmoms=[[1.0, 1, 1]] * 2))
    np.testing.assert_array_equal(atoms.get_initial_magnetic_moments(), initial)
