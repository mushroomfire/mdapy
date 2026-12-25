# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The symmetry of a crystal whose atoms of one element have other magnetic
moments or masses: the results are those without symmetry."""

from types import SimpleNamespace

import numpy as np
import pytest

from mdapy.analysis import WaveVectors
from mdapy.analysis._symmetry import _rotations, _symmetry, _with_moments
from mdapy.build import build_crystal
from mdapy.calculators import DFT, EAM, Calculator, Overlay, SpinHamiltonian
from mdapy.errors import InvalidParameter
from mdapy.properties.elastic import elastic_constants, thermal_elastic_constants
from mdapy.properties.phonons import (
    displaced_supercells,
    force_constants,
    phonons,
    phonons_from_frames,
    primitive_cell,
)
from mdapy.properties.thermodynamics import quasi_harmonic
from mdapy.properties.transport import thermal_conductivity
from mdapy.transform import replicate

from calculators.eam_files import write_setfl

Q = np.array([[0.1, 0.2, 0.3], [0.5, 0.0, 0.0], [0.0, 0.0, 0.5]])


def layers(system):
    """1 and -1 of the atoms of alternate layers along z."""
    return 1.0 - 2.0 * (np.rint(system["positions"][:, 2] / 1.79).astype(int) % 2)


@pytest.fixture(scope="module")
def iron():
    """fcc iron, whose moments couple by a distance-dependent exchange."""
    return build_crystal("fcc", 3.58, elements="Fe"), Overlay(
        [EAM.zhou(["Fe"]), SpinHamiltonian((0.05, 0.1, 2.5), 4.5)]
    )


class Held(Calculator):
    """Iron with collinear moments that the calculator holds, as DFT does."""

    implemented = frozenset({"energy", "forces", "virial"})

    def __init__(self, inner):
        self.inner, self.cutoff, self.elements = inner, inner.cutoff, inner.elements
        self.device, self.precision = inner.device, inner.precision

    def _first_moments(self, system):
        return 2.0 * layers(system)

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        # the strains and displacements are small: the layers stay as they are
        moments = np.outer(self._first_moments(system), [0.0, 0.0, 1.0])
        return self.inner.compute(system.with_columns(magmoms=moments), properties)


@pytest.mark.parametrize("held", [False, True])
def test_layers_of_opposite_moments(iron, held):
    """An antiferromagnet of layers is tetragonal, not cubic."""
    crystal, calculator = iron
    if held:
        calculator = Held(calculator)
    else:
        vectors = 2.0 * np.outer(layers(crystal), [0.0, 0.0, 1.0])
        crystal = crystal.with_columns(magmoms=vectors)
    found, plain = (
        elastic_constants(crystal, calculator, relax=False, symmetry=s).constants
        for s in (None, False)
    )
    np.testing.assert_allclose(found, plain, atol=1e-5)
    assert found[0, 0] - found[2, 2] > 20 and found[5, 5] - found[3, 3] > 5  # GPa
    found, plain = (
        phonons(crystal, calculator, supercell=2, symmetry=s) for s in (None, False)
    )
    np.testing.assert_allclose(found.frequencies(Q), plain.frequencies(Q), atol=1e-6)
    np.testing.assert_allclose(
        found.group_velocities(Q), plain.group_velocities(Q, symmetry=False), atol=1e-6
    )
    # the phonons keep the moments of the cell, which their symmetry needs
    assert abs(found.cell["magmoms"]).sum() == 8.0


def test_operations_that_keep_the_moments(iron):
    crystal = iron[0]
    signs = layers(crystal)

    def count(moments):
        return len(_symmetry(crystal.with_columns(magmoms=moments), True).rotations)

    every = len(_symmetry(crystal, True).rotations)
    assert every == 192
    # numbers: cubic with one moment, noise below 1e-4 included, tetragonal in layers
    assert count(np.zeros(4)) == count(np.full(4, 2.0)) == every
    assert count(2.0 + 1e-7 * signs) == every
    assert count(2.0 * signs) == 32  # 16 rotations and the centring of the layers
    # vectors: the translations between equal moments alone
    along = np.array([0.0, 0.0, 2.0])
    assert count(np.zeros((4, 3))) == every
    assert count(np.tile(along, (4, 1))) == 4
    assert count(np.outer(signs, along)) == 2
    for moments, rotations in [(2.0 * signs, 16), (np.outer(signs, along), 1)]:
        cell = crystal.with_columns(magmoms=moments)
        assert len(_rotations(cell, True)) == rotations


def test_the_primitive_cell_keeps_the_moments(iron):
    crystal = iron[0]
    signs = layers(crystal)
    assert len(primitive_cell(crystal.with_columns(magmoms=np.full(4, 2.0)))) == 1
    for moments in (2.0 * signs, np.outer(signs, [2.0, 0.0, 0.0])):
        cell = primitive_cell(crystal.with_columns(magmoms=moments))
        assert len(cell) == 2
        assert cell["magmoms"].sum() == 0
    # a named path follows the lattice of the atoms
    found = phonons(crystal.with_columns(magmoms=2.0 * signs), EAM.zhou(["Fe"]), supercell=1)  # fmt: skip
    assert found.band_structure("fcc", points=3).frequencies.shape[1] == 12


def test_force_constants_from_frames_keep_the_moments(iron):
    """The displaced supercells of a cell with moments, and what their forces
    give, exactly and fitted."""
    crystal, calculator = iron
    crystal = crystal.with_columns(
        magmoms=2.0 * np.outer(layers(crystal), [0.0, 0.0, 1.0])
    )
    expected = phonons(crystal, calculator, supercell=2, symmetry=False)

    def frames(**options):
        made = displaced_supercells(crystal, supercell=2, **options)
        return [f.with_columns(forces=calculator.compute(f).forces) for f in made]

    found = force_constants(crystal, frames()).phonons()
    np.testing.assert_allclose(found.frequencies(Q), expected.frequencies(Q), atol=1e-6)
    fitted = phonons_from_frames(
        crystal, frames(method="random", count=20, seed=1), supercell=2
    )
    np.testing.assert_allclose(
        fitted.frequencies(Q), expected.frequencies(Q), atol=0.02
    )


@pytest.fixture(scope="module")
def isotopes(iron):
    """fcc copper with layers of two masses along z."""
    cell = build_crystal("fcc", 3.615, elements="Cu")
    masses = np.where(cell["positions"][:, 2] < 0.1, 63.0, 30.0)
    return cell.with_columns(mass=masses), EAM.zhou(["Cu"])


def test_group_velocities_of_layers_of_two_masses(isotopes):
    """The slopes of the frequencies, as finite differences give them; the
    force constants keep the symmetry of the cube."""
    cell, potential = isotopes
    found = phonons(cell, potential, supercell=2)
    plain = phonons(cell, potential, supercell=2, symmetry=False)
    q = np.array([0.2, 0.1, 0.2])
    np.testing.assert_allclose(found.frequencies(q), plain.frequencies(q), atol=1e-8)
    step, slopes = 1e-4, []  # 1/Å
    for axis in np.eye(3):
        dq = cell.box.matrix @ (step * axis) / (2 * np.pi)
        apart = found.frequencies(q + dq) - found.frequencies(q - dq)
        slopes.append(2 * np.pi * apart / (2 * step))
    np.testing.assert_allclose(
        found.group_velocities(q), np.transpose(slopes), atol=2e-3
    )


def test_conductivity_of_layers_of_two_masses(isotopes):
    cell, potential = isotopes
    frames = displaced_supercells(
        cell, supercell=2, method="random", displacement=0.01, count=4, seed=3
    )
    frames = [f.with_columns(forces=potential.compute(f).forces) for f in frames]
    constants = force_constants(cell, frames, cutoff_third=2.8)
    found, plain = (
        thermal_conductivity(constants, [300.0], mesh=4, sigma=0.3, symmetry=s)
        for s in (None, False)
    )
    assert len(found.q) < len(plain.q)
    np.testing.assert_allclose(found.kappa, plain.kappa, atol=0.01)
    assert abs(plain.kappa[0, 0, 0] / plain.kappa[0, 2, 2] - 1) > 0.05


def test_thermal_elastic_constants_of_layers_of_two_masses(tmp_path):
    """The zero-point motion makes the cube tetragonal; without symmetry the
    same constants take a minute."""
    potential = EAM(write_setfl(tmp_path / "CuNi.eam.alloy"))
    cell = build_crystal("fcc", 3.29, elements="Cu")
    cell = cell.with_columns(mass=np.where(cell["positions"][:, 2] < 0.1, 63.0, 30.0))
    volumes, options = (0.98, 0.99, 1.0, 1.01, 1.02), {"supercell": 2, "mesh": 2}
    qha = quasi_harmonic(cell, potential, [10.0], volumes=volumes, **options)
    found = thermal_elastic_constants(qha, potential, **options).isothermal[0]
    assert found[0, 0] == pytest.approx(found[1, 1], abs=1e-4)
    assert found[2, 2] - found[0, 0] == pytest.approx(0.046, abs=0.01)  # GPa
    assert found[3, 3] - found[5, 5] == pytest.approx(0.014, abs=0.005)


def test_wave_vectors_of_layers_of_two_masses(isotopes):
    cell = isotopes[0]
    big = replicate(cell, 2)
    path = [[("Γ", [0, 0, 0]), ("X", [1, 0, 0])]]

    def related(crystal):
        waves = WaveVectors.path(big, crystal, path, symmetry=True)
        return waves.counts[1]

    # up to their sign: along x, y and z, and not along z
    assert related(cell.drop("mass")) == 3
    assert related(cell) == 2


def test_moments_that_dft_holds():
    """Numbers without spin-orbit coupling, vectors with it; those of a
    supercell where its copies repeat them."""
    cell = build_crystal("bcc", 2.87, elements="Fe")

    def held(system=cell, magmoms=None, spin_orbit=False):
        dft = DFT.__new__(DFT)  # which needs a GPU to start
        dft.magmoms, dft.spin_orbit = magmoms, spin_orbit
        together = SimpleNamespace(calculators=(EAM.zhou(["Fe"]), dft))
        for calculator in (dft, together):
            found = _with_moments(system, calculator)
        return found["magmoms"].tolist() if "magmoms" in found.table.columns else None

    assert held() is None
    assert held(magmoms={"Fe": 2.0}) == [2.0, 2.0]
    assert held(magmoms=[2.0, -2.0]) == [2.0, -2.0]
    assert held(magmoms=[2.0, -2.0] * 8) == [2.0, -2.0]
    assert held(magmoms=[2.0, -2.0], spin_orbit=True) == [[0, 0, 2.0], [0, 0, -2.0]]
    assert held(magmoms=[[1.0, 0, 0], [0, 1.0, 0]]) == [[1.0, 0, 0], [0, 1.0, 0]]
    along = {"Fe": (0.0, 0.0, 2.0)}
    assert held(magmoms=along) == [[0, 0, 2.0], [0, 0, 2.0]]
    assert held(cell.drop("element"), magmoms={"Fe": 2.0}) is None
    with pytest.raises(InvalidParameter, match="the magnetic order repeats"):
        held(magmoms=[2.0, -2.0, -2.0, 2.0])
    with pytest.raises(InvalidParameter, match="3 moments for 2 atoms"):
        held(magmoms=[2.0, -2.0, -2.0])
