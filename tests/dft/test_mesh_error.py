# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""ElectronicStructure.mesh_error: against the energy of two fields where the
density hardly changes with the mesh; its irreducible k-points against the
whole meshes, filled by NumPy, for every kind of field that it takes; the names
that went with the model it had; and what it refuses."""

import math

import numpy as np
import pytest

from mdapy import Box, System
from mdapy.calculators import DFT
from mdapy.errors import InvalidParameter
from mdapy.properties.electronic import MeshError, electronic_structure

from dft import espresso, gpu

FCC = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]) * 4.05 / 2
BCC = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]) * 2.83 / 2
SIGMA = 0.2  # eV


def test_the_names_of_the_model():
    error = MeshError(0.25, np.array([4, 4, 4]), np.array([8, 8, 8]))
    with pytest.warns(DeprecationWarning, match="uncertainty is deprecated"):
        assert math.isnan(error.uncertainty)
    with pytest.warns(DeprecationWarning, match="corrections is deprecated"):
        assert error.corrections.tolist() == [0.25, 0.25]
    with pytest.warns(DeprecationWarning, match="ranks is deprecated"):
        assert error.ranks.tolist() == [0, 0]
    assert not error.denser.flags.writeable


def aluminium(count, **options):
    gpu.device()
    options = {"tolerance": 1e-8, **options}
    dft = DFT(544.0, kpoints=(count,) * 3, smearing="gaussian", sigma=SIGMA,
              pseudopotentials={"Al": espresso.pseudo("Al_std.upf")}, **options)  # fmt: skip
    return System(np.zeros((1, 3)), Box(FCC), elements=["Al"]), dft


def test_aluminium_against_two_fields():
    system, dft = aluminium(8)
    structure = electronic_structure(system, dft)
    error = structure.mesh_error()
    assert error.mesh.tolist() == [8, 8, 8] and error.denser.tolist() == [16, 16, 16]
    energies = [aluminium(n)[1].compute(system, ("energy",)).energy for n in (8, 16)]
    change = energies[1] - energies[0]
    print(f"\naluminium: {error.correction * 1e3:.4f} of {change * 1e3:.4f} meV")
    assert abs(change) > 5e-3
    assert error.correction == pytest.approx(change, abs=5e-5)


def whole(structure, count, electrons, most):
    """The band free energy per cell of every k-point of a mesh through Gamma,
    eV, filled with a Gaussian smearing in NumPy."""
    k = np.array(list(np.ndindex(count, count, count))) / count
    e = (structure.energies(k, bands=structure.bands) + structure.fermi).ravel()
    weight = most / count**3
    low, high = e.min() - 5.0, e.max() + 5.0
    for _ in range(80):
        level = 0.5 * (low + high)
        f = np.array([0.5 * math.erfc(x) for x in (e - level) / SIGMA])
        low, high = (level, high) if weight * f.sum() < electrons else (low, level)
    x = (e - level) / SIGMA
    smeared = -0.5 * SIGMA / math.sqrt(math.pi) * np.exp(-x * x)
    return weight * (f * e + smeared).sum()


IRON = System(np.zeros((1, 3)), Box(BCC), elements=["Fe"])
US = "pslibrary/Fe.pbe-spn-rrkjus_psl.1.0.0.UPF"
FR = "pd-fr/Fe-sp_r.upf"
SLAB = System([[0.0, 0.0, 4.0], [1.45, 1.45, 5.6]], Box(np.diag([2.9, 2.9, 12.0])),
              elements=["Al", "Si"])  # fmt: skip
CASES = {
    "ultrasoft with spin": (IRON, {"Fe": US}, 16, dict(magmoms=[2.5])),
    "hubbard": (IRON, {"Fe": "Fe_std.upf"}, 16, dict(magmoms=[2.5], hubbard={"Fe": ("3d", 2.0)})),
    "noncollinear": (IRON, {"Fe": "Fe_std.upf"}, 16, dict(magmoms=[[1.5, 0.0, 2.0]])),
    "spin-orbit": (IRON, {"Fe": FR}, 16, dict(magmoms=[[0.0, 0.0, 2.5]], spin_orbit=True)),
    "spin-orbit without moments": (IRON, {"Fe": FR}, 16, dict(spin_orbit=True)),
    "one species ultrasoft, a dipole": (
        SLAB, {"Al": "pslibrary/Al.pbe-n-rrkjus_psl.1.0.0.UPF", "Si": "Si_std.upf"}, 7,
        dict(dipole_correction="z")),
    "r2scan": (System(np.zeros((1, 3)), Box(FCC), elements=["Al"]), {"Al": "Al_std.upf"}, 3,
               dict(functional="r2scan")),
}  # fmt: skip


@pytest.mark.filterwarnings("ignore:the pseudopotential of Al has a core charge")
@pytest.mark.parametrize("case", CASES)
def test_the_irreducible_mesh_against_the_whole_one(case):
    gpu.device()
    system, files, electrons, options = CASES[case]
    dft = DFT(450.0, kpoints=(3, 3, 3), smearing="gaussian", sigma=SIGMA, tolerance=1e-7,
              pseudopotentials={e: espresso.pseudo(f) for e, f in files.items()}, **options)  # fmt: skip
    structure = electronic_structure(system, dft)
    found = structure.mesh_error().correction
    most = 1.0 if len(np.atleast_1d(options.get("magmoms", ()))) or "spin_orbit" in options else 2.0  # fmt: skip
    free = [
        whole(structure, n, electrons, most) / len(system["positions"]) for n in (3, 6)
    ]
    print(
        f"\n{case}: {found * 1e3:.4f} meV, whole meshes {(free[1] - free[0]) * 1e3:.4f}"
    )
    assert abs(found) > 1e-3
    assert found == pytest.approx(free[1] - free[0], abs=1e-6)


def test_a_charge_and_no_symmetry():
    """Fewer electrons, on the whole mesh but for k and -k."""
    system, dft = aluminium(3, charge=0.5, symmetry=False)
    structure = electronic_structure(system, dft)
    free = [whole(structure, n, 2.5, 2.0) for n in (3, 9)]
    error = structure.mesh_error(3)
    assert error.denser.tolist() == [9, 9, 9]
    assert error.correction == pytest.approx(free[1] - free[0], abs=1e-6)


def test_what_it_refuses():
    system, dft = aluminium(3, tolerance=1e-5)
    structure = electronic_structure(system, dft)
    for fold in (1, 2.0, True):
        with pytest.raises(InvalidParameter, match="fold must be"):
            structure.mesh_error(fold)
