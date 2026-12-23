# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The parameters of the calculator DFT, checked when it is made and before
the GPU part is loaded, so that a machine without one says what is wrong with
them: each refused with its message, and those that are right reaching the
loader, here an MDAPY without a GPU part on any machine."""

import numpy as np
import pytest

from mdapy.calculators import DFT
from mdapy.calculators._dft import scf
from mdapy.errors import InvalidParameter

from dft.test_loader import not_built_in

NO_GPU_PART = "the DFT runs in the GPU part of MDAPY, which is not installed"
RANGES = "tolerance > 0, max_iterations >= 1, 0 < mixing <= 1 and kerker >= 0"
EXCITED = {
    "excitation": {("down", 0): -1, ("down", 1): 1},
    "smearing": "fixed",
    "total_magnetization": 2.0,
}
HUBBARD = "hubbard maps an element to the label of a pseudo-orbital and U >= 0 in eV"


class Communicator:
    """What DFT asks of a communicator of mpi4py, of one process."""

    def Get_size(self):  # noqa: N802
        return 1

    def Get_rank(self):  # noqa: N802
        return 0

    def Allreduce(self, *args):  # noqa: N802
        raise AssertionError("not called when the calculator is made")


@pytest.fixture(autouse=True)
def without_gpu_part(monkeypatch):
    not_built_in(monkeypatch)


@pytest.mark.parametrize(
    ("options", "message"),
    [({"encut": 0.0}, "encut must be positive"), ({"encut": float("nan")}, "encut must be positive"),
     ({"smearing": "cold"}, r"smearing must be one of \['fixed', 'gaussian'"),
     ({"sigma": 0.0}, "sigma must be positive"), ({"sigma": -0.1, "smearing": "fermi-dirac"}, "sigma must be positive"),
     ({"tolerance": 0.0}, RANGES), ({"max_iterations": 0}, RANGES), ({"mixing": 0.0}, RANGES),
     ({"mixing": 1.01}, RANGES), ({"kerker": -0.1}, RANGES),
     ({"ecutrho": 2399.0}, "ecutrho must be at least 4 encut"),
     ({"kpoints": (2, 2)}, "kpoints must be three integers of at least 1"),
     ({"kpoints": (2.0, 2.0, 2.0)}, "kpoints must be three integers"),
     ({"kpoints": (2, 0, 2)}, "kpoints must be three integers"),
     ({"kspacing": 0.0}, "kspacing must be positive"),
     ({"hubbard": {"Fe": "3d"}}, HUBBARD), ({"hubbard": {"Fe": ("3d",)}}, HUBBARD),
     ({"hubbard": {"Fe": (2, 4.0)}}, HUBBARD), ({"hubbard": {"Fe": ("3d", -1.0)}}, HUBBARD),
     ({"moment_radius": 0.0}, "moment_radius must be positive"),
     ({"precision": "single"}, "precision must be 'double', 'mixed' or 'auto'"),
     ({"kernels": "cufft"}, "kernels must be 'mdapy' or 'vendor'"),
     ({"kernels": "auto"}, "kernels must be 'mdapy' or 'vendor'"),
     ({"preconditioner": "tf"}, "preconditioner must be 'kerker' or 'ldos'"),
     ({"magnetic_mixing": 0.0}, "magnetic_mixing must be positive"),
     ({"restart": "first_order"}, "restart must be False, True, 'atomic' or 'second_order'"),
     ({"gpu": -1}, "gpu must be at least 0"),
     ({"comm": object()}, "comm must be a communicator of mpi4py, not <object"),
     ({"basis_correction": "auto"}, "basis_correction must be True, False or a number, not 'auto'"),
     ({"basis_correction": float("nan")}, "basis_correction must be True, False or a number, not nan"),
     ({"basis_correction": None}, "basis_correction must be True, False or a number, not None"),
     ({"dipole_correction": True}, "dipole_correction is an axis, 0, 1, 2 or x, y, z, not True"),
     ({"dipole_correction": "w"}, "axis must be x, y, z or 0, 1, 2, not 'w'"),
     ({"dipole_correction": 3}, "axis must be x, y, z or 0, 1, 2, not 3"),
     ({"charge": "one"}, "charge is a number of elementary charges, not 'one'"),
     ({"charge": True}, "charge is a number of elementary charges, not True"),
     ({"charge": float("inf")}, "charge is a number of elementary charges, not inf"),
     ({"charge": None}, "charge is a number of elementary charges, not None"),
     ({"charge": -1, "dipole_correction": "z"}, "dipole_correction takes no charge"),
     ({"electron_temperature": 0.0}, "electron_temperature must be positive, in K, not 0.0"),
     ({"electron_temperature": float("nan")}, "electron_temperature must be positive"),
     ({"electron_temperature": True}, "electron_temperature must be positive"),
     ({"electron_temperature": [1e4]}, "electron_temperature must be positive"),
     ({"electron_temperature": 1.2e5}, "at most 116045 K, k_B T of 10 eV, not 120000 K"),
     ({"electron_temperature": 1e4, "smearing": "methfessel-paxton"}, "leave smearing and sigma out"),
     ({"functional": "hse", "smearing": "methfessel-paxton"}, "use 'gaussian', 'fermi-dirac'"),
     ({"electron_temperature": 1e4, "sigma": 0.2}, "leave smearing and sigma out"),
     ({"total_magnetization": float("nan")}, "total_magnetization must be a number of Bohr magnetons, not nan"),
     ({"total_magnetization": True}, "total_magnetization must be a number of Bohr magnetons, not True"),
     ({"total_magnetization": "2"}, "total_magnetization must be a number of Bohr magnetons, not '2'"),
     ({"total_magnetization": [1.0, 0.0]}, "total_magnetization must be a number of Bohr magnetons"),
     ({"total_magnetization": 1j}, "total_magnetization must be a number of Bohr magnetons, not 1j"),
     ({"total_magnetization": 1.0, "spin_orbit": True}, "total_magnetization takes none of spin_orbit: it counts"),
     ({"total_magnetization": 1.0, "spin_spiral": (0.1, 0.0, 0.0)}, "total_magnetization takes none of spin_spiral"),
     ({"total_magnetization": 1.0, "magmoms": [1.0], "constrain_moments": True},
      "total_magnetization takes none of constrain_moments: .* the moments of the atoms are then free"),
     ({"total_magnetization": 0.0, "magmoms": [1.0], "constrain_moments": "penalty", "relax_moments": True},
      "total_magnetization takes none of constrain_moments, relax_moments"),
     ({"total_magnetization": 1.0, "magmoms": [1.0], "relax_moments": True},
      "total_magnetization takes none of relax_moments"),
     ({"excitation": {("down", 0): -1, ("down", 1): 1}}, 'excitation takes smearing="fixed" and total_magnetization'),
     ({"excitation": {("down", 0): -1, ("down", 1): 1}, "smearing": "fixed"},
      'excitation takes smearing="fixed" and total_magnetization'),
     ({**EXCITED, "kpoints": (2, 1, 1)}, r"excitation takes one k-point, kpoints=\(1, 1, 1\), not \(2, 1, 1\)"),
     ({**EXCITED, "symmetry": True}, "excitation takes no symmetry=True"),
     ({**EXCITED, "basis_correction": True}, "excitation takes no basis_correction=True"),
     ({**EXCITED, "excitation": "homo"}, "excitation maps orbitals"),
     ({**EXCITED, "excitation": {("down", 0): -1}}, "add up to -1 electrons, not zero")],
)  # fmt: skip
def test_what_is_refused(tmp_path, options, message):
    options = {"encut": 600.0, "pseudopotentials": tmp_path, **options}
    with pytest.raises(InvalidParameter, match=message):
        DFT(options.pop("encut"), **options)


def test_the_pseudopotentials(tmp_path, monkeypatch):
    """By element, a folder, or the folder of MDAPY_PSEUDO_DIR; a file is not a
    folder, and without them there is nothing to read."""
    monkeypatch.delenv("MDAPY_PSEUDO_DIR", raising=False)
    with pytest.raises(InvalidParameter, match="give pseudopotentials, or set MDAPY_PSEUDO_DIR"):  # fmt: skip
        DFT(600.0)
    monkeypatch.setenv("MDAPY_PSEUDO_DIR", str(tmp_path / "none"))
    with pytest.raises(InvalidParameter, match="none is not a folder"):
        DFT(600.0)
    monkeypatch.setenv("MDAPY_PSEUDO_DIR", str(tmp_path))
    with pytest.raises(InvalidParameter, match=NO_GPU_PART):
        DFT(600.0)
    (tmp_path / "Fe.upf").write_text("")
    with pytest.raises(InvalidParameter, match="Fe.upf is not a folder"):
        DFT(600.0, pseudopotentials=tmp_path / "Fe.upf")
    # by element, files not read before they are needed
    with pytest.raises(InvalidParameter, match=NO_GPU_PART):
        DFT(600.0, pseudopotentials={"Fe": tmp_path / "Fe.upf", "Ni": "missing.upf"})


@pytest.mark.parametrize(
    "options",
    [{"smearing": "fixed", "sigma": 0.0}, {"ecutrho": 2400.0, "kpoints": np.array([4, 4, 1])},
     {"kpoints": [1, 1, 1], "kspacing": 0.5}, {"mixing": 1.0, "kerker": 0.0, "max_iterations": 1},
     {"magmoms": {"Fe": 2.5}, "magnetic_mixing": 1.6, "moment_radius": 1.2},
     {"hubbard": {"Fe": ("3d", 4.0), "Ni": ["3d", 0]}}, {"precision": "auto", "kernels": "vendor"},
     {"preconditioner": "ldos", "restart": "second_order"}, {"restart": True, "symmetry": False},
     {"gpu": 0, "comm": Communicator()}, {"comm": Communicator(), "bands": 12, "seed": 3},
     {"basis_correction": True}, {"basis_correction": 0.01},
     {"dipole_correction": "z"}, {"dipole_correction": 0},
     {"charge": -1}, {"charge": np.float64(0.25), "magmoms": {"C": 1.0}}, {"charge": 0, "dipole_correction": 2},
     {"electron_temperature": 20000.0}, {"electron_temperature": 300},
     {"electron_temperature": 1e4, "smearing": "fermi-dirac", "sigma": 1e4 * 8.617333262e-5},
     {"total_magnetization": 2.0}, {"total_magnetization": 0, "magmoms": [1.0, -1.0]},
     {"total_magnetization": -1.5, "magmoms": {"Fe": 2.5}, "hubbard": {"Fe": ("3d", 2.0)}},
     {"total_magnetization": np.float64(2.0), "smearing": "fixed", "functional": "hse"},
     {"total_magnetization": 1.0, "electron_temperature": 3000.0, "restart": True},
     EXCITED, {**EXCITED, "charge": -1, "functional": "hse", "restart": True, "basis_correction": 0.1}],
)  # fmt: skip
def test_what_reaches_the_gpu_part(tmp_path, options):
    with pytest.raises(InvalidParameter, match=NO_GPU_PART):
        DFT(600.0, pseudopotentials=tmp_path, **options)


def test_an_electron_temperature_above_5_ev_warns(tmp_path):
    with pytest.warns(UserWarning, match="k_B T above 5 eV: the frozen cores"):
        with pytest.raises(InvalidParameter, match=NO_GPU_PART):
            DFT(600.0, pseudopotentials=tmp_path, electron_temperature=7e4)


def moment(value, electrons=16.0, smearing="gaussian", magmoms=None, spin_orbit=False,
           spiral=None, constraint=None, dielectric=False, phonon=None):  # fmt: skip
    return scf._fixed_moment(
        value, electrons, smearing, magmoms, spin_orbit, spiral, constraint, dielectric, phonon
    )  # fmt: skip


def test_the_total_moment_a_field_holds():
    """Any moment up to the electrons with a smearing; with fixed occupations
    one that leaves whole numbers of both spins."""
    assert moment(2) == 2.0 and isinstance(moment(2), float)
    assert moment(-16.0) == -16.0 and moment(0.37) == 0.37
    assert moment(np.float64(1.5), electrons=4.5) == 1.5
    for value in (0.0, 2.0, -4.0, 16.0):
        assert moment(value, smearing="fixed") == value
    assert moment(1.0, electrons=257.0, smearing="fixed") == 1.0
    assert moment(1.0, magmoms=np.array([1.0, -1.0])) == 1.0


@pytest.mark.parametrize(
    ("options", "message"),
    [({"value": float("inf")}, "total_magnetization must be a number of Bohr magnetons, not inf"),
     ({"value": None}, "total_magnetization must be a number of Bohr magnetons, not None"),
     ({"value": False}, "total_magnetization must be a number of Bohr magnetons, not False"),
     ({"value": np.ones(2)}, "total_magnetization must be a number of Bohr magnetons"),
     ({"value": 16.5}, "total_magnetization of 16.5 Bohr magnetons is more than the 16 electrons hold"),
     ({"value": -17}, "total_magnetization of -17 Bohr magnetons is more than the 16 electrons hold"),
     ({"value": 1.0, "smearing": "fixed"},
      "fixed occupations fill whole bands of each spin: 16 electrons with total_magnetization 1 are "
      "8.5 of spin up and 7.5 of spin down; use a smearing, or a moment that leaves whole numbers"),
     ({"value": 0.5, "smearing": "fixed"}, "are 8.25 of spin up and 7.75 of spin down"),
     ({"value": 2.0, "electrons": 257.0, "smearing": "fixed"}, "are 129.5 of spin up and 127.5 of spin down"),
     ({"value": 0.0, "electrons": 4.5, "smearing": "fixed"}, "are 2.25 of spin up and 2.25 of spin down"),
     ({"value": 1.0, "magmoms": np.zeros((2, 3))},
      r"total_magnetization takes none of noncollinear spin \(magmoms of vectors\): it counts the "
      "electrons of spin up and down of collinear spins, each with its own Fermi level"),
     ({"value": 1.0, "spin_orbit": True, "magmoms": np.zeros((1, 3))},
      r"takes none of noncollinear spin \(magmoms of vectors\), spin_orbit:"),
     ({"value": 1.0, "spiral": np.array([0.1, 0.0, 0.0])}, "takes none of spin_spiral:"),
     ({"value": 1.0, "constraint": {}}, "takes none of constraint:"),
     ({"value": 1.0, "dielectric": True, "phonon": {}}, "takes none of dielectric, phonon:")],
)  # fmt: skip
def test_the_total_moment_a_field_refuses(options, message):
    with pytest.raises(ValueError, match=message):
        moment(**options)
