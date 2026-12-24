# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The dielectric function at the frequencies of light through the calculator:
the velocity of the bands against differences of their energies, in
silicon with norm-conserving and ultrasoft pseudopotentials and with a PAW
dataset, in nickel with spin and with DFT+U; the static limit against the
response of the bands to a field; the three kinds of pseudopotentials against
each other; with the operations of the crystal and
without; the plasma frequency of aluminium. The sums over the bands and the
mesh themselves in tests/properties/test_optics.py."""

import math

import numpy as np
import pytest

from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.calculators._dft import scf
from mdapy.errors import InvalidParameter
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell

from dft import espresso, gpu, public

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

# no two of the lowest eight bands of silicon closer than 0.5 eV
K = np.array([0.31, 0.12, 0.05])
FILES = {
    "nc": lambda: espresso.pseudo("Si_std.upf"),
    "us": lambda: espresso.pseudo("pslibrary/Si.pbe-n-rrkjus_psl.1.0.0.UPF"),
    "paw": lambda: espresso.pseudo("pslibrary/Si.pbe-n-kjpaw_psl.1.0.0.UPF"),
}


def silicon(kind, symmetry=True, encut=500.0, **settings):
    system = primitive_cell(build_crystal("diamond", 5.43, elements="Si"))
    dft = DFT(encut, kpoints=(4, 4, 4), smearing="fixed", symmetry=symmetry,
              pseudopotentials={"Si": FILES[kind]()}, **settings)  # fmt: skip
    return dft, electronic_structure(system, dft)


def nickel(**settings):
    system = primitive_cell(build_crystal("fcc", 3.52, elements="Ni"))
    # the basis changes with k: at 900 eV the slopes are off by 0.1 eV Å
    dft = DFT(1600.0, kpoints=(6, 6, 6), smearing="gaussian", sigma=0.2, magmoms=[0.7],
              pseudopotentials={"Ni": espresso.pseudo("Ni_std.upf")}, **settings)  # fmt: skip
    return dft, electronic_structure(system, dft)


CASES = {
    "nc": lambda: silicon("nc", encut=1200.0),
    "us": lambda: silicon("us", encut=1000.0),
    "paw": lambda: silicon("paw", encut=1000.0),
    "spin": nickel,
    "hubbard": lambda: nickel(hubbard={"Ni": ("3d", 4.0)}),
}


@pytest.mark.parametrize("case", CASES)
def test_the_diagonal_is_the_slope_of_the_bands(case):
    dft, structure = CASES[case]()
    fixed = structure._ElectronicStructure__fixed
    e, v = dft._velocities(fixed, K[None], 8)
    np.testing.assert_allclose(v, v.conj().transpose(0, 1, 2, 4, 3), atol=1e-8)
    assert np.diff(e, axis=2).min() > 1e-3
    np.testing.assert_allclose(e - structure.fermi, structure.energies(K[None], bands=8), atol=1e-7)  # fmt: skip
    step = 0.02  # 1/Å, differences of the fourth order
    reciprocal = fixed["reciprocal"]
    slopes = []
    for axis in np.eye(3):
        shift = np.linalg.solve(reciprocal.T, step * axis)
        x = structure.energies([K + j * shift for j in (-2, -1, 1, 2)], bands=8)
        slopes.append((x[:, 0] - 8 * x[:, 1] + 8 * x[:, 2] - x[:, 3]) / (12 * step))
    slopes = np.stack(slopes, axis=1)  # (S, 3, B)
    mine = np.einsum("sann->san", v[:, 0]).real
    print(
        case, "largest slope", np.abs(mine).max(), "error", np.abs(mine - slopes).max()
    )
    np.testing.assert_allclose(mine, slopes, atol=5e-4 * np.abs(mine).max())
    if e.shape[0] == 2:  # the spins differ, more so with U
        assert np.abs(mine[0] - mine[1]).max() > 0.05


@pytest.mark.parametrize("kind", FILES)
def test_the_static_limit_is_that_of_the_response(kind):
    """The first step of the response of `dielectric`, which ph.x checks, is
    without local fields and holds all the empty bands: the sum over states
    comes up to it from below, 5e-4 with 80 bands (9e-4 without
    norm-conserving pseudopotentials)."""
    dft, structure = silicon(kind, encut=400.0)
    g = structure._ElectronicStructure__fixed
    r = scf.run(g["cell"], g["positions"], g["kinds"], g["pseudos"], dft.encut / 27.211386245981,
                density_cutoff=g["density_cutoff"], kgrid=(4, 4, 4), smearing="fixed", bands=8,
                grid=g["grid"], smooth_grid=g["smooth_grid"], max_iterations=1, davidson_iterations=300,
                stress=False, symmetry=False, gamma=False, start_density=g["density"],
                start_becsum=g.get("becsum"), first_tolerance=1e-10, first_held=8,
                dielectric=True, dielectric_tolerance=1e3)  # fmt: skip
    assert r["dielectric_iterations"] == 1
    response = np.trace(r["dielectric"]) / 3
    found = structure.dielectric_function(1.0, mesh=4, bands=80, sigma=0.1).epsilon_static  # fmt: skip
    print(kind, "response", response, "sum over states", found[0, 0] - response)
    assert -2e-3 < found[0, 0] - response < 0


def test_the_three_kinds_of_pseudopotentials():
    w = np.arange(0.1, 6.0, 0.1)
    found = {}
    for kind in FILES:
        _, structure = silicon(kind)
        r = structure.dielectric_function(w, mesh=8, bands=40, sigma=0.2)
        found[kind] = r
        print(
            kind,
            "static",
            r.epsilon_static[0, 0],
            "peak",
            r.epsilon.imag[:, 0, 0].max(),
        )
        np.testing.assert_allclose(r.epsilon_static, r.epsilon_static[0, 0] * np.eye(3), atol=1e-5)  # fmt: skip
        assert not r.plasma_frequency.any()
    for kind in ("us", "paw"):
        assert found[kind].epsilon_static[0, 0] == pytest.approx(
            found["nc"].epsilon_static[0, 0], rel=0.02
        )
        error = np.abs(found[kind].epsilon - found["nc"].epsilon).max()
        assert error < 0.08 * np.abs(found["nc"].epsilon).max()


def test_the_operations_of_the_crystal():
    w = np.arange(0.5, 6.0, 0.5)
    first, second = (
        silicon("us", symmetry)[1].dielectric_function(w, mesh=4, bands=12, sigma=0.3)
        for symmetry in (True, False)
    )
    np.testing.assert_allclose(first.epsilon, second.epsilon, atol=1e-3)


def test_aluminium():
    system = primitive_cell(build_crystal("fcc", 4.04, elements="Al"))
    dft = DFT(500.0, kpoints=(12, 12, 12), smearing="gaussian", sigma=0.1,
              pseudopotentials={"Al": public.path("Al.pbe-n-rrkjus_psl.1.0.0.UPF")})  # fmt: skip
    structure = electronic_structure(system, dft)
    with pytest.raises(InvalidParameter, match="needs damping"):
        structure.dielectric_function(1.5)
    r = structure.dielectric_function([0.5, 1.5, 15.0], mesh=24, damping=0.05)
    plasma = math.sqrt(r.plasma_frequency[0, 0])
    print(
        "Al: plasma frequency", plasma, "eV, bands", r.bands, "R", r.reflectivity[:, 0]
    )
    assert 11.5 < plasma < 14.0  # free electrons 15.8
    assert r.reflectivity[0, 0] > 0.9
    assert r.energy_loss[2, 0] > 1.0  # near the plasmon
