# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The end of a self-consistent field by its two energies, that of the input
density (Harris and Foulkes) and that of the output density (Kohn and Sham):
both of second order in what is left of the change of the density, so that with
every kind of field their difference falls as its Hartree energy does; a term
missing in the second would leave one of first order. And the case that needs
them, a spin that is all but empty beside other atoms."""

import warnings

import numpy as np
import pytest

from mdapy import Box, System
from mdapy.calculators import DFT
from mdapy.calculators._dft import scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu
from dft.test_pools import cases, groups

if gpu.module().device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
HARTREE = 27.211386245988


def iron(**options):
    b = 2.87 / BOHR
    return dict(
        cell=np.eye(3) * b, positions=[[0, 0, 0], [0.52, 0.49, 0.5]], kinds=[0, 0],
        pseudos=[read_upf(espresso.pseudo("Fe_std.upf"))], cutoff=20.0, kgrid=(2, 2, 2), smearing="gaussian",
        sigma=0.02, magmoms=[2.5, 2.0], functional="pbe_pw",
    ) | options  # fmt: skip


def paw_iron(**options):
    pp = read_upf(espresso.pseudo("pslibrary/Fe.pbe-spn-kjpaw_psl.1.0.0.UPF"))
    return iron(pseudos=[pp], cutoff=15.0, density_cutoff=120.0) | options


def slab(**options):
    """Hydrogen above three layers of aluminium."""
    a, side = 4.04 / BOHR, 4.04 / 2**0.5 / BOHR
    height = 20.0 / BOHR
    places = np.array([[0, 0, 2.0 / BOHR], [side / 2, side / 2, 2.0 / BOHR + a / 2], [0, 0, 2.0 / BOHR + a],
                       [side / 2 + 0.1 / BOHR, side / 2, 12.5 / BOHR]])  # fmt: skip
    cell = np.diag([side, side, height])
    return dict(
        cell=cell, positions=places @ np.linalg.inv(cell), kinds=[0, 0, 0, 1],
        pseudos=[read_upf(espresso.pseudo("Al_std.upf")), read_upf(espresso.pseudo("H_std.upf"))],
        cutoff=15.0, kgrid=(4, 4, 1), smearing="gaussian", sigma=0.008, magmoms=[0.0, 0.0, 0.0, 1.0],
        functional="pbe_pw", stress=False, magnetic_beta=1.0,
    ) | options  # fmt: skip


def run(case, **options):
    c = dict(case)
    arguments = [c.pop(k) for k in ("cell", "positions", "kinds", "pseudos", "cutoff")]
    c.pop("then", None)
    arguments[:2] = [np.array(x, dtype=float) for x in arguments[:2]]
    return scf.run(*arguments, **{"symmetry": False, **c, **options})


U = {0: ("3D", 2.0 / HARTREE)}
TILTED = [[2.5, 0.0, 0.0], [1.5, 0.0, 1.5]]
KINDS = {
    "collinear": lambda: iron(),
    "PAW": lambda: paw_iron(),
    "with U": lambda: iron(hubbard=U),
    "PAW with U": lambda: paw_iron(hubbard=U),
    "noncollinear": lambda: iron(magmoms=TILTED),
    "noncollinear with U": lambda: iron(magmoms=TILTED, hubbard=U),
    "a spiral": lambda: iron(magmoms=[[2.5, 0, 0], [2.5, 0, 0]], spin_spiral=(0.1, 0.0, 0.0), stress=False),
    "a constraint": lambda: iron(constraint=dict(targets=[2.6, 1.8], strength=0.05)),
    "a constraint of vectors": lambda: iron(magmoms=TILTED, constraint=dict(targets=TILTED, strength=0.05)),
    "warm": lambda: iron(smearing="fermi-dirac", functional="lda_gdsmfb"),
    "a dipole": lambda: slab(kgrid=(2, 2, 1), dipole=(2, 0.9, 0.05)),
    "r2SCAN with spin": lambda: iron(functional="r2scan", cutoff=30.0),
    "spin-orbit": lambda: groups()["gold with spin-orbit coupling at one k-point"],
    "PAW with U and an overlap": lambda: groups()["copper of PAW with U at one k-point"],
    "a charged cell": lambda: cases()["iron of a charged cell"],
    "a fixed moment": lambda: cases()["iron at a fixed total moment"],
    "r2SCAN": lambda: groups()["silicon at Gamma of r2SCAN"],
    "HSE06": lambda: cases()["silicon of HSE06"],
    "excited": lambda: groups()["two hydrogen molecules, one excited"],
}  # fmt: skip


@pytest.mark.parametrize("kind", KINDS)
def test_the_difference_falls_as_the_residual(kind):
    r = run(KINDS[kind](), energy_tolerance=1e-9, density_tolerance=1e-10, output_energies=True)  # fmt: skip
    assert r["converged"] and r["energies_agree"]
    assert abs(r["energy_difference"]) < 1e-9
    apart = np.asarray(r["output_energies"]) - np.asarray(r["energies"])
    assert apart[-1] == r["energy_difference"]
    left = np.asarray(r["accuracy"])
    print(f"\n{kind}: " + " ".join(f"{a / b:.2g}" for a, b in zip(apart, left)))
    # of a hybrid every step, the operator being the same in both
    late = left < 1e-3
    assert late.sum() >= 3
    assert (np.abs(apart[late]) < 10 * left[late] + 1e-10).all()


def test_a_nearly_empty_spin_beside_other_atoms():
    """Hydrogen, whose second spin is empty, above aluminium that carries some
    of both: what the mixing leaves of that spin around the hydrogen changes
    PBE's energy far more than the Hartree energy of it says. At the tolerance
    of a user, 1e-6 eV, these starts ended 5e-6 to 8e-6 eV from a tight field
    before the energy of the output was looked at."""
    tolerance = 1e-6 / HARTREE
    # (ten starts end within 8e-10 hartree of each other so; below 1e-9 the
    # rounding decides whether a start converges)
    tight = run(slab(), energy_tolerance=3e-9, density_tolerance=3e-9)
    assert tight["converged"] and tight["energies_agree"]
    errors = []
    for seed in (2, 7, 17):
        r = run(slab(), energy_tolerance=tolerance, density_tolerance=tolerance, seed=seed)  # fmt: skip
        assert r["converged"] and r["energies_agree"]
        assert abs(r["energy_difference"]) < tolerance
        errors.append(r["energy"] - tight["energy"])
    print(f"\nerrors {np.array(errors) * HARTREE} eV")
    assert np.abs(errors).max() < 3 * tolerance


def test_energies_apart_near_the_last_step_are_a_result():
    """A field that meets all but its two energies close to max_iterations ends
    converged, at whatever step the last one falls."""
    options = dict(
        energy_tolerance=1e-6 / HARTREE, density_tolerance=1e-6 / HARTREE, seed=17
    )
    r = run(slab(), output_energies=True, **options)
    e, left = np.asarray(r["energies"]), np.asarray(r["accuracy"])
    met = (left[1:] < 1e-6 / HARTREE) & (np.abs(np.diff(e)) < 1e-6 / HARTREE)
    first = int(np.flatnonzero(met)[0]) + 2
    assert r["energies_agree"] and r["iterations"] > first
    for last in range(first, r["iterations"]):
        r = run(slab(), max_iterations=last, **options)
        assert r["converged"] and r["iterations"] == first and not r["energies_agree"]
        assert abs(r["energy_difference"]) > 1e-6 / HARTREE


def test_energies_that_stay_apart_end_with_a_warning(tmp_path):
    """The same through the calculator, which says so once, and gives the
    difference each time."""
    case = slab()
    cell = case["cell"] * BOHR
    system = System(case["positions"] @ cell, Box(cell), elements=["Al"] * 3 + ["H"])
    log = tmp_path / "dft.log"

    def dft(**options):
        return DFT(15.0 * HARTREE, kpoints=(4, 4, 1), smearing="gaussian", sigma=0.008 * HARTREE,
                   magmoms={"Al": 0.0, "H": 1.0}, seed=17, symmetry=False, log=log,
                   pseudopotentials={"Al": espresso.pseudo("Al_std.upf"), "H": espresso.pseudo("H_std.upf")},
                   **options)  # fmt: skip

    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        calculator = dft()
        calculator.compute(system, ("energy", "forces"))
        assert abs(calculator.last["energy_difference"]) < 1e-6
        rows = np.loadtxt(log)
        first = int(rows[(np.abs(rows[:, 3]) < 1e-6) & (rows[:, 4] < 1e-6), 1][0])
        assert first < calculator.last["iterations"]
        assert not [w for w in told if "densities differ by" in str(w.message)]
        calculator = dft(max_iterations=first)
        for _ in range(2):
            calculator.compute(system, ("energy", "forces"))
            apart = abs(calculator.last["energy_difference"])
            assert calculator.last["iterations"] == first and apart > 1e-6
    said = [str(w.message) for w in told if "densities differ by" in str(w.message)]
    assert len(said) == 1 and f"{apart:.1e} eV" in said[0]
    assert "eV apart" in log.read_text()
