# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Spin-orbit coupling, fully relativistic norm-conserving pseudopotentials of
PseudoDojo (FR 0.4) on spinors: against Quantum ESPRESSO's pw.x 7.6
(lspinorb) run live on the same cells, gold without magnetism (its bands in
Kramers pairs) and tetragonal iron magnetized along z and along x, the
energy, forces, stress, levels, magnetization and the energy of magnetic
anisotropy; the first bands from atomic orbitals, of every kind; the forces
and the strain derivative against central differences of the energy;
scalar-relativistic pseudopotentials with spin-orbit equal to the field
without spin; what it refuses."""

import numpy as np
import pytest

from mdapy.calculators._dft import scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
TIGHT = dict(
    symmetry=False,
    energy_tolerance=1e-11,
    density_tolerance=1e-13,
    beta=0.3,
    max_iterations=300,
)


def gold():
    """Two atoms of gold in a sheared cell, one off its site, and the
    k-points of a shifted 2 x 2 x 1 mesh with their opposites."""
    a = 4.08 / BOHR
    shear = np.array([[1.0, 0.02, 0.0], [0.0, 1.0, -0.01], [0.0, 0.0, 1.0]])
    fcc = 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float) @ shear
    cell = np.vstack([fcc[0], fcc[1], 2 * fcc[2]])
    positions = np.array([[0.0, 0.0, 0.0], [0.01, -0.02, 0.51]])
    k = (np.indices((2, 2, 1)).reshape(3, -1).T + 0.5) / np.array([2, 2, 1])
    k = np.vstack([k, -k])
    return cell, positions, k, np.full(len(k), 1 / len(k))


def test_gold_against_pw():
    cell, positions, k, w = gold()
    file = espresso.pseudo("pd-fr/Au-sp_r.upf")
    pp = read_upf(file)
    assert pp.spin_orbit
    r = scf.run(cell, positions, [0, 0], [pp], 20.0, kpoints=k, weights=w, smearing="gaussian", sigma=0.01,
                spin_orbit=True, stress=True, **TIGHT)  # fmt: skip
    assert r["converged"]
    np.testing.assert_allclose(r["magnetization"], 0.0, atol=1e-12)
    qe = espresso.run(cell, positions, ["Au", "Au"], {"Au": file}, 20.0, k, w, "gaussian", 0.01, conv_thr=1e-12,
                      threads=8, beta=0.3, maxstep=200, extra=", noncolin = .true., lspinorb = .true.")  # fmt: skip
    assert r["energy"] == pytest.approx(qe["energy"], abs=5e-8)
    np.testing.assert_allclose(r["forces"], qe["forces"], atol=5e-7)
    np.testing.assert_allclose(
        -r["strain_derivative"] / abs(np.linalg.det(cell)), qe["stress"], atol=5e-8
    )
    mine = np.asarray(r["eigenvalues"]).reshape(len(k), -1)[:, :20]
    theirs = np.asarray(qe["eigenvalues"]).reshape(len(k), -1)[:, :20]
    np.testing.assert_allclose(mine, theirs, atol=2e-7)
    # Kramers pairs: without magnetism each level twice at k and -k alike
    np.testing.assert_allclose(mine[:, 0::2], mine[:, 1::2], atol=1e-8)
    np.testing.assert_allclose(mine[:4], mine[4:], atol=1e-8)


def test_iron_magnetized_along_z_and_x_against_pw():
    """Body-centred tetragonal iron (c/a 1.1), LDA, magnetized along z and
    along x: the energy, the magnetization and its size along each, and the
    energy of magnetic anisotropy E(x) - E(z); a number for the moment of
    the atom is its moment along z."""
    a = 2.83 / BOHR
    cell = (
        0.5
        * a
        * np.array([[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]])
        @ np.diag([1.0, 1.0, 1.1])
    )
    k = (np.indices((2, 2, 2)).reshape(3, -1).T + 0.5) / 2
    w = np.full(len(k), 1 / len(k))
    file = espresso.pseudo("pd-fr/Fe-sp_r.upf")
    pp = read_upf(file)
    energies = {}
    for name, axis in (("z", [0.0, 0.0, 1.0]), ("x", [1.0, 0.0, 0.0])):
        m = 2.5 * np.array([axis])
        r = scf.run(cell, np.zeros((1, 3)), [0], [pp], 18.0, kpoints=k, weights=w, smearing="gaussian", sigma=0.01,
                    spin_orbit=True, functional="lda_pw", magmoms=m, stress=False, **TIGHT)  # fmt: skip
        qe = espresso.run(cell, np.zeros((1, 3)), ["Fe"], {"Fe": file}, 18.0, k, w, "gaussian", 0.01, conv_thr=1e-12,
                          threads=16, beta=0.3, maxstep=300, magmoms=m,
                          extra=", lspinorb = .true., input_dft = 'sla+pw'")  # fmt: skip
        assert r["converged"]
        assert r["energy"] == pytest.approx(qe["energy"], abs=1e-7)
        # along the moments; pw.x lets the direction drift by 1e-4
        np.testing.assert_allclose(np.asarray(r["magnetization"]) @ axis, np.asarray(qe["magnetization"]) @ axis,
                                   atol=2e-5)  # fmt: skip
        energies[name] = (r["energy"], qe["energy"])
    # a number for each atom: its moment along z
    r = scf.run(cell, np.zeros((1, 3)), [0], [pp], 18.0, kpoints=k, weights=w, smearing="gaussian", sigma=0.01,
                spin_orbit=True, functional="lda_pw", magmoms=[2.5], stress=False, **TIGHT)  # fmt: skip
    assert r["energy"] == pytest.approx(energies["z"][0], abs=1e-10)
    mine = energies["x"][0] - energies["z"][0]
    assert abs(mine) > 1e-6  # the direction matters
    assert mine == pytest.approx(energies["x"][1] - energies["z"][1], abs=2e-9)


def test_first_bands_of_every_kind():
    """Tetragonal iron magnetized along z at Z, (0, 0, 1/2), where the
    coupling of spin and orbit keeps a symmetry of space and spin: the bands
    from the orbitals of the atom, up and down along z, are those from random
    functions (the orbitals alone lacked a kind of band, which the solver
    never found)."""
    pp = read_upf(espresso.pseudo("pd-fr/Fe-sp_r.upf"))
    cell = np.diag([2.83, 2.83, 3.113]) / BOHR
    bands = {}
    for atomic in (True, False):
        r = scf.run(cell, np.zeros((1, 3)), [0], [pp], 20.0, magmoms=[[0.0, 0.0, 2.5]], spin_orbit=True,
                    kpoints=[[0.0, 0.0, 0.5]], weights=[1.0], smearing="gaussian", sigma=0.01, bands=24,
                    max_iterations=1, first_tolerance=1e-6, davidson_iterations=300, stress=False,
                    atomic_start=atomic)  # fmt: skip
        bands[atomic] = np.asarray(r["eigenvalues"])[0]
    np.testing.assert_allclose(bands[True], bands[False], atol=1e-8)


def test_forces_and_stress_against_differences():
    """The forces and the strain derivative with spin-orbit against central
    differences of the energy, the atom moved and the cell strained at a
    fixed set of plane waves."""
    cell, positions, k, w = gold()
    pp = read_upf(espresso.pseudo("pd-fr/Au-sp_r.upf"))
    options = dict(
        kpoints=k, weights=w, smearing="gaussian", sigma=0.01, spin_orbit=True, **TIGHT
    )
    r = scf.run(cell, positions, [0, 0], [pp], 15.0, stress=True, **options)
    h = 2.5e-4
    direction = np.array([0.3, -0.5, 0.8])
    direction /= np.linalg.norm(direction)
    energies = []
    for s in (1, -1):
        moved = positions.copy()
        moved[1] += s * h * direction @ np.linalg.inv(cell)
        energies.append(
            scf.run(
                cell, moved, [0, 0], [pp], 15.0, grid=r["grid"], stress=False, **options
            )["energy"]
        )
    force = (np.asarray(r["forces"]) + np.asarray(r["net_force"]))[1] @ direction
    assert -(energies[0] - energies[1]) / (2 * h) == pytest.approx(force, abs=2e-7)
    strain = np.zeros((3, 3))
    strain[0, 1] = strain[1, 0] = 0.5 * 1e-4
    energies = [
        scf.run(cell @ (np.eye(3) + s * strain), positions, [0, 0], [pp], 15.0, grid=r["grid"], basis_cell=cell,
                stress=False, **options)["energy"]
        for s in (1, -1)
    ]  # fmt: skip
    assert (energies[0] - energies[1]) / 2e-4 == pytest.approx(
        r["strain_derivative"][0, 1], abs=2e-7
    )


def test_scalar_relativistic_with_spin_orbit():
    """Scalar-relativistic projectors act alike on both spins: spinors held
    without magnetization give the field without spin."""
    cell, positions, k, w = gold()
    pp = read_upf(espresso.pseudo("Si_std.upf"))
    options = dict(
        kpoints=k, weights=w, smearing="gaussian", sigma=0.01, stress=False, **TIGHT
    )
    plain = scf.run(cell, positions, [0, 0], [pp], 12.0, **options)
    spinors = scf.run(cell, positions, [0, 0], [pp], 12.0, spin_orbit=True, **options)
    assert spinors["energy"] == pytest.approx(plain["energy"], abs=1e-9)
    # each converged to its own steps
    np.testing.assert_allclose(spinors["forces"], plain["forces"], atol=1e-7)


def test_what_spin_orbit_refuses():
    cell, positions, k, w = gold()
    pp = read_upf(espresso.pseudo("pd-fr/Au-sp_r.upf"))
    with pytest.raises(
        ValueError, match="fully relativistic pseudopotentials take spin_orbit=True"
    ):
        scf.run(
            cell,
            positions,
            [0, 0],
            [pp],
            12.0,
            kpoints=k,
            weights=w,
            smearing="gaussian",
            sigma=0.01,
        )
    with pytest.raises(
        ValueError, match="noncollinear spin takes none of adaptive_damping"
    ):
        scf.run(cell, positions, [0, 0], [pp], 12.0, kpoints=k, weights=w, smearing="gaussian", sigma=0.01,
                spin_orbit=True, adaptive_damping=True)  # fmt: skip


def test_the_calculator():
    import mdapy
    from mdapy.calculators import DFT
    from mdapy.errors import InvalidParameter

    cell, positions, *_ = gold()
    system = mdapy.System(
        positions @ cell * BOHR, mdapy.Box(cell * BOHR), elements=["Au", "Au"]
    )
    files = {"Au": espresso.pseudo("pd-fr/Au-sp_r.upf")}
    dft = DFT(
        12 * 27.211386245988,
        kpoints=(2, 2, 1),
        pseudopotentials=files,
        spin_orbit=True,
        symmetry=False,
    )
    result = dft.compute(system, ("energy", "forces"))
    assert np.isfinite(result.energy) and np.allclose(dft.last["magnetization"], 0.0)
    with pytest.raises(InvalidParameter, match="spin_orbit takes none of hubbard"):
        DFT(12 * 27.211386245988, kpoints=(2, 2, 1), pseudopotentials=files, spin_orbit=True,
            hubbard={"Au": ("5D", 1.0)}).compute(system)  # fmt: skip
