# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""DFT+U of Dudarev on spinors, E_U = (U/2) Tr[N - N N] of the occupations N
of the orbitals on both spins, complex, as Quantum ESPRESSO's v_hubbard_nc:
antiferromagnetic NiO with U = 6 eV on the 3d of nickel, its moments along z
and along a skew axis, equal to the collinear run (without spin-orbit the
energy does not depend on the axis), and against pw.x 7.6 run live (the
energy, the Hubbard energy, the magnetization, the forces and the stress);
two atoms of iron with spin-orbit coupling (fully relativistic PseudoDojo)
and U = 3 eV on the 3d, magnetized along z and along x, against pw.x (the
energy, the Hubbard energy, the forces, the stress and the energy of
magnetic anisotropy), whose occupations have imaginary parts (the orbital
moment); the symmetry of the crystal, whose magnetic operations with time
reversal take them conjugate; the ultrasoft nickel and the PAW iron of
pslibrary on spinors as collinear; what it refuses."""

import os

import numpy as np
import pytest

import mdapy
from mdapy.calculators import DFT
from mdapy.calculators._dft import scf
from mdapy.calculators._dft import symmetry as symmetries
from mdapy.calculators._dft.upf import read_upf
from mdapy.errors import InvalidParameter

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
EV = 1 / 27.211386245988  # hartree
U = 6.0 * EV
CUTOFF = 25.0
CELL = 4.17 / BOHR * np.array([[1, 0.5, 0.5], [0.5, 1, 0.5], [0.5, 0.5, 1]])
SITES = np.array([[0, 0, 0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]])
DISPLACED = SITES + np.random.default_rng(3).uniform(-0.01, 0.01, (4, 3))
SYMBOLS = ["Ni", "Ni", "O", "O"]
KINDS = [0, 0, 1, 1]
SIZES = np.array([2.0, -2.0, 0.0, 0.0])
SKEW = np.array([1.0, 2.0, 2.0]) / 3.0
TIGHT = dict(density_tolerance=1e-13, energy_tolerance=1e-11, max_iterations=300)


def pseudos():
    files = {s: espresso.pseudo(f"{s}_std.upf") for s in ("Ni", "O")}
    return files, [read_upf(files["Ni"]), read_upf(files["O"])]


def nio(positions=DISPLACED, magmoms=SIZES, functional="pbe_pw", **options):
    _, pps = pseudos()
    return scf.run(
        CELL, positions, KINDS, pps, CUTOFF, kgrid=(2, 2, 2), smearing="gaussian",
        sigma=0.005, functional=functional, magmoms=magmoms, hubbard={0: ("3D", U)},
        stress=True, **{**TIGHT, **options},
    )  # fmt: skip


def test_spinors_as_collinear():
    """Along z the blocks of N on the spins are those of the two channels;
    along a skew axis N is them turned, of the same eigenvalues; the energy,
    the Hubbard energy, the forces and the stress do not change."""
    collinear = nio(symmetry=False)
    assert collinear["converged"]
    up, down = (
        np.array([m[s] for m in collinear["hubbard_occupations"]]) for s in (0, 1)
    )
    for axis in ([0.0, 0.0, 1.0], SKEW):
        r = nio(magmoms=np.outer(SIZES, axis), symmetry=False)
        assert r["converged"]
        print(f"\nNiO along {axis}: E {r['energy'] - collinear['energy']:.1e}, "
              f"E_U {r['hubbard_energy'] - collinear['hubbard_energy']:.1e}, "
              f"forces {np.abs(r['forces'] - collinear['forces']).max():.1e}, "
              f"strain {np.abs(r['strain_derivative'] - collinear['strain_derivative']).max():.1e}, "
              f"steps {len(collinear['energies'])} and {len(r['energies'])}")  # fmt: skip
        # the forces and the strain derivative of first order in the residual
        # (test_noncollinear_ultrasoft)
        assert r["energy"] == pytest.approx(collinear["energy"], abs=1e-9)
        assert r["hubbard_energy"] == pytest.approx(
            collinear["hubbard_energy"], abs=1e-7
        )
        np.testing.assert_allclose(r["forces"], collinear["forces"], atol=5e-7)
        np.testing.assert_allclose(
            r["strain_derivative"], collinear["strain_derivative"], atol=5e-6
        )
        np.testing.assert_allclose(
            r["magnetization"], collinear["magnetization"] * np.asarray(axis), atol=1e-5
        )
        for i, n in enumerate(r["hubbard_occupations"]):
            assert n.shape == (2, 2, 5, 5) and n.dtype == complex
            big = n.transpose(0, 2, 1, 3).reshape(10, 10)
            np.testing.assert_allclose(big, big.conj().T, atol=1e-14)
            values = np.sort(
                np.concatenate([np.linalg.eigvalsh(up[i]), np.linalg.eigvalsh(down[i])])
            )
            np.testing.assert_allclose(np.linalg.eigvalsh(big), values, atol=1e-6)
            if axis[2] == 1.0:  # no spin flip, and up and down as they are
                np.testing.assert_allclose(n[0, 1], 0.0, atol=1e-6)
                np.testing.assert_allclose(n[0, 0].real, up[i], atol=1e-6)
                np.testing.assert_allclose(n[1, 1].real, down[i], atol=1e-6)


def test_against_qe():
    """Moments along the skew axis, the atoms displaced; LDA, as pw.x's
    noncollinear GGA takes the gradient of |m| where MDAPY's is
    multi-collinear (they part where the moments of the two nickel meet), and
    pw.x 7.6 stalls at 4e-11 Ry with noncolin and U (conv_thr 1e-10)."""
    files, pps = pseudos()
    magmoms = np.outer(SIZES, SKEW)
    kpoints, weights = _dft.monkhorst_pack([2, 2, 2], [0.0, 0.0, 0.0], False)
    qe = espresso.run(
        CELL, DISPLACED, SYMBOLS, files, CUTOFF, kpoints, weights, "gaussian", 0.005,
        conv_thr=1e-10, magmoms=magmoms, beta=0.3, maxstep=400, threads=16,
        hubbard={"Ni": ("3d", U)}, extra=", input_dft = 'sla+pw'",
    )  # fmt: skip
    r = nio(magmoms=magmoms, grid=qe["grid"], symmetry=False, functional="lda_pw")
    print(f"\nNiO against pw.x: E {r['energy'] - qe['energy']:.1e}, E_U {r['hubbard_energy'] - qe['hubbard_energy']:.1e}, "
          f"M {np.abs(r['magnetization'] - qe['magnetization']).max():.1e}, forces "
          f"{np.abs(r['forces'] - qe['forces']).max():.1e}")  # fmt: skip
    assert r["converged"]
    assert r["energy"] == pytest.approx(qe["energy"], abs=4e-7)
    # E_U is not stationary: first order in the density of pw.x, which stops
    # at 1e-10 Ry (MDAPY's own agrees with its collinear runs to 1e-8 above)
    assert r["hubbard_energy"] == pytest.approx(qe["hubbard_energy"], abs=5e-7)
    np.testing.assert_allclose(r["magnetization"], qe["magnetization"], atol=1e-5)
    assert r["absolute_magnetization"] == pytest.approx(
        qe["absolute_magnetization"], abs=1e-5
    )
    np.testing.assert_allclose(r["forces"], qe["forces"], atol=1e-6)
    stress = -r["strain_derivative"] / abs(np.linalg.det(CELL))
    np.testing.assert_allclose(stress, qe["stress"], atol=1e-7)


def iron():
    """Two atoms of iron in a body-centred tetragonal cell (c/a 1.1), the
    second moved along c off the centre (forces), and a shifted 2 x 2 x 2
    mesh; the mirrors x -> -x and y -> -y keep both atoms, so that a moment
    along x or z stays there (the energy is stationary in its direction)."""
    a = 2.83 / BOHR
    cell = a * np.diag([1.0, 1.0, 1.1])
    positions = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.52]])
    k = (np.indices((2, 2, 2)).reshape(3, -1).T + 0.5) / 2
    return cell, positions, k, np.full(len(k), 1 / len(k))


def test_spin_orbit_against_qe():
    """Along z and along x: the energy, the Hubbard energy, the
    magnetization along the axis, the forces, the stress and E(x) - E(z)."""
    cell, positions, k, w = iron()
    file = espresso.pseudo("pd-fr/Fe-sp_r.upf")
    pp = read_upf(file)
    u = 3.0 * EV
    energies = {}
    for name, axis in (("z", [0.0, 0.0, 1.0]), ("x", [1.0, 0.0, 0.0])):
        m = 2.5 * np.array([axis, axis])
        r = scf.run(cell, positions, [0, 0], [pp], 18.0, kpoints=k, weights=w, smearing="gaussian", sigma=0.01,
                    spin_orbit=True, functional="lda_pw", magmoms=m, hubbard={0: ("3D", u)}, stress=True,
                    symmetry=False, beta=0.3, **TIGHT)  # fmt: skip
        qe = espresso.run(cell, positions, ["Fe", "Fe"], {"Fe": file}, 18.0, k, w, "gaussian", 0.01,
                          conv_thr=1e-10, threads=16, beta=0.3, maxstep=400, magmoms=m, hubbard={"Fe": ("3d", u)},
                          extra=", lspinorb = .true., input_dft = 'sla+pw'")  # fmt: skip
        assert r["converged"]
        mine, theirs = np.asarray(r["magnetization"]), np.asarray(qe["magnetization"])
        print(f"\nFe+U along {name}: E {r['energy'] - qe['energy']:.1e}, E_U {r['hubbard_energy'] - qe['hubbard_energy']:.1e}, "
              f"M {np.abs(mine - theirs).max():.1e}, forces "
              f"{np.abs(r['forces'] - qe['forces']).max():.1e}, steps {len(r['energies'])}")  # fmt: skip
        assert r["energy"] == pytest.approx(qe["energy"], abs=2e-7)
        # not stationary: first order in the density of pw.x, which stops at
        # 1e-10 Ry
        assert r["hubbard_energy"] == pytest.approx(qe["hubbard_energy"], abs=5e-7)
        # along the axis to the convergence of the field (4e-8 across it), as
        # the mirror normal to x holds it; that of pw.x leans off it by up to
        # 4e-4 Bohr magneton, its direction soft at conv_thr 1e-10 Ry
        np.testing.assert_allclose(
            mine, np.linalg.norm(mine) * np.asarray(axis), atol=1e-6
        )
        assert np.dot(mine, axis) == pytest.approx(np.dot(theirs, axis), abs=2e-5)
        assert np.linalg.norm(np.cross(theirs, axis)) < 1e-3
        np.testing.assert_allclose(r["forces"], qe["forces"], atol=2e-6)
        stress = -r["strain_derivative"] / abs(np.linalg.det(cell))
        np.testing.assert_allclose(stress, qe["stress"], atol=2e-7)
        # the orbital moment: imaginary parts of the occupations of each spin
        assert max(np.abs(n.imag).max() for n in r["hubbard_occupations"]) > 1e-3
        energies[name] = (r["energy"], qe["energy"])
    mine = energies["x"][0] - energies["z"][0]
    assert abs(mine) > 1e-6
    assert mine == pytest.approx(energies["x"][1] - energies["z"][1], abs=5e-9)


def test_symmetry_changes_nothing():
    """NiO along the skew axis, whose magnetic group holds the half
    translation from one nickel to the other with time reversal, both on the
    FFT grid that fits it; and one atom of iron along z with spin-orbit,
    whose magnetic group holds rotations with time reversal."""
    magmoms = np.outer(SIZES, SKEW)
    ops = symmetries.operations(CELL, SITES, KINDS, magmoms)
    assert (ops.reversals < 0).any() and np.abs(ops.translations).max() > 0.4
    grid = tuple(_dft.fft_grid(CELL, 4.0 * CUTOFF, symmetries.fft_factors(ops)))
    on, off = (
        nio(SITES, magmoms=magmoms, symmetry=s, grid=grid) for s in (True, False)
    )
    print(f"\nNiO with and without symmetry: E {on['energy'] - off['energy']:.1e}, E_U "
          f"{on['hubbard_energy'] - off['hubbard_energy']:.1e}, forces "
          f"{np.abs(on['forces'] - off['forces']).max():.1e}")  # fmt: skip
    assert on["operations"] > 1
    assert on["energy"] == pytest.approx(off["energy"], abs=1e-9)
    assert on["hubbard_energy"] == pytest.approx(off["hubbard_energy"], abs=1e-7)
    a = 2.83 / BOHR
    cell = (
        0.5
        * a
        * np.array([[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]])
        @ np.diag([1.0, 1.0, 1.1])
    )
    pp = read_upf(espresso.pseudo("pd-fr/Fe-sp_r.upf"))
    runs = [scf.run(cell, np.zeros((1, 3)), [0], [pp], 18.0, kgrid=(4, 4, 4), smearing="gaussian", sigma=0.01,
                    spin_orbit=True, functional="lda_pw", magmoms=[[0.0, 0.0, 2.5]], hubbard={0: ("3D", 3.0 * EV)},
                    symmetry=s, beta=0.3, **TIGHT) for s in (True, False)]  # fmt: skip
    assert runs[0]["operations"] > 1
    assert runs[0]["energy"] == pytest.approx(runs[1]["energy"], abs=1e-9)
    assert runs[0]["hubbard_energy"] == pytest.approx(
        runs[1]["hubbard_energy"], abs=1e-7
    )
    for a_, b_ in zip(runs[0]["hubbard_occupations"], runs[1]["hubbard_occupations"]):
        np.testing.assert_allclose(a_, b_, atol=1e-6)
    assert np.abs(runs[0]["hubbard_occupations"][0].imag).max() > 1e-3


# fcc nickel of the ultrasoft dataset of pslibrary (test_hubbard_ultrasoft;
# cells of several atoms of it run away at the default mixing) and bcc iron of
# its PAW dataset: file, fcc or bcc, lattice constant (Å), moment, cutoff and
# density cutoff (hartree), U (eV)
AUGMENTED = {
    "Ni US": ("pslibrary/Ni.pbe-spn-rrkjus_psl.1.0.0.UPF", "fcc", 3.52, 0.7, 25.0, 200.0, 4.0),
    "Fe PAW": ("pslibrary/Fe.pbe-spn-kjpaw_psl.1.0.0.UPF", "bcc", 2.87, 2.5, 15.0, 120.0, 3.0),
}  # fmt: skip


@pytest.mark.parametrize("case", list(AUGMENTED))
def test_augmented_spinors_as_collinear(case):
    """The Hubbard orbitals S phi of ultrasoft and PAW pseudopotentials, along
    the skew axis as collinear."""
    file, lattice, a, moment, cutoff, density_cutoff, u = AUGMENTED[case]
    pp = read_upf(espresso.pseudo(file))
    h = a / 2 / BOHR
    fcc = [[0, h, h], [h, 0, h], [h, h, 0]]
    cell = np.array(fcc if lattice == "fcc" else [[-h, h, h], [h, -h, h], [h, h, -h]])
    options = dict(kgrid=(4, 4, 4), smearing="gaussian", sigma=0.01, density_cutoff=density_cutoff,
                   hubbard={0: ("3D", u * EV)}, functional="pbe_pw", stress=True, symmetry=False, **TIGHT)  # fmt: skip
    collinear, spinors = (
        scf.run(cell, np.zeros((1, 3)), [0], [pp], cutoff, magmoms=m, **options)
        for m in ([moment], [moment * SKEW])
    )
    print(f"\n{case} converged {collinear['converged']} and {spinors['converged']}, last changes "
          f"{np.abs(np.diff(collinear['energies'][-3:])).max():.1e} and "
          f"{np.abs(np.diff(spinors['energies'][-3:])).max():.1e}")  # fmt: skip
    assert collinear["converged"] and spinors["converged"]
    print(f"{case} along the skew axis: E {spinors['energy'] - collinear['energy']:.1e}, E_U "
          f"{spinors['hubbard_energy'] - collinear['hubbard_energy']:.1e}, strain "
          f"{np.abs(spinors['strain_derivative'] - collinear['strain_derivative']).max():.1e}, steps "
          f"{len(collinear['energies'])} and {len(spinors['energies'])}")  # fmt: skip
    assert spinors["energy"] == pytest.approx(collinear["energy"], abs=1e-9)
    assert spinors["hubbard_energy"] == pytest.approx(
        collinear["hubbard_energy"], abs=1e-7
    )
    np.testing.assert_allclose(
        spinors["strain_derivative"], collinear["strain_derivative"], atol=5e-6
    )
    assert np.linalg.norm(spinors["magnetization"]) == pytest.approx(
        abs(collinear["magnetization"]), abs=1e-5
    )


def test_what_it_refuses():
    pp = read_upf(espresso.pseudo("pslibrary/Ni.pbe-spn-rrkjus_psl.1.0.0.UPF"))
    with pytest.raises(ValueError, match="hubbard with spin_orbit and ultrasoft"):
        scf.run(np.eye(3) * 5.0, np.zeros((1, 3)), [0], [pp], 10.0, spin_orbit=True,
                magmoms=[[0.0, 0.0, 1.0]], hubbard={0: ("3D", U)})  # fmt: skip
    folder = os.environ["MDAPY_PSEUDO_DIR"]
    system = mdapy.System(np.zeros((1, 3)), mdapy.Box(np.eye(3) * 3.0), elements=["Ni"])
    dft = DFT(10.0 / EV, pseudopotentials={"Ni": f"{folder}/pslibrary/Ni.pbe-spn-rrkjus_psl.1.0.0.UPF"},
              spin_orbit=True, hubbard={"Ni": ("3d", 6.0)})  # fmt: skip
    with pytest.raises(InvalidParameter, match="norm-conserving pseudopotentials only"):
        dft.compute(system)


def test_the_calculator():
    """Noncollinear magmoms with U through DFT: the occupations on both
    spins in last, the energy of scf.run."""
    files, _ = pseudos()
    folder = os.environ["MDAPY_PSEUDO_DIR"]
    system = mdapy.System(SITES @ CELL * BOHR, mdapy.Box(CELL * BOHR), elements=SYMBOLS)
    dft = DFT(CUTOFF / EV, pseudopotentials=folder, kpoints=(2, 2, 2), sigma=0.005 / EV,
              magmoms=np.outer(SIZES, SKEW), hubbard={"Ni": ("3d", 6.0)}, functional="pbe_pw",
              tolerance=1e-9)  # fmt: skip
    energy = dft.compute(system).energy
    reference = nio(SITES, magmoms=np.outer(SIZES, SKEW))
    assert energy == pytest.approx(reference["energy"] / EV, abs=1e-6)
    assert [n.shape for n in dft.last["hubbard_occupations"]] == [(2, 2, 5, 5)] * 2
