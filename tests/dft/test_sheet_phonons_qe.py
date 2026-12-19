# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The non-analytic correction of a polar sheet, Phonons.with_dielectric,
against Quantum ESPRESSO 7.6 run live: h-BN, pw.x and ph.x with the cutoff of
the Coulomb interaction of a sheet (assume_isolated = '2D') on a 4 x 4 mesh of
wave vectors, then q2r.x and matdyn.x with loto_2d. MDAPY takes the same
dynamical matrices of the mesh (the force constants of their 4 x 4
supercell), dielectric tensor and Born charges: its frequencies between the
wave vectors of the mesh, near Γ and across the zone, are matdyn's."""

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from mdapy import Box, System
from mdapy.properties._phonons import Phonons, _lattice_points

from dft import espresso

PROGRAMS = ("pw.x", "ph.x", "q2r.x", "matdyn.x")
if not all(shutil.which(p) for p in PROGRAMS):
    pytest.skip("Quantum ESPRESSO not on PATH", allow_module_level=True)

BOHR = 0.529177210903
RY_BOHR2 = 13.605693122994 / BOHR**2  # eV/Å² of Ry/bohr²
CM = 33.35640951981521  # cm-1 of a THz
A, HEIGHT, MESH = 2.51, 16.0, 4
Q = np.array([[0.0, 0.0, 0.0], [0.005, 0.0, 0.0], [0.02, 0.0, 0.0], [0.05, 0.0, 0.0],
              [0.03, 0.02, 0.0], [0.13, -0.05, 0.0], [0.27, 0.11, 0.0], [0.41, 0.36, 0.0]])  # fmt: skip


def run(program, text, work):
    (work / f"{program}.in").write_text(text)
    env = {**os.environ, "OMP_NUM_THREADS": "8"}
    subprocess.run([program, "-in", f"{program}.in"], cwd=work, env=env, check=True,
                   capture_output=True, text=True, timeout=3600)  # fmt: skip


def dynamical(work, cell):
    """{fractional q: (2, 2, 3, 3) complex dynamical matrix in eV/Å², not
    mass-weighted, the phases of the lattice vectors alone} of ph.x, the
    dielectric tensor and the Born charges."""
    blocks = {}
    for name in sorted(work.glob("hbn.dyn[1-9]*")):
        lines = name.read_text().splitlines()
        k = 0
        while k < len(lines):
            m = re.match(r"\s+q = \(\s*(\S+)\s+(\S+)\s+(\S+)\s*\)", lines[k])
            if m and "Dynamical" in lines[k - 2]:
                q = np.array([float(x) for x in m.groups()]) @ cell.T / cell[0, 0]
                d = np.zeros((2, 2, 3, 3), dtype=complex)
                k += 2
                for _ in range(4):
                    a, b = (int(x) - 1 for x in lines[k].split())
                    for r in range(3):
                        v = [float(x) for x in lines[k + 1 + r].split()]
                        d[a, b, r] = np.array(v[0::2]) + 1j * np.array(v[1::2])
                    k += 4
                blocks[tuple(np.round(np.mod(q, 1.0), 6) % 1.0)] = (q, d * RY_BOHR2)
            k += 1
    lines = [line.strip() for line in (work / "hbn.dyn1").read_text().splitlines()]
    i = lines.index("Dielectric Tensor:")
    epsilon = np.array([[float(x) for x in lines[i + 2 + r].split()] for r in range(3)])
    born = []
    for atom in (1, 2):
        j = lines.index(f"atom #    {atom}")
        born.append([[float(x) for x in lines[j + 1 + r].split()] for r in range(3)])
    return blocks, epsilon, np.array(born)


def test_against_matdyn():
    boron = espresso.pseudo("sssp/B_pbe_v1.01.uspp.F.UPF")
    nitrogen = espresso.pseudo("sssp/N.oncvpsp.upf")
    cell = np.array(
        [[A, 0.0, 0.0], [-A / 2, A * np.sqrt(3) / 2, 0.0], [0.0, 0.0, HEIGHT]]
    )
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        for f in (boron, nitrogen):
            shutil.copy(f, work / f.name)
        run("pw.x", f"""&control
 calculation = 'scf', prefix = 'hbn', outdir = './tmp', pseudo_dir = './'
/
&system
 ibrav = 4, celldm(1) = {A / BOHR:.12f}, celldm(3) = {HEIGHT / A:.12f}, nat = 2, ntyp = 2,
 ecutwfc = 35, ecutrho = 280, assume_isolated = '2D'
/
&electrons
 conv_thr = 1e-12
/
ATOMIC_SPECIES
B 10.811 {boron.name}
N 14.007 {nitrogen.name}
ATOMIC_POSITIONS crystal
B 0.0 0.0 0.0
N 0.333333333333333 0.666666666666667 0.0
K_POINTS automatic
9 9 1 0 0 0
""", work)  # fmt: skip
        run("ph.x", f"""phonons
&inputph
 prefix = 'hbn', outdir = './tmp', tr2_ph = 1e-16, ldisp = .true.,
 nq1 = {MESH}, nq2 = {MESH}, nq3 = 1, fildyn = 'hbn.dyn'
/
""", work)  # fmt: skip
        run("q2r.x", "&input\n fildyn = 'hbn.dyn', zasr = 'no', flfrc = 'hbn.fc', loto_2d = .true.\n/\n", work)  # fmt: skip
        points = "".join("%.12f %.12f %.12f\n" % tuple(q) for q in Q)
        run("matdyn.x", f"""&input
 asr = 'no', flfrc = 'hbn.fc', flfrq = 'hbn.freq', loto_2d = .true., q_in_cryst_coord = .true.
/
{len(Q)}
{points}""", work)  # fmt: skip
        blocks, epsilon, born = dynamical(work, cell)
        values = (work / "hbn.freq").read_text().split("/", 1)[1].split()
    theirs = np.sort(
        np.array(values, dtype=float).reshape(len(Q), 10)[:, 4:] / CM, axis=1
    )
    assert len(blocks) == MESH * MESH
    # the force constants of the supercell of the mesh, C(0 i, R j) = sum_q
    # D_ij(q) e^{-i q.R} / N as q2r.x makes them
    matrix = np.diag([MESH, MESH, 1])
    lattice = _lattice_points(matrix)
    constants = np.zeros((2, len(lattice), 2, 3, 3))
    for q, d in blocks.values():
        phase = np.exp(-2j * np.pi * lattice @ q)
        for i in range(2):
            constants[i] += (phase[:, None, None, None] * d[i][None]).real / len(blocks)
    positions = np.array([[0.0, 0.0, 0.0], [1 / 3, 2 / 3, 0.0]]) @ cell
    sheet = System(positions, Box(cell, pbc=(True, True, False)), elements=["B", "N"])
    plain = Phonons(
        sheet, matrix, constants.reshape(2, -1, 3, 3), np.array([10.811, 14.007])
    )
    mine = np.sort(plain.with_dielectric(epsilon, born).frequencies(Q), axis=1)
    bare = np.sort(plain.frequencies(Q), axis=1)
    print(f"\nh-BN: eps {epsilon[0, 0]:.4f}, Z {born[0, 0, 0]:.4f}; largest |MDAPY - matdyn| "
          f"{np.abs(mine - theirs).max():.2e} THz, {np.abs(bare - theirs).max():.2e} without the correction")  # fmt: skip
    # 3.0e-3 THz of 40 (the force constants of the two programs reach the
    # images of the supercell differently), 3.7 THz without the correction;
    # the 6 x 6 mesh of 20 Å agrees to 1.6e-3
    np.testing.assert_allclose(mine, theirs, atol=5e-3)
    assert np.abs(bare - theirs).max() > 1.0
    # the longitudinal optical mode rises from Γ, the transverse one stays
    assert mine[1, -1] > mine[0, -1] + 0.3 and abs(mine[1, -2] - mine[0, -2]) < 0.01
