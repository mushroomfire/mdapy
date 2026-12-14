# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Voronoi cells against LAMMPS compute voronoi/atom (voro++, the VORONOI
package). Skipped where LAMMPS is not installed. LAMMPS runs in a process of
its own: freud, which other tests load, holds a voro++ too, with which the
compute crashes."""

import subprocess
import sys

import numpy as np
import pytest

import mdapy
from mdapy.analysis import VoronoiAnalysis

from lattices import crystal

pytest.importorskip("lammps")

# the data file, the boundaries and the file of the volumes and the numbers of
# faces, by atom; nothing is written by a LAMMPS without the package
VORO = """
import sys
import numpy as np
from lammps import lammps

data, boundary, out = sys.argv[1:]
lmp = lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
if "VORONOI" in lmp.installed_packages:
    lmp.commands_string(f'''
units metal
atom_style atomic
boundary {boundary}
read_data {data}
mass * 1.0
pair_style zero 6.0
pair_coeff * *
compute voronoi all voronoi/atom
run 0
''')
    n = lmp.extract_global("nlocal")
    order = np.argsort(np.array(lmp.numpy.extract_atom("id")[:n]))
    np.save(out, np.array(lmp.numpy.extract_compute("voronoi", 1, 2)[:n])[order])
lmp.close()
"""


@pytest.mark.parametrize("pbc", [True, (True, False, True)])
def test_volumes_and_faces_as_voro(tmp_path, pbc):
    system = crystal("fcc", 3.6, (4, 4, 4), jitter=0.25, seed=13)
    pbc = np.broadcast_to(pbc, 3)
    # vacuum along non-periodic directions, so that every atom is inside
    matrix = system.box.matrix * np.where(pbc, 1.0, 1.5)[:, None]
    shift = np.where(pbc, 0.0, 0.25) @ matrix
    system = mdapy.System(
        system["positions"] + shift, mdapy.Box(matrix, pbc=pbc), elements="Cu"
    )
    data = tmp_path / "in.data"
    mdapy.io.write(data, system)
    boundary = " ".join("p" if p else "f" for p in system.box.pbc)
    out = tmp_path / "cells.npy"
    subprocess.run(
        [sys.executable, "-c", VORO, str(data), boundary, str(out)], check=True
    )
    if not out.exists():
        pytest.skip("LAMMPS without the VORONOI package")
    cells = np.load(out)
    result = VoronoiAnalysis(faces=True).compute(system)
    np.testing.assert_allclose(result.volume, cells[:, 0], rtol=1e-10)
    # LAMMPS counts the walls of the box among the faces; coordination does not
    faces = np.diff(result.offsets)
    np.testing.assert_array_equal(faces, cells[:, 1])
    walls = np.add.reduceat(result.j < 0, result.offsets[:-1])
    np.testing.assert_array_equal(result.coordination, faces - walls)
    assert walls.any() == (not np.all(pbc))
