# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The zero-field splitting against PyZFS (github.com/MICCoMpy/pyzfs) on the same
orbitals, run live by the Python that MDAPY_PYZFS names, that of an environment
of its own; skipped without it. PyZFS sums over the periodic images without the
term of G = 0, as _spin_spin(periodic=True) does, and has the factor
1 / (2 S (2S - 1)) of S = 1 for every spin."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from mdapy.properties._zero_field import _spin_spin

from .test_zero_field import gaussian, orthonormal, waves

# orbitals on a grid into PyZFS by its class of loaders of wavefunctions
DRIVER = """
import json, sys
import numpy as np
from ase import Atoms
from pyzfs.common.cell import Cell
from pyzfs.common.ft import FourierTransform
from pyzfs.common.wfc.baseloader import WavefunctionLoader
from pyzfs.common.wfc.wavefunction import Wavefunction
from pyzfs.zfs.main import ZFSCalculation

data = np.load(sys.argv[1])
psi, ups = data["orbitals"], int(data["ups"])

class Loader(WavefunctionLoader):
    def scan(self):
        names = [("up", i) if i < ups else ("down", i - ups) for i in range(len(psi))]
        self.wfc = Wavefunction(
            Cell(Atoms(cell=data["cell"], pbc=True)), FourierTransform(*psi.shape[1:]),
            ups, len(psi) - ups, names, [""] * len(psi), gamma=False)
    def load(self, iorbs, sdm):
        for i, one in enumerate(psi):
            self.wfc.set_psir(i, one)

run = ZFSCalculation(Loader())
run.solve()
print(json.dumps(np.asarray(run.D).tolist()))
"""


@pytest.mark.parametrize(("ups", "downs"), [(3, 1), (4, 1)])
def test_against_pyzfs(ups, downs, tmp_path):
    python = os.environ.get("MDAPY_PYZFS")
    if not python:
        pytest.skip("MDAPY_PYZFS names no Python with PyZFS")
    rng = np.random.default_rng(8)
    cell = np.array([[7.0, 0.0, 0.0], [0.5, 7.5, 0.0], [0.0, -0.5, 8.0]])
    miller, g = waves(cell, 8.0)
    rows, _ = orthonormal(
        np.stack(
            [
                gaussian(g, cell, 3.5 + rng.uniform(-1, 1, 3), a)
                for a in (0.9, 1, 1.1, 1.3, 1.5)
            ]
        )
    )
    turned = np.linalg.qr(rng.normal(size=(5, 5)))[0]
    up = turned[:ups] @ rows
    down = np.linalg.qr(turned + 0.2 * rng.normal(size=(5, 5)))[0][:downs] @ rows
    # the grid that holds products of two orbitals
    shape = tuple(4 * int(n) + 4 for n in np.abs(miller).max(axis=0))
    boxes = np.zeros((ups + downs, *shape), dtype=complex)
    boxes[(slice(None), *np.mod(miller, shape).T)] = np.concatenate([up, down])
    file = tmp_path / "orbitals.npz"
    np.savez(file, orbitals=np.fft.ifftn(boxes, axes=(1, 2, 3)), ups=ups, cell=cell)
    script = tmp_path / "driver.py"
    script.write_text(DRIVER)
    done = subprocess.run(
        [python, "-I", str(script), str(file)],
        capture_output=True, text=True, timeout=600, cwd=tmp_path,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    theirs = np.array(json.loads(done.stdout.strip().splitlines()[-1]))
    spin = (ups - downs) / 2
    ours = _spin_spin(up, down, miller, cell, periodic=True)
    size = np.abs(ours.tensor).max()
    print(f"\nS = {spin}: PyZFS / ours", np.abs(theirs).max() / size, file=sys.stderr)
    np.testing.assert_allclose(
        theirs / (spin * (2 * spin - 1)), ours.tensor, atol=2e-6 * size
    )
