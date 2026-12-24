# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The bands of the Hamiltonian put together in Python at the density of a field
(at_density) are those of the field, at the k-points of its mesh: without
spin, with spin, with ultrasoft pseudopotentials and with PAW datasets."""

import numpy as np
import pytest

from mdapy.calculators._dft import scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu

if gpu.module().device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
FCC = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]) * 4.05 / 2 / BOHR
BCC = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]) * 2.83 / 2 / BOHR


@pytest.mark.parametrize("name, cell, cutoff, moment", [
    ("Al_std.upf", FCC, 10.0, None),
    ("Fe_std.upf", BCC, 25.0, 2.5),
    ("pslibrary/Fe.pbe-spn-rrkjus_psl.1.0.0.UPF", BCC, 20.0, 2.5),
    ("pslibrary/Fe.pbe-spn-kjpaw_psl.1.0.0.UPF", BCC, 20.0, 2.5),
])  # fmt: skip
def test_the_bands_of_a_field(name, cell, cutoff, moment):
    from dft import at_density

    pp = read_upf(espresso.pseudo(name))
    site = [[0.0, 0.0, 0.0]]
    r = scf.run(cell, site, [0], [pp], cutoff, kgrid=(3, 3, 3), smearing="gaussian", sigma=0.02,
                magmoms=None if moment is None else [moment], energy_tolerance=1e-12,
                density_tolerance=1e-14, symmetry=False)  # fmt: skip
    assert r["converged"]
    spins, count = r["spins"], len(r["kpoints"])
    held = np.asarray(r["occupations"]).reshape(spins, count, -1)[:, :4] > 1e-8
    levels = np.asarray(r["eigenvalues"]).reshape(spins, count, -1)[:, :4]
    arguments = (cell, site, [0], [pp], r["density"], tuple(r["grid"]), cutoff,
                 (8 if pp.ultrasoft else 4) * cutoff, scf.functional_of([pp]))  # fmt: skip
    options = dict(smooth_grid=tuple(r["smooth_grid"]), becsum=r.get("becsum"))
    for spin in range(spins):
        h = at_density.hamiltonian(*arguments, spin=spin, **options)
        own, _ = at_density.snapshots(h, np.asarray(r["kpoints"])[:4], held.shape[-1], tolerance=1e-10)  # fmt: skip
        np.testing.assert_allclose(own[held[spin]], levels[spin][held[spin]], atol=1e-8)
