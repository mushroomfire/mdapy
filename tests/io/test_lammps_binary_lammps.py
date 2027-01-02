# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Binary dumps of LAMMPS against the text dumps of the same run. Skipped
where LAMMPS is not installed."""

import numpy as np
import pytest

import mdapy

lammps = pytest.importorskip("lammps")

# a general triclinic box needs the lattice and the atoms to be built in it
BOXES = {
    "orthogonal": "lattice fcc 3.6\nregion b block 0 3 0 3 0 2\ncreate_box 2 b\n"
    "create_atoms 1 box",
    "tilted": "lattice fcc 3.6\nregion b prism 0 3 0 3 0 2 0.5 0.3 0.2\n"
    "create_box 2 b\ncreate_atoms 1 box",
    "general": "lattice custom 3.6 a1 1 0 0 a2 0 1 0 a3 0 0 1 basis 0 0 0 "
    "basis 0.5 0.5 0 basis 0.5 0 0.5 basis 0 0.5 0.5 triclinic/general\n"
    "create_box 2 NULL 0 3 0 3 0 2\ncreate_atoms 1 box",
}
COLUMNS = "id type q x y z xu yu zu vx vy vz fx fy fz ix iy iz c_s[*]"


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("units", ["metal", "real"])
@pytest.mark.parametrize("shape", BOXES)
def test_as_the_text_dump(tmp_path, shape, units):
    general = "triclinic/general yes " if shape == "general" else ""
    lmp = lammps.lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
    try:
        lmp.commands_string(
            f"units {units}\natom_style charge\nboundary p p f\n{BOXES[shape]}\n"
            "set type 1 type/fraction 2 0.5 1234\nset type 1 charge 0.5\n"
            "mass * 63.5\nvelocity all create 300 111\n"
            "pair_style zero 3.0\npair_coeff * *\ncompute s all stress/atom NULL\n"
            f"dump b all custom 5 {tmp_path}/b.bin {COLUMNS}\n"
            f"dump t all custom 5 {tmp_path}/t.dump {COLUMNS}\n"
            f"dump a all atom 5 {tmp_path}/a.bin\n"
            f"dump at all atom 5 {tmp_path}/a.dump\n"
            f"dump_modify b units yes time yes sort id {general}\n"
            f"dump_modify t units yes time yes sort id format float %.17g {general}\n"
            f"dump_modify a sort id scale no\ndump_modify at sort id scale no\n"
            "fix 1 all nve\nrun 10\n"
        )
    finally:
        lmp.close()
    for binary, text, tolerance in (("b.bin", "t.dump", 0), ("a.bin", "a.dump", 1e-5)):
        ours = list(mdapy.io.read_trajectory(tmp_path / binary))
        theirs = list(mdapy.io.read_trajectory(tmp_path / text))
        assert len(ours) == len(theirs) == 3
        for a, b in zip(ours, theirs):
            assert a.info == pytest.approx(b.info)
            assert a.table.columns == b.table.columns
            for name in a.table.columns:
                np.testing.assert_allclose(
                    a[name].astype(float),
                    b[name].astype(float),
                    rtol=tolerance,  # %g of dump atom has six digits
                    atol=max(tolerance, 1e-12),
                )
            np.testing.assert_allclose(
                a.box.matrix, b.box.matrix, atol=max(tolerance, 1e-12)
            )
            np.testing.assert_allclose(
                a.box.origin, b.box.origin, atol=max(tolerance, 1e-12)
            )
            assert a.box.pbc.tolist() == b.box.pbc.tolist()


def test_elements_and_several_processes(tmp_path):
    """Element names are not in the binary file, and the atoms that each
    process wrote come in chunks."""
    lmp = lammps.lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
    try:
        lmp.commands_string(
            f"units metal\n{BOXES['orthogonal']}\n"
            "set type 1 type/fraction 2 0.5 1234\nmass * 63.5\n"
            f"dump b all custom 1 {tmp_path}/b.bin id element x y z\n"
            f"dump t all custom 1 {tmp_path}/t.dump id element x y z\n"
            "dump_modify b element Cu Ni sort id\n"
            "dump_modify t element Cu Ni sort id\nrun 0\n"
        )
    finally:
        lmp.close()
    ours = mdapy.io.read(tmp_path / "b.bin", elements=["Cu", "Ni"])
    theirs = mdapy.io.read(tmp_path / "t.dump")
    assert ours["element"].tolist() == theirs["element"].tolist()
    assert "element" not in mdapy.io.read(tmp_path / "b.bin").table.columns
