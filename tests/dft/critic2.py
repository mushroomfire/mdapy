# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""critic2 (GPL-3, built apart) run live for the tests of Bader's partition:
the weight method of Yu and Trinkle (YT) on fields written as cube files with
every digit. CRITIC2 names the program, else critic2 on the PATH; the tests
that need it are skipped without it."""

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest


def _program() -> str:
    found = os.environ.get("CRITIC2") or shutil.which("critic2")
    if not found:
        pytest.skip("no critic2")
    return found


def write_cube(path, values, cell, numbers, positions) -> None:
    """A cube file of values (n1, n2, n3) on the grid of the cell (rows,
    bohr), the atoms of atomic numbers at positions (bohr), the origin at 0."""
    grid = values.shape
    lines = ["MDAPY test", "a field on the grid of a cell"]
    lines.append(f"{len(numbers):5d} {0.0:.12f} {0.0:.12f} {0.0:.12f}")
    for n, row in zip(grid, np.asarray(cell, dtype=float)):
        step = row / n
        lines.append(f"{n:5d} {step[0]:.15f} {step[1]:.15f} {step[2]:.15f}")
    for z, p in zip(numbers, positions):
        lines.append(f"{int(z):5d} {float(z):.6f} {p[0]:.15f} {p[1]:.15f} {p[2]:.15f}")
    flat = np.asarray(values, dtype=float).reshape(-1)
    body = "\n".join(
        " ".join(f"{x:.15e}" for x in flat[i : i + 6]) for i in range(0, len(flat), 6)
    )
    Path(path).write_text("\n".join(lines) + "\n" + body + "\n")


def yt(reference, integrand, cell, numbers, positions) -> tuple[np.ndarray, np.ndarray]:
    """critic2's YT: the volume (bohr^3) of the basin of each atom and the
    integral of integrand over it, the basins of the reference (both (n1, n2,
    n3), per bohr^3, on the grid of the cell in bohr), from its table of the
    integrated atomic properties (nine digits)."""
    exe = _program()
    with tempfile.TemporaryDirectory() as work:
        write_cube(Path(work, "ref.cube"), reference, cell, numbers, positions)
        write_cube(Path(work, "val.cube"), integrand, cell, numbers, positions)
        Path(work, "in.cri").write_text(
            "crystal ref.cube\nload ref.cube\nload val.cube\n"
            "reference 1\nintegrable 2\nyt\n"
        )
        out = subprocess.run([exe, "in.cri"], cwd=work, capture_output=True, text=True,
                             check=True, timeout=1800).stdout  # fmt: skip
    table = out[out.index("* Integrated atomic properties") :]
    table = table[: table.index("-----")]
    rows = [
        line.split()
        for line in table.splitlines()
        if re.match(r"^\s+\d+\s+\d+\s+\d+\s", line)
    ]
    volumes = np.array([float(r[6]) for r in rows])
    integrals = np.array([float(r[-1]) for r in rows])
    return volumes, integrals
