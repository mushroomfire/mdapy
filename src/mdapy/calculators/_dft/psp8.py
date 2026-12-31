# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Local pseudopotentials of ABINIT's format psp8 without projectors, such as
the bulk-derived ones of the BLPS library (.lps, .psp), in hartree atomic
units as the file; and read_pseudopotential, which tells the formats apart by
their content, as these files have no extension of their own."""

import hashlib
from pathlib import Path

import numpy as np

from mdapy.calculators._dft.upf import Pseudopotential, _float, read_upf
from mdapy.errors import InvalidParameter

# pspxc of ABINIT, or minus the numbers of libxc, to the name of the functional;
# LDA with the correlation of Perdew and Zunger (2) becomes that of Perdew and
# Wang, both fits of the same energies
_FUNCTIONALS = {2: "LDA", 7: "LDA", -1012: "LDA", 11: "PBE", -101130: "PBE", -116133: "PBESOL"}  # fmt: skip

_REACH = 12.0  # bohr, the least length of the mesh, -Z / r where a file ends before


def _code(text: str) -> int | None:
    """pspcod, the number that opens the third line of a file of ABINIT; None
    if the file is not one."""
    lines = text.splitlines()
    try:
        [_float(x) for x in lines[1].split()[:2]]
        return [int(x) for x in lines[2].split()[:5]][0]
    except (IndexError, ValueError):
        return None


def read_pseudopotential(path: str | Path) -> Pseudopotential:
    """The pseudopotential of a file: UPF, or a local one in psp8.

    Raises
    ------
    InvalidParameter
        For any other file, and what read_upf and read_psp8 refuse.
    """
    path = Path(path)
    text = path.read_bytes().decode("utf-8", errors="replace")
    if "<UPF" in text or "<PP_HEADER" in text:
        return read_upf(path)
    code = _code(text)
    if code == 8:
        return read_psp8(path)
    if code is not None:
        raise InvalidParameter(
            f"{path.name}: a pseudopotential of ABINIT with pspcod = {code}; of its "
            "formats only psp8 without projectors is read"
        )
    raise InvalidParameter(
        f"{path.name}: neither a UPF file nor a local pseudopotential in psp8"
    )


def read_psp8(path: str | Path) -> Pseudopotential:
    """The local pseudopotential of a psp8 file without projectors. The file
    holds no density of the free atom and no orbitals: atom is zeros. A mesh
    that ends before 12 bohr is continued, the potential as -Z / r.

    Raises
    ------
    InvalidParameter
        For a file with projectors, spin-orbit terms or a core charge, or one
        whose potential is cut short or does not end as -Z / r.
    """
    from mdapy.elements import SYMBOLS

    path = Path(path)
    raw = path.read_bytes()
    lines = raw.decode("utf-8", errors="replace").splitlines()
    try:
        number, valence = (_float(x) for x in lines[1].split()[:2])
        _, exchange, lmax, _, mesh = (int(x) for x in lines[2].split()[:5])
        core = _float(lines[3].split()[1])
        projectors = [int(x) for x in lines[4].split()[: lmax + 1]]
        extension = int(lines[5].split()[0])
        element = SYMBOLS[round(number) or len(SYMBOLS)]  # 0 is no element
    except (IndexError, ValueError):
        raise InvalidParameter(
            f"{path.name}: the header of psp8 is not whole"
        ) from None
    if any(projectors) or extension > 1:
        raise InvalidParameter(
            f"{path.name}: a psp8 file with projectors; only local pseudopotentials are "
            "read from psp8. Take the UPF file of the same pseudopotential, which "
            "PseudoDojo and ONCVPSP give too"
        )
    if core > 0:
        raise InvalidParameter(
            f"{path.name}: a psp8 file with a core charge; take a UPF file"
        )
    try:
        table = np.array(
            [[_float(x) for x in line.split()[1:3]] for line in lines[7 : 7 + mesh]]
        )
        r, local = table.T
    except ValueError:
        r = local = np.zeros(0)
    if len(r) != mesh or mesh < 3:
        raise InvalidParameter(
            f"{path.name}: {len(r)} of {mesh} points of the potential"
        )
    step = r[-1] / (mesh - 1)
    if step <= 0 or np.abs(r - step * np.arange(mesh)).max() > 1e-6:
        raise InvalidParameter(f"{path.name}: the radial mesh is not uniform from 0")
    if abs(r[-1] * local[-1] + valence) > 1e-3 * valence:
        raise InvalidParameter(
            f"{path.name}: the potential does not end as -Z / r with Z = {valence:g}"
        )
    if r[-1] < _REACH:  # the start from Gaussian atoms needs room
        full = step * np.arange(int(np.ceil(_REACH / step)) + 1)
        local = np.concatenate([local, -valence / full[mesh:]])
        r, mesh = full, len(full)
    return Pseudopotential(
        element=element,
        valence=valence,
        functional=_FUNCTIONALS.get(exchange, f"pspxc = {exchange}"),
        r=r,
        rab=np.full(mesh, step),
        local=local,
        projectors=(),
        dij=np.zeros((0, 0)),
        core=None,
        atom=np.zeros(mesh),
        orbitals=(),
        digest=hashlib.sha256(raw).hexdigest(),
        reach=float(r[-1]),  # silicon of BLPS ends at 10.5 bohr
    )
