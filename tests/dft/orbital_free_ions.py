# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Local pseudopotentials written by the tests of the orbital-free DFT, whose
Fourier transforms are closed forms: V(r) = -Z erf(r / w) / r + A exp(-(r / s)^2),
in hartree and bohr."""

import math

import numpy as np

# Z, w, A, s: three electrons with a core that keeps them out, near the density
# of aluminum, and two electrons in a wider one
IONS = {"Al": (3.0, 1.1, 3.2, 0.9), "Mg": (2.0, 1.3, 1.6, 1.1)}


def potential(element: str, r: np.ndarray) -> np.ndarray:
    z, w, a, s = IONS[element]
    coulomb = [math.erf(x / w) / x if x > 0 else 2 / math.sqrt(math.pi) / w for x in r]
    return -z * np.array(coulomb) + a * np.exp(-((r / s) ** 2))


def transform(element: str, q: np.ndarray) -> np.ndarray:
    """v(q) in hartree bohr^3; at q = 0 without the divergence of the charge."""
    z, w, a, s = IONS[element]
    q = np.asarray(q, dtype=float)
    core = a * (math.sqrt(math.pi) * s) ** 3 * np.exp(-0.25 * (q * s) ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        ion = np.where(
            q > 1e-9,
            -4 * math.pi * z * np.exp(-0.25 * (q * w) ** 2) / q**2,
            math.pi * z * w * w,
        )
    return ion + core


def text(element: str, exchange: int = 2) -> str:
    """The psp8 file of an ion."""
    r = 0.01 * np.arange(1201)
    lines = [
        f"{element} of the tests",
        f" {13 if element == 'Al' else 12}.0 {IONS[element][0]} 20261231 zatom,zion,pspd",
        f" 8 {exchange} 0 0 {len(r)} 0 pspcod,pspxc,lmax,lloc,mmax,r2well",
        " 0 0 0 rchrg fchrg qchrg",
        " 0 0 0 0 0 nproj",
        " 0 extension_switch",
        "0",
    ]
    lines += [
        f"{i + 1} {x:.10f} {y:.16E}"
        for i, (x, y) in enumerate(zip(r, potential(element, r)))
    ]
    return "\n".join(lines) + "\n"


def write(folder, exchange: int = 2) -> dict[str, str]:
    """The files of both ions in a folder, by element."""
    files = {}
    for element in IONS:
        path = folder / f"{element}.psp8"
        path.write_text(text(element, exchange))
        files[element] = str(path)
    return files
