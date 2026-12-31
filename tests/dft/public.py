# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Public files for the tests: pseudopotentials for the tests of the DFT on
the processor, a few small files of the library of Quantum ESPRESSO, of GBRV
and of BLPS, one of each kind that read_pseudopotential reads; and the densities of states and
the tables of the heat capacity and of the electron-phonon coupling of hot
electrons that Lin, Zhigilei and Celli distribute with Phys. Rev. B 77,
075133 (2008). Downloaded once into the folder MDAPY_TEST_CACHE (default
~/.cache/mdapy/tests) and checked by their SHA-256. A test skips where a file
cannot be downloaded."""

import functools
import hashlib
import os
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

import pytest

_QE = "https://pseudopotentials.quantum-espresso.org/upf_files/"
_GBRV = "https://www.physics.rutgers.edu/gbrv/"
# the bulk-derived local pseudopotentials of Carter's group (CC BY-ND 4.0), at a commit
_BLPS = (
    "https://raw.githubusercontent.com/PrincetonUniversity/BLPSLibrary/"
    "b3406622cd129478002ef16e53044e175321ad71/"
)
_LZC = "https://compmat.org/electron-phonon-coupling/"

FILES = {
    # norm-conserving, UPF 2: von Barth and Car, LDA
    "Al.pz-vbc.UPF": (
        _QE,
        "4eab06b63f87f07ede2d5a193e6d993a09107167fd6b8647afa807342501d6e5",
    ),
    # ultrasoft, UPF 2: pslibrary 1.0.0, s, p and d projectors
    "Al.pbe-n-rrkjus_psl.1.0.0.UPF": (
        _QE,
        "cc4f5dc6afe09c8f482dc7645e6e7cca546a55f8d907c71c825c62bf85a38d3e",
    ),
    # PAW, UPF 2: pslibrary 1.0.0, one-center densities up to l = 4
    "Fe.pbe-spn-kjpaw_psl.1.0.0.UPF": (
        _QE,
        "a8c4ca198bc91c217b6b05670605b6d0c7865e8d36eb0d2154e9c33ba58e279a",
    ),
    # PAW, UPF 2: pslibrary 1.0.0, of light atoms for the hyperfine tensors
    "C.pbe-n-kjpaw_psl.1.0.0.UPF": (
        _QE,
        "8a25fbf64c4fa257c68c01dc9a96e5b23c6a5ac0b09f45f271e1c946a65ed657",
    ),
    "H.pbe-kjpaw_psl.1.0.0.UPF": (
        _QE,
        "dd48be99c7a91c4163ed123cdac938af189a9f62f382c41e3f664d00a586839d",
    ),
    "N.pbe-n-kjpaw_psl.1.0.0.UPF": (
        _QE,
        "abe5bd581a36b8873ea610a60244f5609cc3c8f2044ae382b8bff0142616fd2c",
    ),
    # ultrasoft, UPF 1: GBRV 1.0, the charges pseudized inside rinner
    "al_pbe_v1.uspp.F.UPF": (
        _GBRV,
        "0fdd0d7cf85ffb2b872041de4a9626c1f70646c4b81181b7dba92beb61f5811d",
    ),
    # ultrasoft, UPF 1: GBRV 1.4, 3s 3p 3d 4s 4p orbitals (that of SSSP 1.3)
    "ni_pbe_v1.4.uspp.F.UPF": (
        _GBRV,
        "f76b86ce60cde3d83dfcc8df79ba05478db573d158289f1b226919442d977d25",
    ),
    # local, psp8 without projectors: LDA of aluminum and silicon, PBE of aluminum
    "LDA/real/al.lda.lps": (
        _BLPS,
        "c56cb5db5b738ad3307a5beea9d2210ca7cd2f36dfbe255aaf747dc8e94adffb",
    ),
    "LDA/real/si.lda.lps": (
        _BLPS,
        "e26b53025cdc2a062c2b4a38040278b92352932dd9c946994a003d6d87fb7218",
    ),
    "GGA/real/al.gga.psp": (
        _BLPS,
        "d76ceac60058e230eac514fc419269433a33b199eb6abfa7d6ab43cde248bd1d",
    ),
    # Lin, Zhigilei and Celli: G(T_e) in 1e17 W/(m3 K), C_e(T_e) in 1e5 J/(m3 K),
    # both with T_e in 1e4 K, and the density of states they were made from,
    # states/eV/atom with the energy from the Fermi level in eV
    "G_Al.dat": (
        _LZC,
        "fbbca37ddc000b81bf4d7f037d1d2b489bc51e28064d14134dec8c2e7bd5e499",
    ),
    "Ce_Al.dat": (
        _LZC,
        "c318fe1c8a142717ad57ee594e2012816d45bd938ad0e461ccc2fd73f0c98630",
    ),
    "DOS-50K/DOS_Al.dat": (
        _LZC,
        "ff7e8154dd6644217603f68a578f174f1c5a07301bce496c5914af5b00050c62",
    ),
    "G_Cu.dat": (
        _LZC,
        "57f0befa34f9286072a9b3fdba2e8698a6ffe70f8a6e4c17ff932ec3948d9c1d",
    ),
    "Ce_Cu.dat": (
        _LZC,
        "5ac11e6ebebfc648055b096c46a2bc0b21766adcadace033a8c1cd65fc09093b",
    ),
    "DOS-50K/DOS_Cu.dat": (
        _LZC,
        "cbf970d534b0064d3d9b253808402e72885a6705e39d0741b1efb832aeb3dfe5",
    ),
    "G_Ni.dat": (
        _LZC,
        "ba197adbe6b6987df7a41b57c94f5681c51568b7f904d526572daf0c2ed5e45c",
    ),
    "Ce_Ni.dat": (
        _LZC,
        "cf79670c126d9b3b4af7c5aaebb653ebcfb9f0efa6a06a9118487a96d1c02f32",
    ),
    "DOS-50K/DOS_Ni.dat": (
        _LZC,
        "d5ffb7c93ebf0b3ea541acda197e9f68bef410070c9d87ca5097b7d097092f9a",
    ),
}


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@functools.cache
def path(name: str) -> Path:
    """The path of the public file name in the cache, downloaded if it is not
    there; a skip if it cannot be downloaded, a failure if it is not the file
    of the SHA-256 above."""
    site, digest = FILES[name]
    default = Path.home() / ".cache" / "mdapy" / "tests"
    kind = "hot-electrons" if site == _LZC else "pseudopotentials"
    target = Path(os.environ.get("MDAPY_TEST_CACHE") or default) / kind / name
    folder = target.parent

    def cached() -> bool:
        return target.is_file() and _digest(target.read_bytes()) == digest

    if cached():
        return target
    try:
        with urllib.request.urlopen(site + name, timeout=120) as response:
            data = response.read()
    except OSError as error:
        if isinstance(error, urllib.error.HTTPError):
            # it holds the connection, which would be reported in a later test
            error.close()
        pytest.skip(f"{name} could not be downloaded from {site}: {error}")
    if _digest(data) != digest:
        pytest.fail(f"{site}{name} is not the file of SHA-256 {digest}")
    folder.mkdir(parents=True, exist_ok=True)
    # whole or not at all, for the workers of pytest-xdist that download it too
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as part:
        part.write(data)
    try:
        os.replace(part.name, target)
    except OSError:
        # on Windows, while another worker reads the one it put there
        os.unlink(part.name)
        if not cached():
            raise
    return target
