# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The versions and the machine, as an issue should tell them."""

import importlib.metadata
import os
import platform
import shutil
import sys
from typing import TextIO

import numpy as np

from mdapy import __version__, _core
from mdapy.core.threads import get_num_threads

# what MDAPY requires besides numpy, and what its code uses when installed, by
# the names pip knows them under
_REQUIRED = ("polars", "matplotlib", "spglib", "seekpath")
_OPTIONAL = (
    "ase",
    "freud-analysis",
    "lammps",
    "mdapy-cuda12",
    "mdapy-rocm6",
    "nvidia-cublas-cu12",
    "nvidia-cufft-cu12",
    "nvidia-cusolver-cu12",
    "ovito",
    "pymatgen-core",
    "torch",
)
# the column of the names: the longest, nvidia-cusolver-cu12, and a space
_WIDTH = 21


def _installed(package: str) -> str:
    # read from the files of the package, as importing one can take seconds
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _glibc() -> tuple[tuple[str, str], ...]:
    """The row of the C library of Linux, of the version in use; none elsewhere."""
    try:
        found = os.confstr("CS_GNU_LIBC_VERSION")
    except (
        AttributeError,
        ValueError,
        OSError,
    ):  # Windows has no confstr, macOS no name
        return ()
    return (("glibc", found.split()[-1]),) if found else ()


def _gpu_part() -> str:
    """Where the GPU part of MDAPY comes from, and the GPU it runs on."""
    from mdapy.calculators import _gpu
    from mdapy.errors import InvalidParameter

    try:
        found = _gpu.module()
    except InvalidParameter as error:  # a package of another version
        return str(error)
    if found is None:
        return "none"
    package = found.__name__.split(".")[0]
    where = "built with MDAPY" if package == "mdapy" else package.replace("_", "-")
    try:
        device = found.device_name()
    except RuntimeError as error:
        device = str(error)
    return f"{where}; {device}"


def show_versions(file: TextIO | None = None) -> None:
    """Print the versions of MDAPY, Python and the packages MDAPY depends on,
    and the processor, memory and GPU of this machine, to paste into an issue.

    Parameters
    ----------
    file : text stream, optional
        Where to print them; the standard output by default.
    """
    memory = _core.core.memory_bytes()
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]
    blocks = (
        (
            ("MDAPY", __version__),
            ("Atom indices", f"{_core.index_bits} bits"),
            ("Python", sys.version.replace("\n", " ")),
            ("Platform", platform.platform()),
            *_glibc(),
        ),
        (
            ("CPU", _core.core.cpu_name() or platform.machine()),
            (
                "Logical CPUs",
                f"{os.cpu_count()}, {_core.core.hardware_threads()} usable",
            ),
            ("MDAPY threads", str(get_num_threads())),
            ("Memory", f"{memory / 2**30:.1f} GB" if memory else "unknown"),
            ("GPU", _core.visualization.gpu_device() or "none found"),
            ("GPU part", _gpu_part()),
            ("FFmpeg", "found" if shutil.which("ffmpeg") else "not found"),
        ),
        (
            ("numpy", f"{np.__version__} ({blas})"),
            *((package, _installed(package)) for package in _REQUIRED),
        ),
        tuple((package, _installed(package)) for package in _OPTIONAL),
    )
    text = "\n\n".join(
        "\n".join(f"{name:<{_WIDTH}}{value}" for name, value in block)
        for block in blocks
    )
    print(text, file=file)
