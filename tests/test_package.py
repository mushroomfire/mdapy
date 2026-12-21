# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

import re
import tomllib
from pathlib import Path

from packaging.requirements import Requirement

import mdapy


def test_version_is_pep440():
    assert re.fullmatch(r"\d+\.\d+\.\d+((a|b|rc)\d+)?(\.dev\d+)?", mdapy.__version__)


def test_the_build_knows_its_commit():
    # the hash of the sources it was built from, with -dirty for changes not
    # committed, or unknown outside a git checkout (cmake/commit.cmake)
    from mdapy import _core

    assert re.fullmatch(r"[0-9a-f]{40}(-dirty)?|unknown", _core.commit)


def test_public_names_exist():
    for name in mdapy.__all__:
        assert hasattr(mdapy, name), name


def test_errors_and_units_are_importable_as_modules():
    from mdapy.errors import Cancelled
    from mdapy.units import BOLTZMANN

    assert mdapy.errors.Cancelled is Cancelled
    assert mdapy.units.BOLTZMANN == BOLTZMANN


def test_the_gpu_part_is_of_the_version_of_mdapy():
    """mdapy-cuda12 takes its version from MDAPY, and the extra cuda12 of
    MDAPY asks for that version; the package carries the license of MDAPY."""
    root = Path(__file__).parent.parent
    project = tomllib.loads((root / "pyproject.toml").read_text())
    (requirement,) = project["project"]["optional-dependencies"]["cuda12"]
    assert requirement.startswith(f"mdapy-cuda12=={mdapy.__version__};")
    extras = project["project"]["optional-dependencies"]
    # cuda12-vendor: the GPU part with NVIDIA's libraries for DFT(kernels="vendor")
    vendor = [Requirement(spec).name for spec in extras["cuda12-vendor"]]
    assert extras["cuda12-vendor"][0] == requirement
    assert vendor == [
        "mdapy-cuda12",
        "nvidia-cublas-cu12",
        "nvidia-cufft-cu12",
        "nvidia-cusolver-cu12",
    ]
    for platform, machine, cuda, rocm in (
        ("win32", "AMD64", True, False),
        ("win32", "ARM64", False, False),
        ("linux", "x86_64", True, True),
        ("linux", "aarch64", True, False),
        ("darwin", "arm64", False, False),
    ):
        env = {"sys_platform": platform, "platform_machine": machine}
        for name in ("cuda12", "cuda12-vendor", "rocm6"):
            expected = rocm if name == "rocm6" else cuda
            for spec in extras[name]:
                assert Requirement(spec).marker.evaluate(env) == expected
    plugin = tomllib.loads((root / "cuda12" / "pyproject.toml").read_text())
    version = plugin["tool"]["scikit-build"]["metadata"]["version"]
    assert version["input"] == "../src/mdapy/__init__.py"
    assert (
        version["regex"]
        == project["tool"]["scikit-build"]["metadata"]["version"]["regex"]
    )
    assert (root / "cuda12" / "LICENSE").read_text() == (root / "LICENSE").read_text()
    # mdapy-rocm6, the same for AMD GPUs
    (requirement,) = project["project"]["optional-dependencies"]["rocm6"]
    assert requirement.startswith(f"mdapy-rocm6=={mdapy.__version__};")
    amd = tomllib.loads((root / "rocm6" / "pyproject.toml").read_text())
    assert (
        amd["tool"]["scikit-build"]["metadata"]
        == plugin["tool"]["scikit-build"]["metadata"]
    )
    assert (root / "rocm6" / "LICENSE").read_text() == (root / "LICENSE").read_text()
