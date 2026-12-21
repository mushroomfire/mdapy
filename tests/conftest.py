# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

import importlib.util
import json
import os
import re

# Figures drawn off screen: on macOS the default backend makes every process
# that draws an application with an icon in the Dock, the workers of pytest
# and the processes the examples of the documentation start among them.
os.environ.setdefault("MPLBACKEND", "Agg")

import pytest  # noqa: E402

import mdapy  # noqa: E402

# OVITO and freud both use voro++: the Voronoi tessellation of whichever is
# loaded second crashes. OVITO is loaded first, before any test module
# imports freud, and freud's Voronoi tessellation runs in processes of its own.
if importlib.util.find_spec("ovito") is not None:
    import ovito.modifiers  # noqa: F401


def lammps_package_missing(error: BaseException) -> str | None:
    """The package a LAMMPS binary said it lacks in this error, or None."""
    found = re.search(r"is part of the (\S+) package which is not", str(error))
    return found[1] if found else None


@pytest.hookimpl(wrapper=True)
def pytest_pyfunc_call(pyfuncitem):
    """A LAMMPS without a package that a test needs skips the test. CI checks
    that its LAMMPS has the packages, so that nothing is skipped there."""
    try:
        return (yield)
    except Exception as error:
        package = lammps_package_missing(error)
        if package is None:
            raise
        pytest.skip(f"LAMMPS without the {package} package")


def pytest_collection_modifyitems(config, items):
    """With MDAPY_TEST_PART=k/n, only the k-th of n parts of about the same
    time (tests/parts.py), as CI runs them side by side."""
    part = os.environ.get("MDAPY_TEST_PART")
    if not part:
        return
    from parts import DURATIONS, part_of

    k, n = (int(word) for word in part.split("/"))
    if not 1 <= k <= n:
        raise pytest.UsageError(f"MDAPY_TEST_PART={part}: k/n with 1 <= k <= n")
    seconds = json.loads(DURATIONS.read_text(encoding="utf-8"))
    parts = part_of([item.nodeid for item in items], seconds, n)
    kept = [item for item in items if parts[item.nodeid] == k - 1]
    config.hook.pytest_deselected(
        items=[item for item in items if parts[item.nodeid] != k - 1]
    )
    items[:] = kept


@pytest.fixture(autouse=True)
def _restore_num_threads():
    """Every test starts and ends with the same global thread setting."""
    before = mdapy.get_num_threads()
    yield
    mdapy.set_num_threads(before)
