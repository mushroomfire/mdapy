# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The tests in parts of about the same time, which CI runs side by side
(MDAPY_TEST_PART=k/n, tests/conftest.py).

A part takes whole files, so that the fixtures of a module run once, and the
examples of the documentation one by one, as they take most of the time. The
seconds of each come from durations.json; refresh it from the reports of a whole
run, such as those that the coverage jobs of CI keep: ``python tests/parts.py
times-*.xml``.
"""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

#: The seconds of each file and of each example of the documentation.
DURATIONS = Path(__file__).with_name("durations.json")
#: The file whose tests are shared out one by one.
ONE_BY_ONE = "tests/test_docs.py"
#: The seconds of a file or test that durations.json does not hold yet.
UNKNOWN = 10.0


def unit(nodeid: str) -> str:
    """The unit a test goes with: its file, or itself in ONE_BY_ONE."""
    path = nodeid.split("::")[0]
    return nodeid if path == ONE_BY_ONE else path


def part_of(nodeids: list[str], seconds: dict[str, float], n: int) -> dict[str, int]:
    """The part, 0 to n - 1, of each test: the units, longest first, each to
    the part of the least time so far; the same for every part that collects
    the same tests."""
    units: dict[str, list[str]] = {}
    for nodeid in nodeids:
        units.setdefault(unit(nodeid), []).append(nodeid)
    cost = {name: seconds.get(name, UNKNOWN) for name in units}
    loads = [0.0] * n
    parts = {}
    for name in sorted(units, key=lambda name: (-cost[name], name)):
        k = loads.index(min(loads))
        loads[k] += cost[name]
        for nodeid in units[name]:
            parts[nodeid] = k
    return parts


def durations(*junit: str) -> dict[str, float]:
    """The seconds of each unit in the junit reports of pytest."""
    seconds: dict[str, float] = {}
    for case in (c for f in junit for c in ET.parse(f).getroot().iter("testcase")):
        if not case.get("classname"):  # not a test of a file, as an error of collection
            continue
        names = case.get("classname", "").split(".")
        path = []
        for name in names:
            path.append(name)
            if name.startswith("test_"):
                break
        nodeid = "/".join(path) + ".py::" + case.get("name", "")
        key = unit(nodeid)
        seconds[key] = seconds.get(key, 0.0) + float(case.get("time") or 0.0)
    return {key: round(value, 1) for key, value in sorted(seconds.items())}


if __name__ == "__main__":
    DURATIONS.write_text(json.dumps(durations(*sys.argv[1:]), indent=0) + "\n")
