# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

import json

from parts import DURATIONS, ONE_BY_ONE, durations, part_of

NODEIDS = [
    "tests/a/test_x.py::test_1",
    "tests/a/test_x.py::test_2",
    "tests/b/test_y.py::TestY::test_3",
    "tests/test_z.py::test_4",
    f"{ONE_BY_ONE}::test_examples_run[one.md]",
    f"{ONE_BY_ONE}::test_examples_run[two.md]",
    "tests/test_new.py::test_5",
]
SECONDS = {
    "tests/a/test_x.py": 40.0,
    "tests/b/test_y.py": 30.0,
    "tests/test_z.py": 5.0,
    f"{ONE_BY_ONE}::test_examples_run[one.md]": 50.0,
    f"{ONE_BY_ONE}::test_examples_run[two.md]": 20.0,
}


def test_every_test_in_one_part():
    for n in (1, 2, 3, 7):
        parts = part_of(NODEIDS, SECONDS, n)
        assert sorted(parts) == sorted(NODEIDS)
        assert set(parts.values()) <= set(range(n))


def test_files_stay_together_and_examples_split():
    # six units (four files, two examples) in six parts: one each
    parts = part_of(NODEIDS, SECONDS, 6)
    assert len(set(parts.values())) == 6
    assert parts["tests/a/test_x.py::test_1"] == parts["tests/a/test_x.py::test_2"]
    one, two = (
        f"{ONE_BY_ONE}::test_examples_run[{name}.md]" for name in ("one", "two")
    )
    assert parts[one] != parts[two]


def test_longest_first_to_the_lightest_part():
    # 50, 40, 30 open the parts; 20 joins 30, the unknown file (10 s) joins 40,
    # and 5 joins the first of the equal parts: 55, 50, 50
    parts = part_of(NODEIDS, SECONDS, 3)
    totals = [0.0] * 3
    for name, seconds in [*SECONDS.items(), ("tests/test_new.py", 10.0)]:
        member = next(nodeid for nodeid in NODEIDS if nodeid.startswith(name))
        totals[parts[member]] += seconds
    assert totals == [55.0, 50.0, 50.0]


def test_the_same_parts_whatever_the_order():
    assert part_of(NODEIDS, SECONDS, 3) == part_of(NODEIDS[::-1], SECONDS, 3)


def test_durations_of_a_junit_report(tmp_path):
    report = tmp_path / "run.xml"
    report.write_text(
        "<testsuites><testsuite>"
        '<testcase classname="tests.a.test_x" name="test_1" time="1.5"/>'
        '<testcase classname="tests.a.test_x.TestX" name="test_2" time="2.0"/>'
        '<testcase classname="tests.test_docs" name="test_examples_run[one.md]" time="3"/>'
        "</testsuite></testsuites>"
    )
    assert durations(str(report)) == {
        "tests/a/test_x.py": 3.5,
        f"{ONE_BY_ONE}::test_examples_run[one.md]": 3.0,
    }


def test_the_table_is_read():
    seconds = json.loads(DURATIONS.read_text(encoding="utf-8"))
    assert all(isinstance(value, float) for value in seconds.values())
    assert any(name.startswith(ONE_BY_ONE) for name in seconds)
