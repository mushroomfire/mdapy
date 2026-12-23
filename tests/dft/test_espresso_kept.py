# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The runs of Quantum ESPRESSO kept in MDAPY_REFERENCE_CACHE (espresso._kept):
one run for one input, another for another input, pseudopotential or program,
and none kept without the folder or of a run that failed."""

import sys

import pytest

from dft import espresso

if sys.platform == "win32":
    pytest.skip("the stand-in for pw.x is not a program there", allow_module_level=True)


@pytest.fixture
def made(tmp_path, monkeypatch):
    """A function that runs a stand-in for pw.x of an input with the
    pseudopotential X.upf holding a text, as a new process would, and the
    inputs it was called with."""
    calls = []

    def run(text, threads=4):
        calls.append(text)
        if "fails" in text:
            raise RuntimeError("no convergence")
        return text.upper(), {"a": "1"}, ("x", ("y",))

    def start(what, upf="one", program="6", folder="pseudo"):
        for name, content in ((f"{folder}/X.upf", upf), ("bin/pw.x", program)):
            path = tmp_path / name
            path.parent.mkdir(exist_ok=True)
            path.write_text(content)
        (tmp_path / "bin/pw.x").chmod(0o755)
        monkeypatch.setenv("PATH", str(tmp_path / "bin"))
        espresso._digest.cache_clear()
        text = f"pseudo_dir = '{tmp_path / folder}'\n X 1.0 X.upf\n{what}"
        found = espresso._kept(run)(text, threads=2)
        assert found == (text.upper(), {"a": "1"}, ("x", ("y",))) or folder != "pseudo"
        return found

    return start, calls


def test_one_run_for_one_input(made, tmp_path, monkeypatch):
    start, calls = made
    monkeypatch.setenv("MDAPY_REFERENCE_CACHE", str(tmp_path / "kept"))
    for _ in range(3):
        start("a")
    assert len(calls) == 1
    start("b")
    start("a", upf="two")
    start("a", program="7")
    assert len(calls) == 4
    # the same pseudopotential in another folder is the same run
    start("a", program="7", folder="elsewhere")
    assert len(calls) == 4
    for _ in range(2):
        with pytest.raises(RuntimeError, match="no convergence"):
            start("fails")
    assert calls[-2:] == [calls[-1]] * 2
    assert not list((tmp_path / "kept").glob("*.part"))


def test_live_without_the_folder(made, tmp_path, monkeypatch):
    start, calls = made
    monkeypatch.delenv("MDAPY_REFERENCE_CACHE", raising=False)
    start("a")
    start("a")
    assert len(calls) == 2
    monkeypatch.setenv("MDAPY_REFERENCE_CACHE", str(tmp_path / "kept"))
    # a pseudopotential that is not where the input says: not kept
    run = espresso._kept(lambda text: (calls.append(text), text)[1])
    for _ in range(2):
        run("pseudo_dir = '/nowhere'\n Y 1.0 Y.upf")
        run.cache_clear()
    assert len(calls) == 4
    assert not (tmp_path / "kept").exists()
