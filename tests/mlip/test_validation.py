# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The validation of potentials: embedded-atom potentials against themselves,
against one another and against spoiled copies, whose errors are known."""

import copy
import dataclasses
import html
import json
import math
import subprocess
import sys
import warnings
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from mdapy import units
from mdapy.build import add_vacancies, build_crystal
from mdapy.calculators import EAM, Calculator, Morse, Overlay
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import CalculationFailed, Cancelled, InvalidParameter
from mdapy.io import write
from mdapy.mlip import (
    Validation,
    ValidationResult,
    _validation,
    _validation_sources,
    checks,
    perturb,
)
from mdapy.mlip.checks import Check, Quantity
from mdapy.properties.defects import interstitial_formation_energy
from mdapy.simulation import minimize
from mdapy.transform import replicate

ZHOU = EAM.zhou(["Al"])


def aluminium(a=4.05):
    return build_crystal("fcc", a, elements="Al")


def far():
    """Aluminium with a weak force between farther neighbors: other stackings and
    shears, the same vacancy and surfaces."""
    return Overlay([ZHOU, Morse({"Al": (0.0004, 1.5, 4.05)}, cutoff=6.5)])


class Counted(Calculator):
    """A calculator that counts its calls and keeps the moments it got."""

    def __init__(self, inner, *, constant=0.0):
        self.__inner, self.__constant = inner, constant
        self.cutoff, self.elements = inner.cutoff, inner.elements
        self.implemented = inner.implemented
        self.last = {"calls": 0, "moments": []}

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        self.last["calls"] += 1
        if "magmoms" in system.table.columns:
            self.last["moments"].append((len(system), system["magmoms"].copy()))
        found = self.__inner.compute(system, properties)
        energy = None
        if found.energy is not None:
            energy = found.energy + self.__constant * len(system)
        # as a DFT, whose moments after the computation are not those it began with
        return dataclasses.replace(
            found, energy=energy, per_atom={"magmoms": np.full(len(system), 0.1)}
        )


def number(result, check, quantity, column="value", potential=None):
    rows = result.table.filter(
        (pl.col("check") == check) & (pl.col("quantity") == quantity)
    )
    if potential is not None:
        rows = rows.filter(pl.col("potential") == potential)
    return rows[column].item()


@pytest.fixture(scope="module")
def spoiled(tmp_path_factory):
    folder = tmp_path_factory.mktemp("spoiled")
    validation = Validation(folder, {"fcc": aluminium()}, reference=ZHOU)
    shifted = Counted(ZHOU, constant=-3.7)
    return folder, validation.run({"same": ZHOU, "far": far, "shifted": shifted})


def test_a_potential_against_itself(spoiled):
    _, result = spoiled
    rows = result.table.filter(pl.col("potential") == "same")
    assert len(rows) == 24
    assert (rows["error"] == 0).all() and rows["became"].is_null().all()
    # an energy has a verdict only where its order is turned or with a tolerance
    order = rows["check"] == "phase_order"
    assert rows.filter(~order)["passed"].all()
    assert rows.filter(~order)["note"].is_null().all()
    assert rows.filter(order)["passed"].to_list() == [None, None]
    assert rows.filter(order)["note"].to_list() == ["no tolerance"] * 2
    assert set(rows["source"]) == {"EAM"} and set(rows["level"]) == {1}
    assert dict(result.table.schema) == _validation._COLUMNS


def test_an_energy_of_each_element_changes_nothing(spoiled):
    _, result = spoiled
    rows = result.table.filter(pl.col("potential") == "shifted")
    assert rows["passed"].all()
    assert np.abs(rows["error"] / rows["reference"]).max() < 1e-6


def test_spoiled_checks_fail_and_no_others(spoiled):
    _, result = spoiled
    failed = result.failed.select("potential", "check", "quantity").rows()
    assert {p for p, _, _ in failed} == {"far"}
    # where the bonds stay as they are, compressed or cut, nothing fails
    passed = {"compression", "vacancy", "surface", "interstitial"}
    assert not passed & {c for _, c, _ in failed}
    assert ("far", "phase_order", "hcp") in failed
    assert ("far", "phonons", "X lowest") in failed
    assert ("far", "elastic", "C44") in failed
    assert ("far", "stacking_fault", "intrinsic") in failed
    assert number(result, "phase_order", "hcp", potential="far") < 0
    assert number(result, "phase_order", "hcp", potential="same") > 0


def test_known_values(spoiled):
    _, result = spoiled
    crystal = minimize(aluminium(), ZHOU, cell="full", max_force=1e-4)
    volume = crystal.system.box.volume / 4
    assert number(result, "equation_of_state", "volume", potential="same") == (
        pytest.approx(volume, rel=1e-3)
    )
    c = {n: number(result, "elastic", n, potential="same") for n in ("C11", "C12")}
    bulk = number(result, "equation_of_state", "bulk_modulus", potential="same")
    assert (c["C11"] + 2 * c["C12"]) / 3 == pytest.approx(bulk, rel=0.05)
    # Birch: the pressure at 90 % of the volume from the bulk modulus alone
    pressure = number(result, "compression", "90 %", potential="same")
    assert bulk * 0.1 < pressure < bulk * 0.2
    assert number(result, "phonons", "X highest", potential="same") > number(
        result, "phonons", "X lowest", potential="same"
    )


def test_text_table_and_log(spoiled):
    folder, result = spoiled
    text = str(result)
    assert "same: 22 passed, 0 failed, 2 without a verdict" in text
    assert "FAILED" in text and "GPa" in text
    assert pl.read_csv(folder / "table.csv").height == len(result.table)
    log = (folder / "log.txt").read_text(encoding="utf-8")
    assert "reference fcc relaxed" in log and "far fcc-phonons in" in log


@pytest.mark.parametrize(
    ("element", "kind", "a", "wanted"),
    [
        (
            "W",
            "bcc",
            3.17,
            {"H lowest", "N highest", "unstable", "(110)", "<111> dumbbell"},
        ),
        (
            "Mg",
            "hcp",
            3.2,
            {"Γ highest", "A lowest", "intrinsic", "(10-10)", "octahedral"},
        ),
    ],
)
def test_bcc_and_hcp(tmp_path, element, kind, a, wanted):
    potential = EAM.zhou([element])
    crystal = build_crystal(kind, a, elements=element)
    result = Validation(tmp_path, {kind: crystal}, reference=potential).run(
        {"same": potential}
    )
    assert wanted <= set(result.table["quantity"])
    assert result.table["passed"].all()


def test_the_orientation_and_the_cell_do_not_matter(tmp_path):
    turned = build_crystal(
        "fcc", 4.05, elements="Al", orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)]
    )
    some = [checks.elastic(), checks.surface(), checks.stacking_fault()]
    result = Validation(
        tmp_path, {"cube": aluminium(), "turned": turned}, checks=some
    ).run({"zhou": ZHOU})
    values = [
        result.table.filter(pl.col("crystal") == c)["value"] for c in ("cube", "turned")
    ]
    np.testing.assert_allclose(*values, rtol=2e-3)
    assert set(result.table["note"]) == {"no reference"}


def test_a_compound(tmp_path):
    """Crystals without a name: every constant, slabs across the box, the waves of
    the supercell; no vacancy, fault or phases of an element."""
    potential = EAM.zhou(["Cu", "Au"])
    cell = build_crystal("l1_2", 3.8, elements=("Au", "Cu"))
    result = Validation(tmp_path, {"L12": cell}, reference=potential).run(
        {"same": potential}
    )
    table = result.table
    assert len(table.filter(pl.col("check") == "elastic")) == 21
    assert {"across a", "across b", "across c", "highest"} <= set(table["quantity"])
    none = table.filter(pl.col("passed").is_null())
    assert set(none["check"]) == {
        *("phase_order", "vacancy", "interstitial", "stacking_fault"),
    }
    assert set(none["note"]) == {"does not apply to this crystal"}
    # phases of one's own
    other = build_crystal("cscl", 3.0, elements=("Au", "Cu"))
    wrong = Validation(
        tmp_path, {"L12": cell}, checks=[checks.phase_order({"B2": other})]
    ).run({"same": potential})
    assert "another composition" in wrong.table["note"].item()


def test_phases_of_ones_own(tmp_path):
    phases = {"diamond": build_crystal("diamond", 6.0, elements="Al")}
    result = Validation(
        tmp_path,
        {"fcc": aluminium()},
        reference=ZHOU,
        checks=[checks.phase_order(phases)],
        tolerances={"phase_order": 5.0},
    ).run({"zhou": ZHOU})
    assert number(result, "phase_order", "diamond") > 100
    assert result.table["passed"].item()


# -- verdicts


def test_verdicts_of_noisy_numbers():
    """Wrong passes and wrong failures below 5 % at every error, noise and
    tolerance."""
    rng = np.random.default_rng(5)
    for error in (0.0, 0.5, 0.95, 1.05, 1.5, 3.0):
        for noise in (0.02, 0.2, 1.0):
            seen = [
                _validation._verdict(error + noise * x, noise, 1.0)
                for x in rng.normal(size=4000)
            ]
            wrong = seen.count(error > 1.0)
            assert wrong / len(seen) < 0.05
    assert _validation._verdict(0.5, 0.0, 1.0) is True
    assert _validation._verdict(-1.5, 0.0, 1.0) is False
    assert _validation._verdict(0.9, 0.2, 1.0) is None


def test_the_sign_of_a_difference(spoiled, tmp_path):
    """The other side of the crystal fails within the tolerance, but not where the
    phases are as good as degenerate, nor where noise may have turned the sign."""
    _, result = spoiled
    assert (
        number(result, "phase_order", "hcp", "note", "far") == "the order is reversed"
    )
    assert number(result, "phase_order", "hcp", "passed", "far") is False

    def verdict(value, error, reference, sign=1.0):
        check = Check(
            "x",
            constant,
            "meV",
            5.0,
            sign=sign,
            options={"value": value, "error": error},
        )
        row = (
            Validation(
                tmp_path,
                {"fcc": aluminium()},
                checks=[check],
                values={"fcc": {"x": reference}},
            )
            .run({"zhou": ZHOU})
            .table
        )
        return row["passed"].item()

    assert verdict(-1.0, 0.0, 2.0) is False
    assert verdict(-1.0, 0.0, 2.0, sign=None) is True
    assert verdict(1.0, 0.0, 2.0) is True
    assert verdict(-1.0, 0.0, 0.5) is True  # the reference is 0 for this purpose
    assert verdict(-0.1, 0.0, 1.5, sign=2.0) is True
    assert verdict(-1.0, 0.7, 2.0) is None
    assert verdict(-1.0, 0.0, Quantity(2.0, 0.6)) is None
    assert verdict(-1.0, 0.2, Quantity(2.5, 0.2)) is False


def constant(calculator, crystal, *, value=1.0, error=0.0, became=None):
    return Quantity(value, error, became=became)


def test_references_of_every_kind(tmp_path):
    some = [
        Check("exact", constant, "eV", 0.1, reference=1.05),
        Check("known", constant, "eV", 0.1, reference=None),
        Check("unknown", constant, "eV", 0.1, reference=None),
        Check("noisy", constant, "eV", 0.1, options={"error": 0.2}),
        Check("free", constant, "eV"),
        Check("relative", constant, "eV", None, 0.5),
        Check("tight", constant, "eV", 0.1),
        Check("moved", constant, "eV", 0.1, options={"became": "bcc"}),
    ]
    paper = Quantity(1.2, source="a paper")
    result = Validation(
        tmp_path,
        {"fcc": aluminium()},
        reference=ZHOU,
        checks=some,
        values={"fcc": {"known": paper, "tight": 1.01, "free": {"other": 2.0}}},
        tolerances={"tight": 0.001},
    ).run({"zhou": ZHOU})
    rows = {(r["check"], r["quantity"]): r for r in result.table.iter_rows(named=True)}
    told = {k[0]: (r["passed"], r["source"], r["note"]) for k, r in rows.items()}
    assert told["exact"] == (True, "exact", None)
    assert told["known"] == (False, "a paper", None)
    assert told["unknown"] == (None, None, "no reference")
    assert told["noisy"] == (None, "EAM", "the noise is too large to tell")
    assert rows["free", "free"]["note"] == "no tolerance"
    assert rows["free", "other"]["note"] == "the check gives no such number"
    assert rows["free", "other"]["value"] is None
    assert told["relative"] == (True, "EAM", None)
    assert told["tight"] == (False, "given", None)
    assert told["moved"] == (None, "EAM", "with the reference it became bcc")
    assert "became bcc" in str(result) and "±" in str(result)


def test_a_crystal_unstable_under_strain_is_no_reference(tmp_path):
    # bcc copper has C11 < C12 with this EAM and stays bcc by its symmetry
    copper = EAM.zhou(["Cu"])
    crystals = {
        "bcc": build_crystal("bcc", 2.87, elements="Cu"),
        "fcc": build_crystal("fcc", 3.61, elements="Cu"),
    }
    result = Validation(
        tmp_path, crystals, reference=copper, checks=[checks.elastic()]
    ).run({"itself": copper})
    bcc, fcc = (result.table.filter(pl.col("crystal") == c) for c in ("bcc", "fcc"))
    value = dict(zip(bcc["quantity"], bcc["reference"]))
    assert value["C11"] < value["C12"] and value["C44"] > 0
    assert bcc["passed"].is_null().all() and fcc["passed"].all()
    note = "with the reference it became unstable under a small strain"
    assert set(bcc["note"]) == {note} and fcc["note"].is_null().all()

    # the other way round the potential fails
    known = {"bcc": {"elastic": {"C11": 170.0, "C12": 120.0, "C44": 80.0}}}
    judged = Validation(
        tmp_path / "known",
        {"bcc": crystals["bcc"]},
        values=known,
        checks=[checks.elastic()],
    ).run({"EAM": copper})
    assert judged.table["passed"].to_list() == [False] * 3
    assert set(judged.table["became"]) == {"unstable under a small strain"}


def test_a_structure_that_changes(tmp_path):
    """A crystal that falls into another is no number to compare; it fails where
    the reference stays."""
    # strained along the path of Bain: the shape of fcc with the name of neither
    c = 3.18
    path = build_crystal("bcc", 2.9, elements="Al")
    path = path.with_box(np.diag([2.9, 2.9, 2.9 * 1.3]), scale_positions=True)
    end = checks._relaxed(path, ZHOU, "full", 0.01, 500)
    assert checks._became(path, end) == "fcc"
    assert checks._became(aluminium(), aluminium(c)) is None
    shaken = perturb(replicate(aluminium(), 2), 1, displacement=0.01, seed=1)[0]
    assert checks._became(shaken, shaken) is None
    assert checks._structure(perturb(shaken, 1, displacement=0.4, seed=2)[0]) == "P1"
    pulled = shaken["positions"].copy()
    pulled[3] += (0.9, 0.0, 0.0)
    assert "an atom moved 0.9" in checks._moved(
        shaken, shaken.with_columns(positions=pulled)
    )

    given = {"path": {"free": 1.0}}
    result = Validation(
        tmp_path,
        {"path": path},
        checks=[Check("free", constant, "eV", 0.1)],
        values=given,
    ).run({"zhou": ZHOU})
    row = result.table.row(0, named=True)
    assert row["became"] == "fcc" and row["passed"] is False
    assert row["note"] == "the structure did not stay what it was"
    both = Validation(
        tmp_path / "both",
        {"path": path},
        reference=ZHOU,
        checks=[Check("free", constant, "eV", 0.1)],
    ).run({"zhou": ZHOU})
    assert both.table["passed"].item() is None


def broken(calculator, crystal, *, kind="fails", only=None):
    if only is not None and calculator.cutoff != only:
        return 1.0
    if kind == "nan":
        return float("nan")
    if kind == "empty":
        return {}
    if kind == "text":
        return "much"
    if kind == "cancel":
        raise Cancelled("stopped")
    if kind == "bug":
        raise KeyError("a mistake of the script")
    raise CalculationFailed("ran away")


def test_failures(tmp_path):
    spoiled = far()
    crystals = {"fcc": aluminium()}
    some = [
        Check("both", broken, "eV", 0.1),
        Check("nan", broken, "eV", 0.1, options={"kind": "nan"}),
        Check("potential", broken, "eV", 0.1, options={"only": spoiled.cutoff}),
        Check("reference", broken, "eV", 0.1, options={"only": ZHOU.cutoff}),
        Check(
            "less",
            broken,
            "eV",
            0.1,
            options={"kind": "empty", "only": spoiled.cutoff},
        ),
    ]
    assert spoiled.cutoff != ZHOU.cutoff
    validation = Validation(tmp_path, crystals, reference=ZHOU, checks=some)
    rows = {
        r["check"]: (r["passed"], r["note"] or "")
        for r in validation.run({"far": spoiled}).table.iter_rows(named=True)
    }
    assert rows["both"][0] is None and "the reference failed" in rows["both"][1]
    assert rows["nan"][0] is None and "not a finite number" in rows["nan"][1]
    assert rows["potential"][0] is False and "ran away" in rows["potential"][1]
    assert rows["reference"][0] is None and "ran away" in rows["reference"][1]
    # the other failures are not stored
    assert not list((tmp_path / "references").glob("*-both-*"))
    for kind, error in (
        ("text", InvalidParameter),
        ("cancel", Cancelled),
        ("bug", KeyError),
    ):
        with pytest.raises(error):
            Validation(
                tmp_path, crystals, checks=[Check("x", broken, options={"kind": kind})]
            ).run({"zhou": ZHOU})


def test_crystals_that_do_not_relax(tmp_path):
    copper = EAM.zhou(["Cu"])
    one = [Check("free", constant, "eV", 0.1)]
    result = Validation(tmp_path, {"fcc": aluminium()}, reference=ZHOU, checks=one).run(
        {"copper": copper}
    )
    row = result.table.row(0, named=True)
    assert row["passed"] is False and "did not relax" in row["note"]
    result = Validation(
        tmp_path, {"fcc": aluminium()}, reference=copper, checks=one
    ).run({"zhou": ZHOU})
    row = result.table.row(0, named=True)
    assert row["passed"] is None and "the reference failed" in row["note"]
    few = Validation(tmp_path, {"fcc": aluminium(4.3)}, checks=one, max_steps=1)
    assert "did not converge" in few.run({"zhou": ZHOU}).table["note"].item()


def test_an_interstitial_that_changes_its_site():
    crystal = replicate(build_crystal("fcc", 3.615, elements="Cu"), 3)
    copper = EAM.zhou(["Cu"])

    def became(*own, **site):
        made = interstitial_formation_energy(crystal, copper, max_force=1e-3, **site)
        return checks._moved(made.initial, made.system, atoms=list(own), far=0.2)

    assert became(-1, position=(0.5 * 3.615, 0.0, 0.0)) is None
    assert became(0, -1, dumbbell=(1, 0, 0)) is None
    assert "moved" in became(-1, position=(1.7, 0.1, 0.05))  # to the dumbbell


def test_the_report(spoiled, tmp_path):
    _, result = spoiled
    path = tmp_path / "report.html"
    result.report(path)
    text = path.read_text(encoding="utf-8")
    assert text.count("data:image/png;base64,") == 1
    assert text.count("<td class=failed>FAILED") == 2 * len(result.failed)
    assert "&lt;100&gt; dumbbell" in text and "<100>" not in text
    assert "2 of 2" in text and '"max_force": 0.01' in html.unescape(text)
    assert "http" not in text  # nothing from elsewhere
    assert result.settings["reference"]["calculator"] == "EAM"
    assert set(result.settings["potentials"]) == {"same", "far", "shifted"}
    own = Validation(
        tmp_path,
        {"fcc": aluminium()},
        checks=[checks.phase_order({"other": aluminium()}), Check("free", constant)],
    ).run({"zhou": ZHOU})
    assert own.settings["reference"] is None
    phases = own.settings["checks"]["phase_order"]["options"]["phases"]
    assert "4 atoms" in phases["other"]
    own.report(path)
    text = path.read_text(encoding="utf-8")
    assert "None." in text and "<img" not in text


# -- a check of one's own


def divacancy(calculator, crystal, *, repeat=3):
    """The binding of two vacancies side by side, in eV."""
    bulk = replicate(crystal, (repeat, repeat, repeat))
    energy = calculator.compute(bulk, ("energy",)).energy

    def formation(atoms):
        cell = add_vacancies(bulk, atoms=atoms)
        end = minimize(cell, calculator, max_force=0.01).energy
        return end - energy * len(cell) / len(bulk)

    return 2 * formation([0]) - formation([0, 1])


def test_a_check_of_ones_own(tmp_path):
    own = Check("divacancy", divacancy, unit="eV", tolerance=0.05)
    counted = Counted(ZHOU)
    validation = Validation(
        tmp_path,
        {"fcc": aluminium()},
        reference=lambda: counted,
        checks=[*checks.METALS[4:5], own],
    )
    result = validation.run({"far": far()})
    assert number(result, "divacancy", "divacancy", "reference") == pytest.approx(
        0.06, abs=0.02
    )
    assert number(result, "divacancy", "divacancy", "passed") is True
    assert list((tmp_path / "references").glob("fcc-divacancy-*.json"))
    # a later check of a name takes the place of the earlier
    other = Check("vacancy", divacancy, "eV", 0.05, options={"repeat": 2})
    again = Validation(tmp_path, {"fcc": aluminium()}, checks=[*checks.METALS, other])
    rows = again.run({"far": far()}).table
    assert rows.filter(pl.col("check") == "vacancy")["quantity"].to_list() == [
        "vacancy"
    ]
    assert number(again.run({"far": far()}), "vacancy", "vacancy") < 0.2


# -- the stored references


def test_references_are_computed_once(tmp_path):
    some = [checks.vacancy(length=6), Check("free", constant, options={"value": 2.0})]

    def run(crystal=None, checks=some, inner=ZHOU, **more):
        counted = Counted(inner)
        result = Validation(
            tmp_path,
            {"fcc": aluminium() if crystal is None else crystal},
            reference=counted,
            checks=checks,
            **more,
        ).run({"zhou": ZHOU})
        return counted.last["calls"], result.table.drop("seconds")

    first, table = run()
    again, same = run()
    # only the probe that tells the calculator
    assert first > 3 and again == 1
    assert table.equals(same)
    assert run(crystal=aluminium(4.06))[0] > 1
    assert run(max_force=0.02)[0] > 1
    assert run(checks=[checks.vacancy(length=8)])[0] > 1
    higher = dataclasses.replace(some[1], version=2)
    assert run(checks=[higher])[0] == 1  # no computation in it
    files = len(list((tmp_path / "references").glob("fcc-free-*")))
    assert files == 4
    # the same public settings, but another potential: told by its numbers
    calls, other = run(inner=far())
    assert calls > 1 and not other.equals(table)
    # shared by another validation
    counted = Counted(far())
    Validation(
        tmp_path / "other",
        {"fcc": aluminium()},
        reference=counted,
        checks=some,
        references=tmp_path / "references",
    ).run({"zhou": ZHOU})
    assert counted.last["calls"] == 1


def test_spoiled_files_are_made_again(tmp_path):
    def run():
        return (
            Validation(
                tmp_path, {"fcc": aluminium()}, reference=ZHOU, checks=checks.METALS[:3]
            )
            .run({"zhou": ZHOU})
            .table.drop("seconds")
        )

    table = run()
    files = sorted((tmp_path / "references").glob("*.json"))
    assert len(files) == 4
    whole = [f.read_text(encoding="utf-8") for f in files]
    files[0].write_text(whole[0][: len(whole[0]) // 2], encoding="utf-8")
    changed = json.loads(whole[1])
    changed["content"]["seconds"] = -1.0
    files[1].write_text(json.dumps(changed), encoding="utf-8")
    files[2].write_text("[]", encoding="utf-8")
    files[3].unlink()
    # what an interrupted write leaves
    (tmp_path / "references" / f".{files[3].name}.1.part").write_text("{")
    assert run().equals(table)
    for file in files:
        assert json.loads(file.read_text(encoding="utf-8"))["content"]["seconds"] >= 0


def test_stored_numbers_alone(tmp_path):
    """Where the calculator of the reference cannot run."""
    some = [checks.vacancy(length=6), checks.elastic()]
    crystals = {"fcc": aluminium()}
    test = labelled(2)

    def run(reference, checks=some, folder="a", **more):
        return Validation(
            tmp_path / folder, crystals, reference=reference, checks=checks, **more
        ).run({"far": far()})

    with pytest.raises(InvalidParameter, match="holds no numbers"):
        run("stored")
    made = run(ZHOU, test=test)
    assert made.settings["labels"] == "two frames compared with reference"
    numbers = made.settings["reference"]["numbers"]
    assert set(numbers) == {"fcc-relaxed", "fcc-vacancy", "fcc-elastic"}
    assert set(numbers.values()) == {"computed in this run"}
    again = run(ZHOU).settings["reference"]["numbers"]
    assert all(told.startswith("stored 20") for told in again.values())

    stored = run("stored", test=test)
    drop = ("seconds", "source")
    assert stored.table.drop(drop).equals(made.table.drop(drop))
    assert "EAM, stored" in set(stored.table["source"])
    assert stored.settings["reference"]["cutoff"] == ZHOU.cutoff
    assert stored.settings["labels"] == "two frames compared with reference"
    assert "stored 20" in stored.settings["reference"]["numbers"]["fcc-elastic"]
    # what is not there has no verdict, and is told
    more = run("stored", checks=[*some, checks.surface()], test=labelled(3)[1:])
    surfaces = more.table.filter(pl.col("check") == "surface")
    assert surfaces["passed"].is_null().all()
    assert set(surfaces["note"]) == {"no reference: it is not among the stored numbers"}
    assert more.settings["labels"].startswith("not compared: there are no")
    failing = [Check("fails", broken, "eV", 0.1)]
    assert run("stored", checks=failing).table["passed"].item() is False
    # an unreadable file is as one that is not there
    file = next((tmp_path / "a" / "references").glob("fcc-elastic-*"))
    whole = file.read_text(encoding="utf-8")
    file.write_text(whole[:100], encoding="utf-8")
    assert (
        run("stored")
        .table.filter(pl.col("check") == "elastic")["passed"]
        .is_null()
        .all()
    )
    # numbers of another potential beside them, of the same public settings
    file.write_text(whole, encoding="utf-8")
    other = [checks.compression()]
    run(EAM.zhou(["Al", "Cu"]), checks=other, folder="b")
    Validation(
        tmp_path / "b",
        crystals,
        reference=ZHOU,
        checks=some,
        references=tmp_path / "a" / "references",
    ).run({"far": far()})
    for one in (tmp_path / "b" / "references").glob("*.json"):
        one.rename(tmp_path / "a" / "references" / one.name)
    with pytest.raises(InvalidParameter, match="two calculators, which differ in elem"):
        run("stored")
    run(Counted(ZHOU), folder="c")
    run(Counted(far()), folder="c", checks=other)
    with pytest.raises(InvalidParameter, match="the energy of a shaken crystal"):
        run("stored", folder="c")


def test_stored_numbers_of_a_dft_of_several_elements(tmp_path):
    for element in ("Al", "Cu"):
        (tmp_path / f"{element}.upf").write_text(element)

    class Two(StandIn):
        def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
            return EAM.zhou(["Al", "Cu"]).compute(system, properties)

    crystals = {e: build_crystal("fcc", 3.8, elements=e) for e in ("Al", "Cu")}
    one = [Check("energy", energy, "eV", 0.1)]
    potential = {"zhou": EAM.zhou(["Al", "Cu"])}

    def run(reference):
        return Validation(
            tmp_path / "v", crystals, reference=reference, checks=one
        ).run(potential)

    run(Two(tmp_path))
    result = run("stored")
    assert result.table["passed"].all()
    assert set(result.settings["reference"]["pseudopotentials"]) == {"Al", "Cu"}
    (tmp_path / "Al.upf").write_text("another")
    run(Two(tmp_path))
    with pytest.raises(InvalidParameter, match="differ in Al"):
        run("stored")


def test_two_processes_in_a_folder(tmp_path):
    script = tmp_path / "script.py"
    script.write_text(
        "import sys\n"
        "from mdapy.build import build_crystal\n"
        "from mdapy.calculators import EAM\n"
        "from mdapy.mlip import Validation, checks\n"
        "zhou = EAM.zhou(['Al'])\n"
        "for _ in range(5):\n"
        "    result = Validation(sys.argv[1], {'fcc': build_crystal('fcc', 4.05,"
        " elements='Al')}, reference=zhou, checks=checks.METALS[:5]).run({'z': zhou})\n"
        "    assert result.table['passed'].all()\n"
    )
    command = [sys.executable, str(script), str(tmp_path / "shared")]
    both = [subprocess.Popen(command) for _ in range(2)]
    assert [p.wait(timeout=300) for p in both] == [0, 0]
    folder = tmp_path / "shared" / "references"
    assert len(list(folder.iterdir())) == 6
    for file in folder.iterdir():
        json.loads(file.read_text(encoding="utf-8"))


def test_a_changed_function_is_told(tmp_path, monkeypatch):
    def run():
        return Validation(
            tmp_path,
            {"fcc": aluminium()},
            reference=ZHOU,
            checks=[Check("own", constant, "eV", 0.1)],
        ).run({"zhou": ZHOU})

    def told():
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            run()
        return any("raise its version" in str(w.message) for w in seen)

    assert not told() and not told()
    source = SimpleNamespace(getsource=lambda f: "another")
    monkeypatch.setattr(_validation_sources, "inspect", source)
    assert told()

    def fails(function):
        raise OSError

    monkeypatch.setattr(
        _validation_sources, "inspect", SimpleNamespace(getsource=fails)
    )
    assert told()


def test_files_of_a_calculator_count_by_what_they_hold(tmp_path):
    class Model:
        def __init__(self, path):
            self.path = str(path)

    one, two = tmp_path / "one.txt", tmp_path / "two.txt"
    one.write_text("a")
    two.write_text("a")
    first = _validation_sources._identity(Model(one), ["Al"])
    assert first == _validation_sources._identity(Model(two), ["Al"])
    two.write_text("b")
    assert first != _validation_sources._identity(Model(two), ["Al"])


# -- a DFT, by a stand-in, as it runs on a GPU


class StandIn(_validation_sources.DFT):
    def __init__(self, folder, encut=500.0, constant=0.0):
        self.encut, self.ecutrho, self.functional = encut, None, None
        self.smearing, self.sigma, self.hubbard = "gaussian", 0.1, {}
        self.charge, self.electron_temperature = 0.0, None
        self.spin_orbit, self.total_magnetization = False, None
        self.cutoff, self.elements = ZHOU.cutoff, None
        self.magmoms = None
        self.__folder, self.last = folder, {"calls": 0, "moments": []}
        self.pseudopotentials = {}

    def _pseudopotential_file(self, element):
        return self.__folder / f"{element}.upf"

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        self.last["calls"] += 1
        self.last["moments"].append(self.magmoms)
        return ZHOU.compute(system, properties)


def test_a_dft_is_told_by_its_settings(tmp_path):
    (tmp_path / "Al.upf").write_text("a pseudopotential")
    some = [Check("energy", energy, "eV", 0.1)]

    def run(**settings):
        dft = StandIn(tmp_path, **settings)
        Validation(
            tmp_path / "v", {"fcc": aluminium()}, reference=dft, checks=some
        ).run({"zhou": ZHOU})
        return dft.last["calls"]

    assert run() > 0
    assert run() == 0  # not even a probe
    assert run(encut=600.0) > 0
    (tmp_path / "Al.upf").write_text("another")
    assert run() > 0


def energy(calculator, crystal):
    return calculator.compute(crystal, ("energy",)).energy


def test_label_and_reference_must_agree(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for folder, text in ((a, "a"), (b, "b")):
        folder.mkdir()
        (folder / "Al.upf").write_text(text)
    test = labelled(2)
    with pytest.raises(InvalidParameter, match="differ in encut, pseudopotentials"):
        Validation(
            tmp_path / "v",
            {"fcc": aluminium()},
            reference=StandIn(a),
            label=StandIn(b, encut=600.0),
            test=test,
            checks=[Check("energy", energy, "eV", 0.1)],
        ).run({"zhou": ZHOU})


# -- magnetic moments


@pytest.mark.parametrize(
    ("element", "kind", "a"), [("Fe", "bcc", 2.87), ("Co", "hcp", 2.5)]
)
def test_moments_reach_every_structure(tmp_path, element, kind, a):
    inner = EAM.zhou([element])
    crystal = build_crystal(kind, a, elements=element)
    crystal = crystal.with_columns(magmoms=np.full(len(crystal), 2.2))
    for check in checks.METALS[:9]:
        potential, reference = Counted(inner), Counted(inner)
        result = Validation(
            tmp_path / check.name, {kind: crystal}, reference=reference, checks=[check]
        ).run({"same": potential})
        assert result.table["passed"].all()
        for one in (potential, reference):
            seen = one.last["moments"]
            assert len(seen) == one.last["calls"] > 0
            assert all((m == 2.2).all() and len(m) == n for n, m in seen)


def test_moments_of_an_antiferromagnet(tmp_path):
    """Up and down stay with their atoms: half and half in each supercell and
    slab, and what is built anew does not apply."""
    crystal = build_crystal("bcc", 2.87, elements="Fe")
    crystal = crystal.with_columns(magmoms=np.array([2.2, -2.2]))
    potential = Counted(EAM.zhou(["Fe"]))
    result = Validation(tmp_path, {"afm": crystal}).run({"iron": potential})
    seen = potential.last["moments"]
    assert len(seen) == potential.last["calls"]
    for n, moments in seen:
        assert set(np.abs(moments)) == {2.2}
        assert abs(moments.sum()) < 2.2 * (n % 2) + 1e-9
    none = result.table.filter(pl.col("note") == "does not apply to this crystal")
    assert set(none["check"]) == {"phase_order", "interstitial", "stacking_fault"}
    assert {"atom 0", "atom 1", "across c"} <= set(result.table["quantity"])


def test_moments_are_given_as_a_calculator_takes_them(tmp_path):
    crystal = build_crystal("bcc", 2.87, elements="Al")
    moments = np.array([[0.0, 0.0, 1.5], [0.0, 0.0, -1.5]])
    dft = StandIn(tmp_path)
    dft.magmoms = {"Al": 9.0}
    ready = _validation_sources._ready(dft, crystal.with_columns(magmoms=moments))
    ready.compute(crystal.with_columns(magmoms=moments))
    ready.compute(crystal.with_columns(magmoms=moments[:, [2, 1, 0]]))
    ready.compute(crystal)
    along, across, own = dft.last["moments"]
    assert along.tolist() == [1.5, -1.5]
    assert across.shape == (2, 3)
    assert own == dft.magmoms == {"Al": 9.0}

    def held(crystal):
        """The moments that the symmetry of the crystal must keep."""
        return ready._first_moments(crystal).tolist()

    assert held(crystal) == [9.0, 9.0]
    assert held(crystal.with_columns(magmoms=moments)) == [1.5, -1.5]
    across = moments[:, [2, 1, 0]]
    assert held(crystal.with_columns(magmoms=across)) == across.tolist()
    dft.spin_orbit = True
    assert held(crystal.with_columns(magmoms=moments[:, 2])) == moments.tolist()
    ready = _validation_sources._Moments(EAM.zhou(["Al"]))
    assert ready._first_moments(crystal) is None
    assert _validation_sources._ready(dft, crystal) is dft

    potential = Counted(ZHOU)
    potential.magnetic = True
    vectors = crystal.with_columns(magmoms=moments)
    assert _validation_sources._ready(potential, vectors) is potential
    numbers = crystal.with_columns(magmoms=moments[:, 2])
    _validation_sources._ready(potential, numbers).compute(numbers)
    assert potential.last["moments"][0][1].tolist() == moments.tolist()


# -- the test frames


def labelled(count, *, constant=0.0, kinds=("shaken",)):
    frames = perturb(replicate(aluminium(), 2), count, displacement=0.1, seed=3)
    out = []
    for k, frame in enumerate(frames):
        found = ZHOU.compute(frame, ("energy", "forces", "virial"))
        info = {"config_type": kinds[k % len(kinds)]}
        info |= {"energy": found.energy + constant * len(frame), "virial": found.virial}
        table = frame.with_columns(forces=found.forces).table
        out.append(System(table=table, box=frame.box, info=info))
    return out


def test_errors_on_test_frames(tmp_path):
    test = labelled(4, constant=-5.0, kinds=("a", "b"))
    write(tmp_path / "test.xyz", test)
    result = Validation(
        tmp_path,
        {},
        reference=Counted(ZHOU, constant=-5.0),
        test=tmp_path / "test.xyz",
        atom_energies={"Al": -5.0},
        tolerances={"errors": {"energy": 1.0, "forces": 1.0}},
    ).run({"same": ZHOU, "far": far(), "copper": EAM.zhou(["Cu"])})
    table = result.table.filter(pl.col("check") == "errors")
    assert set(table["level"]) == {0}
    same = table.filter(pl.col("potential") == "same")
    assert set(same["crystal"]) == {"all", "a", "b"} and len(same) == 9
    assert same["value"].max() < 1e-3
    assert same.filter(pl.col("quantity") != "virial")["passed"].all()
    worse = table.filter((pl.col("potential") == "far") & (pl.col("crystal") == "all"))
    forces = [far().compute(f, ("forces",)).forces - f["forces"] for f in test]
    rmse = 1e3 * np.sqrt(np.mean(np.concatenate(forces) ** 2))
    row = worse.row(by_predicate=pl.col("quantity") == "forces", named=True)
    assert row["value"] == pytest.approx(rmse, rel=1e-4) and row["passed"] is False
    copper = table.filter(pl.col("potential") == "copper")
    assert copper["passed"].to_list() == [False]


def test_labels_of_another_method(tmp_path):
    test = labelled(3)
    crystals = {"fcc": aluminium()}
    one = [Check("free", constant, "eV", 0.1)]
    for reference in (far(), Counted(far())):
        with pytest.raises(InvalidParameter, match="give label="):
            Validation(
                tmp_path, crystals, reference=reference, test=test, checks=one
            ).run({"zhou": ZHOU})
    # the labels are those of label, the reference is another
    result = Validation(
        tmp_path, crystals, reference=far(), label=ZHOU, test=test, checks=one
    ).run({"zhou": ZHOU})
    assert len(result.table) == 4
    # frames without energies and forces, and no calculator to ask
    bare = [f.drop("forces") for f in test]
    result = Validation(tmp_path, crystals, reference=ZHOU, test=bare, checks=one).run(
        {"zhou": ZHOU}
    )
    assert set(result.table["quantity"]) == {"energy", "virial", "free"}
    result = Validation(tmp_path, crystals, test=test, checks=one).run({"zhou": ZHOU})
    assert len(result.table) == 4
    with pytest.raises(InvalidParameter, match="a dict by quantity"):
        Validation(tmp_path, {}, test=test, tolerances={"errors": 1.0}).run(
            {"zhou": ZHOU}
        )


# -- numbers and parameters


def test_the_force_limit_matters_little(tmp_path):
    """Forces of 0.01 eV/Å, which the field of a DFT supports, against forces a
    hundred times smaller: a tenth of the tolerance or less."""
    tables = [
        Validation(
            tmp_path / str(limit), {"fcc": aluminium()}, reference=ZHOU, max_force=limit
        )
        .run({"zhou": ZHOU})
        .table
        for limit in (0.01, 1e-4)
    ]
    change = (tables[0]["value"] - tables[1]["value"]).abs() / tables[0]["tolerance"]
    assert change.max() < 0.1


def test_the_two_objects_check_what_they_get():
    assert Quantity(np.float32(2), 1).error == 1.0
    for wrong in (("a",), (1.0, -1.0), (1.0, None)):
        with pytest.raises(InvalidParameter):
            Quantity(*wrong)
    with pytest.raises(InvalidParameter, match="source"):
        Quantity(1.0, source=3)
    for wrong in (
        {"name": ""},
        {"function": 3},
        {"tolerance": -1.0},
        {"tolerance": {"a": "b"}},
        {"relative": None},
        {"reference": "computed"},
        {"options": [1]},
        {"sign": -1.0},
        {"version": 1.5},
    ):
        with pytest.raises(InvalidParameter):
            Check(**({"name": "x", "function": constant} | wrong))
    Check("x", constant, tolerance={"a": None, "b": 1.0})
    assert [c.name for c in checks.METALS] == [
        "phase_order",
        "equation_of_state",
        "compression",
        "elastic",
        "vacancy",
        "interstitial",
        "surface",
        "stacking_fault",
        "phonons",
        "dynamics",
        "frames",
    ]


def test_invalid_parameters(tmp_path):
    crystals = {"fcc": aluminium()}
    open_ = aluminium()
    open_ = open_.with_box(Box(open_.box.matrix, pbc=False))
    bare = System(positions=np.zeros((1, 3)), box=4.0)
    one = Check("free", constant)
    for given, more in (
        ([aluminium()], {}),
        ({"bare": bare}, {}),
        ({"open": open_}, {}),
        (crystals, {"checks": [constant]}),
        (crystals, {"checks": [Check("errors", constant)]}),
        (crystals, {"checks": [Check("x", constant, options={"a": object()})]}),
        (crystals, {"max_force": 0.0}),
        (crystals, {"reference": "computed"}),
        (crystals, {"max_steps": "many"}),
        (crystals, {"tolerances": {"elastics": 1.0}}),
        (crystals, {"tolerances": 3.0}),
        (crystals, {"values": {"bcc": {}}}),
        (crystals, {"values": {"fcc": {"elastics": 1.0}}}),
    ):
        with pytest.raises(InvalidParameter):
            Validation(tmp_path, given, **more)
    validation = Validation(tmp_path, crystals, checks=[one])
    for wrong in ({}, [ZHOU], {"x": lambda: 3}):
        with pytest.raises(InvalidParameter):
            validation.run(wrong)
    options = {"a": np.arange(2), "b": np.float64(1), "c": tmp_path, "d": [None, True]}
    assert _validation_sources._known(options)["a"] == [0, 1]
    assert isinstance(
        Validation(tmp_path, crystals, checks=[one]).run({"z": ZHOU}), ValidationResult
    )


# -- states of temperature and pressure


class Scaled(Calculator):
    """All energies of a potential times a number: at no pressure the structures of
    a temperature are then those of the potential at the temperature over the
    number, and its melting point is the number times as high."""

    def __init__(self, inner, factor):
        self.__inner, self.factor = inner, factor
        self.cutoff, self.elements = inner.cutoff, inner.elements
        self.implemented = inner.implemented
        self.last = {"calls": 0}

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        self.last["calls"] += 1
        found = self.__inner.compute(system, properties, neighbors=neighbors)
        scaled = {
            name: getattr(found, name) * self.factor
            for name in ("energy", "forces", "virial")
            if getattr(found, name) is not None
        }
        return dataclasses.replace(found, **scaled)


# a cell of 108 atoms and a few ps: the liquid of 32, so far below the melting point,
# turned solid in a third of the runs, as rounding had it
SHORT = {"time": 2.0, "length": 12.0, "timestep": 0.004}
HOT = (
    checks.dynamics(**SHORT, reference="compute"),
    checks.frames(**SHORT, count=8, spacing=0.25),
)
STATES = [(450, 0), (450, 0.0, "liquid")]


@pytest.fixture(scope="module")
def hot(tmp_path_factory):
    folder = tmp_path_factory.mktemp("hot")
    reference = Scaled(ZHOU, 1.02)
    validation = Validation(
        folder, {"fcc": aluminium()}, reference=reference, states=STATES, checks=HOT
    )
    return folder, validation.run({"EAM": ZHOU})


def at(result, check, quantity, state, column="value"):
    rows = result.table.filter(
        (pl.col("check") == check)
        & (pl.col("quantity") == quantity)
        & (pl.col("state") == state)
    )
    return rows[column].item()


SOLID, LIQUID = "450 K, 0 GPa", "450 K, 0 GPa, liquid"


def test_dynamics_at_each_state(hot):
    _, result = hot
    assert set(result.table["state"]) == {SOLID, LIQUID}
    assert set(result.table["level"]) == {2}
    assert result.table["became"].is_null().all()
    rest = minimize(aluminium(), ZHOU, cell="full").system.box.volume / 4
    solid, liquid = (at(result, "dynamics", "volume", s) for s in (SOLID, LIQUID))
    assert rest < solid < liquid < 1.2 * rest
    for state in (SOLID, LIQUID):
        assert 0 < at(result, "dynamics", "volume", state, "value_error") < 0.2
        assert abs(at(result, "dynamics", "drift", state)) < 0.1
        assert at(result, "dynamics", "drift", state, "source") == "exact"
        assert at(result, "dynamics", "drift", state, "passed")


def test_frames_tell_the_volume_and_the_melting_point_of_the_reference(hot):
    _, result = hot
    for state in (SOLID, LIQUID):
        forces = at(result, "frames", "forces", state)
        assert forces == pytest.approx(100 * 0.02 / 1.02, rel=1e-6)
        # the reference is as the potential at a lower temperature: smaller
        error = at(result, "frames", "volume", state, "error")
        noise = at(result, "frames", "volume", state, "reference_error")
        assert -3 * noise < error < 0.15 + 3 * noise
    # -9 K; but so small a cell in so short a run, its liquid far below the
    # melting point, gives -5 to -31 K with other seeds, and rounding is enough to
    # part two processors: the size alone. test_the_first_order_of_a_free_energy
    # and test_the_error_of_a_melting_point hold them to numbers
    assert at(result, "frames", "melting_shift", SOLID, "value_error") > 0
    assert abs(at(result, "frames", "melting_shift", SOLID)) < 45
    assert "melting_shift" in str(result) and LIQUID in str(result)


def test_states_are_stored_and_read_without_the_reference(hot, monkeypatch):
    folder, result = hot
    kept = sorted(p.name for p in (folder / "references").iterdir())
    assert len([n for n in kept if "-label-" in n]) == 16
    assert len(list((folder / "potentials").iterdir())) == 5

    def unwanted(*_, **__):
        raise AssertionError("computed again")

    monkeypatch.setattr(checks, "MolecularDynamics", unwanted)
    for reference in (Scaled(ZHOU, 1.02), "stored"):
        again = Validation(
            folder, {"fcc": aluminium()}, reference=reference, states=STATES, checks=HOT
        ).run({"EAM": ZHOU})
        same = [c for c in result.table.columns if c != "source"]
        assert again.table.select(same).equals(result.table.select(same))
        origins = again.settings["reference"]["numbers"].values()
        assert all(o.startswith("stored") for o in origins)
    # frames of another potential have no labels among the stored
    one = checks.Check(
        "own", shaken_frames, tolerance={"forces": 5.0}, reference="frames"
    )
    missing = Validation(
        folder, {"fcc": aluminium()}, reference="stored", checks=[one]
    ).run({"EAM": ZHOU})
    assert missing.table["note"].to_list() == [_validation_sources._MISSING]


def test_labels_of_another_potential_of_the_same_settings_are_made_again(tmp_path):
    crystals = {"fcc": aluminium()}
    one = Check("own", shaken_frames, reference="frames", tolerance={"forces": 5.0})
    found = []
    for factor in (1.0, 1.1):
        reference = Hidden(ZHOU, factor)
        result = Validation(tmp_path, crystals, reference=reference, checks=[one]).run(
            {"EAM": ZHOU}
        )
        found.append(number(result, "own", "forces"))
    assert found[0] == pytest.approx(0, abs=1e-9)
    assert found[1] == pytest.approx(100 * 0.1 / 1.1, rel=1e-6)


def shaken_frames(calculator, crystal, *, count=3):
    cell = replicate(crystal, (2, 1, 1))
    rng = np.random.default_rng(3)
    return [
        cell.with_columns(
            positions=cell["positions"] + rng.normal(0, 0.05, (len(cell), 3)),
            forces=np.zeros((len(cell), 3)),
        )
        for _ in range(count)
    ]


class Hidden(Calculator):
    """A calculator whose settings do not tell what it gives."""

    def __init__(self, inner, factor):
        self.__made = Scaled(inner, factor)
        self.cutoff, self.elements = inner.cutoff, inner.elements
        self.implemented = inner.implemented

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        return self.__made.compute(system, properties, neighbors=neighbors)


def test_frames_of_ones_own(tmp_path):
    one = Check("own", shaken_frames, reference="frames", tolerance={"forces": 5.0})
    crystals = {"fcc": aluminium()}
    result = Validation(
        tmp_path, crystals, reference=Scaled(ZHOU, 1.01), checks=[one]
    ).run({"EAM": ZHOU})
    assert result.table["quantity"].to_list() == ["forces", "energy"]
    assert number(result, "own", "forces") == pytest.approx(100 * 0.01 / 1.01)
    assert number(result, "own", "forces", "passed")
    assert result.table["state"].is_null().all()

    alone = Validation(tmp_path / "alone", crystals, checks=[one]).run({"EAM": ZHOU})
    assert alone.table["note"].to_list() == ["no reference to label the frames"]
    failing = Validation(
        tmp_path / "failing", crystals, reference=EAM.zhou(["Cu"]), checks=[one]
    ).run({"EAM": ZHOU})
    assert "the reference failed" in failing.table["note"].item()
    assert failing.table["passed"].item() is None


def test_frames_that_are_none(tmp_path):
    crystals = {"fcc": aluminium()}
    for given in (3.0, aluminium(), [1.0]):
        one = Check("own", lambda c, s, given=given: given, reference="frames")
        with pytest.raises(InvalidParameter, match="a list of Systems"):
            Validation(tmp_path, crystals, reference=ZHOU, checks=[one]).run(
                {"EAM": ZHOU}
            )
    # frames that the potential itself cannot compute
    one = Check(
        "own",
        lambda c, s: [build_crystal("fcc", 3.6, elements="Cu")],
        reference="frames",
    )
    result = Validation(tmp_path, crystals, reference=ZHOU, checks=[one]).run(
        {"EAM": ZHOU}
    )
    assert result.table["passed"].to_list() == [False]


def test_a_crystal_that_melts_and_a_liquid_that_does_not(tmp_path):
    result = Validation(
        tmp_path,
        {"fcc": aluminium()},
        reference=ZHOU,
        states=[(1500, 0), (60, 0, "liquid")],
        checks=[checks.dynamics(**SHORT), checks.frames(**SHORT, count=3)],
    ).run({"EAM": ZHOU})
    melted = at(result, "dynamics", "volume", "1500 K, 0 GPa", "became")
    assert melted.startswith("another structure or a liquid")
    solid = at(result, "dynamics", "volume", "60 K, 0 GPa, liquid", "became")
    assert solid.startswith("a crystal")
    failed = result.table.filter(pl.col("check") == "frames")
    assert failed["passed"].to_list() == [False, False]
    assert "at the state the structure became" in failed["note"][0]


def test_places_of_a_phase():
    crystal = minimize(aluminium(), ZHOU, cell="full").system
    crystal = crystal.with_info(temperature=300.0, pressure=0.0, phase="crystal")
    phase = checks._Phase(ZHOU, crystal, length=8.0, timestep=0.002, seed=1)
    cell = phase.cell
    rng = np.random.default_rng(1)

    def shaken(shift):
        moved = cell["positions"] + rng.normal(0, 0.15, (len(cell), 3)) + shift
        return cell.with_columns(positions=moved)

    drifting = [shaken([0.4 * k, 0, 0]) for k in range(30)]  # all of them together
    assert phase.became(drifting) is None
    hop = np.zeros((len(cell), 3))
    hop[5] = [2.02, 2.02, 0]
    assert phase.became([shaken(hop) for _ in range(30)]).startswith("rearranged")

    crystal = crystal.with_info(temperature=300.0, pressure=0.0, phase="liquid")
    liquid = checks._Phase(ZHOU, crystal, length=8.0, timestep=0.002, seed=1)
    away = rng.uniform(-4, 4, (len(cell), 3))
    assert liquid.became(drifting).startswith("a crystal")
    assert liquid.became([shaken(away) for _ in range(30)]).startswith("a solid")
    walk = np.cumsum(rng.normal(0, 0.8, (30, len(cell), 3)), axis=0)
    assert liquid.became([shaken(step) for step in walk]) is None


def test_the_error_of_a_mean_from_blocks():
    crystal = aluminium().with_info(temperature=300.0, pressure=0.0, phase="crystal")
    phase = checks._Phase(ZHOU, crystal, length=4.0, timestep=0.002, seed=1)
    rng = np.random.default_rng(2)
    means, errors, slopes, spreads = [], [], [], []
    time = np.arange(2000) * 0.02
    for _ in range(200):
        noise = rng.normal(0, 1, 2020)
        noise = np.convolve(noise, np.ones(21), "valid") / 21  # correlated
        mean, error = phase.mean(5 + noise)
        slope, spread = phase.drift(time, 0.3 * time + noise)
        means.append(mean), errors.append(error)
        slopes.append(slope), spreads.append(spread)
    assert np.mean(means) == pytest.approx(5, abs=0.01)
    assert np.mean(slopes) == pytest.approx(0.3, abs=0.001)
    # the error told is the scatter of independent runs
    assert np.sqrt(np.mean(np.square(errors))) == pytest.approx(np.std(means), rel=0.2)
    assert np.sqrt(np.mean(np.square(spreads))) == pytest.approx(
        np.std(slopes), rel=0.25
    )


def frames_of(shift, *, volume=16.0, modulus=80.0, enthalpy=-3.5, spread=0.0):
    """Frames of 10 atoms whose labels lie higher by shift, in eV per atom."""
    n = 10
    rng = np.random.default_rng(4)
    energies = n * shift + rng.permutation(np.linspace(-1, 1, 12)) * spread
    box = (np.eye(3) * (n * volume) ** (1 / 3)).tolist()
    info = {
        "temperature": 600.0,
        "volume": volume,
        "bulk_modulus": modulus,
        "enthalpy": enthalpy,
    }
    forces = rng.normal(0, 1, (12, n, 3))
    own = [
        {
            "system": {"box": box},
            "info": info,
            "energy": 0.0,
            "forces": f,
            "virial": np.zeros((3, 3)),
        }
        for f in forces
    ]
    labels = [
        {"energy": e, "forces": 1.1 * f, "virial": np.eye(3) * n * volume * 0.001}
        for e, f in zip(energies, forces)
    ]
    return _validation._Frames(own, labels)


def test_the_first_order_of_a_free_energy():
    numbers, known, why = frames_of(0.1).numbers("EAM")
    assert why is None
    assert numbers["forces"].value == pytest.approx(100 * 0.1 / 1.1)
    assert numbers["energy"].value == pytest.approx(0, abs=1e-9)
    # a pressure higher by 0.001 eV/Å³ = 0.1602 GPa against a modulus of 80 GPa
    assert known["volume"].value == pytest.approx(16 * (1 + 0.1602177 / 80), rel=1e-6)

    solid = frames_of(0.100, enthalpy=-3.5)
    liquid = frames_of(0.102, enthalpy=-3.4, volume=17.0)
    shift, zero, why = _validation._melting(solid, liquid, 600.0)
    # the liquid 2 meV higher, with an entropy of 100 meV / 600 K
    assert why is None and zero.value == 0
    assert shift.value == pytest.approx(-0.002 / (0.1 / 600))


def test_the_error_of_a_melting_point():
    """Energies drawn from Gaussians, for which mean less variance over 2kT is the
    free energy: the shift is right on average, and its error is its scatter."""
    rng = np.random.default_rng(11)
    kt, n, width = units.BOLTZMANN * 600.0, 10, 0.01
    solid, liquid = frames_of(0.1), frames_of(0.1, enthalpy=-3.4)
    found = []
    for _ in range(400):
        solid.energy = rng.normal(1.0, width, 12)
        liquid.energy = rng.normal(1.05, 1.5 * width, 12)
        shift, _, why = _validation._melting(solid, liquid, 600.0)
        assert why is None
        found.append((shift.value, shift.error))
    value, error = np.array(found).T
    higher = 0.05 - (1.5**2 - 1) * width**2 / (2 * kt)  # eV of the 10 atoms
    exact = -higher / n / (0.1 / 600)
    assert value.mean() == pytest.approx(exact, abs=4 * value.std() / 20)
    assert np.sqrt((error**2).mean()) == pytest.approx(value.std(), rel=0.15)


def test_when_frames_tell_no_shift(monkeypatch):
    far_off = frames_of(0.1, spread=1.0)
    _, known, why = far_off.numbers("EAM")
    assert "volume" not in known and "too much for the first order" in why
    assert "does not rise" in frames_of(0.1, modulus=-1.0).numbers("EAM")[2]
    few = frames_of(0.1)
    few.energy = few.energy[:2]
    assert "three frames" in few.first_order()
    good = frames_of(0.1)
    melting = _validation._melting
    assert "too much" in melting(far_off, good, 600.0)[2]
    assert "enthalpy" in melting(good, frames_of(0.1, enthalpy=-3.6), 600.0)[2]
    soft = frames_of(0.1, modulus=1.0)
    assert "volumes" in melting(good, soft, 600.0)[2]


def test_a_melting_point_that_cannot_be_told(tmp_path):
    states = [(450, 0), (450, 0, "liquid")]
    result = Validation(
        tmp_path,
        {"fcc": aluminium()},
        reference=Scaled(ZHOU, 1.5),
        states=states,
        checks=[HOT[1]],
    ).run({"EAM": ZHOU})
    assert at(result, "frames", "melting_shift", SOLID, "passed") is None
    assert "differ too much" in at(result, "frames", "melting_shift", SOLID, "note")
    assert not at(result, "frames", "forces", SOLID, "passed")


def stated(calculator, crystal):
    return crystal.info["temperature"] + crystal.info["pressure"]


def test_values_at_states(tmp_path):
    one = Check("sum", stated, tolerance=0.1, reference=None, states=True)
    crystals = {"fcc": aluminium()}
    result = Validation(
        tmp_path,
        crystals,
        states=[(300, 0), (300, 50)],
        values={"fcc": {"sum": {(300, 0): 300.0, (300.0, 50.0): {"sum": 351.0}}}},
        checks=[one],
    ).run({"EAM": ZHOU})
    assert result.table["passed"].to_list() == [True, False]
    assert result.table["state"].to_list() == ["300 K, 0 GPa", "300 K, 50 GPa"]
    with pytest.raises(InvalidParameter, match="given by state"):
        Validation(tmp_path, crystals, values={"fcc": {"sum": 3.0}}, checks=[one])
    without = Validation(tmp_path, crystals, checks=[one, Check("one", constant)])
    without = without.run({"EAM": ZHOU})
    assert without.settings["not run"] == ["sum"]
    assert "no states were given, so these did not run: sum" in str(without)


@pytest.mark.parametrize(
    "state", [300, (300,), (0, 0), (300, math.nan), (300, 0, "gas"), ("a", 0)]
)
def test_states_that_are_none(tmp_path, state):
    with pytest.raises(InvalidParameter, match="a state|temperature"):
        Validation(tmp_path, {"fcc": aluminium()}, states=[state])


class Meshed(Calculator):
    """An EAM that counts points along each cell as kspacing of a DFT does, and
    keeps the count and the moments of each cell, with its copies."""

    def __init__(self, spacing):
        self.spacing, self.points, self.magmoms = spacing, None, None
        self.cutoff, self.elements = ZHOU.cutoff, ZHOU.elements
        self.implemented = ZHOU.implemented
        self.seen = []

    def count(self, system):
        return self.points or math.ceil(self.spacing / system.box.lengths[0] - 1e-8)

    def _for_small_strains(self, system):
        held = copy.copy(self)
        held.points = self.count(system)
        return held

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        self.seen.append((self.count(system), self.magmoms is not None))
        return ZHOU.compute(system, properties)


@pytest.mark.parametrize("magnetic", [False, True])
def test_one_mesh_over_small_strains(tmp_path, magnetic):
    crystal = aluminium()
    if magnetic:
        crystal = crystal.with_columns(magmoms=np.full(len(crystal), 2.2))
    # nine points, and ten in a cell a little shorter
    calculator = Meshed(9 * crystal.box.lengths[0] * (1 - 1e-4))
    ready = _validation_sources._ready(calculator, crystal)
    limits = {"max_force": 0.01, "max_steps": 100}
    for check, counts in (
        (checks.elastic(), {9}),
        (checks.equation_of_state(), {9}),
        (checks.equation_of_state(range=0.3), {9, 10, 11}),
    ):
        calculator.seen.clear()
        check.function(ready, crystal, **{**check.options, **limits})
        assert {n for n, _ in calculator.seen} >= counts
        assert len({n for n, _ in calculator.seen}) == 1 or len(counts) > 1
        assert {moments for _, moments in calculator.seen} == {magnetic}
    assert calculator.points is None and calculator.magmoms is None


def test_a_potential_that_gives_no_number_fails(tmp_path):
    """On one of the test frames, with a tolerance and without; the virial counts
    its six components, as Predictions and the training."""

    class Broken(Counted):
        def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
            r = super().compute(system, properties, neighbors=neighbors)
            if system.info.get("energy") != test[1].info["energy"]:
                return r
            return dataclasses.replace(r, energy=np.nan, forces=r.forces * np.nan)

    test = labelled(4, kinds=("a", "b"))
    result = Validation(
        tmp_path, {}, test=test, tolerances={"errors": {"energy": 1.0}}
    ).run({"broken": Broken(ZHOU), "far": far()})
    table = result.table.filter(pl.col("potential") == "broken")
    whole = {r["quantity"]: r for r in table.to_dicts() if r["crystal"] == "all"}
    assert whole["energy"]["passed"] is False and whole["forces"]["passed"] is False
    assert whole["energy"]["value"] == np.inf
    assert "not a finite number" in whole["forces"]["note"]
    table = result.table.filter(
        (pl.col("potential") == "far")
        & (pl.col("crystal") == "all")
        & (pl.col("quantity") == "virial")
    )
    from mdapy.mlip import predict

    expected = 1e3 * predict(test, far()).rmse()["virial"]
    assert table["value"].item() == pytest.approx(expected, rel=1e-12)
    with pytest.raises(InvalidParameter, match=r"lack the elements \['Al'\]"):
        Validation(tmp_path, {}, test=test, atom_energies={"Cu": -1.0})
