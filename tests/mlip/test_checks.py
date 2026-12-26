# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The checks of a validation for semiconductors and alloys, and those on demand:
against scans and searches by brute force, symmetries, energies put together by hand, and constants of the elements, which must change nothing."""

import dataclasses

import numpy as np
import polars as pl
import pytest

from mdapy.build import (
    GrainBoundary,
    TwinBoundary,
    add_vacancies,
    build_crystal,
    sqs_alloy,
)
from mdapy.calculators import EAM, Calculator, StillingerWeber
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.mlip import Validation, checks
from mdapy.properties.defects import grain_boundary_energy
from mdapy.simulation import minimize
from mdapy.transform import replicate

ALLOY = EAM.zhou(["Cu", "Au"])
COPPER = EAM.zhou(["Cu"])


class Shifted(Calculator):
    """Every element with an energy of its own, as in a DFT with other
    pseudopotentials: no property of a material depends on it."""

    def __init__(self, inner, shifts):
        self.__inner, self.shifts = inner, shifts
        self.cutoff, self.elements = inner.cutoff, inner.elements
        self.implemented = inner.implemented

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        found = self.__inner.compute(system, properties)
        if found.energy is None:
            return found
        elements = system.table["element"].cast(pl.String).to_list()
        shift = sum(self.shifts[e] for e in elements)
        return dataclasses.replace(found, energy=found.energy + shift)


def run(folder, crystal, potentials, *given, **options):
    options = {"reference": next(iter(potentials.values()))} | options
    return Validation(folder, {"crystal": crystal}, checks=given, **options).run(
        potentials
    )


def numbers(result, check):
    rows = result.table.filter(pl.col("check") == check)
    return dict(rows.select("quantity", "value").rows())


@pytest.fixture(scope="module")
def silicon_potential(tmp_path_factory):
    folder = tmp_path_factory.mktemp("sw")
    text = "Si Si Si 2.1683 2.0951 1.80 21.0 1.20 -0.333333333333 7.049556277 "
    (folder / "Si.sw").write_text(text + "0.6022245584 4.0 0.0 0.0\n")
    return StillingerWeber(folder / "Si.sw")


@pytest.fixture(scope="module")
def silicon(tmp_path_factory, silicon_potential):
    crystal = build_crystal("diamond", 5.43, elements="Si")
    given = [*checks.SEMICONDUCTORS, checks.approach(), checks.vacancy_migration()]
    folder = tmp_path_factory.mktemp("silicon")
    return run(folder, crystal, {"SW": silicon_potential}, *given)


def test_silicon(silicon):
    rows = silicon.table.filter(pl.col("check") != "vacancy_migration")
    assert rows["passed"].all() and rows["became"].is_null().all()
    assert silicon.settings["not run"] == ["dynamics", "frames"]
    elastic = numbers(silicon, "elastic")
    bulk = numbers(silicon, "equation_of_state")["bulk_modulus"]
    assert (elastic["C11"] + 2 * elastic["C12"]) / 3 == pytest.approx(bulk, rel=0.01)
    phonons = numbers(silicon, "phonons")
    assert phonons["Γ lowest"] == pytest.approx(phonons["Γ highest"], rel=1e-3)
    note = silicon.table.filter(pl.col("check") == "vacancy_migration")["note"]
    assert note.item() == "does not apply to this crystal"


def test_phases_of_silicon(silicon, silicon_potential):
    phases = numbers(silicon, "phase_order")
    # the potential ends before the second neighbors, by which the two differ
    assert phases["hexagonal diamond"] == pytest.approx(0, abs=1e-6)
    ground = minimize(
        build_crystal("diamond", 5.43, elements="Si"), silicon_potential, cell="full"
    )

    def energy(places, lengths):
        cell = System(np.array(places) * lengths, Box(lengths), elements="Si")
        found = silicon_potential.compute(cell, ("energy",)).energy / len(cell)
        return 1e3 * (found - ground.energy / 8)

    lowest = min(energy([[0, 0, 0]], [a] * 3) for a in np.arange(2.4, 2.8, 0.005))
    assert phases["simple cubic"] == pytest.approx(lowest, abs=0.2)
    tin = [[0, 0, 0], [0.5, 0, 0.25], [0.5, 0.5, 0.5], [0, 0.5, 0.75]]
    lowest = min(
        energy(tin, [a, a, ratio * a])
        for a in np.arange(4.6, 5.2, 0.01)
        for ratio in np.arange(0.48, 0.62, 0.005)
    )
    assert phases["β-tin"] == pytest.approx(lowest, abs=0.5)


def test_defects_of_silicon(silicon, silicon_potential):
    found = numbers(silicon, "interstitial")
    assert found["<110> split"] < found["tetrahedral"] < found["hexagonal"]
    # the lowest vacancy of many starts, which are far from the places of the crystal
    a = minimize(
        build_crystal("diamond", 5.43, elements="Si"), silicon_potential, cell="full"
    ).system.box.lengths[0]
    big = build_crystal("diamond", a, elements="Si", repeat=2)
    perfect = silicon_potential.compute(big, ("energy",)).energy
    holed = add_vacancies(big, atoms=[0])
    ends = []
    for seed in range(12):
        shift = np.random.default_rng(seed).normal(0, 0.3, (63, 3))
        start = holed.with_columns(positions=holed["positions"] + shift)
        end = minimize(start, silicon_potential, max_force=0.01, max_steps=3000)
        ends.append(end.energy - 63 / 64 * perfect)
    vacancy = numbers(silicon, "vacancy")["vacancy"]
    assert vacancy == pytest.approx(min(ends), abs=0.02)
    assert vacancy < max(ends) - 1  # the one that keeps the symmetry


def test_approach(silicon, tmp_path):
    found = numbers(silicon, "approach")
    fall = found.pop("fall")
    assert fall == 0 and np.all(np.diff(list(found.values())) > 0)

    class Holed(Calculator):
        """A hole in the energy of two atoms close to one another."""

        cutoff, elements, implemented = 5.0, ("Cu",), COPPER.implemented

        def compute(self, system, properties=("energy",), *, neighbors=None):
            made = COPPER.compute(system, ("energy", "forces", "virial"))
            step = system["positions"] - system["positions"][0]
            step -= np.round(step / system.box.lengths) * system.box.lengths
            near = np.sort(np.linalg.norm(step, axis=1))[1]
            hole = 100 * np.exp(-(((near - 1.05) / 0.1) ** 2))
            return dataclasses.replace(made, energy=made.energy - hole)

    crystal = build_crystal("fcc", 3.61, elements="Cu")
    result = run(tmp_path, crystal, {"holed": Holed()}, checks.approach())
    assert numbers(result, "approach")["fall"] > 10
    row = result.table.filter(pl.col("quantity") == "fall")
    assert row["passed"].item() is False and row["source"].item() == "exact"
    for wrong in ((), (0.8, 0.9), (1.0, 0.9), (0.5, 0.0)):
        with pytest.raises(InvalidParameter, match="must fall from below 1"):
            checks.approach(wrong)


# -- alloys


@pytest.fixture(scope="module")
def alloy():
    parent = build_crystal("fcc", 3.87, elements="Cu", repeat=2)
    return sqs_alloy(parent, {"Cu": 0.75, "Au": 0.25}, seed=1, steps=5000)


def pure():
    return {
        "Cu": build_crystal("fcc", 3.61, elements="Cu"),
        "Au": build_crystal("fcc", 4.08, elements="Au"),
    }


def test_energies_of_the_elements_change_nothing(alloy, tmp_path):
    shifted = Shifted(ALLOY, {"Cu": -1.7, "Au": 23.0})
    given = [
        checks.vacancy(length=7.0, sites=6),
        checks.swap(pairs=8, length=7.0),
        checks.formation(pure()),
        checks.elastic(average=True),
    ]
    result = run(tmp_path, alloy, {"same": ALLOY, "shifted": shifted}, *given)
    assert result.table["passed"].all()
    assert result.table["error"].abs().max() < 1e-5
    assert set(numbers(result, "elastic")) == {"C11", "C12", "C44"}
    assert set(numbers(result, "vacancy")) == {"mean", "scatter"}
    swaps = numbers(result, "swap")
    assert len(swaps) == 8 and all("Cu " in n and "Au " in n for n in swaps)
    assert np.std(list(swaps.values())) > 0.01  # the sites differ


def test_alloy_checks_by_hand(tmp_path):
    """In an ordered compound the sites of an element are alike."""
    cell = build_crystal("l1_2", 3.75, elements=("Cu", "Au"))
    given = [
        checks.vacancy(length=7.0, sites=2, max_force=1e-3),
        checks.swap(length=7.0, max_force=1e-3),
        checks.formation(pure(), max_force=1e-3),
        checks.elastic(average=True),
        checks.elastic(),
    ]
    result = run(tmp_path, cell, {"EAM": ALLOY}, *given[:4], max_stress=1e-3)
    rest = minimize(cell, ALLOY, cell="full", max_force=1e-4, max_stress=1e-4).system
    big = replicate(rest, (2, 2, 2))
    energy = ALLOY.compute(big, ("energy",)).energy

    def relaxed(system):
        return minimize(system, ALLOY, max_force=1e-3).energy

    elements = big.table["element"].cast(pl.String).to_list()
    gold, copper = elements.index("Au"), elements.index("Cu")
    # taken out of the compound, 3 of 4 copper, and put back in at its energy
    mean = 0.75 * relaxed(add_vacancies(big, atoms=[copper])) - 31 / 32 * energy
    mean += 0.25 * relaxed(add_vacancies(big, atoms=[gold]))
    assert numbers(result, "vacancy")["mean"] == pytest.approx(mean, abs=1e-3)
    assert numbers(result, "vacancy")["scatter"] == pytest.approx(0, abs=1e-6)

    swaps = numbers(result, "swap")
    assert len(swaps) == 3  # gold with each of three coppers
    elements[gold], elements[copper] = "Cu", "Au"
    traded = big.with_columns(element=np.array(elements))
    trade = relaxed(traded) - energy
    assert list(swaps.values()) == pytest.approx([trade] * 3, abs=1e-3)

    def alone(name):
        found = minimize(pure()[name], ALLOY, cell="full", max_stress=1e-3)
        return found.energy / 4

    formed = energy / 32 - 0.75 * alone("Cu") - 0.25 * alone("Au")
    found = numbers(result, "formation")["formation"]
    assert found == pytest.approx(1e3 * formed, abs=0.01)

    whole = run(tmp_path, cell, {"EAM": ALLOY}, given[4], max_stress=1e-3)
    whole, mean = numbers(whole, "elastic"), numbers(result, "elastic")
    assert mean["C44"] == pytest.approx(whole["C55"], rel=1e-3)
    assert mean["C12"] == pytest.approx(whole["C13"], rel=1e-3)


def test_what_alloy_checks_do_not_apply_to(alloy, tmp_path):
    copper = pure()["Cu"]
    result = run(tmp_path, copper, {"EAM": ALLOY}, checks.swap())
    assert result.table["note"].item() == "does not apply to this crystal"
    result = run(
        tmp_path, copper, {"EAM": ALLOY}, checks.formation(pure()), checks.vacancy()
    )
    assert numbers(result, "formation")["formation"] == pytest.approx(0, abs=0.1)
    for given, message in (
        ({"Cu": copper}, "a crystal of the element Au"),
        (pure() | {"Au": copper}, "crystal of Au holds other atoms"),
    ):
        result = run(tmp_path, alloy, {"EAM": ALLOY}, checks.formation(given))
        assert message in result.table["note"].item()
    # atoms of two elements that are no neighbors
    split = build_crystal("fcc", 3.61, elements="Cu", repeat=(1, 1, 12))
    away = checks._swap(
        ALLOY,
        split.with_columns(
            element=np.array(["Au"] + ["Cu"] * (len(split) - 1)),
            positions=split["positions"] * [1, 1, 0.5]
            + np.where(np.arange(len(split))[:, None] == 0, [0, 0, 32.0], 0),
        ),
        pairs=3, length=3.0, max_force=0.01, max_steps=10,
    )  # fmt: skip
    assert away == {}


# -- on demand


@pytest.mark.parametrize(
    ("element", "kind", "a", "names"),
    [
        ("Cu", "fcc", 3.61, ["vacancy_migration"]),
        ("W", "bcc", 3.165, ["vacancy_migration"]),
        ("Mg", "hcp", 3.2, ["in the basal plane", "between planes"]),
    ],
)
def test_vacancy_migration(tmp_path, element, kind, a, names):
    potential = EAM.zhou([element])
    crystal = build_crystal(kind, a, elements=element)
    check = checks.vacancy_migration(max_force=0.005, max_steps=3000)
    result = run(tmp_path, crystal, {"EAM": potential}, check)
    found = numbers(result, "vacancy_migration")
    assert list(found) == names
    if kind == "hcp":
        assert found[names[0]] != pytest.approx(found[names[1]], abs=1e-3)
        return
    # the saddle is the atom half way, where the symmetry holds it
    rest = minimize(crystal, potential, cell="full", max_force=1e-4).system
    big = replicate(rest, (3, 3, 3))
    holed = add_vacancies(big, atoms=[0])
    step = holed.box.to_fractional(holed["positions"] - big["positions"][0])
    step = (step - np.round(step)) @ holed.box.matrix
    atom = np.argmin(np.linalg.norm(step, axis=1))
    middle = holed["positions"].copy()
    middle[atom] -= step[atom] / 2
    if kind == "fcc":
        ends = [
            minimize(s, potential, max_force=1e-3).energy
            for s in (holed, holed.with_columns(positions=middle))
        ]
        assert found[names[0]] == pytest.approx(ends[1] - ends[0], abs=0.003)


def test_a_path_that_does_not_converge(tmp_path, monkeypatch):
    def stand_in(*given, **options):
        return type("Path", (), {"converged": False, "steps": 7, "max_force": 0.3})

    monkeypatch.setattr(checks, "neb", stand_in)
    result = run(
        tmp_path, pure()["Cu"], {"EAM": COPPER}, checks.vacancy_migration(length=7.0)
    )
    assert "the path did not converge in 7 steps" in result.table["note"].item()


def test_quasi_harmonic(tmp_path):
    """Against molecular dynamics at a temperature where few terms count."""
    given = [
        checks.quasi_harmonic((150,)),
        checks.dynamics(time=10.0, length=10.0, timestep=0.004),
    ]
    nickel, potential = build_crystal("fcc", 3.52, elements="Ni"), EAM.zhou(["Ni"])
    result = run(tmp_path, nickel, {"EAM": potential}, *given, states=[(150, 0)])
    found = numbers(result, "quasi_harmonic")
    moving = numbers(result, "dynamics")["volume"]
    rest = minimize(nickel, potential, cell="full").system.box.volume / 4
    # of quantum and classical vibrations, whose zero-point energy differs
    assert found["volume at 150 K"] == pytest.approx(moving, rel=0.002)
    assert moving > 1.001 * rest
    assert 10 < found["expansion at 150 K"] < 100
    few = checks.quasi_harmonic((150,), volumes=(0.99, 1.0, 1.01))
    refused = run(tmp_path, nickel, {"EAM": potential}, few)
    assert "InvalidParameter" in refused.table["note"].item()


def test_grain_boundaries(tmp_path):
    copper = pure()["Cu"]
    sigma5 = GrainBoundary((0, 0, 1), 5, (3, 1, 0))
    check = checks.grain_boundary({"Σ5 (310)": sigma5}, thickness=12.0)
    found = numbers(run(tmp_path, copper, {"EAM": COPPER}, check), "grain_boundary")
    rest = minimize(copper, COPPER, cell="full", max_force=1e-3).system
    direct = grain_boundary_energy(
        rest, sigma5, COPPER, thickness=12.0, max_force=0.01, max_steps=500
    )
    assert found["Σ5 (310)"] == pytest.approx(direct.energy, rel=2e-3)
    magnesium, potential = build_crystal("hcp", 3.2, elements="Mg"), EAM.zhou(["Mg"])
    check = checks.grain_boundary({"twin": TwinBoundary((1, 0, -1, 2))}, thickness=15.0)
    found = numbers(
        run(tmp_path, magnesium, {"EAM": potential}, check), "grain_boundary"
    )
    assert 0.02 < found["twin"] < 0.4
    with pytest.raises(InvalidParameter, match="must be a GrainBoundary"):
        checks.grain_boundary({"Σ5": 5})


def test_hugoniot(tmp_path):
    short = {"time": 4.0, "length": 8.0, "timestep": 0.002}
    check = checks.hugoniot([20, 60], **short)
    result = run(tmp_path, pure()["Cu"], {"EAM": COPPER}, check)
    found = numbers(result, "hugoniot")
    # the numbers of the page on shock Hugoniots, of 256 atoms and 20 ps
    density = 63.546 * 1.66053907
    assert density / found["volume at 60 GPa"] == pytest.approx(11.33, rel=0.01)
    assert found["temperature at 60 GPa"] == pytest.approx(1000, rel=0.08)
    assert found["temperature at 20 GPa"] == pytest.approx(445, rel=0.08)
    assert set(result.table["note"]) == {"no reference"}
    assert set(result.table["level"]) == {2}


def test_melting_point(tmp_path, monkeypatch):
    asked = []

    def stand_in(crystal, calculator, **options):
        asked.append((len(crystal), options))
        return type("Found", (), {"temperature": 1100.0, "error": 4.0})

    monkeypatch.setattr(checks, "_melting_point_of", stand_in)
    check = checks.melting_point(1200, num_atoms=4000)
    values = {"crystal": {"melting_point": checks.Quantity(1358.0, source="known")}}
    result = run(tmp_path, pure()["Cu"], {"EAM": COPPER}, check, values=values)
    assert result.table["value"].item() == 1100.0
    assert result.table["passed"].item() is False
    n, options = asked[0]
    assert n == 4 and options["temperature"] == 1200 and options["num_atoms"] == 4000


def test_the_moments_of_a_swap_go_with_the_atoms(monkeypatch):
    """All that belongs to an atom does, but its place, number and restraint."""
    cell = build_crystal("cscl", 2.85, elements=("Fe", "Co"))
    n = len(cell)
    given = {"Fe": 2.6, "Co": 1.7}
    names = cell.table["element"].cast(pl.String).to_list()
    cell = cell.with_columns(
        magmoms=np.array([given[e] for e in names]), id=np.arange(1, n + 1)
    )
    seen = []

    def relaxed(system, *_):
        seen.append(system)
        return system.with_info(energy=0.0)

    monkeypatch.setattr(checks, "_relaxed", relaxed)
    monkeypatch.setattr(checks, "_moved", lambda *_: None)
    checks._swap(None, cell, pairs=2, length=5.0, max_force=None, max_steps=None)
    before, *traded = seen
    assert traded
    for system in traded:
        elements = system.table["element"].cast(pl.String).to_list()
        assert elements != before.table["element"].cast(pl.String).to_list()
        assert system["magmoms"].tolist() == [given[e] for e in elements]
        for name in ("positions", "id"):
            np.testing.assert_array_equal(system[name], before[name])
