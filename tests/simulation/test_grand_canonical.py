# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Grand canonical Monte Carlo: an ideal gas in closed form, places independent of
each other, the chemical potential of virtual insertions given back, and what a
result holds."""

import io
import math

import numpy as np
import polars as pl
import pytest
from properties.test_insertion import wavelength

from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import EAM, LennardJones
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.core.threads import CancelToken
from mdapy.errors import (
    CalculationFailed,
    Cancelled,
    InvalidParameter,
    MissingProperty,
)
from mdapy.properties.thermodynamics import insertion_chemical_potential
from mdapy.simulation.monte_carlo import grand_canonical_monte_carlo
from simulation.test_semi_grand import equal_elements, in_errors

from calculators.eam_files import write_setfl


def empty(side):
    return System(box=Box(np.eye(3) * side), positions=np.zeros((0, 3)), elements=[])


@pytest.fixture(scope="module")
def potential(tmp_path_factory):
    return EAM(write_setfl(tmp_path_factory.mktemp("eam") / "alloy"))


class Whole:
    """A potential that computes whole energies only."""

    def __init__(self, potential):
        self.elements, self.cutoff = potential.elements, potential.cutoff
        self.device, self.compute = "cpu", potential.compute


@pytest.mark.parametrize("trials", [60.0, 7.5])
def test_an_ideal_gas(tmp_path, trials):
    """A Poisson number of atoms of the mean V exp(mu / kT) / L^3, from none."""
    potential = equal_elements(tmp_path / "equal", ("Cu", "Ni"))
    temperature, mean, side = 800.0, 30.0, 25.0
    kt = units.BOLTZMANN * temperature
    length = wavelength(58.6934, temperature)
    result = grand_canonical_monte_carlo(
        empty(side), potential, element="Ni",
        chemical_potential=kt * math.log(mean * length**3 / side**3),
        temperature=temperature, rounds=4000, trials=trials, min_distance=1e-3,
        equilibration=100, seed=1,
    )  # fmt: skip
    assert in_errors(result.atoms, mean, result.atoms_error) < 4.5
    assert result.atoms_error < 0.5
    n = result.records["n"].to_numpy()[101:]
    assert n.var() == pytest.approx(mean, rel=0.15)
    # one side of the two always takes
    assert result.insertion_acceptance == pytest.approx(min(1, mean / trials), rel=0.03)
    assert result.removal_acceptance == pytest.approx(min(1, trials / mean), rel=0.03)
    last = result.records.row(-1, named=True)
    assert last["inserted"] - last["removed"] == last["n"] == len(result.system)


def test_places_apart_from_each_other(potential):
    """Nickel in the holes of a wide crystal of copper, few enough to be apart: at
    the chemical potential that insertions give, as many as they say."""
    crystal = build_crystal("fcc", 4.6, elements="Cu", repeat=(3, 3, 3))
    temperature = 3000.0
    kt = units.BOLTZMANN * temperature
    free = insertion_chemical_potential(
        [crystal] * 20, potential, "Ni", temperature, trials=2000, min_distance=1.5
    )
    mean = 0.2
    result = grand_canonical_monte_carlo(
        crystal, potential, element="Ni",
        chemical_potential=free.chemical_potential + kt * math.log(mean),
        temperature=temperature, rounds=3000, min_distance=1.5, seed=2,
    )  # fmt: skip
    # the weights of no and one atom: 1 and the mean
    n = result.records["n"].to_numpy()[1:]
    ratio = (n == 1).sum() / (n == 0).sum()
    blocks = np.array([(b == 1).sum() / (b == 0).sum() for b in np.array_split(n, 10)])
    error = math.hypot(blocks.std(ddof=1) / math.sqrt(10), mean * free.error / kt)
    assert in_errors(ratio, mean, error) < 4.5 and error < 0.03
    energy = potential.compute(result.system).energy
    assert result.system.info["energy"] == pytest.approx(energy, abs=1e-8)


def test_one_after_the_other(potential):
    """Whole energies make the same atoms come and go as the kernel."""
    crystal = build_crystal("fcc", 4.4, elements="Cu", repeat=(2, 2, 2))
    options = {
        "element": "Ni", "chemical_potential": -4.0, "temperature": 3000.0,
        "rounds": 6, "trials": 25, "min_distance": 1.4, "seed": 5,
    }  # fmt: skip
    one = grand_canonical_monte_carlo(crystal, potential, **options)
    two = grand_canonical_monte_carlo(crystal, Whole(potential), **options)
    last = one.records.row(-1, named=True)
    assert last["inserted"] > 3 and last["removed"] > 0
    counts = ["round", "n", "inserted", "removed"]
    assert one.records.select(counts).equals(two.records.select(counts))
    np.testing.assert_allclose(one.records["energy"], two.records["energy"], atol=1e-8)
    np.testing.assert_array_equal(one.system["positions"], two.system["positions"])
    options["chemical_potential"] = 1.0
    three = grand_canonical_monte_carlo(empty(9.0), Whole(potential), **options)
    four = grand_canonical_monte_carlo(empty(9.0), potential, **options)
    assert three.records["n"].max() > 0
    np.testing.assert_array_equal(three.system["positions"], four.system["positions"])


def test_what_the_result_holds(potential):
    crystal = build_crystal("fcc", 4.4, elements="Cu", repeat=(3, 3, 3))
    n = len(crystal)
    crystal = System(
        table=crystal.table.with_columns(
            id=pl.Series(np.arange(n) + 11),
            type=pl.Series(np.full(n, 1, np.int32)),
            mass=pl.Series(np.full(n, 63.5)),
            velocities=pl.Series(np.ones((n, 3)), dtype=pl.Array(pl.Float64, 3)),
            atomic_energies=pl.Series(np.zeros(n)),
        ),
        box=crystal.box,
        info={"name": "x", "stress": 1},
    )
    text, seen = io.StringIO(), []
    options = {
        "element": "Ni", "chemical_potential": -3.5, "temperature": 3000.0,
        "min_distance": 1.4,
    }  # fmt: skip
    result = grand_canonical_monte_carlo(
        crystal, potential, rounds=7, record_every=3, log=text,
        progress=lambda *a: seen.append(a), **options,
    )  # fmt: skip
    assert result.records["round"].to_list() == [0, 3, 6, 7]
    assert seen == [(k, 7) for k in range(1, 8)]
    rows = [line for line in text.getvalue().splitlines() if line[:1] not in ("#", "")]
    assert len(rows) == 4 and "Ni comes and goes" in text.getvalue()
    after = result.system
    table, new = after.table, after["element"] == "Ni"
    assert new.sum() == result.records["n"][-1] > 0
    assert (
        after["id"][~new] == np.arange(n) + 11
    ).all() and "atomic_energies" not in table.columns
    assert len(set(after["id"])) == len(after) and after["id"][new].min() > n + 10
    assert (after["type"][new] == 2).all() and (after["type"][~new] == 1).all()
    assert after["mass"][new] == pytest.approx(58.6934)
    speed = math.sqrt(units.BOLTZMANN * 3000.0 / (58.6934 * units.AMU_A2_PER_PS2_TO_EV))
    assert after["velocities"][new].std() == pytest.approx(speed, rel=0.4)
    assert set(after.info) == {"name", "energy"}
    assert after.info["energy"] == pytest.approx(potential.compute(after).energy)
    assert result.element == "Ni" and math.isnan(result.atoms_error)
    # goes on from there, the type and the mass those the atoms have
    again = grand_canonical_monte_carlo(after, potential, rounds=1, **options)
    assert set(again.system["type"][again.system["element"] == "Ni"]) == {2}


def test_atoms_outside_an_open_box(potential):
    """Where no atom may come none goes."""
    box = Box(np.diag([12.0, 12.0, 10.0]), pbc=(True, True, False))
    x = [[3.0, 3.0, 5.0], [9.0, 9.0, 14.0]]
    system = System(box=box, positions=x, elements=["Ni", "Ni"])
    result = grand_canonical_monte_carlo(
        system, potential, element="Ni", chemical_potential=-50.0, temperature=500.0,
        rounds=1, trials=5,
    )  # fmt: skip
    np.testing.assert_allclose(result.system["positions"], [x[1]])


def test_what_is_refused(potential):
    crystal = build_crystal("fcc", 3.6, elements="Cu", repeat=(2, 2, 2))

    def run(system=crystal, calculator=potential, **options):
        given = {
            "element": "Ni", "chemical_potential": -2.0, "temperature": 300.0,
            "rounds": 2,
        }  # fmt: skip
        return grand_canonical_monte_carlo(system, calculator, **(given | options))

    with_charge = crystal.with_columns(charge=np.zeros(len(crystal)))
    for given, message in (
        ({"element": 3}, "element must be one"),
        ({"element": "Al"}, "no Al"),
        ({"chemical_potential": math.inf}, "chemical_potential must be a finite"),
        ({"temperature": 0.0}, "temperature"),
        ({"rounds": 0}, "rounds"),
        ({"equilibration": 2}, "less than rounds"),
        ({"trials": 0.0}, "trials"),
        ({"trials": 1e9}, "trials must be at most"),
        ({"min_distance": 0.0}, "min_distance"),
        ({"min_distance": 5.5}, "at most the cutoff of the potential, 5.0"),
        ({"seed": 2**64}, "seed"),
        ({"system": with_charge}, "'charge'"),
        ({"system": empty(5.0)}, "needs trials"),
    ):
        with pytest.raises(InvalidParameter, match=message):
            run(**given)
    with pytest.raises(MissingProperty, match="element"):
        run(crystal.drop("element"))
    on_each_other = System(
        box=crystal.box, positions=np.zeros((2, 3)), elements=["Cu", "Cu"]
    )
    with pytest.raises(CalculationFailed, match="not finite"):
        run(on_each_other, LennardJones({"Cu": (0.1, 2.3)}, cutoff=5.0), element="Cu")
    token = CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        run(cancel=token)

    class Magnetic(LennardJones):
        magnetic = True

    with pytest.raises(InvalidParameter, match="magnetic"):
        run(calculator=Magnetic({"Cu": (0.1, 2.3)}, cutoff=5.0), element="Cu")
