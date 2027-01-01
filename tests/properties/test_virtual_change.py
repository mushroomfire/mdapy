# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Chemical potential differences from virtual changes of element: each energy
change against two whole energies, for every potential; the averages against
all the arrangements of a ring of atoms, the ideal mixture, Gaussian changes
of known answer and the free energies of two pure crystals; and the signs of an
average that is not converged."""

import itertools
import math
import warnings
from pathlib import Path

import numpy as np
import pytest
from simulation.test_swap import alloy, ring
from simulation.test_swap_mirap import alloy as ternary

from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import EAM, MIRAP, NEP, LennardJones
from mdapy.core.system import System
from mdapy.core.threads import num_threads
from mdapy.elements import atomic_masses
from mdapy.errors import CalculationFailed, InvalidParameter, MissingProperty
from mdapy.properties import _virtual_change as module
from mdapy.properties.thermodynamics import chemical_potential_difference, free_energy
from mdapy.simulation import MolecularDynamics, minimize
from mdapy.simulation.controls import SwapAtoms
from mdapy.simulation.monte_carlo import swap_monte_carlo
from mdapy.units import BOLTZMANN

from calculators import eam_files
from calculators.eam_files import write_setfl
from calculators.nep_files import write_nep

MIRAP_FILES = Path(__file__).parents[1] / "calculators" / "mirap_files"

_POTENTIALS = {
    "eam/alloy": lambda folder: EAM(write(folder / "alloy", False)),
    "eam/fs": lambda folder: EAM(write(folder / "fs", True)),
    "zhou": lambda folder: EAM.zhou(["Cu", "Ni"]),
    "nep": lambda folder: NEP(write_nep(folder / "nep", zbl="universal")),
    "nep cutoffs": lambda folder: NEP(
        write_nep(folder / "cutoffs", cutoffs=((3.5, 3.0), (5.0, 4.5)), zbl="universal")
    ),
    "mirap": lambda folder: MIRAP(MIRAP_FILES / "plain.txt"),
    "mirap cutoffs": lambda folder: MIRAP(MIRAP_FILES / "per_type_cutoffs.txt"),
    "mirap zbl": lambda folder: MIRAP(MIRAP_FILES / "zbl_takeover.txt"),
    "mirap tier_s": lambda folder: MIRAP(MIRAP_FILES / "tier_s.txt"),
}


def write(path, fs):
    write_setfl(path, fs=fs)
    return path


@pytest.fixture(scope="module")
def potentials(tmp_path_factory):
    folder = tmp_path_factory.mktemp("potentials")
    return {name: make(folder) for name, make in _POTENTIALS.items()}


def quiet(*args, **options):
    """Without the warning of too few samples."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return chemical_potential_difference(*args, **options)


# -- the energy changes --------------------------------------------------------


def each_against_whole_energies(potential, reference, system, elements, atoms=None):
    """Every change, or those of some atoms, is that of two whole energies."""
    result = quiet([system], potential, elements, 1000.0)
    names = np.array(system["element"])
    before = reference.compute(system).energy
    seen = 0
    for changes, one, other in (
        (result.forward_changes, *elements),
        (result.backward_changes, *elements[::-1]),
    ):
        places = np.flatnonzero(names == one)
        assert changes.shape == (1, len(places))
        for k in range(0, len(places), max(1, len(places) // (atoms or len(places)))):
            changed = names.copy()
            changed[places[k]] = other
            after = reference.compute(system.with_columns(element=changed)).energy
            assert changes[0, k] == pytest.approx(after - before, abs=1e-9)
            seen += abs(after - before) > 1e-3
    assert seen > 0


@pytest.mark.parametrize("name", _POTENTIALS)
@pytest.mark.parametrize(
    "cells, matrix, pbc",
    [
        ((1, 1, 1), None, (True, True, True)),  # several images of an atom in reach
        ((2, 2, 1), None, (True, True, True)),
        ((3, 3, 3), None, (True, False, False)),
        ((2, 3, 3), [[1, 0, 0], [0.3, 1, 0], [-0.2, 0.25, 1]], (True, True, True)),
    ],
)
def test_each_change_is_that_of_the_whole_energy(potentials, name, cells, matrix, pbc):
    matrix = None if matrix is None else np.array(matrix, dtype=float)
    mirap = name.startswith("mirap")
    system = (ternary if mirap else alloy)(cells, seed=3, matrix=matrix, pbc=pbc)
    each_against_whole_energies(
        potentials[name],
        potentials[name],
        system,
        ("Co", "Ni") if mirap else ("Cu", "Ni"),
        atoms=12,
    )


@pytest.mark.parametrize("name", ["zhou", "nep cutoffs", "mirap cutoffs"])
def test_a_pure_system(potentials, name):
    """The other element is not in the system, nor in the model of its atoms."""
    potential = potentials[name]
    one, other = ("Cr", "Ni") if name.startswith("mirap") else ("Ni", "Cu")
    crystal = build_crystal("fcc", 3.56, elements=one, repeat=(3, 3, 3))
    system = System(
        box=crystal.box,
        positions=crystal["positions"]
        + np.random.default_rng(1).normal(scale=0.05, size=(len(crystal), 3)),
        elements=crystal["element"],
    )
    each_against_whole_energies(potential, potential, system, (one, other), atoms=8)
    ahead = quiet([system], potential, (one, other), 900.0)
    back = quiet([system], potential, (other, one), 900.0)
    assert ahead.fraction == 0.0 and back.fraction == 1.0
    assert ahead.backward is None and back.forward is None
    assert ahead.effective[1] == 0.0
    assert ahead.excess == ahead.forward == pytest.approx(-back.backward, abs=1e-12)
    assert back.excess == back.backward


@pytest.mark.parametrize("name", ["eam/alloy", "nep", "mirap"])
def test_any_number_of_threads(potentials, name):
    mirap = name == "mirap"
    system = (ternary if mirap else alloy)((5, 5, 5), seed=2)
    changes = []
    for threads in (1, 3):
        with num_threads(threads):
            r = quiet(
                [system],
                potentials[name],
                ("Co", "Ni") if mirap else ("Cu", "Ni"),
                1000.0,
            )
            changes.append(
                np.concatenate([r.forward_changes[0], r.backward_changes[0]])
            )
    np.testing.assert_array_equal(*changes)


# -- the averages --------------------------------------------------------------


def arrangements(system, nickel):
    """The system with every arrangement of so many nickel atoms."""
    n = len(system)
    for places in itertools.combinations(range(n), nickel):
        names = np.array(["Cu"] * n)
        names[list(places)] = "Ni"
        yield system.with_columns(element=names)


def test_every_arrangement_of_a_ring(potentials):
    """The averages over all arrangements give the difference of the free
    energies of two numbers of atoms exactly, with (N_B + 1) in its place; and
    those of configurations drawn agree within their errors."""
    potential, (a, b), kt = potentials["eam/alloy"], (5, 3), 0.12
    temperature = kt / BOLTZMANN
    system = ring((a, b))
    weights, results, sums = [], [], []
    for nickel in (b, b + 1):
        frames = list(arrangements(system, nickel))
        energies = np.array([potential.compute(s).energy for s in frames])
        boltzmann = np.exp(-energies / kt)
        sums.append(boltzmann.sum())
        weights.append(boltzmann / boltzmann.sum())
        results.append(quiet(frames, potential, ("Cu", "Ni"), temperature))
    exact = -kt * math.log(sums[1] / sums[0])
    ahead = weights[0] @ np.exp(-results[0].forward_changes / kt).mean(axis=1)
    back = weights[1] @ np.exp(-results[1].backward_changes / kt).mean(axis=1)
    assert -kt * math.log(a / (b + 1) * ahead) == pytest.approx(exact, abs=1e-12)
    assert kt * math.log((b + 1) / a * back) == pytest.approx(exact, abs=1e-12)
    factors = np.exp(-results[0].forward_changes / kt)
    assert factors.std() > 0.3 * factors.mean()  # not a trivial case

    masses = 1.5 * kt * math.log(np.divide(*atomic_masses(["Cu", "Ni"])))
    rng = np.random.default_rng(4)
    for nickel, way, ideal in (
        (b, "forward", -math.log(a / (b + 1))),
        (b + 1, "backward", math.log((b + 1) / a)),
    ):
        k = nickel - b
        frames = list(arrangements(system, nickel))
        drawn = [frames[i] for i in rng.choice(len(frames), 3000, p=weights[k])]
        result = quiet(drawn, potential, ("Cu", "Ni"), temperature, blocks=30)
        value = getattr(result, way) - masses + ideal * kt
        error = getattr(result, f"{way}_error")
        assert 0 < error < 0.01
        assert abs(value - exact) < 4 * error


def test_swaps_of_a_ring(potentials):
    """The frames of the Monte Carlo of swaps: the same averages."""
    potential, (a, b), kt = potentials["eam/alloy"], (5, 3), 0.12
    system = ring((a, b))
    sums = [
        sum(
            math.exp(-potential.compute(s).energy / kt) for s in arrangements(system, m)
        )
        for m in (b, b + 1)
    ]
    exact = -kt * math.log(sums[1] / sums[0]) + kt * math.log(a / (b + 1))
    frames, now = [], next(iter(arrangements(system, b)))
    for seed in range(1500):
        now = swap_monte_carlo(
            now, potential, temperature=kt / BOLTZMANN, swaps=10, seed=seed
        ).system
        frames.append(now)
    result = quiet(frames, potential, ("Cu", "Ni"), kt / BOLTZMANN, blocks=20)
    masses = 1.5 * kt * math.log(np.divide(*atomic_masses(["Cu", "Ni"])))
    assert abs(result.forward - masses - exact) < 4 * result.forward_error


def test_an_ideal_mixture(tmp_path, monkeypatch):
    """Two elements of one potential: what is left is that of the masses."""
    pair = eam_files.pair
    monkeypatch.setitem(eam_files.PARAMETERS, "Ni", eam_files.PARAMETERS["Cu"])
    monkeypatch.setattr(
        eam_files, "pair", lambda a, b, r, abrupt=False: pair("Cu", "Cu", r, abrupt)
    )
    potential = EAM(write(tmp_path / "alike", False))
    system = alloy((3, 3, 3)).with_columns(
        element=np.where(np.arange(108) % 4 == 0, "Ni", "Cu")
    )
    result = quiet([system] * 3, potential, ("Cu", "Ni"), 700.0)
    cu, ni = atomic_masses(["Cu", "Ni"])
    exact = 1.5 * BOLTZMANN * 700.0 * math.log(cu / ni)
    for value in (result.excess, result.forward, result.backward):
        assert value == pytest.approx(exact, abs=1e-12)
    assert result.fraction == 0.25
    assert result.effective == pytest.approx((243, 81), rel=1e-9)
    assert result.error == pytest.approx(0.0, abs=1e-12)


def gaussian(rng, mean, sigma, frames, a, b):
    """Changes both ways in kT of a Gaussian density: with one way of this mean,
    the other has the density times exp(-u), and the answer is the mean less
    half the variance."""
    return (
        rng.normal(mean, sigma, (frames, a)),
        -rng.normal(mean - sigma**2, sigma, (frames, b)),
        mean - 0.5 * sigma**2,
    )


@pytest.mark.parametrize("a, b", [(50, 50), (95, 5), (5, 95)])  # x = 0.5, 0.05, 0.95
def test_gaussian_changes(a, b):
    """The value within its error, the error right, and smaller than of either
    way alone, for equal and unequal numbers of the two elements."""
    rng = np.random.default_rng(7)
    off, ways = [], []
    for _ in range(200):
        *changes, exact = gaussian(rng, 30.0, 1.5, 40, a, b)
        out = module._estimates(*changes, blocks=10)
        off.append([out[k] - exact for k in ("excess", "forward", "backward")])
        ways.append([out[k] for k in ("error", "forward_error", "backward_error")])
    off, ways = np.array(off), np.array(ways)
    spread = off.std(axis=0)
    assert abs(off[:, 0].mean()) < 4 * spread[0] / math.sqrt(200)
    assert (ways**2).mean(axis=0)[0] ** 0.5 == pytest.approx(spread[0], rel=0.2)
    assert spread[0] < 1.02 * min(spread[1:])


def test_bennett_where_neither_way_reaches():
    """Changes so broad that each way alone is far off."""
    rng = np.random.default_rng(3)
    *changes, exact = gaussian(rng, 30.0, 4.0, 100, 200, 200)
    out = module._estimates(*changes, blocks=10)
    assert abs(out["forward"] - exact) > 0.5 and abs(out["backward"] - exact) > 0.5
    assert abs(out["excess"] - exact) < 0.15


def test_large_changes_do_not_overflow():
    changes = np.full((4, 6), 1000.0) + np.arange(6) * 0.1
    out = module._estimates(changes, -changes, blocks=4)
    assert 999.0 < out["excess"] < 1001.0
    assert module._estimates(-changes, changes, 4)["excess"] == pytest.approx(
        -out["excess"], abs=1e-9
    )
    # two sets that do not overlap at all still end, between the two
    out = module._estimates(changes, -changes + 800.0, blocks=4)
    assert 200.0 <= out["excess"] <= 1001.0


# -- what the user is told -----------------------------------------------------


def outcome(**changed):
    values = dict(
        elements=("Cu", "Zn"),
        temperature=800.0,
        fraction=0.3,
        excess=0.1,
        error=1e-3,
        forward=0.1,
        backward=0.1,
        forward_error=1e-3,
        backward_error=1e-3,
        effective=(1e4, 1e4),
        forward_changes=np.zeros((1, 700)),
        backward_changes=np.zeros((1, 300)),
    )
    return module.ChemicalPotentialDifference(**(values | changed))


def test_the_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        module._warn(outcome())
        module._warn(outcome(backward=0.104))  # within three errors
        module._warn(outcome(backward=0.1005, forward_error=0.0, backward_error=0.0))
        module._warn(outcome(backward=None, backward_error=None, effective=(1e4, 0.0)))
    with pytest.warns(UserWarning, match="differ by 5.0 meV, their errors are 1.4"):
        module._warn(outcome(backward=0.105))
    with warnings.catch_warnings():  # of so few atoms the ways need not agree
        warnings.simplefilter("error")
        module._warn(
            outcome(
                backward=0.105,
                forward_changes=np.zeros((1, 10)),
                backward_changes=np.zeros((1, 10)),
            )
        )
    with pytest.warns(UserWarning, match="about 12 of the changes of Zn into Cu"):
        module._warn(outcome(effective=(1e4, 12.0)))


def test_a_single_frame_has_no_error(potentials):
    with pytest.warns(UserWarning, match="not be converged"):
        result = chemical_potential_difference(
            [alloy((2, 2, 2))], potentials["zhou"], ("Cu", "Ni"), 300.0
        )
    assert math.isnan(result.error) and math.isnan(result.forward_error)
    with pytest.raises(ValueError):
        result.forward_changes[0, 0] = 0.0


def test_what_is_refused(potentials):
    potential, system = potentials["zhou"], alloy((2, 2, 2))
    pair = ("Cu", "Ni")

    def refused(match, *args, error=InvalidParameter, **options):
        with pytest.raises(error, match=match):
            chemical_potential_difference(*args, **options)

    argon = LennardJones({"Ar": (0.0104, 3.4)}, 8.5)
    refused("need an EAM, a NEP or a MIRAP", [system], argon, pair, 300.0)
    experts = MIRAP(MIRAP_FILES / "experts.txt")
    refused("mole_experts = false", [system], experts, ("Co", "Ni"), 300.0)
    refused("several systems", system, potential, pair, 300.0)
    for wrong in ("Cu", ("Cu",), ("Cu", "Cu"), ("Cu", "Xx")):
        refused("two different ones", [system], potential, wrong, 300.0)
    refused("temperature", [system], potential, pair, 0.0)
    refused("blocks", [system], potential, pair, 300.0, blocks=1)
    refused("no frames", [], potential, pair, 300.0)
    refused("one composition", [system, alloy((2, 2, 2), seed=1).with_columns(
        element=np.array(["Cu"] * 31 + ["Ni"]))], potential, pair, 300.0)  # fmt: skip
    refused("no atom of", [system], potential, ("Au", "Ag"), 300.0)
    for name in ("zhou", "nep"):
        refused("no parameters for", [system], potentials[name], ("Cu", "Au"), 300.0)
    bare = System(box=system.box, positions=system["positions"])
    refused("element column", [bare], potential, pair, 300.0, error=MissingProperty)
    x = system["positions"].copy()
    x[1] = x[0]
    refused(
        "atoms may overlap",
        [System(box=system.box, positions=x, elements=system["element"])],
        potential,
        pair,
        300.0,
        error=CalculationFailed,
    )


@pytest.mark.long_dynamics
@pytest.mark.filterwarnings("ignore:the chemical potential difference may not")
def test_from_one_pure_crystal_to_the_other(tmp_path):
    """The excess integrated over the fraction from 0 to 1 is the difference of
    the free energies of the two pure crystals, from another method."""
    write_setfl(tmp_path / "alloy")
    potential = EAM(tmp_path / "alloy")
    temperature, lengths, energies = 800.0, {}, {}
    for element, a in (("Cu", 3.6), ("Ni", 3.5)):
        crystal = minimize(
            build_crystal("fcc", a, elements=element, repeat=(3, 3, 3)),
            potential,
            cell="full",
            max_stress=1e-3,
        ).system
        lengths[element] = crystal.box.matrix[0, 0] / 3
        energies[element] = free_energy(
            crystal, potential, temperature, timestep=0.002, equilibration=2.0,
            switching=5.0, repeats=2, seed=3,
        ).free_energy[0]  # fmt: skip
    fractions, excess = [], []
    for x in (0.0, 0.25, 0.5, 0.75, 1.0):
        a = lengths["Cu"] * (1 - x) + lengths["Ni"] * x
        system = build_crystal(
            "fcc", a, elements="Ni" if x == 1 else "Cu", repeat=(3, 3, 3)
        )
        options = dict(ensemble="npt", temperature=temperature, pressure=0.0)
        if 0 < x < 1:
            system = random_alloy(system, {"Cu": 1 - x, "Ni": x}, seed=1)
            options["controls"] = SwapAtoms(every=20, swaps=108, seed=4)
        md = MolecularDynamics(system, potential, timestep=0.002)
        md.velocities(temperature, seed=2)
        md.run(1000, **options)
        result = chemical_potential_difference(
            md.iterate(4000, save_every=200, **options),
            potential,
            ("Cu", "Ni"),
            temperature,
        )
        fractions.append(result.fraction)
        excess.append(result.excess)
    fit = np.polynomial.Polynomial.fit(fractions, excess, 3)
    whole = fit.integ(lbnd=0.0)(1.0)
    assert whole == pytest.approx(energies["Ni"] - energies["Cu"], abs=0.005)
