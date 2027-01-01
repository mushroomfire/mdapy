# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Virtual insertions: the ideal gas, a field of fixed atoms against its integral on
a grid, and the same numbers by whole energies. Ideal gases of molecules against
tabulated entropies."""

import math
import warnings

import numpy as np
import pytest
from simulation.test_semi_grand import equal_elements

from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import EAM, LennardJones
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import CalculationFailed, InvalidParameter, MissingProperty
from mdapy.properties.thermodynamics import (
    gas_chemical_potential,
    insertion_chemical_potential,
)

from calculators.eam_files import write_setfl

_KT = units.BOLTZMANN * 1000.0


def wavelength(mass, temperature):
    """h / sqrt(2 pi m kT) in Å, in SI units."""
    momentum = math.sqrt(
        2
        * math.pi
        * mass
        * units.ATOMIC_MASS_UNIT_SI
        * units.BOLTZMANN_SI
        * temperature
    )
    return units.PLANCK_SI / momentum * 1e10


def gas_of(n, side, element="Cu", seed=0):
    x = np.random.default_rng(seed).random((n, 3)) * side
    return System(box=Box(np.eye(3) * side), positions=x, elements=[element] * n)


def test_an_ideal_gas(tmp_path):
    """Without energy, mu = kT ln[(n + 1) L^3 / V], and the excess that of N points
    in V; volumes that differ are averaged."""
    potential = equal_elements(tmp_path / "equal", ("Cu", "Ni"))
    frames = [gas_of(5, side, seed=int(side)) for side in (20.0, 23.0)]
    result = insertion_chemical_potential(
        frames, potential, "Cu", 1000.0, trials=200, min_distance=1e-3
    )
    volume = (20.0**3 + 23.0**3) / 2
    exact = _KT * math.log(6 * wavelength(63.546, 1000.0) ** 3 / volume)
    assert result.chemical_potential == pytest.approx(exact, rel=1e-9)
    assert result.excess is None and result.atoms == 5
    assert result.changes.shape == (2, 200) and (result.changes == 0.0).all()
    assert result.effective == pytest.approx(
        200 * (20.0**3 + 23.0**3) ** 2 / (20.0**6 + 23.0**6)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        other = insertion_chemical_potential(
            [gas_of(5, 20.0)], potential, "Ni", 1000.0, trials=1, min_distance=1e-3
        )
    exact = _KT * math.log(5 * wavelength(58.6934, 1000.0) ** 3 / 20.0**3)
    assert other.excess == pytest.approx(exact, rel=1e-9)
    assert other.excess == pytest.approx(
        other.chemical_potential - _KT * math.log(1 / 5)
    )
    assert math.isnan(other.error)


@pytest.fixture(scope="module")
def potential(tmp_path_factory):
    return EAM(write_setfl(tmp_path_factory.mktemp("eam") / "alloy"))


def test_in_a_crystal_at_rest(potential):
    """The mean over random points against that over a grid, of whole energies; a
    small crystal in which the atom meets its images too, and a larger distance."""
    crystal = build_crystal("fcc", 4.6, elements="Cu")
    axis = (np.arange(16) + 0.5) / 16 * 4.6
    points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    before = potential.compute(crystal).energy
    changes = np.full(len(points), np.inf)
    for k, p in enumerate(points):
        away = p - crystal["positions"]
        away -= 4.6 * np.round(away / 4.6)
        if np.linalg.norm(away, axis=1).min() < 1.5:
            continue
        x = np.vstack([crystal["positions"], p])
        atoms = System(box=crystal.box, positions=x, elements=["Cu"] * 4 + ["Ni"])
        changes[k] = potential.compute(atoms).energy - before
    kt = units.BOLTZMANN * 3000.0
    exact = -kt * math.log(np.exp(-changes / kt).mean() * crystal.box.volume)
    exact += 3 * kt * math.log(wavelength(58.6934, 3000.0))
    result = insertion_chemical_potential(
        [crystal] * 20, potential, "Ni", 3000.0, trials=1000, min_distance=1.5
    )
    off = result.chemical_potential - exact
    print(f"{off:.4f} eV, error {result.error:.4f}")
    assert abs(off) < 4.5 * math.hypot(result.error, 2e-3) and result.error < 0.01


def test_by_whole_energies(potential):
    """A potential that computes whole energies only gives the same numbers, also
    into no atoms at all."""

    class Whole:
        elements, cutoff, device = potential.elements, potential.cutoff, "cpu"
        compute = staticmethod(potential.compute)

    crystal = build_crystal("fcc", 4.0, elements="Cu", repeat=(2, 2, 2))
    empty = System(box=crystal.box, positions=np.zeros((0, 3)), elements=[])
    for system in (crystal, empty):
        given = ([system] * 2, potential, "Ni", 2000.0)
        options = {"trials": 30, "min_distance": 1.2, "seed": 3}
        with pytest.warns(UserWarning, match="of the insertions carry the average"):
            fast = insertion_chemical_potential(*given, **options)
        with pytest.warns(UserWarning, match="may not be converged"):
            slow = insertion_chemical_potential(
                given[0], Whole(), *given[2:], **options
            )
        np.testing.assert_allclose(fast.changes, slow.changes, atol=1e-9, rtol=1e-11)
        assert np.isinf(fast.changes).any() == (len(system) > 0)
        assert fast.error == pytest.approx(slow.error, abs=1e-9)


def test_what_is_refused(potential):
    crystal = build_crystal("fcc", 3.6, elements="Cu", repeat=(2, 2, 2))

    def run(frames=(crystal,), element="Ni", temperature=300.0, **options):
        return insertion_chemical_potential(
            frames,
            options.pop("calculator", potential),
            element,
            temperature,
            **options,
        )

    for given, message in (
        ({"frames": crystal}, "several systems"),
        ({"frames": ()}, "no frames"),
        ({"frames": (crystal, build_crystal("fcc", 3.6, elements="Cu"))}, "one compos"),
        ({"element": "Xx"}, "element must be one"),
        ({"element": "Al"}, "no Al"),
        ({"temperature": -1.0}, "temperature"),
        ({"min_distance": 0.0}, "min_distance must be a positive"),
        ({"min_distance": 5.1}, "at most the cutoff"),
        ({"trials": 0}, "trials"),
        ({"blocks": 1}, "blocks"),
    ):
        with pytest.raises(InvalidParameter, match=message):
            run(**given)
    with pytest.raises(MissingProperty, match="element"):
        run((crystal.drop("element"),))
    with pytest.raises(CalculationFailed, match="no insertion"):
        run(min_distance=4.0)

    class Magnetic(LennardJones):
        magnetic = True

    lj = Magnetic({"Cu": (0.1, 2.3)}, cutoff=5.0)
    with pytest.raises(InvalidParameter, match="magnetic"):
        run(calculator=lj, element="Cu")


# -- gases ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "gas, atoms, entropy",
    [
        ("H2", 2, 130.680),
        ("N2", 2, 191.609),
        ("O2", 2, 205.152),
        ("He", 1, 126.153),
        ("Ne", 1, 146.328),
        ("Ar", 1, 154.846),
    ],
)
def test_entropies(gas, atoms, entropy):
    """The standard entropies of CODATA in J / (mol K), at 298.15 K and 1 bar."""
    up, down = (gas_chemical_potential(gas, t, 1e-4, 0.0) for t in (298.16, 298.14))
    found = -atoms * (up - down) / 0.02 / units.KJ_PER_MOL_TO_EV * 1e3
    assert found == pytest.approx(entropy, abs=0.1)


def test_what_a_gas_depends_on():
    at = gas_chemical_potential("H2", 600.0, 1e-4, -6.7)
    kt = units.BOLTZMANN * 600.0
    more = gas_chemical_potential("H2", 600.0, 1e-3, -6.7)
    assert more - at == pytest.approx(0.5 * kt * math.log(10.0))
    assert gas_chemical_potential("H2", 600.0, 1e-4, -4.7) - at == pytest.approx(1.0)
    still = gas_chemical_potential("H2", 600.0, 1e-4, -6.7, zero_point=False)
    # 4401.213 / 2 - 121.336 / 4 wave numbers, for two atoms
    assert at - still == pytest.approx(0.5 * 2170.2725 * 1.239841984e-4, rel=1e-9)
    # an ideal gas of atoms: the density p / kT
    helium = gas_chemical_potential("He", 600.0, 1e-4, 0.5)
    density = math.exp((helium - 0.5) / kt) / wavelength(4.002602, 600.0) ** 3
    assert density == pytest.approx(1e-4 * units.GPA_TO_EV_PER_A3 / kt, rel=1e-6)


@pytest.mark.parametrize(
    "given, message",
    [
        (("CO", 300.0, 1e-4, 0.0), "gas must be one of"),
        (("H2", 0.0, 1e-4, 0.0), "temperature"),
        (("H2", 300.0, -1.0, 0.0), "pressure"),
        (("H2", 300.0, 1e-4, math.nan), "energy"),
    ],
)
def test_gases_refused(given, message):
    with pytest.raises(InvalidParameter, match=message):
        gas_chemical_potential(*given)
