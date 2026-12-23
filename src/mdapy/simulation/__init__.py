# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Simulations: energy minimization, minimum energy paths, saddle points, Monte Carlo,
parallel tempering and molecular dynamics, in MDAPY or in LAMMPS, with the controls of a
run in ``mdapy.simulation.controls``. The properties that these give, such as elastic constants or
free energies, are in ``mdapy.properties``."""

from mdapy.simulation._dimer import DimerResult, dimer
from mdapy.simulation._dynamics import MolecularDynamics
from mdapy.simulation._kmc import (
    EventCatalog,
    KineticMonteCarloResult,
    find_events,
    kinetic_monte_carlo,
)
from mdapy.simulation._minimize import MinimizeResult, minimize
from mdapy.simulation._neb import NEBResult, neb
from mdapy.simulation._swap import SwapMonteCarloResult, swap_monte_carlo
from mdapy.simulation._tempering import ParallelTempering, temperature_ladder
from mdapy.simulation._velocities import set_pka, thermal_velocities

__all__ = [
    "DimerResult",
    "EventCatalog",
    "KineticMonteCarloResult",
    "MinimizeResult",
    "MolecularDynamics",
    "NEBResult",
    "ParallelTempering",
    "SwapMonteCarloResult",
    "dimer",
    "find_events",
    "kinetic_monte_carlo",
    "minimize",
    "neb",
    "set_pka",
    "swap_monte_carlo",
    "temperature_ladder",
    "thermal_velocities",
]
