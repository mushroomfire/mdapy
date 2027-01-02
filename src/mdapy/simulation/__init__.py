# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Simulations: energy minimization, minimum energy paths, saddle points, parallel tempering
and molecular dynamics, in MDAPY or in LAMMPS, with the controls of a run in
``mdapy.simulation.controls``, Monte Carlo in ``mdapy.simulation.monte_carlo`` and the
rate theory of radiation damage in ``mdapy.simulation.rate_theory``. The
properties that these give, such as elastic constants or free energies, are in
``mdapy.properties``."""

from mdapy.simulation._dimer import DimerResult, dimer
from mdapy.simulation._dynamics import MolecularDynamics
from mdapy.simulation._minimize import MinimizeResult, minimize
from mdapy.simulation._neb import NEBResult, neb
from mdapy.simulation._refinement import StructureRefinementResult, refine_structure
from mdapy.simulation._tempering import ParallelTempering, temperature_ladder
from mdapy.simulation._velocities import set_pka, thermal_velocities

__all__ = [
    "DimerResult",
    "MinimizeResult",
    "MolecularDynamics",
    "NEBResult",
    "ParallelTempering",
    "StructureRefinementResult",
    "dimer",
    "minimize",
    "neb",
    "refine_structure",
    "set_pka",
    "temperature_ladder",
    "thermal_velocities",
]
