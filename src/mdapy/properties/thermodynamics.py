# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Thermodynamics: free energies, in the quasi-harmonic approximation or by
thermodynamic integration, melting points, chemical potentials of alloys, of dissolved atoms and of
gases, phases of alloys in equilibrium, phase diagrams, the stability of phases at 0 K
and the Hugoniot of shocks.

>>> from mdapy.properties.thermodynamics import quasi_harmonic
"""

from mdapy.properties._alloy_phases import (
    AlloyCoexistence,
    AlloyFreeEnergy,
    AlloyPhaseBoundary,
    alloy_free_energy,
    follow_phase_boundary,
)
from mdapy.properties._free_energy import (
    FreeEnergyResult,
    PhaseCoexistence,
    free_energy,
)
from mdapy.properties._gas import gas_chemical_potential
from mdapy.properties._insertion import (
    InsertionChemicalPotential,
    insertion_chemical_potential,
)
from mdapy.properties._melting import (
    MeltingAttempt,
    MeltingPointResult,
    melting_point,
)
from mdapy.properties._phase_diagram import (
    BinaryPhaseDiagram,
    PhaseBoundary,
    PressureTemperatureDiagram,
    TieLine,
    binary_phase_diagram,
    pressure_temperature_diagram,
)
from mdapy.properties._quasi_harmonic import (
    QuasiHarmonicResult,
    SheetQuasiHarmonicResult,
    quasi_harmonic,
)
from mdapy.properties._shock import ShockHugoniot, shock_hugoniot
from mdapy.properties._stability import (
    PhaseStability,
    StabilityRegion,
    phase_stability,
)
from mdapy.properties._virtual_change import (
    ChemicalPotentialDifference,
    chemical_potential_difference,
)

__all__ = [
    "AlloyCoexistence",
    "AlloyFreeEnergy",
    "AlloyPhaseBoundary",
    "BinaryPhaseDiagram",
    "ChemicalPotentialDifference",
    "FreeEnergyResult",
    "InsertionChemicalPotential",
    "MeltingAttempt",
    "MeltingPointResult",
    "PhaseBoundary",
    "PhaseCoexistence",
    "PhaseStability",
    "PressureTemperatureDiagram",
    "QuasiHarmonicResult",
    "SheetQuasiHarmonicResult",
    "ShockHugoniot",
    "StabilityRegion",
    "TieLine",
    "alloy_free_energy",
    "binary_phase_diagram",
    "chemical_potential_difference",
    "follow_phase_boundary",
    "free_energy",
    "gas_chemical_potential",
    "insertion_chemical_potential",
    "melting_point",
    "phase_stability",
    "pressure_temperature_diagram",
    "quasi_harmonic",
    "shock_hugoniot",
]
