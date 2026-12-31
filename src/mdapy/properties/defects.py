# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The energies of defects: of a vacancy, an interstitial, a surface, a stacking fault and a grain
boundary at 0 K, and the free energy of a stacking fault at a temperature; the structures of
a grain boundary found by annealing; the elastic dipole of a point defect and its relaxation
volume, and the activation volume of an event;
the formation energies of charged point defects and their transition levels; the
luminescence and absorption lineshapes of a defect from its phonons; the gamma
surface of a plane, and the core of a dislocation in it by the Peierls-Nabarro model;
the core of a dislocation relaxed in a small cylinder with a flexible boundary.

>>> from mdapy.properties.defects import vacancy_formation_energy
"""

from mdapy.properties._activation_volume import (
    ActivationVolumeResult,
    activation_volume,
)
from mdapy.properties._charged_defects import (
    BandFillingResult,
    DefectFormationResult,
    FiniteSizeResult,
    TransitionLevelsResult,
    band_filling,
    charge_transition_levels,
    defect_formation_energy,
    finite_size_correction,
)
from mdapy.properties._defect_energies import (
    GammaSurfaceResult,
    InterstitialResult,
    StackingFaultResult,
    SurfaceResult,
    VacancyResult,
    gamma_surface,
    interstitial_formation_energy,
    stacking_fault_energy,
    surface_energy,
    vacancy_formation_energy,
)
from mdapy.properties._elastic_dipole import ElasticDipoleResult, elastic_dipole
from mdapy.properties._fault_free_energy import (
    FaultFreeEnergyResult,
    stacking_fault_free_energy,
)
from mdapy.properties._flexible_boundary import (
    RelaxedDislocationResult,
    relax_dislocation,
)
from mdapy.properties._grain_boundary import (
    GrainBoundaryResult,
    grain_boundary_energy,
)
from mdapy.properties._grain_boundary_search import (
    GrainBoundarySearchResult,
    GrainBoundaryStructure,
    grain_boundary_search,
)
from mdapy.properties._luminescence import (
    ConfigurationCoordinateResult,
    DisplacementResult,
    HuangRhysResult,
    LineshapeResult,
    configuration_coordinate,
    configuration_displacement,
    huang_rhys,
)
from mdapy.properties._peierls_nabarro import (
    PeierlsNabarroResult,
    peierls_nabarro,
)
from mdapy.properties._positron import (
    PositronLifetimeResult,
    PositronTrappingResult,
    positron_lifetime,
    positron_trapping,
)

__all__ = [
    "ActivationVolumeResult",
    "BandFillingResult",
    "ConfigurationCoordinateResult",
    "DefectFormationResult",
    "DisplacementResult",
    "ElasticDipoleResult",
    "FaultFreeEnergyResult",
    "FiniteSizeResult",
    "GammaSurfaceResult",
    "GrainBoundaryResult",
    "GrainBoundarySearchResult",
    "GrainBoundaryStructure",
    "HuangRhysResult",
    "InterstitialResult",
    "LineshapeResult",
    "PeierlsNabarroResult",
    "PositronLifetimeResult",
    "PositronTrappingResult",
    "RelaxedDislocationResult",
    "StackingFaultResult",
    "SurfaceResult",
    "TransitionLevelsResult",
    "VacancyResult",
    "activation_volume",
    "band_filling",
    "charge_transition_levels",
    "configuration_coordinate",
    "configuration_displacement",
    "defect_formation_energy",
    "elastic_dipole",
    "finite_size_correction",
    "gamma_surface",
    "grain_boundary_energy",
    "grain_boundary_search",
    "huang_rhys",
    "interstitial_formation_energy",
    "peierls_nabarro",
    "positron_lifetime",
    "positron_trapping",
    "relax_dislocation",
    "stacking_fault_energy",
    "stacking_fault_free_energy",
    "surface_energy",
    "vacancy_formation_energy",
]
