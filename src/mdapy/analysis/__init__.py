# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Analyses of the properties of systems."""

from mdapy.analysis._atomic_vibrations import AtomicVibrations, AtomicVibrationsResult
from mdapy.analysis._binning import REDUCTIONS, SpatialBinning, SpatialBinningResult
from mdapy.analysis._bond_correlation import (
    BondOrientationalCorrelation,
    BondOrientationalCorrelationResult,
)
from mdapy.analysis._bonds import (
    BondAngleDistribution,
    BondAngleResult,
    BondLengthDistribution,
    BondLengthResult,
    ClusterAnalysis,
    ClusterResult,
    WarrenCowley,
    WarrenCowleyResult,
)
from mdapy.analysis._correlation import SpatialCorrelation, SpatialCorrelationResult
from mdapy.analysis._diffuse import (
    DiffuseScattering,
    DiffuseScatteringResult,
    PowderProfile,
)
from mdapy.analysis._dislocation_core import (
    DifferentialDisplacement,
    DifferentialDisplacementResult,
    DisregistryResult,
    disregistry,
)
from mdapy.analysis._dislocations import (
    CrystalClusters,
    DislocationAnalysis,
    DislocationLine,
    DislocationResult,
    read_dislocations,
)
from mdapy.analysis._displacement import AtomicDisplacement, AtomicDisplacementResult
from mdapy.analysis._distribution import (
    CoordinationNumber,
    CoordinationResult,
    RadialDistributionFunction,
    RadialDistributionResult,
    StructureFactor,
    StructureFactorResult,
)
from mdapy.analysis._dynamic_scattering import (
    DynamicStructureFactor,
    DynamicStructureFactorResult,
)
from mdapy.analysis._dynamics import (
    DisplacementResult,
    FrameDifference,
    FrameDifferenceResult,
    LindemannIndex,
    LindemannResult,
    MeanSquaredDisplacement,
    TimeAverage,
    TimeAverageResult,
    TimeSeries,
    TimeSeriesResult,
    trajectory_lines,
)
from mdapy.analysis._elastic_strain import ElasticStrain, ElasticStrainResult
from mdapy.analysis._entropy import EntropyFingerprint, EntropyResult
from mdapy.analysis._grain_tracking import GrainTracking, GrainTrackingResult
from mdapy.analysis._isosurface import isosurface
from mdapy.analysis._nye_tensor import NyeTensor, NyeTensorResult
from mdapy.analysis._polyhedra import (
    CoordinationPolyhedra,
    CoordinationPolyhedraResult,
)
from mdapy.analysis._rings import RingResult, RingStatistics
from mdapy.analysis._scattering import (
    ElectronDiffraction,
    ElectronDiffractionResult,
    PowderDiffraction,
    PowderDiffractionResult,
    TotalScattering,
    TotalScatteringResult,
)
from mdapy.analysis._species import ChemicalSpecies, SpeciesResult
from mdapy.analysis._spin_scattering import (
    SpinStructureFactor,
    SpinStructureFactorResult,
)
from mdapy.analysis._statistics import OPERATIONS, Histogram, HistogramResult, reduce
from mdapy.analysis._steinhardt import SteinhardtParameters, SteinhardtResult
from mdapy.analysis._strain import AtomicStrain, StrainResult
from mdapy.analysis._sublattice import (
    LATTICES,
    SublatticeOrder,
    SublatticeOrderResult,
)
from mdapy.analysis._surface_mesh import SurfaceMesh, SurfaceMeshResult, SurfaceRegions
from mdapy.analysis._symmetry import SpaceGroup, SpaceGroupResult
from mdapy.analysis._temperature import AtomicTemperature, TemperatureResult
from mdapy.analysis._van_hove import SelfVanHove, SelfVanHoveResult
from mdapy.analysis._vibrations import (
    VelocityAutocorrelation,
    VelocityAutocorrelationResult,
)
from mdapy.analysis._voronoi import (
    VoronoiAnalysis,
    VoronoiPolyhedra,
    VoronoiResult,
)
from mdapy.analysis._voronoi_connections import (
    VoronoiConnections,
    VoronoiConnectionsResult,
)
from mdapy.analysis._waves import WaveVectors
from mdapy.analysis._wigner_seitz import WignerSeitz, WignerSeitzResult
from mdapy.core.mesh import TriangleMesh

__all__ = [
    "GrainTracking",
    "GrainTrackingResult",
    "TriangleMesh",
    "OPERATIONS",
    "LATTICES",
    "REDUCTIONS",
    "AtomicDisplacement",
    "AtomicDisplacementResult",
    "SpatialBinning",
    "SpatialBinningResult",
    "SpatialCorrelation",
    "SpatialCorrelationResult",
    "isosurface",
    "DisplacementResult",
    "FrameDifference",
    "FrameDifferenceResult",
    "Histogram",
    "HistogramResult",
    "reduce",
    "LindemannIndex",
    "LindemannResult",
    "MeanSquaredDisplacement",
    "TimeAverage",
    "TimeAverageResult",
    "TimeSeries",
    "TimeSeriesResult",
    "trajectory_lines",
    "DynamicStructureFactor",
    "DynamicStructureFactorResult",
    "SelfVanHove",
    "SelfVanHoveResult",
    "SpinStructureFactor",
    "SpinStructureFactorResult",
    "VelocityAutocorrelation",
    "VelocityAutocorrelationResult",
    "WaveVectors",
    "AtomicStrain",
    "AtomicTemperature",
    "BondAngleDistribution",
    "BondAngleResult",
    "BondLengthDistribution",
    "BondLengthResult",
    "ChemicalSpecies",
    "ClusterAnalysis",
    "ClusterResult",
    "CrystalClusters",
    "DifferentialDisplacement",
    "DifferentialDisplacementResult",
    "DislocationAnalysis",
    "DislocationLine",
    "DislocationResult",
    "DisregistryResult",
    "disregistry",
    "read_dislocations",
    "ElasticStrain",
    "ElasticStrainResult",
    "CoordinationNumber",
    "CoordinationPolyhedra",
    "CoordinationPolyhedraResult",
    "CoordinationResult",
    "EntropyFingerprint",
    "EntropyResult",
    "NyeTensor",
    "NyeTensorResult",
    "RadialDistributionFunction",
    "RadialDistributionResult",
    "SteinhardtParameters",
    "SteinhardtResult",
    "SpaceGroup",
    "SpaceGroupResult",
    "StrainResult",
    "StructureFactor",
    "StructureFactorResult",
    "SublatticeOrder",
    "SublatticeOrderResult",
    "TotalScattering",
    "TotalScatteringResult",
    "DiffuseScattering",
    "DiffuseScatteringResult",
    "PowderProfile",
    "PowderDiffraction",
    "PowderDiffractionResult",
    "ElectronDiffraction",
    "ElectronDiffractionResult",
    "SurfaceMesh",
    "SurfaceMeshResult",
    "SurfaceRegions",
    "TemperatureResult",
    "VoronoiAnalysis",
    "VoronoiPolyhedra",
    "VoronoiResult",
    "AtomicVibrations",
    "BondOrientationalCorrelation",
    "BondOrientationalCorrelationResult",
    "AtomicVibrationsResult",
    "VoronoiConnections",
    "VoronoiConnectionsResult",
    "WarrenCowley",
    "WarrenCowleyResult",
    "SpeciesResult",
    "RingStatistics",
    "RingResult",
    "WignerSeitz",
    "WignerSeitzResult",
]
