# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The electronic structure from the DFT calculator: the bands along a path
through the Brillouin zone, the density of states, and the densities and
potentials on the grid, the response to an electric field and to light, the error of
the energy from the mesh of wave vectors, and the energy of magnetic
anisotropy by the force theorem, the crystal orbital Hamilton and
overlap populations of pairs of atoms, the coupling of the electrons to the
phonons, the zero-field splitting of a high spin, the hyperfine tensors of
the nuclei and the electric field gradients at them, the electrons at a temperature of their own for the
two-temperature model, the energy loss of fast
electrons and X-rays, the energy with exact exchange and the correlation of
the random-phase approximation, the electronic stopping power of a fast atom, the
energy absorbed from a laser pulse, the spectrum of a kick, images of the
scanning tunneling microscope, and files
of the bands, the densities of states and the fields, cube files and those of
VASP among them.

>>> from mdapy.properties.electronic import electronic_structure
"""

from mdapy.properties._electronic import (
    BaderResult,
    CrystalOrbitalPopulations,
    DielectricFunction,
    DielectricResponse,
    ElectronicBandStructure,
    ElectronicDOS,
    ElectronicStructure,
    ElectronicThermalProperties,
    ElectronPhononCoupling,
    EnergyLoss,
    FieldGradients,
    HotElectrons,
    HyperfineTensors,
    MagneticAnisotropy,
    MeshError,
    OrbitalPopulations,
    ProjectedDOS,
    QuasiparticleBandStructure,
    QuasiparticleEnergies,
    RPAEnergy,
    UnfoldedBandStructure,
    VolumetricField,
    ZeroFieldSplitting,
    electronic_structure,
    hot_electrons,
)
from mdapy.properties._electronic_files import read_electronic, write_electronic
from mdapy.properties._laser import (
    KickSpectrum,
    LaserExcitation,
    LaserPulse,
    kick_spectrum,
    laser_excitation,
)
from mdapy.properties._stopping import StoppingPower, electronic_stopping
from mdapy.properties._tunneling import TunnelingImage, TunnelingScan
from mdapy.properties._volumetric_files import read_volumetric, write_cube

__all__ = [
    "BaderResult",
    "CrystalOrbitalPopulations",
    "DielectricFunction",
    "DielectricResponse",
    "ElectronPhononCoupling",
    "ElectronicBandStructure",
    "ElectronicDOS",
    "ElectronicStructure",
    "ElectronicThermalProperties",
    "EnergyLoss",
    "FieldGradients",
    "HotElectrons",
    "HyperfineTensors",
    "KickSpectrum",
    "LaserExcitation",
    "LaserPulse",
    "MagneticAnisotropy",
    "MeshError",
    "OrbitalPopulations",
    "ProjectedDOS",
    "QuasiparticleBandStructure",
    "QuasiparticleEnergies",
    "RPAEnergy",
    "StoppingPower",
    "TunnelingImage",
    "TunnelingScan",
    "UnfoldedBandStructure",
    "VolumetricField",
    "ZeroFieldSplitting",
    "electronic_stopping",
    "electronic_structure",
    "hot_electrons",
    "kick_spectrum",
    "laser_excitation",
    "read_electronic",
    "read_volumetric",
    "write_cube",
    "write_electronic",
]
