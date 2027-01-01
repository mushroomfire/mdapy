# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Images and diffraction patterns of transmission electron microscopes, with
the multiple scattering of the electrons in the sample (the multislice
method)."""

from mdapy.analysis.microscopy._bonding import BondingPotential
from mdapy.analysis.microscopy._contrast import ContrastWave, DiffractionContrast
from mdapy.analysis.microscopy._diffraction import (
    ConvergentBeamDiffraction,
    DiffractionPattern,
)
from mdapy.analysis.microscopy._lens import Lens
from mdapy.analysis.microscopy._scanning import Detector, Scan, ScanningMicroscopy
from mdapy.analysis.microscopy._specimen import specimen
from mdapy.analysis.microscopy._transmission import (
    ExitWave,
    Micrograph,
    TransmissionMicroscopy,
)

__all__ = [
    "BondingPotential",
    "ContrastWave",
    "ConvergentBeamDiffraction",
    "Detector",
    "DiffractionContrast",
    "DiffractionPattern",
    "ExitWave",
    "Lens",
    "Micrograph",
    "Scan",
    "ScanningMicroscopy",
    "TransmissionMicroscopy",
    "specimen",
]
