# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Experiments with X-rays: the picture that a flat detector records of a sample in a
beam, and the fine structure of absorption edges (EXAFS)."""

from mdapy.analysis.xray._beam import XrayBeam
from mdapy.analysis.xray._detector import DetectorAngles, FlatDetector
from mdapy.analysis.xray._diffraction import DetectorDiffraction
from mdapy.analysis.xray._fine_structure import EXAFS, EXAFSResult, EXAFSTransform
from mdapy.analysis.xray._image import DetectorImage

__all__ = [
    "EXAFS",
    "EXAFSResult",
    "EXAFSTransform",
    "DetectorAngles",
    "DetectorDiffraction",
    "DetectorImage",
    "FlatDetector",
    "XrayBeam",
]
