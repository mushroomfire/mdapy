# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Ranges of ions in matter: how deep fast ions stop in crystals, layers and
amorphous structures, along channels and off them.

>>> from mdapy.simulation.ion_ranges import Layer, debye_displacement, ion_ranges
"""

from mdapy.simulation._ion_ranges import (
    IonRanges,
    Layer,
    debye_displacement,
    ion_ranges,
)

__all__ = ["IonRanges", "Layer", "debye_displacement", "ion_ranges"]
