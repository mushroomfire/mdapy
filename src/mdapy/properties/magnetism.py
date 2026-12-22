# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Magnetic interactions from the DFT calculator: the energies of flat spin
spirals, and from those of a mesh the exchange interactions of a
ferromagnet, the stiffness of its spin waves and its Curie temperature.

>>> from mdapy.properties.magnetism import exchange
"""

from mdapy.properties._magnetism import (
    Exchange,
    SpiralEnergies,
    exchange,
    spiral_energies,
)

__all__ = ["Exchange", "SpiralEnergies", "exchange", "spiral_energies"]
