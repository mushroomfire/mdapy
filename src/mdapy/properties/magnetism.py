# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Magnetic interactions from the DFT calculator: the energies of flat spin
spirals, from those of a mesh the exchange interactions of a ferromagnet,
the stiffness of its spin waves and its Curie temperature, and from the first
order of the spin-orbit coupling its Dzyaloshinskii-Moriya interaction.

>>> from mdapy.properties.magnetism import exchange
"""

from mdapy.properties._magnetism import (
    Exchange,
    SpiralEnergies,
    Spiralization,
    exchange,
    spiral_energies,
    spiralization,
)

__all__ = [
    "Exchange",
    "SpiralEnergies",
    "Spiralization",
    "exchange",
    "spiral_energies",
    "spiralization",
]
