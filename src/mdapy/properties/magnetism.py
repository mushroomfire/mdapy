# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Magnetic interactions from the DFT calculator: the energies of flat spin
spirals, from those of a mesh the exchange interactions of a ferromagnet,
the stiffness of its spin waves and its Curie temperature, and from the first
order of the spin-orbit coupling its Dzyaloshinskii-Moriya interaction; the
exchange interactions of every pair of magnetic atoms of a cell, whatever its
collinear order, from one field. From a
SpinHamiltonian the magnons of any magnetic structure in linear spin-wave theory,
and what they scatter of neutrons. Also the atoms and moments of a spiral or of a spin wave, for pictures and runs,
and the Curie temperature of runs of several sizes, where their cumulants of
Binder cross.

>>> from mdapy.properties.magnetism import exchange
"""

from mdapy.properties._binder import (
    BinderCrossing,
    binder_crossing,
    sample_magnetization,
)
from mdapy.properties._magnetism import (
    Exchange,
    SpiralEnergies,
    Spiralization,
    exchange,
    spiral_energies,
    spiralization,
)
from mdapy.properties._pair_exchange import PairExchange, pair_exchange
from mdapy.properties._spin_waves import (
    MagnonBandStructure,
    MagnonDOS,
    MagnonMoments,
    MagnonScattering,
    MagnonSpectrum,
    SpinWaves,
    spin_waves,
)
from mdapy.properties._spiral_supercell import spiral_supercell

__all__ = [
    "BinderCrossing",
    "Exchange",
    "MagnonBandStructure",
    "MagnonDOS",
    "MagnonMoments",
    "MagnonScattering",
    "MagnonSpectrum",
    "PairExchange",
    "SpinWaves",
    "SpiralEnergies",
    "Spiralization",
    "binder_crossing",
    "exchange",
    "pair_exchange",
    "sample_magnetization",
    "spin_waves",
    "spiral_energies",
    "spiral_supercell",
    "spiralization",
]
