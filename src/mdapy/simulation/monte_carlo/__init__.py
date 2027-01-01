# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Monte Carlo that runs by itself: swaps of atoms, changes of element at given chemical
potentials, the directions of magnetic moments, and kinetic Monte Carlo. Swaps and changes that alternate with molecular dynamics
are the controls ``SwapAtoms`` and ``ChangeElements`` of ``mdapy.simulation.controls``."""

from mdapy.simulation.monte_carlo._kmc import (
    EventCatalog,
    KineticMonteCarloResult,
    find_events,
    kinetic_monte_carlo,
)
from mdapy.simulation.monte_carlo._semi_grand import (
    SemiGrandMonteCarloResult,
    semi_grand_monte_carlo,
)
from mdapy.simulation.monte_carlo._spins import (
    SpinMonteCarloResult,
    spin_monte_carlo,
)
from mdapy.simulation.monte_carlo._swap import SwapMonteCarloResult, swap_monte_carlo

__all__ = [
    "EventCatalog",
    "KineticMonteCarloResult",
    "SemiGrandMonteCarloResult",
    "SpinMonteCarloResult",
    "SwapMonteCarloResult",
    "find_events",
    "kinetic_monte_carlo",
    "semi_grand_monte_carlo",
    "spin_monte_carlo",
    "swap_monte_carlo",
]
