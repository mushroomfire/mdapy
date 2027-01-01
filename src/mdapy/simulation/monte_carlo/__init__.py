# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Monte Carlo that runs by itself: swaps of atoms, changes of element at given chemical
potentials, atoms that come and go at one, the directions of magnetic moments, force-bias
Monte Carlo of the places, and kinetic Monte Carlo. Those that alternate with molecular
dynamics are the controls ``SwapAtoms``, ``ChangeElements``, ``ExchangeAtoms`` and
``ForceBias`` of ``mdapy.simulation.controls``."""

from mdapy.simulation.monte_carlo._exchange import (
    GrandCanonicalMonteCarloResult,
    grand_canonical_monte_carlo,
)
from mdapy.simulation.monte_carlo._force_bias import (
    ForceBiasResult,
    force_bias_monte_carlo,
)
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
    "ForceBiasResult",
    "GrandCanonicalMonteCarloResult",
    "KineticMonteCarloResult",
    "SemiGrandMonteCarloResult",
    "SpinMonteCarloResult",
    "SwapMonteCarloResult",
    "find_events",
    "force_bias_monte_carlo",
    "grand_canonical_monte_carlo",
    "kinetic_monte_carlo",
    "semi_grand_monte_carlo",
    "spin_monte_carlo",
    "swap_monte_carlo",
]
