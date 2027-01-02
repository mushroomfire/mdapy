# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Monte Carlo that runs by itself: swaps of atoms, changes of element at given chemical
potentials, atoms that come and go at one, the directions of magnetic moments, force-bias
Monte Carlo of the places, and kinetic Monte Carlo, of any events, of the jumps of a
vacancy on a lattice or of the defects that radiation leaves. Those that alternate with molecular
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
from mdapy.simulation.monte_carlo._objects import (
    DamageEvents,
    ObjectMonteCarloResult,
    object_monte_carlo,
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
from mdapy.simulation.monte_carlo._vacancy import (
    VacancyMonteCarloResult,
    vacancy_monte_carlo,
)
from mdapy.simulation.monte_carlo._vacancy_model import (
    VacancyJumpFit,
    VacancyJumpModel,
    fit_vacancy_jumps,
)

__all__ = [
    "DamageEvents",
    "EventCatalog",
    "ForceBiasResult",
    "GrandCanonicalMonteCarloResult",
    "KineticMonteCarloResult",
    "ObjectMonteCarloResult",
    "SemiGrandMonteCarloResult",
    "SpinMonteCarloResult",
    "SwapMonteCarloResult",
    "VacancyJumpFit",
    "VacancyJumpModel",
    "VacancyMonteCarloResult",
    "find_events",
    "fit_vacancy_jumps",
    "force_bias_monte_carlo",
    "grand_canonical_monte_carlo",
    "kinetic_monte_carlo",
    "object_monte_carlo",
    "semi_grand_monte_carlo",
    "spin_monte_carlo",
    "swap_monte_carlo",
    "vacancy_monte_carlo",
]
