# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Rate theory of radiation damage: how clusters of vacancies and interstitials grow
with time and dose, up to years, from their energies and diffusion coefficients.

>>> from mdapy.simulation.rate_theory import DefectClusters, Stage, cluster_dynamics
"""

from mdapy.simulation._rate_theory import (
    DefectClusters,
    RateTheoryResult,
    Stage,
    capillary_law,
    cluster_dynamics,
    loop_law,
)

__all__ = [
    "DefectClusters",
    "RateTheoryResult",
    "Stage",
    "capillary_law",
    "cluster_dynamics",
    "loop_law",
]
