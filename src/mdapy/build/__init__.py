# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Structure builder: crystals, alloys and defects."""

from mdapy.build._alloy import random_alloy
from mdapy.build._crystal import STRUCTURES, build_crystal
from mdapy.build._defects import (
    add_interstitials,
    add_vacancies,
    add_vacuum,
    slip,
    substitute,
)
from mdapy.build._dislocation import edge_dislocation, insert_dislocation
from mdapy.build._dislocation_models import (
    DISLOCATIONS,
    Dislocation,
    dislocation_cylinder,
    dislocation_quadrupole,
)
from mdapy.build._enumerate import Enumeration, magnetic_orders, ordered_structures
from mdapy.build._grain_boundary import (
    GrainBoundary,
    TwinBoundary,
    build_bicrystal,
    coincidence_boundaries,
)
from mdapy.build._graphene import add_graphene
from mdapy.build._polycrystal import (
    build_polycrystal,
    gradient_seeds,
    random_rotations,
    rotations_about,
    twin_lamellae,
)
from mdapy.build._space_group import build_from_space_group
from mdapy.build._sqs import sqs_alloy

__all__ = [
    "DISLOCATIONS",
    "Dislocation",
    "Enumeration",
    "GrainBoundary",
    "STRUCTURES",
    "TwinBoundary",
    "add_graphene",
    "add_interstitials",
    "add_vacancies",
    "add_vacuum",
    "build_bicrystal",
    "build_crystal",
    "build_from_space_group",
    "build_polycrystal",
    "coincidence_boundaries",
    "dislocation_cylinder",
    "dislocation_quadrupole",
    "edge_dislocation",
    "insert_dislocation",
    "magnetic_orders",
    "ordered_structures",
    "random_alloy",
    "gradient_seeds",
    "random_rotations",
    "rotations_about",
    "slip",
    "sqs_alloy",
    "substitute",
    "twin_lamellae",
]
