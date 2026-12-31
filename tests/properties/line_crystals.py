# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Crystals at rest, with the potential, the elastic constants and the force
constants that dislocations along a line need."""

import tempfile
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from mdapy.build import DISLOCATIONS, build_crystal
from mdapy.calculators import EAM, StillingerWeber
from mdapy.properties.elastic import elastic_constants
from mdapy.properties.phonons import phonons
from mdapy.simulation import minimize


@cache
def crystal(structure):
    """A potential, its crystal at rest, and the force constants along the line."""
    if structure == "fcc":
        calculator, element, a, name = EAM.zhou(["Al"]), "Al", 4.05, "fcc edge"
    elif structure == "bcc":
        calculator, element, a, name = EAM.zhou(["Fe"]), "Fe", 2.866, "bcc screw"
    else:
        calculator, element, a, name = silicon(), "Si", 5.431, "diamond screw"
    cell = build_crystal(structure, a, elements=element)
    cell = minimize(cell, calculator, cell="isotropic", max_force=1e-7).system
    c = elastic_constants(cell, calculator).constants
    a = cell.box.matrix[0, 0]
    axes = DISLOCATIONS[name].orientation
    oriented = build_crystal(structure, a, elements=element, orientation=axes)
    wide = 4 * calculator.cutoff / oriented.box.matrix.diagonal()[:2]
    supercell = (*np.ceil(wide).astype(int).tolist(), 1)
    return SimpleNamespace(
        name=name,
        element=element,
        calculator=calculator,
        a=a,
        elastic=(c[0, 0], c[0, 1], c[3, 3]),
        cell=oriented,
        constants=phonons(oriented, calculator, supercell=supercell),
    )


def silicon():
    # Stillinger and Weber (1985): epsilon sigma a lambda gamma cos A B p q tol
    line = "Si Si Si 2.1683 2.0951 1.80 21.0 1.20 -0.333333333333 7.049556277 0.6022245584 4.0 0.0 0.0"
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "Si.sw"
        path.write_text(line + "\n")
        return StillingerWeber(path, ["Si"])
