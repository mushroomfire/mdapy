# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Magnets with the terms of a SpinHamiltonian that hold for each atom or bond, for the
tests of their dynamics on the processor and on the GPU: bonds, tensors, the
Dzyaloshinskii-Moriya interaction and an anisotropy by type, each by itself and all."""

import numpy as np

import mdapy
from mdapy.calculators import SpinHamiltonian
from mdapy.simulation.controls import Hold

from calculators.test_spin_bonds import (
    AXES,
    FIELD,
    KS,
    LATTICE,
    bonds,
    everything,
    two_kinds,
)

CUTOFF = 3.2
CURVE = (0.008, 0.2171, 1.841)
SHELLS = ([2.511, 2.9], [0.012, 0.005])
TERMS = ["bonds", "tensors", "dmi", "dmi and a curve", "types", "all"]


def hamiltonian(term, **options):
    """One of TERMS by itself (the DMI with no other exchange, and with that of a
    curve), or all with a field."""
    vectors, types, tensors, ds = bonds()
    if term == "all":
        return everything(**options)
    if term == "bonds":
        numbers = np.trace(tensors, axis1=1, axis2=2) / 3.0
        return SpinHamiltonian((vectors, numbers, types), CUTOFF, **options)
    if term == "tensors":
        return SpinHamiltonian((vectors, tensors, types), CUTOFF, **options)
    if term == "types":
        return SpinHamiltonian(
            SHELLS, CUTOFF, anisotropy=5.0 * KS, axis=AXES, **options
        )
    exchange = CURVE if "curve" in term else (vectors, 0.0 * tensors, types)
    return SpinHamiltonian(exchange, CUTOFF, dmi=(vectors, ds, types), **options)


def magnet(repeat=3, seed=0, bare=0.0):
    """CsCl of two types with moments in random directions, a share bare of them
    zero, its planes between the faces of the cells of the checkerboard."""
    system = two_kinds(repeat, seed)
    magmoms = np.array(system["magmoms"])
    magmoms[np.random.default_rng(seed + 1).random(len(magmoms)) < bare] = 0.0
    return system.with_columns(
        positions=system["positions"] + LATTICE / 4, magmoms=magmoms
    )


def held(system):
    return Hold(np.ones(len(system), dtype=bool))


def cell_of(places, box, magmoms, types):
    return mdapy.System(
        np.asarray(places, dtype=float), mdapy.Box(np.asarray(box, dtype=float)),
        elements=["Fe"] * len(places),
    ).with_columns(
        magmoms=np.asarray(magmoms, dtype=float),
        type=np.asarray(types, dtype=np.int32),
        velocities=np.zeros((len(places), 3)),
    )  # fmt: skip


__all__ = [
    "CURVE",
    "CUTOFF",
    "FIELD",
    "TERMS",
    "cell_of",
    "hamiltonian",
    "held",
    "magnet",
]
