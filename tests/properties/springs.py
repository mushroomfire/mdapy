# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""A fourth order made of springs, k (e · (u_j - u_i))⁴ / 24 along each bond of
direction e, for tests of what is done with fourth order force constants: it
has all of their symmetries and needs no fit."""

import dataclasses
import itertools

import numpy as np

from mdapy.properties.phonons import FourthOrder


def with_springs(constants, cutoff, k=40.0):
    """Force constants with the fourth order of springs of k (eV/Å⁴) between
    the atoms closer than the cutoff (Å), instead of their own."""
    cell = constants.cell
    positions, box = np.asarray(cell["positions"]), cell.box.matrix
    terms = {}
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3)))
    for i, j in itertools.product(range(len(cell)), repeat=2):
        for shift in shifts:
            bond = positions[j] + shift @ box - positions[i]
            length = np.linalg.norm(bond)
            if not 1e-6 < length < cutoff:
                continue
            e = bond / length
            tensor = k * np.einsum("a,b,c,d->abcd", e, e, e, e)
            # each leg on i or on j, the first on i: the bond from j comes too
            for ends in itertools.product((0, 1), repeat=3):
                atoms = (i, *(j if end else i for end in ends))
                cells = tuple(tuple(shift * end) for end in ends)
                sign = (-1) ** sum(ends)
                key = (atoms, cells)
                terms[key] = terms.get(key, 0.0) + sign * tensor
    atoms, cells = (np.array(part) for part in zip(*terms))
    fourth = FourthOrder(cell, atoms, cells, np.array(list(terms.values())))
    return dataclasses.replace(constants, fourth=fourth)
