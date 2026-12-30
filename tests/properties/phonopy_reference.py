# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Phonopy with the force constants of phonons of mdapy, so that what it makes
of them compares to rounding."""

import numpy as np

from mdapy.properties._phonons import _masses, _supercell


def of(ours):
    """A Phonopy of the cell, the supercell and the force constants of ours."""
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms

    cell = ours.cell
    unit = PhonopyAtoms(
        symbols=cell.table["element"].cast(str).to_list(),
        cell=cell.box.matrix,
        scaled_positions=cell.box.to_fractional(cell["positions"]),
        masses=_masses(cell),
    )
    theirs = Phonopy(unit, supercell_matrix=ours.supercell.T, primitive_matrix="P")
    big = _supercell(cell, ours.supercell)
    fractional = big.box.to_fractional(big["positions"])
    order = matching(theirs.supercell.scaled_positions, fractional)
    assert (order[theirs.primitive.p2s_map] == np.arange(len(cell))).all()
    theirs.force_constants = np.ascontiguousarray(ours.force_constants[:, order])
    return theirs


def matching(first, second):
    """The place in second of each point of first, fractions of one box."""
    apart = first[:, None] - second[None]
    apart -= np.round(apart)
    apart = np.abs(apart).sum(axis=2)
    assert apart.min(axis=1).max() < 1e-6
    return np.argmin(apart, axis=1)
