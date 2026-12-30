# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""What moves in each phonon mode: the part of each atom, how far the mode is
longitudinal, and over how many atoms it spreads."""

from dataclasses import dataclass

import numpy as np

from mdapy.errors import InvalidParameter
from mdapy.properties._unfolding import _shared

# wave vectors nearer than this, in units of the reciprocal lattice vectors, to
# a reciprocal lattice vector are Γ, where no direction is along the wave
_GAMMA = 1e-5


@dataclass(frozen=True)
class ModeParts:
    """What moves in each phonon mode at one or K wave vectors. Modes of one
    frequency, which can be mixed at will, each have the mean over them.

    Attributes
    ----------
    frequencies : numpy.ndarray
        (3n,) or (K, 3n) float64 frequencies in THz, ascending; imaginary ones
        as negative. In a connected ``BandStructure`` each column is a branch,
        here and in the other arrays.
    projected : numpy.ndarray
        (3n, n) or (K, 3n, n) float64 the part of each atom of the cell in the
        kinetic energy of the mode; their sum is 1.
    longitudinal : numpy.ndarray
        (3n,) or (K, 3n) float64 the part of the kinetic energy of the motion
        along the wave vector: 1 for a longitudinal and 0 for a transverse
        mode; NaN at Γ.
    participation_ratio : numpy.ndarray
        (3n,) or (K, 3n) float64 the fraction of the atoms of the cell that take
        part in the mode: 1 when all of them have the same part and 1/n when a
        single one moves.
    elements : tuple of str or None
        The element of each atom of the cell.
    """

    frequencies: np.ndarray
    projected: np.ndarray
    longitudinal: np.ndarray
    participation_ratio: np.ndarray
    elements: tuple[str, ...] | None

    def __post_init__(self):
        for array in (
            self.frequencies,
            self.projected,
            self.longitudinal,
            self.participation_ratio,
        ):
            array.flags.writeable = False

    def element(self, name: str) -> np.ndarray:
        """The part of the atoms of one element in the modes.

        Parameters
        ----------
        name : str
            The element.

        Returns
        -------
        numpy.ndarray
            (3n,) or (K, 3n) float64 the sum of ``projected`` over its atoms.

        Raises
        ------
        InvalidParameter
            For an element that the cell does not have.
        """
        if self.elements is None or name not in self.elements:
            raise InvalidParameter(f"the cell has no atoms of {name!r}")
        return self.projected[..., np.array(self.elements) == name].sum(axis=-1)


def _parts(
    q: np.ndarray, waves: np.ndarray, frequencies: np.ndarray, vectors: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The parts of the atoms (K, 3n, n), the longitudinal part (K, 3n) and the
    participation ratio (K, 3n) of modes of ascending frequencies (K, 3n) and
    polarization vectors (K, 3n, n, 3), at the wave vectors q (K, 3) in units
    of the reciprocal lattice vectors, waves in 1/Å."""
    projected = (np.abs(vectors) ** 2).sum(axis=3)
    longitudinal = np.full(frequencies.shape, np.nan)
    for k in np.flatnonzero(np.abs(q - np.round(q)).max(axis=1) > _GAMMA):
        along = vectors[k] @ (waves[k] / np.linalg.norm(waves[k]))
        longitudinal[k] = (np.abs(along) ** 2).sum(axis=1)
    for k in range(len(q)):
        shared = _shared(
            frequencies[k], np.column_stack([projected[k], longitudinal[k]])
        )
        projected[k], longitudinal[k] = shared[:, :-1], shared[:, -1]
    ratio = 1 / (projected.shape[2] * (projected**2).sum(axis=2))
    return projected, longitudinal, ratio
