# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The result of the quasiparticle energies of the GW approximation."""

from dataclasses import dataclass, field

import numpy as np

from mdapy.core.result import Result
from mdapy.errors import InvalidParameter


@dataclass(frozen=True)
class QuasiparticleEnergies(Result):
    """The energies at which a crystal gives up and takes an electron, in the
    one-shot GW approximation on the bands of its self-consistent field. S is
    the spins, K the wave vectors and B the bands computed.

    Attributes
    ----------
    energies : numpy.ndarray
        (S, K, B) float64 the quasiparticle energies in eV relative to
        ``fermi``, without a cutoff of the response.
    errors : numpy.ndarray
        (S, K, B) float64 the uncertainty in eV of ``energies`` from that
        cutoff alone, by how much they change when the limit is taken from the
        upper half of ``cutoffs``. It holds nothing of the mesh, of ``encut``,
        of the pseudopotentials or of the approximation.
    kohn_sham : numpy.ndarray
        (S, K, B) float64 the energies of the bands in eV relative to
        ``fermi``.
    exchange : numpy.ndarray
        (S, K, B) float64 the exact exchange of each state with the valence
        electrons in eV.
    correlation : numpy.ndarray
        (S, K, B) float64 the correlation self-energy in eV at ``energies``.
    semilocal : numpy.ndarray
        (S, K, B) float64 the exchange-correlation potential of the valence
        electrons in each state in eV, which the two replace.
    renormalization : numpy.ndarray
        (S, K, B) float64 the share of a state that the quasiparticle keeps.
    doubtful : numpy.ndarray
        (S, K, B) bool where the energy is doubtful: ``renormalization`` is
        below 0.6, or the equation has several solutions, of which that with
        the largest ``renormalization`` is taken, or none around the energy of
        the band.
    kpoints : numpy.ndarray
        (K, 3) float64 the wave vectors, fractions of the reciprocal lattice
        vectors.
    bands : numpy.ndarray
        (2,) int32 the first and the last band, counted from 0.
    occupied : numpy.ndarray
        (S,) int32 number of bands that hold electrons.
    fermi : float64
        The zero of the energies in eV, that of the bands of the
        ``ElectronicStructure``.
    mesh : numpy.ndarray
        (3,) int32 wave vectors along each reciprocal lattice vector.
    cutoffs : numpy.ndarray
        (C,) float64 cutoffs of the response in eV, from the largest.
    dielectric : numpy.ndarray
        (3, 3) float64 the static dielectric tensor of the electrons, in the
        random-phase approximation with local fields.
    """

    energies: np.ndarray
    errors: np.ndarray
    kohn_sham: np.ndarray
    exchange: np.ndarray
    correlation: np.ndarray
    semilocal: np.ndarray
    renormalization: np.ndarray
    doubtful: np.ndarray
    kpoints: np.ndarray
    bands: np.ndarray
    occupied: np.ndarray
    fermi: float
    mesh: np.ndarray
    cutoffs: np.ndarray
    dielectric: np.ndarray
    _tables: tuple = field(repr=False)

    def __edges(self, energies: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(S, K) the highest of energies of the occupied bands and the lowest
        of the empty ones, among those computed."""
        band = np.arange(self.bands[0], self.bands[1] + 1)
        held = (band < self.occupied[:, None])[:, None]
        below = np.where(held, energies, -np.inf).max(axis=2)
        return below, np.where(held, np.inf, energies).min(axis=2)

    @property
    def gap(self) -> float:
        """The lowest energy of an empty band less the highest of an occupied
        one in eV, float64, among the wave vectors and bands computed; infinite
        where these hold only one of the two."""
        below, above = self.__edges(self.energies)
        return float(above.min() - below.max())

    @property
    def direct_gap(self) -> float:
        """The same at one wave vector, the smallest in eV, float64, of each
        spin with itself."""
        below, above = self.__edges(self.energies)
        return float((above - below).min())

    def self_energy(
        self, kpoint: int, band: int, spin: int = 0
    ) -> tuple[np.ndarray, np.ndarray]:
        """The correlation self-energy of a state around the energy of its band,
        from which its quasiparticle energy comes: where the line ``energy -
        kohn_sham - exchange + semilocal`` meets it.

        Parameters
        ----------
        kpoint : int32
            Index among ``kpoints``.
        band : int32
            Number of the band, counted from 0, one of those of ``bands``.
        spin : int32, optional
            0 or 1. Default 0.

        Returns
        -------
        energies : numpy.ndarray
            (E,) float64 energies in eV relative to ``fermi``.
        values : numpy.ndarray
            (E,) float64 the self-energy in eV.

        Raises
        ------
        InvalidParameter
            If ``kpoint``, ``band`` or ``spin`` is not one that was computed.
        """
        spins, points, _ = self.energies.shape
        first, last = (int(b) for b in self.bands)
        for name, value, low, high in (
            ("kpoint", kpoint, 0, points - 1),
            ("band", band, first, last),
            ("spin", spin, 0, spins - 1),
        ):
            if not low <= value <= high:
                raise InvalidParameter(
                    f"self_energy: {name} must be from {low} to {high}, not {value}"
                )
        energies, values = self._tables[spin][kpoint][band - first]
        return energies.copy(), values.copy()

    def highest_occupied(self, *, kohn_sham: bool = False) -> float:
        """The highest energy of an occupied band in eV relative to ``fermi``,
        float64, among the wave vectors and bands computed: the zero from which
        band structures are mostly drawn.

        Parameters
        ----------
        kohn_sham : bool, optional
            Whether of ``kohn_sham`` and not of ``energies``. Default False.

        Returns
        -------
        float64
            The energy; minus infinity where no band computed is occupied.
        """
        return float(
            self.__edges(self.kohn_sham if kohn_sham else self.energies)[0].max()
        )


@dataclass(frozen=True)
class QuasiparticleBandStructure(QuasiparticleEnergies):
    """Quasiparticle energies along a path through the Brillouin zone: those of
    ``QuasiparticleEnergies`` at the wave vectors of the path, and where these
    are on it.

    Attributes
    ----------
    distances : numpy.ndarray
        (K,) float64 distance of each wave vector along the path, in 1/Å.
    labels : tuple of (float64, str)
        The distance and the label of each special point; two points that
        meet at a break of the path share a label such as "U|K".
    """

    distances: np.ndarray
    labels: tuple[tuple[float, str], ...]
