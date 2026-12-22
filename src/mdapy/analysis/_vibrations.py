# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The velocity autocorrelation of the atoms of a trajectory, the vibrational
density of states and the diffusion coefficient it gives."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import ArrayLike

from mdapy import units
from mdapy.analysis._distribution import _elements
from mdapy.analysis._time_correlation import (
    _SLICE,
    _checked_resolution,
    _correlate,
    _frequencies,
    _in_slices,
    _Reader,
    _spectrum,
)
from mdapy.core._atoms import _mask
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.elements import atomic_masses
from mdapy.errors import InvalidParameter, MissingProperty


@dataclass(frozen=True)
class VelocityAutocorrelationResult(Result):
    """The velocity autocorrelation, the vibrational density of states and
    the diffusion coefficient of the atoms of a trajectory.

    Attributes
    ----------
    times : numpy.ndarray
        (L + 1,) float64 lags in ps, from 0.
    correlation : numpy.ndarray
        (L + 1,) float64, the mean of v(t) · v(0) over the atoms and the
        time origins in Å²/ps².
    frequencies : numpy.ndarray
        (L + 1,) float64 frequencies in THz, from 0 to half the number of
        frames in a ps.
    dos : numpy.ndarray
        (L + 1,) float64, the vibrational density of states in 1/THz per
        atom, each atom weighted by its mass; it integrates to 3.
    diffusion : numpy.ndarray
        (L + 1,) float64, a third of the integral of the correlation up to
        each lag in Å²/ps, which tends to the diffusion coefficient.
    correlation_error, dos_error, diffusion_error : numpy.ndarray or None
        (L + 1,) float64 their standard errors, from blocks of the time or
        from the runs; None with fewer than four blocks.
    partial_correlation, partial_dos, partial_diffusion : dict
        (L + 1,) float64 those of the atoms of each element, per atom of it;
        the density of states of all the atoms is their mean by the number
        of atoms. Empty without an element column.
    temperature : float64
        The temperature in K of the kinetic energy, of 3 directions per atom.
    num_frames : int32
        The number of frames read.
    num_blocks : int32
        The number of blocks behind the errors.
    """

    times: np.ndarray
    correlation: np.ndarray
    frequencies: np.ndarray
    dos: np.ndarray
    diffusion: np.ndarray
    correlation_error: np.ndarray | None
    dos_error: np.ndarray | None
    diffusion_error: np.ndarray | None
    partial_correlation: dict[str, np.ndarray] = field(default_factory=dict)
    partial_dos: dict[str, np.ndarray] = field(default_factory=dict)
    partial_diffusion: dict[str, np.ndarray] = field(default_factory=dict)
    temperature: float = 0.0
    num_frames: int = 0
    num_blocks: int = 0

    @property
    def energies(self) -> np.ndarray:
        """(L + 1,) float64 the energies h ν of the frequencies in meV."""
        return self.frequencies * units.PLANCK * 1e3


def _running(correlation: np.ndarray, dt: float) -> np.ndarray:
    """A third of the trapezoid integrals of (..., L + 1) correlations."""
    steps = 0.5 * dt * (correlation[..., 1:] + correlation[..., :-1])
    out = np.zeros_like(correlation)
    np.cumsum(steps, axis=-1, out=out[..., 1:])
    return out / 3.0


class VelocityAutocorrelation:
    """The velocity autocorrelation of the atoms of a trajectory, and with it
    their vibrational density of states and diffusion coefficient.

    Parameters
    ----------
    resolution : float64, optional
        The full width at half maximum in THz of the Gaussian that broadens
        the density of states; the correlation reaches lags of 1.5 over it.
        Default 0.2.
    """

    def __init__(self, resolution: float = 0.2):
        self.resolution = _checked_resolution(resolution)

    def compute(
        self,
        *runs: Iterable[System],
        atoms: ArrayLike | None = None,
        interval: float | None = None,
        progress: Any = None,
        cancel: Any = None,
    ) -> VelocityAutocorrelationResult:
        """The correlation over the frames of a run, or of several runs.

        Parameters
        ----------
        *runs : iterable of System
            The frames of a run, such as a Trajectory, a list, or what
            ``MolecularDynamics.iterate`` gives, read once; or several
            independent runs of the same atoms. Each frame has
            ``velocities`` in Å/ps and an ``element`` or a ``mass`` column;
            the atoms are matched by the ``id`` column where the first frame
            has one, else in the same order.
        atoms : array_like, optional
            A boolean mask or indices of the atoms of the first frame of each
            run to take. Default all.
        interval : float64, optional
            The time between frames in ps. Default that of the ``time`` in
            the information of the frames, as MDAPY's dynamics gives it.
        progress : callable, optional
            Called as ``progress(done, total)`` with the frames read; total
            is 0 when their number is not known.
        cancel : CancelToken, optional
            Stops the calculation, which raises ``mdapy.errors.Cancelled``.

        Returns
        -------
        VelocityAutocorrelationResult
            The correlation, the density of states and the diffusion.

        Raises
        ------
        InvalidParameter
            Without frames or atoms, for frames of other atoms, not equally
            apart in time or without a time and no ``interval``, for a run
            shorter than the longest lag, or atoms that do not move.
        MissingProperty
            Without velocities, or without elements and masses.
        """

        def prepare(frame: System):
            if "velocities" not in frame.table.columns:
                raise MissingProperty("the frames need the velocities column")
            keep = None if atoms is None else np.flatnonzero(_mask(atoms, len(frame)))
            if keep is not None and len(keep) == 0:
                raise InvalidParameter("atoms selects no atom")
            if "mass" in frame.table.columns:
                masses = frame["mass"].astype(np.float64)
            elif "element" in frame.table.columns:
                symbols = frame.table["element"].cast(pl.String).to_list()
                masses = atomic_masses(symbols)
            else:
                raise MissingProperty(
                    "the frames need the mass of every atom: an element or a mass"
                )
            found = _elements(frame)
            names = ("",) if found is None else tuple(found[0])
            index = np.zeros(len(frame), np.int64) if found is None else found[1]
            if keep is not None:
                masses, index = masses[keep], index[keep]
            sizes = np.bincount(index, minlength=len(names))
            present = np.flatnonzero(sizes)  # the elements among the atoms chosen
            member = (index[None, :] == present[:, None]).astype(np.float64)
            key = (tuple(names[k] for k in present), tuple(sizes[present].tolist()))
            return key, (keep, member, member * masses)

        reader = _Reader(
            runs, ("velocities",), interval, False, prepare, progress, cancel
        )

        def chosen(batches):
            for (velocities,) in batches:
                keep = reader.atoms[0]
                yield [velocities if keep is None else velocities[:, keep]]

        blocks, lags = _correlate(
            reader,
            self.resolution,
            ("correlation", "weighted"),
            chosen,
            lambda arrays, origins, size: _velocity_sums(
                arrays[0], origins, size, reader.atoms[1], reader.atoms[2], reader.check
            ),
        )
        dt = reader.dt
        names, sizes = reader.key
        count = sum(sizes)
        mean = blocks.mean()
        kinetic = mean["weighted"][:, 0].sum()  # of m v² over the atoms
        if not kinetic > 0:
            raise InvalidParameter("the atoms do not move")

        def estimate(c: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
            total = c["correlation"].sum(axis=0) / count
            weighted = c["weighted"].sum(axis=0)
            return {
                "correlation": total,
                # twice for the two sides of the spectrum
                "dos": 6.0 / weighted[0] * _spectrum(weighted, dt, self.resolution),
                "diffusion": _running(total, dt),
            }

        made = estimate(mean)
        errors = blocks.errors(estimate) or {}
        partial = {}
        if names != ("",):
            own = mean["correlation"] / np.array(sizes)[:, None]
            dos = 6.0 * count / kinetic / np.array(sizes)[:, None]
            dos = dos * _spectrum(mean["weighted"], dt, self.resolution)
            running = _running(own, dt)
            partial = {
                "partial_correlation": dict(zip(names, own)),
                "partial_dos": dict(zip(names, dos)),
                "partial_diffusion": dict(zip(names, running)),
            }
        return VelocityAutocorrelationResult(
            times=np.arange(lags + 1) * dt,
            frequencies=_frequencies(lags, dt),
            **made,
            **{f"{name}_error": errors.get(name) for name in made},
            **partial,
            temperature=float(
                kinetic * units.AMU_A2_PER_PS2_TO_EV / (3 * count * units.BOLTZMANN)
            ),
            num_frames=reader.num_frames,
            num_blocks=blocks.num_blocks,
        )

    def __repr__(self) -> str:
        return f"VelocityAutocorrelation(resolution={self.resolution})"


def _velocity_sums(
    velocities: np.ndarray,
    origins: int,
    size: int,
    member: np.ndarray,
    weighted: np.ndarray,
    check: Callable[[], None],
) -> dict[str, np.ndarray]:
    """The cross spectra (K, F) of the velocities (M, N, 3) at the time
    origins and at every frame, summed over the atoms with the weights (K, N)
    of each element and those times the masses."""

    def part(first: int, last: int) -> tuple[np.ndarray, np.ndarray]:
        x = np.ascontiguousarray(velocities[:, first:last].transpose(1, 2, 0))
        start = np.fft.rfft(x[..., :origins], n=size)
        cross = (np.conj(start) * np.fft.rfft(x, n=size)).sum(axis=1)
        return tuple(
            np.einsum("ta,af->tf", w[:, first:last], cross) for w in (member, weighted)
        )

    step = max(1, _SLICE // (3 * size))
    sums = [0.0, 0.0]
    for found in _in_slices(part, velocities.shape[1], step, check):
        sums = [a + b for a, b in zip(sums, found)]
    return {
        name: np.fft.irfft(total, n=size)
        for name, total in zip(("correlation", "weighted"), sums)
    }
