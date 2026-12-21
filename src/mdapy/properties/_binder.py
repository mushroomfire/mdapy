# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The Curie temperature of a simulated magnet from the magnetization of
runs of cells of several sizes at several temperatures: the cumulant of
Binder, U = 1 - <M^4> / (3 <M^2>^2) of the size M of the magnetization
(Z. Phys. B 43, 119 (1981)), is 2/3 in the ordered magnet and 4/9 where the
three components of the magnetization are Gaussian, and at the Curie
temperature it does not change with the size of the cell, so that the
curves of two sizes cross there. The susceptibility,
N (<M^2> - <|M|>^2) / (k T), peaks near it. The errors are those of a
bootstrap of blocks of the runs: each run is cut into blocks, long against
the time the magnetization takes to forget itself, and the blocks of a size
and a temperature are drawn again, with repetition, many times."""

import multiprocessing
import os
import pickle
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from mdapy import units
from mdapy.core import threads
from mdapy.core.result import Result
from mdapy.errors import InvalidParameter

# the variables that set the threads of what a run may load
_THREADS = (
    threads.ENV_NUM_THREADS,
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "POLARS_MAX_THREADS",
)


@dataclass(frozen=True)
class BinderCrossing(Result):
    """The cumulant of Binder and the susceptibility of cells of several
    sizes over temperatures, and where the cumulants of two sizes cross.

    Attributes
    ----------
    temperatures : numpy.ndarray
        (T,) float64 the temperatures in K, ascending.
    sizes : numpy.ndarray
        (S,) int64 the sizes of the cells, ascending, as the samples name
        them.
    binder : numpy.ndarray
        (S, T) float64 the cumulant 1 - <M^4> / (3 <M^2>^2) of each size at
        each temperature; NaN where there is no sample.
    binder_error : numpy.ndarray
        (S, T) float64 its standard error.
    magnetization : numpy.ndarray
        (S, T) float64 the mean size <|M|> of the magnetization, in the unit
        of the samples (Bohr magnetons per atom for those of ``thermo``).
    magnetization_error : numpy.ndarray
        (S, T) float64 its standard error.
    susceptibility : numpy.ndarray or None
        (S, T) float64 N (<M^2> - <|M|>^2) / (k T) in the squared unit of the
        samples per eV; None without ``atoms``.
    susceptibility_error : numpy.ndarray or None
        (S, T) float64 its standard error.
    crossing : numpy.ndarray
        (S - 1,) float64 the temperature in K where the cumulants of each
        size and the next cross: where their difference, positive below the
        Curie temperature, first turns negative, on the line between the two
        temperatures; NaN where it does not.
    crossing_error : numpy.ndarray
        (S - 1,) float64 its standard error; NaN where fewer than half of the
        draws of the bootstrap cross.
    counts : numpy.ndarray
        (S, T) int64 the values of the magnetization used of each size at
        each temperature.
    """

    temperatures: np.ndarray
    sizes: np.ndarray
    binder: np.ndarray
    binder_error: np.ndarray
    magnetization: np.ndarray
    magnetization_error: np.ndarray
    susceptibility: np.ndarray | None
    susceptibility_error: np.ndarray | None
    crossing: np.ndarray
    crossing_error: np.ndarray
    counts: np.ndarray


def _alone() -> None:
    """A process of a pool keeps to one thread."""
    threads.set_num_threads(1)  # pragma: no cover - runs in the other processes


def _one(task: tuple[Callable, int, float, int]) -> np.ndarray:
    run, size, temperature, seed = task
    return np.asarray(run(size, temperature, seed), dtype=float)


def sample_magnetization(
    run: Callable[[int, float, int], Any],
    temperatures: Sequence[float],
    sizes: Sequence[int],
    *,
    replicas: int = 1,
    processes: int | None = None,
    seed: int | None = None,
) -> dict[tuple[int, float], list[np.ndarray]]:
    """Runs a simulation at every size and temperature, several times with
    other seeds, in processes of one thread each, and collects the
    magnetization each recorded.

    Parameters
    ----------
    run : callable
        ``run(size, temperature, seed)`` runs one simulation of a cell of
        that size (int32) at that temperature (float64, K) with that seed
        (int32, positive) and returns its magnetization over time, (F, 3)
        float64 or its size (F,) float64, such as the column
        ``magnetization`` of ``thermo``. With more than one process it must
        be a function of a module, or of a script whose runs start under
        ``if __name__ == "__main__":``, since each process loads it anew.
    temperatures : sequence of float64
        The temperatures in K.
    sizes : sequence of int32
        The sizes of the cells, as ``run`` understands them.
    replicas : int32, optional
        The runs of each size and temperature. Default 1.
    processes : int32, optional
        The processes that run at once; 1 runs in this process. Default the
        number of processors, at most that of the runs.
    seed : int32, optional
        The seed the seeds of the runs come from; unpredictable when None.

    Returns
    -------
    dict
        ``(size, temperature)`` to the list of the magnetizations of its
        runs, each (F, 3) or (F,) float64: what ``binder_crossing`` takes.

    Raises
    ------
    InvalidParameter
        If ``run`` is not callable or cannot be sent to another process,
        there is no temperature or size, or ``replicas`` or ``processes`` is
        not a positive integer.
    """
    if not callable(run):
        raise InvalidParameter("run must be a function run(size, temperature, seed)")
    temperatures = [float(t) for t in temperatures]
    sizes = [int(s) for s in sizes]
    if not temperatures or not sizes:
        raise InvalidParameter("a temperature and a size at least are needed")
    for name, value in (("replicas", replicas), ("processes", processes)):
        if value is not None and (
            isinstance(value, bool) or int(value) != value or value < 1
        ):
            raise InvalidParameter(f"{name} must be a positive integer, not {value!r}")
    keys = [(s, t) for s in sizes for t in temperatures for _ in range(replicas)]
    seeds = np.random.SeedSequence(seed).generate_state(len(keys), dtype=np.uint32)
    tasks = [
        (run, s, t, int(number % (2**31 - 1)) + 1)
        for (s, t), number in zip(keys, seeds)
    ]
    count = min(len(tasks), processes or os.cpu_count() or 1)
    if count == 1:
        results = [_one(task) for task in tasks]
    else:
        try:
            pickle.dumps(run)
        except (pickle.PicklingError, AttributeError, TypeError) as error:
            raise InvalidParameter(
                "run cannot be sent to other processes: define it in a module or "
                f"at the top of a script, or pass processes=1 ({error})"
            ) from None
        # spawn, not fork, which hangs polars; each process on one thread,
        # which it reads from these variables as it starts
        kept = {name: os.environ.get(name) for name in _THREADS}
        os.environ.update(dict.fromkeys(_THREADS, "1"))
        try:
            with ProcessPoolExecutor(
                count, multiprocessing.get_context("spawn"), initializer=_alone
            ) as pool:
                results = list(pool.map(_one, tasks))
        finally:
            for name, value in kept.items():
                if value is None:
                    del os.environ[name]
                else:
                    os.environ[name] = value
    samples: dict[tuple[int, float], list[np.ndarray]] = {}
    for key, result in zip(keys, results):
        samples.setdefault(key, []).append(result)
    return samples


def _cumulants(
    sums: np.ndarray, atoms: float, temperature: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The cumulant, <|M|> and the susceptibility from the sums (..., 4) of
    1, M, M^2 and M^4."""
    n = sums[..., 0]
    first, second, fourth = (sums[..., k] / n for k in (1, 2, 3))
    with np.errstate(divide="ignore", invalid="ignore"):
        binder = 1.0 - fourth / (3.0 * second * second)
    chi = atoms * (second - first * first) / (units.BOLTZMANN * temperature)
    return binder, first, chi


def _crossings(temperatures: np.ndarray, difference: np.ndarray) -> np.ndarray:
    """Where the rows of difference (R, T), over the temperatures (T,),
    first pass from positive to not positive: (R,), NaN where none does."""
    out = np.full(len(difference), np.nan)
    if difference.shape[1] < 2:
        return out
    falls = (difference[:, :-1] > 0.0) & (difference[:, 1:] <= 0.0)
    rows = np.flatnonzero(falls.any(axis=1))
    k = falls[rows].argmax(axis=1)
    above, below = difference[rows, k], difference[rows, k + 1]
    out[rows] = temperatures[k] + above / (above - below) * (
        temperatures[k + 1] - temperatures[k]
    )
    return out


def binder_crossing(
    samples: Mapping[tuple[int, float], Any],
    *,
    atoms: Mapping[int, int] | None = None,
    skip: float = 0.5,
    blocks: int = 8,
    resamples: int = 1000,
    seed: int | None = None,
) -> BinderCrossing:
    """The cumulant of Binder and the susceptibility of each size at each
    temperature, from the magnetization of runs, and the temperatures where
    the cumulants of two sizes cross: the Curie temperature, with its error.

    Parameters
    ----------
    samples : mapping
        ``(size, temperature)``, the size of the cell (int32) and the
        temperature in K (float64), to the magnetization of a run, (F, 3)
        float64 or its size (F,) float64, or to a sequence of those of
        several runs: what ``sample_magnetization`` returns, or the column
        ``magnetization`` of the ``thermo`` of runs made elsewhere.
    atoms : mapping, optional
        The number of magnetic atoms of each size, for the susceptibility.
        Default None: no susceptibility.
    skip : float64, optional
        The part of each run left out at its start, while it settles, from 0
        to less than 1. Default 0.5.
    blocks : int32, optional
        The blocks each run is cut into for the errors, 2 at least; a block
        must be long against the time the magnetization takes to change.
        Default 8.
    resamples : int32, optional
        The draws of the bootstrap. Default 1000.
    seed : int32, optional
        The seed of the bootstrap; unpredictable when None.

    Returns
    -------
    BinderCrossing

    Raises
    ------
    InvalidParameter
        If there are no samples, a key is not ``(size, temperature)`` with a
        positive temperature, a magnetization is not (F, 3) or (F,) and
        finite, a run is too short for its blocks, a size is missing from
        ``atoms``, or ``skip``, ``blocks`` or ``resamples`` is out of range.
    """
    if not (np.ndim(skip) == 0 and 0.0 <= skip < 1.0):
        raise InvalidParameter(f"skip must be from 0 to less than 1, not {skip!r}")
    for name, value, least in (("blocks", blocks, 2), ("resamples", resamples, 1)):
        if isinstance(value, bool) or int(value) != value or value < least:
            raise InvalidParameter(
                f"{name} must be an integer, {least} at least, not {value!r}"
            )
    if not samples:
        raise InvalidParameter("there are no samples")
    # the sums of 1, M, M^2 and M^4 over each block of each run
    parts: dict[tuple[int, float], list[np.ndarray]] = {}
    for key, runs in samples.items():
        try:
            given, temperature = key
            size, temperature = int(given), float(temperature)
        except (TypeError, ValueError):
            given, size, temperature = None, 0, -1.0
        if not temperature > 0.0 or size != given:
            raise InvalidParameter(
                f"a sample is named (size, temperature), not {key!r}"
            )
        if isinstance(runs, np.ndarray) and runs.dtype != object:
            runs = [runs]
        for run in runs:
            values = np.asarray(run, dtype=float)
            if values.ndim == 2 and values.shape[1] == 3:
                values = np.sqrt(np.einsum("ij,ij->i", values, values))
            if values.ndim != 1 or not np.isfinite(values).all():
                raise InvalidParameter(
                    f"the magnetization of {key!r} must be finite, (F, 3) or (F,)"
                )
            values = values[int(skip * len(values)) :]
            if len(values) < blocks:
                raise InvalidParameter(
                    f"a run of {key!r} has {len(values)} values after the skip, "
                    f"fewer than its {blocks} blocks"
                )
            for block in np.array_split(values, blocks):
                square = block * block
                parts.setdefault((size, temperature), []).append(
                    np.array([len(block), block.sum(), square.sum(), (square**2).sum()])
                )
    sizes = np.array(sorted({s for s, _ in parts}), dtype=np.int64)
    temperatures = np.array(sorted({t for _, t in parts}))
    if atoms is not None and any(int(s) not in atoms for s in sizes):
        raise InvalidParameter("atoms must give the number of atoms of every size")
    shape = (len(sizes), len(temperatures))
    binder, mean, chi = (np.full(shape, np.nan) for _ in range(3))
    errors = [np.full(shape, np.nan) for _ in range(3)]
    counts = np.zeros(shape, dtype=np.int64)
    drawn = np.full((int(resamples),) + shape, np.nan)
    rng = np.random.default_rng(seed)
    for i, size in enumerate(sizes):
        n = float(atoms[int(size)]) if atoms is not None else 1.0
        for j, temperature in enumerate(temperatures):
            if (int(size), float(temperature)) not in parts:
                continue
            sums = np.stack(parts[(int(size), float(temperature))])
            counts[i, j] = int(sums[:, 0].sum())
            binder[i, j], mean[i, j], chi[i, j] = _cumulants(
                sums.sum(axis=0), n, temperature
            )
            draws = rng.integers(len(sums), size=(int(resamples), len(sums)))
            again = _cumulants(sums[draws].sum(axis=1), n, temperature)
            drawn[:, i, j] = again[0]
            for error, values in zip(errors, again):
                error[i, j] = values.std()
    crossing = np.full(len(sizes) - 1, np.nan)
    crossing_error = np.full(len(sizes) - 1, np.nan)
    for i in range(len(sizes) - 1):
        both = counts[i].astype(bool) & counts[i + 1].astype(bool)
        t = temperatures[both]
        crossing[i] = _crossings(t, (binder[i + 1] - binder[i])[None, both])[0]
        again = _crossings(t, drawn[:, i + 1, both] - drawn[:, i, both])
        found = np.isfinite(again)
        if 2 * found.sum() >= len(again):
            crossing_error[i] = again[found].std()
    return BinderCrossing(
        temperatures=temperatures,
        sizes=sizes,
        binder=binder,
        binder_error=errors[0],
        magnetization=mean,
        magnetization_error=errors[1],
        susceptibility=chi if atoms is not None else None,
        susceptibility_error=errors[2] if atoms is not None else None,
        crossing=crossing,
        crossing_error=crossing_error,
        counts=counts,
    )
