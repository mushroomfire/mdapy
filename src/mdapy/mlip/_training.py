# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Training sets of machine-learned potentials: the predictions of a model
against the labels of the frames, the spread of a committee of models,
how far frames lie from others, and frames that look wrong."""

import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from mdapy._core import neighbor as _neighbors
from mdapy.calculators import MIRAP
from mdapy.core._frames import Frames, batches
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.core.threads import get_num_threads
from mdapy.elements import COVALENT_RADII
from mdapy.errors import InvalidParameter, MissingProperty
from mdapy.mlip._mirap_frames import mirap_results
from mdapy.neighbor._neighbor_list import _run

# GPUMD's components of a virial, and its mark of a missing reference
_GPUMD_VIRIAL = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0))
_GPUMD_MISSING = -1e5


@dataclass(frozen=True)
class Predictions(Result):
    """The energies, forces and virials of frames: the labels and the
    predictions of a model.

    Attributes
    ----------
    atoms : numpy.ndarray
        (F,) int64 the number of atoms of each frame.
    energy : numpy.ndarray
        (F, 2) float64, the label and the prediction of each frame, in eV per atom;
        NaN for a frame without a label.
    forces : numpy.ndarray
        (A, 2, 3) float64, the label and the prediction of the force on each atom of
        all frames one after the other, in eV/Å; NaN without labels.
    virial : numpy.ndarray
        (F, 2, 3, 3) float64, the label and the prediction of the virial of each
        frame, in eV per atom; NaN where either is missing.
    """

    atoms: np.ndarray
    energy: np.ndarray
    forces: np.ndarray
    virial: np.ndarray

    @property
    def frame_of_atom(self) -> np.ndarray:
        """(A,) the frame of each atom of ``forces``."""
        return np.repeat(np.arange(len(self.atoms)), self.atoms)

    def table(self) -> pl.DataFrame:
        """The errors of each frame: of the energy per atom in eV, the root
        mean square and the largest error of the force components in eV/Å,
        and the root mean square error of the virial per atom in eV over its
        six independent components. An error is NaN where the frame has no label,
        and infinite where it has one and the prediction is not a finite number.

        Returns
        -------
        polars.DataFrame
            One row per frame: frame, atoms, energy, energy_error,
            force_rmse, force_max_error, virial_rmse.
        """
        frame = self.frame_of_atom
        count = len(self.atoms)
        energy, forces, virial = self._errors()
        error = forces**2
        with np.errstate(invalid="ignore"):
            sums = np.bincount(frame, error.sum(axis=1), minlength=count)
            largest = np.full(count, np.nan)
            np.fmax.at(largest, frame, np.abs(forces).max(axis=1))
            force_rmse = np.sqrt(sums / (3 * np.maximum(self.atoms, 1)))
            virial = np.sqrt((virial**2).mean(axis=1))
        return pl.DataFrame(
            {
                "frame": np.arange(count),
                "atoms": self.atoms,
                "energy": self.energy[:, 0],
                "energy_error": energy,
                "force_rmse": force_rmse,
                "force_max_error": largest,
                "virial_rmse": virial,
            }
        )

    def _errors(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The errors: (F,) of the energies, (A, 3) of the forces and (F, 6) of
        the six independent components of the virials, xx, yy, zz, xy, yz, zx,
        as GPUMD and mirap count them. NaN where there is no label, infinite
        where there is one and the prediction is not finite."""

        def errors(both: np.ndarray) -> np.ndarray:
            label, prediction = both[:, 0], both[:, 1]
            wrong = np.isfinite(label) & ~np.isfinite(prediction)
            with np.errstate(invalid="ignore"):
                return np.where(wrong, np.inf, prediction - label)

        rows, columns = zip(*_GPUMD_VIRIAL)
        if np.isnan(self.virial[:, 1]).all():  # a model that computes none
            virial = np.full((len(self.virial), 6), np.nan)
        else:
            virial = errors(self.virial)[:, list(rows), list(columns)]
        return errors(self.energy), errors(self.forces), virial

    def rmse(self) -> dict[str, float]:
        """The root mean square errors over all frames with labels.

        Returns
        -------
        dict
            ``energy`` in eV per atom, ``forces`` in eV/Å over the force
            components, ``virial`` in eV per atom over the six independent
            components, as GPUMD. Infinite where a prediction is not a finite
            number, and NaN where no frame has the label.
        """
        return {
            name: _root_mean_square(errors)
            for name, errors in zip(("energy", "forces", "virial"), self._errors())
        }

    def worst(self, count: int, *, by: str = "force_rmse") -> np.ndarray:
        """The frames of the largest errors.

        Parameters
        ----------
        count : int32
            How many.
        by : str, optional
            A column of ``table``: energy_error (by its size),
            force_rmse, force_max_error or virial_rmse. Default force_rmse.

        Returns
        -------
        numpy.ndarray
            int64 the frames, the largest error first: those whose prediction is
            not a finite number, and last those without the label.
        """
        columns = ("energy_error", "force_rmse", "force_max_error", "virial_rmse")
        if by not in columns:
            raise InvalidParameter(f"by must be one of {columns}, not {by!r}")
        values = np.abs(self.table()[by].to_numpy())
        values = np.where(np.isnan(values), -np.inf, values)
        order = np.argsort(-values, kind="stable")
        return order[: max(int(count), 0)]


def _root_mean_square(errors: np.ndarray) -> float:
    """That of the errors that are not NaN; NaN where all are."""
    errors = errors[~np.isnan(errors)]
    return float(np.sqrt(np.mean(errors**2))) if errors.size else float("nan")


def _labels(frame: System) -> tuple[float, np.ndarray, np.ndarray]:
    """The energy, forces and virial of a frame per atom, NaN where it has
    none."""
    n = len(frame)
    energy = frame.info.get("energy")
    energy = float(energy) / n if energy is not None and n else np.nan
    forces = (
        np.asarray(frame["forces"], dtype=np.float64)
        if "forces" in frame.table.columns
        else np.full((n, 3), np.nan)
    )
    virial = frame.info.get("virial")
    virial = (
        np.asarray(virial, dtype=np.float64) / n
        if virial is not None and n
        else np.full((3, 3), np.nan)
    )
    return energy, forces, virial


def _results(
    frames: list[System], calculator: Any, wanted: Sequence[str]
) -> list[tuple[float, np.ndarray, np.ndarray | None]]:
    """The energy, forces and virial (None where not computed) of each frame:
    of a NEP model many frames at a time, a frame on a thread, and of a MIRAP
    model on the GPU many frames at once; of any other, frame by frame."""

    def alone(frame: System) -> tuple[float, np.ndarray, np.ndarray | None]:
        r = calculator.compute(frame, wanted)
        virial = None if r.virial is None else np.asarray(r.virial)
        return float(r.energy), np.asarray(r.forces), virial

    if isinstance(calculator, MIRAP):
        found = mirap_results(frames, calculator)
        return [alone(f) if r is None else r for f, r in zip(frames, found)]
    batch = getattr(calculator, "_frame_results", None)
    if batch is None:
        return [alone(frame) for frame in frames]
    packed = Frames(frames)
    energies, forces, virials = batch(packed)
    sizes = np.diff(packed.starts)
    totals = np.bincount(
        np.repeat(np.arange(len(frames)), sizes),
        weights=energies,
        minlength=len(frames),
    )
    starts = packed.starts
    return [
        (float(totals[k]), forces[starts[k] : starts[k + 1]], virials[k])
        for k in range(len(frames))
    ]


def predict(frames: Sequence[System], calculator: Any) -> Predictions:
    """The predictions of a model against the labels of frames, such as
    those of a training set.

    Parameters
    ----------
    frames : sequence of System
        The frames, their labels the info ``energy`` (eV) and ``virial``
        (eV) and the column ``forces`` (eV/Å), as extended XYZ files of
        training sets hold them.
    calculator : Calculator
        The model: any MDAPY calculator, such as NEP, or an ASE calculator
        through ``mdapy.interop.from_ase_calculator``.

    Returns
    -------
    Predictions
        The labels and the predictions, per atom.
    """
    wanted = ["energy", "forces"]
    if "virial" in calculator.implemented:
        wanted.append("virial")
    atoms, energy, forces, virial = [], [], [], []
    for part in batches(frames):
        for frame, (e, f, w) in zip(part, _results(part, calculator, wanted)):
            n = len(frame)
            label_energy, label_forces, label_virial = _labels(frame)
            atoms.append(n)
            energy.append([label_energy, e / n if n else np.nan])
            forces.append(np.stack([label_forces, f], axis=1))
            virial.append(
                [
                    label_virial,
                    w / n if w is not None and n else np.full((3, 3), np.nan),
                ]
            )
    if not atoms:
        raise InvalidParameter("there are no frames")
    return Predictions(
        atoms=np.array(atoms, dtype=np.int64),
        energy=np.array(energy, dtype=np.float64),
        forces=np.concatenate(forces).reshape(-1, 2, 3),
        virial=np.array(virial, dtype=np.float64),
    )


def _atom_counts(path: Path) -> np.ndarray:
    """The number of atoms of each frame of an XYZ file."""
    counts = []
    with open(path, encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            n = int(line)
            counts.append(n)
            for _ in range(n + 1):
                next(file)
    return np.array(counts, dtype=np.int64)


def read_gpumd(
    directory: str | Path, kind: str = "train", *, xyz: str | Path | None = None
) -> Predictions:
    """The predictions of a NEP model against its training or test set,
    from the files GPUMD or torchnep write: energy, force and virial.

    Parameters
    ----------
    directory : str or Path
        The directory of ``energy_train.out``, ``force_train.out`` and
        ``virial_train.out`` (or ``_test``).
    kind : str, optional
        ``"train"`` or ``"test"``. Default train.
    xyz : str or Path, optional
        The extended XYZ file of the frames, whose frames give the number of
        atoms of each. Default ``train.xyz`` (or ``test.xyz``) in the directory.

    Returns
    -------
    Predictions
        The labels and the predictions, the frames in the order of the
        training set; virials NaN where it has none.
    """
    if kind not in ("train", "test"):
        raise InvalidParameter(f"kind must be train or test, not {kind!r}")
    directory = Path(directory)
    try:
        energy = np.loadtxt(directory / f"energy_{kind}.out", ndmin=2)
        forces = np.loadtxt(directory / f"force_{kind}.out", ndmin=2)
        written = np.loadtxt(directory / f"virial_{kind}.out", ndmin=2)
        xyz = Path(xyz) if xyz is not None else directory / f"{kind}.xyz"
        atoms = _atom_counts(xyz)
    except (OSError, ValueError, StopIteration) as error:
        raise InvalidParameter(
            f"cannot read the {kind} output of GPUMD: {error}"
        ) from None
    if energy.shape[1] != 2 or forces.shape[1] != 6 or written.shape[1] != 12:
        raise InvalidParameter("the GPUMD files do not have 2, 6 and 12 columns")
    if not len(written) == len(energy) == len(atoms) or atoms.sum() != len(forces):
        raise InvalidParameter(f"the GPUMD files do not hold the frames of {xyz.name}")
    virial = np.full((len(energy), 2, 3, 3), np.nan)
    for k, (i, j) in enumerate(_GPUMD_VIRIAL):
        for side, column in ((1, k), (0, 6 + k)):
            value = written[:, column]
            if side == 0:
                value = np.where(value > _GPUMD_MISSING, value, np.nan)
            virial[:, side, i, j] = virial[:, side, j, i] = value
    return Predictions(
        atoms=atoms,
        energy=energy[:, ::-1].copy(),
        forces=np.stack([forces[:, 3:], forces[:, :3]], axis=1),
        virial=virial,
    )


@dataclass(frozen=True)
class CommitteeResult(Result):
    """How much the predictions of several models differ.

    Attributes
    ----------
    atoms : numpy.ndarray
        (F,) int64 the number of atoms of each frame.
    energy : numpy.ndarray
        (F,) float64, the standard deviation of the energy per atom of each frame in
        eV.
    forces : numpy.ndarray
        (A,) float64 of each atom of all frames one after the other, the root mean
        square over the models of the distance of its force from their mean
        force, in eV/Å.
    max_force : numpy.ndarray
        (F,) float64, the largest of ``forces`` in each frame.
    """

    atoms: np.ndarray
    energy: np.ndarray
    forces: np.ndarray
    max_force: np.ndarray


def committee(frames: Sequence[System], calculators: Sequence[Any]) -> CommitteeResult:
    """The spread of the predictions of several models of frames: large
    where they disagree, as where none of them was trained.

    Parameters
    ----------
    frames : sequence of System
        The frames.
    calculators : sequence of Calculator
        Two or more models, such as NEP models trained with other seeds,
        or models of other kinds.

    Returns
    -------
    CommitteeResult
        The spread of the energies and the forces.
    """
    if len(calculators) < 2:
        raise InvalidParameter("a committee needs two or more models")
    atoms, energy, forces, largest = [], [], [], []
    for part in batches(frames):
        each = [_results(part, c, ("energy", "forces")) for c in calculators]
        for k, frame in enumerate(part):
            n = len(frame)
            e = np.array([found[k][0] for found in each]) / max(n, 1)
            f = np.stack([found[k][1] for found in each])
            spread = np.sqrt(((f - f.mean(axis=0)) ** 2).sum(axis=2).mean(axis=0))
            atoms.append(n)
            energy.append(e.std())
            forces.append(spread)
            largest.append(spread.max() if n else 0.0)
    if not atoms:
        raise InvalidParameter("there are no frames")
    return CommitteeResult(
        atoms=np.array(atoms, dtype=np.int64),
        energy=np.array(energy),
        forces=np.concatenate(forces),
        max_force=np.array(largest),
    )


def novelty(points: Any, reference: Any = None) -> np.ndarray:
    """How far each point lies from the nearest of others, such as the
    descriptors of candidate frames from those of a training set.

    Parameters
    ----------
    points : array_like
        (M, D) float64, the points.
    reference : array_like, optional
        (K, D) float64, the points to measure from. Default the other points of
        ``points``, whose zero distances find repeated frames.

    Returns
    -------
    numpy.ndarray
        (M,) float64, the distance of each point from the nearest reference point.
    """
    x = np.asarray(points, dtype=np.float64)
    alone = reference is None
    y = x if alone else np.asarray(reference, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise InvalidParameter("points and reference must be (M, D) and (K, D)")
    if len(y) < (2 if alone else 1):
        raise InvalidParameter("there are no other points to measure from")
    # |y|^2 - 2 x.y in float32 for each pair; every point within its
    # rounding of the smallest is a candidate, whose distance is then
    # computed exactly: the nearest is always among them
    norms = (y**2).sum(axis=1)
    x32, y32, norms32 = (
        x.astype(np.float32),
        y.astype(np.float32),
        norms.astype(np.float32),
    )
    epsilon = float(np.finfo(np.float32).eps)
    slack = (
        4.0 * (x.shape[1] + 2) * epsilon * ((x**2).sum(axis=1) + norms.max())
    ).astype(np.float32)
    found = np.empty(len(x))
    block = max(1, (1 << 22) // max(len(y), 1))
    # one product at a time, which NumPy itself shares among the processors:
    # its products from several threads at once are now and then wrong
    one = threading.Lock()

    def nearest(start: int) -> None:
        part = x[start : start + block]
        rows = np.arange(len(part))
        with one:
            squared = x32[start : start + block] @ y32.T
        squared *= -2.0
        squared += norms32
        if alone:
            squared[rows, start + rows] = np.inf
        limit = squared.min(axis=1) + slack[start : start + len(part)]
        i, j = np.nonzero(squared <= limit[:, None])
        best = np.full(len(part), np.inf)
        for k in range(0, len(i), 1 << 16):  # bounded memory when many tie
            np.minimum.at(
                best,
                i[k : k + (1 << 16)],
                np.linalg.norm(
                    part[i[k : k + (1 << 16)]] - y[j[k : k + (1 << 16)]], axis=1
                ),
            )
        found[start : start + len(part)] = best

    with ThreadPoolExecutor(get_num_threads()) as pool:
        list(pool.map(nearest, range(0, len(x), block)))
    return found


def check_frames(frames: Sequence[System], *, close: float = 0.5) -> pl.DataFrame:
    """What may be wrong with each frame of a training set: atoms too close,
    a net force, missing labels.

    Parameters
    ----------
    frames : sequence of System
        The frames, with an ``element`` column.
    close : float64, optional
        Two atoms closer than this fraction of the sum of their covalent
        radii are too close. Default 0.5.

    Returns
    -------
    polars.DataFrame
        One row per frame: frame, atoms; closest, the smallest distance of
        two atoms over the sum of their covalent radii where it is below the
        fraction, else inf; too_close; net_force, the length of the sum of
        the forces in eV/Å (NaN without forces); and has_energy,
        has_forces, has_virial.
    """
    if not close > 0:
        raise InvalidParameter(f"close must be positive, not {close!r}")
    rows = []
    for part in batches(frames):
        # the closest pairs of many frames at a time, a frame on a thread
        packed = Frames(part)
        if packed.numbers is None:
            raise MissingProperty("check_frames needs the element column")
        closest = _run(
            _neighbors.closest_pairs,
            *packed.arrays(),
            COVALENT_RADII[packed.numbers],
            float(close),
        )
        for frame, near in zip(part, closest):
            has_forces = "forces" in frame.table.columns
            rows.append(
                {
                    "frame": len(rows),
                    "atoms": len(frame),
                    "closest": float(near),
                    "too_close": bool(near < close),
                    "net_force": float(
                        np.linalg.norm(frame.table["forces"].to_numpy().sum(axis=0))
                    )
                    if has_forces
                    else float("nan"),
                    "has_energy": frame.info.get("energy") is not None,
                    "has_forces": has_forces,
                    "has_virial": frame.info.get("virial") is not None,
                }
            )
    return pl.DataFrame(rows)
