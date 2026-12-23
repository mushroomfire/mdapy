# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The frames of the training of a MIRAP model: their labels and neighbors as
arrays, the validation set that mirap holds out, batches of them, and the errors
of a model on them."""

import hashlib
import os
from collections.abc import Sequence
from typing import Any

import numpy as np

from mdapy import units
from mdapy._core import training as _native
from mdapy.core._frames import Frames
from mdapy.core.system import System
from mdapy.core.threads import _native_token
from mdapy.elements import SYMBOLS
from mdapy.errors import InvalidParameter
from mdapy.io import read_trajectory
from mdapy.neighbor._neighbor_list import _run

# the largest weight of a frame, as in mirap
_MAX_WEIGHT = 100.0
# the six components of a virial that mirap counts
_SIX = [0, 4, 8, 1, 5, 6]
# the split leaves frames of at most 4 atoms, and strata below 20 frames, in training
_SMALL, _MEDIUM, _FEWEST = 4, 15, 20


def _label(frame: System, name: str, shape: tuple[int, ...]) -> np.ndarray | None:
    """A label of a frame, or None: forces from the table, the rest from info."""
    if name == "forces":
        value = frame["forces"] if "forces" in frame.table.columns else None
    else:
        value = frame.info.get(name)
    if value is None:
        return None
    value = np.asarray(value, dtype=np.float64)
    if value.shape != shape or not np.isfinite(value).all():
        raise InvalidParameter(f"{name} must be finite numbers of shape {shape}")
    return value


def read_frames(source: Any, name: str) -> list[System]:
    """Frames given as such or as a file, checked."""
    if isinstance(source, (str, os.PathLike)):
        with read_trajectory(source) as found:
            frames = list(found)
    elif isinstance(source, Sequence):
        frames = list(source)
    else:
        raise InvalidParameter(
            f"{name} must be Systems or the path of a file, not {type(source).__name__}"
        )
    if not frames:
        raise InvalidParameter(f"{name} has no frames")
    for k, frame in enumerate(frames):
        if not isinstance(frame, System):
            raise InvalidParameter(
                f"{name} must be Systems, not {type(frame).__name__}"
            )
        if len(frame) == 0 or "element" not in frame.table.columns:
            raise InvalidParameter(f"{name} frame {k} has no atoms or no elements")
    return frames


class FrameSet:
    """Frames one after the other as the kernels take them.

    Parameters
    ----------
    frames : sequence of System
        The frames, their labels as ``predict`` reads them, or the stress (GPa)
        instead of the virial, and their weights in ``info``.
    name : str
        What they are, for the errors: train, valid or test.
    """

    def __init__(self, frames: Sequence[System], name: str):
        self.name = name
        self.packed = Frames(frames)
        self.count = len(frames)
        self.frames = self.packed.starts
        self.sizes = np.diff(self.frames)
        self.volumes = np.abs(np.linalg.det(self.packed.matrices))
        atoms = int(self.frames[-1])
        self.energy = np.zeros(self.count)
        self.forces = np.zeros((atoms, 3))
        self.virial = np.zeros((self.count, 9))
        self.weight = np.ones(self.count)
        self.has_energy = np.zeros(self.count, dtype=np.uint8)
        self.has_forces = np.zeros(atoms, dtype=np.uint8)
        self.has_virial = np.zeros(self.count, dtype=np.uint8)
        for k, frame in enumerate(frames):
            try:
                self.__read(k, frame)
            except InvalidParameter as error:
                raise InvalidParameter(f"{name} frame {k}: {error}") from None

    def __read(self, k: int, frame: System) -> None:
        energy = _label(frame, "energy", ())
        if energy is not None:
            self.energy[k], self.has_energy[k] = energy, 1
        forces = _label(frame, "forces", (len(frame), 3))
        if forces is not None:
            atoms = slice(self.frames[k], self.frames[k + 1])
            self.forces[atoms], self.has_forces[atoms] = forces, 1
        virial = _label(frame, "virial", (3, 3))
        if virial is None:
            stress = _label(frame, "stress", (3, 3))
            if stress is not None:
                virial = -stress * (self.volumes[k] * units.GPA_TO_EV_PER_A3)
        if virial is not None:
            self.virial[k], self.has_virial[k] = virial.ravel(), 1
        weight = _label(frame, "weight", ())
        if weight is not None:
            if not 0 < weight <= _MAX_WEIGHT:
                raise InvalidParameter(
                    f"the weight must be in (0, {_MAX_WEIGHT:g}], not {weight:g}"
                )
            self.weight[k] = weight

    @property
    def elements(self) -> set[str]:
        """The elements in the frames."""
        return {SYMBOLS[z] for z in np.unique(self.packed.numbers)}

    def fingerprint(self) -> str:
        """A hash of the frames, their labels and their weights."""
        found = hashlib.sha256()
        for array in (
            *self.packed.arrays(),
            self.packed.numbers,
            *(self.energy, self.forces, self.virial, self.weight),
            *(self.has_energy, self.has_forces, self.has_virial),
        ):
            found.update(np.ascontiguousarray(array).data)
        return found.hexdigest()

    def find_neighbors(
        self,
        elements: Sequence[str],
        cutoff_radial: float,
        cutoff_angular: float,
        single: bool,
        cancel: Any = None,
    ) -> None:
        """Finds the pairs of all frames, for the batches of a model."""
        self.types = len(elements)
        self.species = self.packed.species(elements, "the training")
        frame = np.repeat(np.arange(self.count), self.sizes)
        counts = np.bincount(
            frame * self.types + self.species, minlength=self.count * self.types
        ).reshape(self.count, self.types)
        self.counts = counts.astype(np.float64)
        # frames of one composition share the mixed weights of the net
        shares = counts // np.gcd.reduce(counts, axis=1)[:, None]
        _, composition = np.unique(shares, axis=0, return_inverse=True)
        self.composition = composition.ravel()
        self.cutoff_angular = float(cutoff_angular)
        self.offsets, self.neighbors, self.vectors = _run(
            _native.frame_pairs,
            *self.packed.arrays(),
            float(cutoff_radial),
            single,
            None,
            _native_token(cancel),
        )

    def batch(self, chosen: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Some frames as a session prepares them, in the order that needs the
        fewest matrix products: the frames of one composition one after the other,
        and next to each other the compositions with as many atoms.

        Returns
        -------
        np.ndarray
            The frames in the order of the batch.
        dict
            The arrays of the batch.
        """
        chosen = np.sort(chosen)
        _, composition = np.unique(self.composition[chosen], return_inverse=True)
        atoms = np.bincount(composition, self.sizes[chosen])[composition]
        chosen = chosen[np.lexsort((composition, atoms))]
        batch = _native.frame_batch(
            self.frames,
            self.species,
            self.offsets,
            self.neighbors,
            self.vectors,
            chosen.tolist(),
            self.types,
            self.cutoff_angular,
        )
        for name in ("energy", "virial", "weight", "has_energy", "has_virial"):
            batch[name] = getattr(self, name)[chosen]
        for name in ("forces", "has_forces"):
            batch[name] = getattr(self, name)[batch["atoms"]]
        return chosen, batch

    def batches(
        self, order: np.ndarray, batch_size: int, batch_atoms: int
    ) -> list[np.ndarray]:
        """The frames of an order cut into batches as mirap cuts them: of
        batch_size frames, or with batch_atoms of the fewest frames that reach the
        next multiple of so many atoms."""
        if not batch_atoms or not len(order):
            return [order[k : k + batch_size] for k in range(0, len(order), batch_size)]
        total = np.cumsum(self.sizes[order])
        ends = np.arange(batch_atoms, total[-1] + batch_atoms, batch_atoms)
        cuts = np.minimum(np.searchsorted(total, ends) + 1, len(order))
        cuts = np.unique(np.concatenate([[0], cuts]))
        return [order[a:b] for a, b in zip(cuts[:-1], cuts[1:])]


def _permutation(random: np.random.RandomState, n: int) -> np.ndarray:
    """torch.randperm(n) with a generator of the seed of random: both draw the
    same 32 bits from a Mersenne twister."""
    order = np.arange(n)
    draws = random.randint(0, 2**32, max(n - 1, 0), dtype=np.uint64)
    for i, draw in enumerate(draws.tolist()):
        k = i + draw % (n - i)
        order[i], order[k] = order[k], order[i]
    return order


def _held_out(share: float, n: int) -> int:
    return max(1, round(share * n))


def split(
    frames: Sequence[System], share: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """The frames of the training and of the validation, split as mirap does: the
    share of each stratum, the frames of the same elements and size class, but for
    small frames and rare strata, which all stay in the training. Where that leaves
    less than half of the share, frames at random."""
    strata: dict[tuple[str, int], list[int]] = {}
    for k, frame in enumerate(frames):
        present = frame.table["element"].to_physical().unique().to_list()
        size = 0 if len(frame) <= _SMALL else 1 if len(frame) <= _MEDIUM else 2
        key = "-".join(sorted(SYMBOLS[z] for z in present))
        strata.setdefault((key, size), []).append(k)
    random = np.random.RandomState(seed)
    held: list[int] = []
    for key in sorted(strata):
        of = strata[key]
        if key[1] == 0 or len(of) < _FEWEST:
            continue
        count = min(_held_out(share, len(of)), len(of) - 1)
        held += [of[p] for p in _permutation(random, len(of))[:count]]
    if len(held) < _held_out(0.5 * share, len(frames)):
        count = _held_out(share, len(frames))
        if count >= len(frames):
            raise InvalidParameter(
                f"valid={share:g} leaves none of the {len(frames)} frames for the training"
            )
        held = _permutation(np.random.RandomState(seed), len(frames))[:count].tolist()
    valid = np.sort(np.array(held, dtype=np.int64))
    return np.setdiff1d(np.arange(len(frames)), valid), valid


class Measured:
    """What a model gives for the frames of a set: the energy of each, and the sums
    over a frame of the errors of the force components and of the six components
    of the stress in eV/Å³, their sizes and their squares."""

    def __init__(self, frames: FrameSet):
        self.of = frames
        self.known = np.zeros(frames.count, dtype=bool)
        self.energy = np.zeros(frames.count)
        self.forces = np.zeros((frames.count, 2))
        self.stress = np.zeros((frames.count, 2))

    def add(
        self,
        chosen: np.ndarray,
        batch: dict[str, Any],
        energies: np.ndarray,
        forces: np.ndarray,
        virials: np.ndarray,
    ) -> None:
        """The outcome of a batch."""
        self.known[chosen] = True
        self.energy[chosen] = energies
        error = (forces.reshape(-1, 3) - batch["forces"]) * batch["has_forces"][:, None]
        first = batch["frames"][:-1]
        self.forces[chosen, 0] = np.add.reduceat(np.abs(error).sum(1), first)
        self.forces[chosen, 1] = np.add.reduceat((error**2).sum(1), first)
        error = (virials.reshape(-1, 9) - batch["virial"])[:, _SIX]
        error *= batch["has_virial"][:, None]
        error /= self.of.volumes[chosen][:, None]
        self.stress[chosen, 0] = np.abs(error).sum(1)
        self.stress[chosen, 1] = (error**2).sum(1)

    def errors(self, chosen: np.ndarray) -> dict[str, float]:
        """The errors on some frames, not weighted: of the energy per atom in eV,
        of the force components in eV/Å and of the stress in GPa; NaN without
        labels."""
        of = self.of
        has = of.has_energy[chosen] != 0
        energy = ((self.energy - of.energy) / of.sizes)[chosen][has]
        atoms = np.add.reduceat(of.has_forces.astype(np.int64), of.frames[:-1])
        found = {}
        for name, sums, count, unit in (
            ("energy", (np.abs(energy).sum(), (energy**2).sum()), has.sum(), 1.0),
            ("forces", self.forces[chosen].sum(0), 3 * atoms[chosen].sum(), 1.0),
            (
                "stress",
                self.stress[chosen].sum(0),
                6 * int(of.has_virial[chosen].sum()),
                units.EV_PER_A3_TO_GPA,
            ),
        ):
            total, squares = (float(s) / count if count else np.nan for s in sums)
            found[f"{name}_rmse"] = unit * squares**0.5
            found[f"{name}_mae"] = unit * total
        return found


def _ridge(a: np.ndarray, b: np.ndarray, factor: float) -> np.ndarray:
    size = len(a)
    return np.linalg.solve(a + factor * np.trace(a) / size * np.eye(size), b)


def energy_references(frames: FrameSet) -> np.ndarray:
    """The energy of an atom of each element by least squares on the energies of
    the frames, before the training."""
    has = frames.has_energy != 0
    a = frames.counts[has]
    if not has.any():
        return np.zeros(frames.types)
    return _ridge(a.T @ a, a.T @ frames.energy[has], 1e-6)


class EnergyShift:
    """The change of the energy references by weighted least squares on the errors
    of the energy per atom that the steps of an epoch had."""

    def __init__(self, frames: FrameSet):
        self.of = frames
        self.a = np.zeros((frames.types, frames.types))
        self.b = np.zeros(frames.types)

    def add(self, chosen: np.ndarray, energies: np.ndarray) -> None:
        of = self.of
        counts = of.counts[chosen]
        weight = of.weight[chosen] * of.has_energy[chosen] / of.sizes[chosen] ** 2
        self.a += counts.T @ (weight[:, None] * counts)
        self.b += counts.T @ (weight * (energies - of.energy[chosen]))

    def solve(self) -> np.ndarray:
        """What to take from the references."""
        if not np.trace(self.a) > 0:
            return np.zeros(len(self.b))
        return _ridge(self.a, self.b, 1e-8)


def last_shift(frames: FrameSet, energies: np.ndarray, repeats: int = 30) -> np.ndarray:
    """What to take from the energy references after the training: the shift of
    the least mean absolute error of the energy per atom, by least squares weighted
    again and again."""
    has = frames.has_energy != 0
    if not has.any():
        return np.zeros(frames.types)
    a = frames.counts[has] / frames.sizes[has][:, None]
    r = (energies[has] - frames.energy[has]) / frames.sizes[has]
    ridge = 1e-8 * np.trace(a.T @ a) / frames.types * np.eye(frames.types)
    d = np.linalg.solve(a.T @ a + ridge, a.T @ r)
    for _ in range(repeats):
        weighted = a.T / np.maximum(np.abs(r - a @ d), 1e-4)
        d = np.linalg.solve(weighted @ a + ridge, weighted @ r)
    return d
