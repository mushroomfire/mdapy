# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The extrapolation grade of MIRAP models, as mirap defines it.

An atom of an element is the row b = [h, x] of the last hidden layer and the
features that the net reads: the slopes of its energy by the parameters of that
element alone. The rows of the training set span a subspace, of which some rows,
the active ones, span the largest volume (MaxVol). A row is written in the basis
of the active ones, b = c A, and its grade is the largest |c|."""

import hashlib
import os
from collections.abc import Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mdapy.calculators import MIRAP
from mdapy.core._frames import Frames
from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.mlip import _mirap_frames, _trainer

_FORMAT = "mdapy active set 1"
# directions of singular values below this part of the largest are not kept
_SMALLEST = 1e-4
# the active rows are exchanged until no training row has a larger grade
_TOLERANCE = 1.01
# rows above this part of the tolerance take part in the exchanges of a pass
_NEAR = 0.65
_PASSES = 10
# exchanges after which the inverse is computed again, against the rounding of its updates
_FRESH = 256
# the atoms of a batch, the rows an element begins from, and the memory of the rows
# kept from pass to pass
_ATOMS, _FIRST, _KEPT = 4096, 4096, 2 * 1024**3


@dataclass(frozen=True)
class Grades:
    """The extrapolation grades of frames.

    Attributes
    ----------
    frames : numpy.ndarray
        (F,) float64, the largest grade of the atoms of each frame; 0 without atoms.
    atoms : numpy.ndarray
        (N,) float64, the grade of each atom, the frames one after the other: the
        larger of ``inside`` and ``outside``, infinite for an element without
        training atoms.
    inside : numpy.ndarray
        (N,) float64, the largest coefficient of the atom in the active
        environments.
    outside : numpy.ndarray
        (N,) float64, the part of the atom that no training atom spans, over the
        largest such part in the training set.
    """

    frames: np.ndarray
    atoms: np.ndarray
    inside: np.ndarray
    outside: np.ndarray


def _pivots(a: np.ndarray, block: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """The rows that Gaussian elimination with partial pivoting takes one after the
    other, and the sizes of the pivots."""
    a = a.copy()
    m, n = a.shape
    order = np.arange(m)
    for start in range(0, n, block):
        end = min(start + block, n)
        for k in range(start, end):
            p = k + int(np.argmax(np.abs(a[k:, k])))
            if p != k:
                a[[k, p]] = a[[p, k]]
                order[[k, p]] = order[[p, k]]
            if a[k, k] != 0:
                a[k + 1 :, k] /= a[k, k]
                a[k + 1 :, k + 1 : end] -= np.outer(a[k + 1 :, k], a[k, k + 1 : end])
        if end < n:
            for k in range(start + 1, end):
                a[k, end:] -= a[k, start:k] @ a[start:k, end:]
            a[end:, end:] -= a[end:, start:end] @ a[start:end, end:]
    return order[:n], np.abs(np.diagonal(a)).copy()


class _Element:
    """The subspace of the rows of an element and its active rows.

    ``basis`` (K, r) has the directions kept and ``scale`` (r,) one over the root
    mean square of the training rows along each; ``active`` (r, r) are the active
    rows in these coordinates, ``inverse`` its inverse, ``source`` (r, 2) the frame
    and the atom of each, and ``beyond`` the largest part of a training row outside
    the subspace."""

    SAVED = ("basis", "scale", "active", "source", "beyond", "atoms")

    def __init__(self, name: str):
        self.name = name
        self.beyond, self.atoms, self.exchanges, self._since = 0.0, 0, 0, 0

    @property
    def rank(self) -> int:
        return self.basis.shape[1]

    def project(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The coordinates of rows in the subspace, and the norm outside it."""
        y = rows @ self.basis
        if self.basis.shape[0] == self.rank:  # the rest would be rounding
            return y * self.scale, np.zeros(len(rows))
        rest = np.einsum("ij,ij->i", rows, rows) - np.einsum("ij,ij->i", y, y)
        return y * self.scale, np.sqrt(np.maximum(rest, 0.0))

    def invert(self) -> None:
        self.inverse = np.linalg.inv(self.active)
        self._since = 0

    def begin(self, x: np.ndarray, source: np.ndarray) -> np.ndarray:
        """The first active rows, by elimination with pivoting. Directions that the
        rows do not span leave the subspace; returns those kept."""
        keep = np.ones(x.shape[1], dtype=bool)
        while True:
            chosen, sizes = _pivots(x[:, keep])
            bad = sizes <= 1e-9 * sizes.max()
            if bad.all():
                raise InvalidParameter(
                    f"the training atoms of {self.name} span no direction"
                )
            if not bad.any():
                break
            keep[np.flatnonzero(keep)[bad]] = False
        self.basis, self.scale = self.basis[:, keep], self.scale[keep]
        self.active, self.source = x[chosen][:, keep], source[chosen]
        self.invert()
        return keep

    def exchange(
        self, x: np.ndarray, source: np.ndarray, tolerance: float, c: np.ndarray
    ) -> None:
        """Exchanges rows with active ones, the one of the largest coefficient first,
        until none is above the tolerance. The row that leaves takes the place
        of the one that enters, so that it can come back; c are the coefficients
        of the rows, and x, source and c are changed in place."""
        done = 0
        while True:
            i, j = divmod(int(np.argmax(np.abs(c))), c.shape[1])
            pivot = c[i, j]
            if abs(pivot) <= tolerance:
                break
            v = c[i].copy()
            v[j] -= 1.0
            c -= np.outer(c[:, j], v / pivot)
            self.inverse -= np.outer(self.inverse[:, j], v / pivot)
            c[i] = v * (-1.0 / pivot)
            c[i, j] += 1.0
            for a, b in ((x, self.active), (source, self.source)):
                row = a[i].copy()
                a[i] = b[j]
                b[j] = row
            done += 1
            self._since += 1
            if self._since >= _FRESH:
                self.invert()
                c[:] = x @ self.inverse
        if done:
            self.invert()
            c[:] = x @ self.inverse
        self.exchanges += done

    def exchange_above(
        self, x: np.ndarray, source: np.ndarray, tolerance: float
    ) -> None:
        """The exchanges among the rows above the tolerance, until there are none."""
        for _ in range(50):
            c = x @ self.inverse
            above = np.flatnonzero(np.abs(c).max(axis=1) > tolerance)
            if not len(above):
                break
            some, of = x[above], source[above]
            self.exchange(some, of, tolerance, c[above])
            x[above], source[above] = some, of


class _Rows:
    """The rows of the atoms of frames, batch by batch and in their order. With
    ``keep`` they stay in memory from pass to pass, as far as they fit."""

    def __init__(self, model: MIRAP, frames: Frames, keep: bool = False):
        self.model = _mirap_frames.ModelSession(model, frames)
        self.names = np.array(self.model.elements)
        self.species = frames.species(self.model.elements, "MIRAP")
        self.starts = frames.starts
        self.sizes = np.diff(frames.starts)
        # as mirap cuts them: no more atoms than _ATOMS, but for a larger frame
        lists, atoms = [[]], 0
        for k in np.flatnonzero(self.sizes):
            if lists[-1] and atoms + self.sizes[k] > _ATOMS:
                lists.append([])
                atoms = 0
            lists[-1].append(k)
            atoms += self.sizes[k]
        self.lists = [np.array(of) for of in lists if of]
        architecture = self.model.architecture
        self.last = architecture["neurons"][-1]
        # mirap leaves the features out where the energy has no linear part in them
        at, self.linear = 0, True
        for name, shape in _trainer.module().mirap_parameters(architecture):
            size = int(np.prod(shape))
            if name == "lin_w":
                self.linear = bool(self.model.parameters[at : at + size].any())
            at += size
        self.kept: list[np.ndarray] | None = [] if keep else None

    def compute(self) -> Iterator[np.ndarray]:
        """The rows of each batch as the model gives them."""
        with closing(self.model.batches(self.lists)) as batches:
            for k, (chosen, batch) in enumerate(batches):
                n = len(batch["species"])
                rows = self.model.session.rows().reshape(n, -1)
                # the batch has the frames in an order of its own
                sizes = self.sizes[chosen]
                first = np.cumsum(self.sizes[self.lists[k]])
                first = first - self.sizes[self.lists[k]]
                at = np.repeat(first[np.searchsorted(self.lists[k], chosen)], sizes)
                at += np.arange(n) - np.repeat(np.cumsum(sizes) - sizes, sizes)
                ordered = np.empty(
                    (n, rows.shape[1] if self.linear else self.last),
                    dtype=np.float32 if self.model.single else np.float64,
                )
                ordered[at] = rows[:, : ordered.shape[1]]
                yield ordered

    def __iter__(self) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """The species, the rows and the frame and atom of the atoms of a batch."""
        ready = self.kept is not None and len(self.kept) == len(self.lists)
        kept: list[np.ndarray] | None = None if self.kept is None else []
        used = 0
        for of, rows in zip(self.lists, self.kept if ready else self.compute()):
            if not ready and kept is not None:
                used += rows.nbytes
                kept.append(rows)
                if used > _KEPT:
                    kept = None
            sizes = self.sizes[of]
            first = np.repeat(self.starts[of], sizes)
            inside = np.arange(len(rows)) - np.repeat(np.cumsum(sizes) - sizes, sizes)
            source = np.stack([np.repeat(of, sizes), inside], axis=1)
            yield self.species[first + inside], rows.astype(np.float64), source
        if not ready:
            self.kept = kept


def _hash(model: MIRAP) -> str:
    return hashlib.sha256(Path(model.path).read_bytes()).hexdigest()


def _check(model: Any) -> None:
    """Refuses what has no grades, and says what has."""
    if not isinstance(model, MIRAP):
        raise InvalidParameter(f"grades are of a MIRAP model, not {model!r}")
    if model.device != "cuda":
        raise InvalidParameter(
            'grades are computed on the GPU: give the model as MIRAP(..., device="cuda")'
        )
    if model.magnetic or model._file_model.equivariant:
        kind = "magnetic" if model.magnetic else "MIRAP-X"
        raise InvalidParameter(
            f"MDAPY has no grades of a {kind} model; the program mirap has: "
            "mirap extrapolation"
        )


def _packed(frames: Sequence[System]) -> Frames:
    frames = list(frames)
    if not frames:
        raise InvalidParameter("there are no frames")
    return Frames(frames)


class ActiveSet:
    """The atomic environments of a training set that its others can be written
    in, for the extrapolation grade of a MIRAP model.

    The grade of an atom is up to about 1 where the training set surrounds its
    environment, and larger the further it lies outside. Make a set with
    ``build``, or read one with ``load``; it belongs to its model file.

    Attributes
    ----------
    elements : tuple of str
        The elements of the training frames.
    ranks : dict
        The number of environments of each element.
    converged : bool
        Whether no training atom has a grade above ``tolerance``.
    tolerance : float64
        The largest grade that the training atoms were to have.
    """

    def __init__(self, model: MIRAP):
        _check(model)
        self.__model = model
        self.__of: dict[str, _Element] = {}
        self.tolerance = _TOLERANCE
        self.converged = False
        self._largest = np.nan  # of the grades of the training atoms

    @property
    def elements(self) -> tuple[str, ...]:
        return tuple(self.__of)

    @property
    def ranks(self) -> dict[str, int]:
        return {name: of.rank for name, of in self.__of.items()}

    @classmethod
    def build(
        cls, frames: Sequence[System], model: MIRAP, *, seed: int = 0
    ) -> "ActiveSet":
        """Chooses the environments of a model from its training frames.

        Parameters
        ----------
        frames : sequence of System
            The training frames of the model, with an ``element`` column.
        model : MIRAP
            The model, with ``device="cuda"``.
        seed : int32, optional
            Of the atoms that the choice begins from. Sets of other seeds are as
            good, and their grades differ by some ten percent, of a few frames by
            up to about half.

        Returns
        -------
        ActiveSet
            The environments.

        Raises
        ------
        InvalidParameter
            If the model is not on the GPU, or MDAPY has no grades of its kind.
        MemoryError
            If the GPU has too little memory.
        """
        active = cls(model)
        packed = _packed(frames)
        if not len(packed.positions):
            raise InvalidParameter("the training frames have no atoms")
        rows = _Rows(model, packed, keep=True)
        counts = np.bincount(rows.species, minlength=len(rows.names))
        draws = np.random.default_rng(seed).random(len(rows.species))
        first: list[np.ndarray] = []  # the atoms each element begins from
        grams: list[Any] = [0.0] * len(counts)
        samples: list[list] = [[] for _ in counts]
        for species, b, source in rows:
            if not first:
                most = max(_FIRST, 2 * b.shape[1])
                for t, count in enumerate(counts):
                    atoms = np.flatnonzero(rows.species == t)
                    if count > most:
                        atoms = atoms[np.argsort(-draws[atoms])[:most]]
                    first.append(atoms)
                chosen = np.zeros(len(rows.species), dtype=bool)
                chosen[np.concatenate(first)] = True
            here = chosen[packed.starts[source[:, 0]] + source[:, 1]]
            for t in np.unique(species):
                of = species == t
                grams[t] = grams[t] + b[of].T @ b[of]
                samples[t].append((b[of & here], source[of & here]))
        for t, name in enumerate(rows.names):
            element = active.__of[str(name)] = _Element(str(name))
            b, source = (np.concatenate(x) for x in zip(*samples[t]))
            if counts[t] > len(b):  # in the order drawn
                place = np.argsort(-draws[packed.starts[source[:, 0]] + source[:, 1]])
                b, source = b[place], source[place]
            _begin(element, grams[t], int(counts[t]), b, source)
        of = list(active.__of.values())
        _pass(of, rows)
        most = max(4096, 4 * max(element.rank for element in of))
        for _ in range(_PASSES):
            above, active._largest, hot = _pass(of, rows, most)
            if not above:
                active.converged = True
                break
            for t, (_, x, source) in hot.items():
                of[t].exchange_above(x, source, _TOLERANCE)
        else:
            above, active._largest, _ = _pass(of, rows, 1)
            active.converged = not above
        return active

    def save(self, path: str | os.PathLike) -> None:
        """Writes the set to a file, ``.npz``.

        Parameters
        ----------
        path : str or os.PathLike
            The file. It holds a hash of the model file too, without which its
            grades mean nothing.
        """
        path = Path(path)
        # two jobs may write the same set at a time
        part = path.with_name(f"part-{os.getpid()}-{path.name}")
        arrays: dict[str, Any] = {
            f"{name}.{key}": getattr(of, key)
            for name, of in self.__of.items()
            for key in _Element.SAVED
        }
        with open(part, "wb") as file:
            np.savez(
                file,
                format=_FORMAT,
                model=_hash(self.__model),
                elements=np.array(self.elements),
                tolerance=self.tolerance,
                converged=self.converged,
                **arrays,
            )
        os.replace(part, path)

    @classmethod
    def load(cls, path: str | os.PathLike, model: MIRAP) -> "ActiveSet":
        """Reads a set that ``save`` wrote.

        Parameters
        ----------
        path : str or os.PathLike
            The file.
        model : MIRAP
            The model it was built for, with ``device="cuda"``.

        Returns
        -------
        ActiveSet
            The set.

        Raises
        ------
        InvalidParameter
            If the file is no active set, or of another model file.
        """
        active = cls(model)
        with np.load(path) as file:
            if "format" not in file or str(file["format"]) != _FORMAT:
                raise InvalidParameter(f"{path} is no active set of MDAPY")
            if str(file["model"]) != _hash(model):
                raise InvalidParameter(
                    f"{path} was built for another model file than {model.path}"
                )
            active.tolerance = float(file["tolerance"])
            active.converged = bool(file["converged"])
            for name in file["elements"].tolist():
                of = active.__of[name] = _Element(name)
                for key in _Element.SAVED:
                    value = file[f"{name}.{key}"]
                    setattr(of, key, value if value.ndim else value.item())
                of.invert()
        return active

    def grades(self, frames: Sequence[System]) -> Grades:
        """The extrapolation grades of frames.

        Parameters
        ----------
        frames : sequence of System
            The frames, with an ``element`` column.

        Returns
        -------
        Grades
            The grade of each frame and of each atom.
        """
        packed = _packed(frames)
        inside = np.full(len(packed.positions), np.inf)
        outside = inside.copy()
        if len(inside):
            rows = _Rows(self.__model, packed)
            for species, b, source in rows:
                at = packed.starts[source[:, 0]] + source[:, 1]
                for t in np.unique(species):
                    of = self.__of.get(str(rows.names[t]))
                    if of is None:
                        continue
                    mine = species == t
                    x, rest = of.project(b[mine])
                    inside[at[mine]] = np.abs(x @ of.inverse).max(axis=1)
                    outside[at[mine]] = rest / of.beyond
        atoms = np.maximum(inside, outside)
        whole = np.zeros(packed.count)
        some = np.flatnonzero(np.diff(packed.starts))
        if len(some):
            whole[some] = np.maximum.reduceat(atoms, packed.starts[some])
        return Grades(whole, atoms, inside, outside)

    def choose(self, frames: Sequence[System], count: int) -> list[int]:
        """The frames that would add most to the training set.

        They are visited from the highest grade down, and one is taken if it is
        still outside, above ``tolerance``, once those taken before it are part of
        the set, so that of similar frames one is taken. The set itself does not change.

        Parameters
        ----------
        frames : sequence of System
            The frames to choose from, with an ``element`` column.
        count : int32
            The most frames to take.

        Returns
        -------
        list of int32
            The places of the frames taken, in the order they were taken; fewer
            than ``count`` when fewer are new.
        """
        frames = list(frames)
        grade = self.grades(frames).frames
        order = np.flatnonzero(grade > self.tolerance)
        order = order[np.argsort(-grade[order], kind="stable")]
        taken: list[int] = []
        if not len(order) or count < 1:
            return taken
        of = {name: _copy(element) for name, element in self.__of.items()}
        wider: dict[str, np.ndarray] = {}  # the directions of the frames taken
        rows = _Rows(self.__model, _packed([frames[k] for k in order]))
        for species, b, source in rows:
            for k in np.unique(source[:, 0]):
                frame = source[:, 0] == k
                highest, parts = 0.0, []
                for t in np.unique(species[frame]):
                    name = str(rows.names[t])
                    if name not in of:
                        highest = np.inf
                        continue
                    mine = frame & (species == t)
                    part = _Part(of[name], b[mine], source[mine], wider.get(name))
                    highest = max(highest, part.grade)
                    parts.append(part)
                if highest <= self.tolerance:
                    continue
                for part in parts:
                    part.join(wider, self.tolerance)
                taken.append(int(order[k]))
                if len(taken) == count:
                    return taken
        return taken

    def __repr__(self) -> str:
        return f"ActiveSet({self.ranks}, model={self.__model.path!r})"


def _copy(of: _Element) -> _Element:
    new = _Element(of.name)
    for key in (*_Element.SAVED, "inverse"):
        value = getattr(of, key)
        setattr(new, key, value.copy() if isinstance(value, np.ndarray) else value)
    return new


class _Part:
    """The atoms of one element in a frame that may be chosen."""

    def __init__(
        self,
        of: _Element,
        rows: np.ndarray,
        source: np.ndarray,
        wider: np.ndarray | None,
    ):
        self.of, self.rows, self.source, self.wider = of, rows, source, wider
        self.x, rest = of.project(rows)
        self.rest = rest**2
        if wider is not None:
            along = rows @ wider
            self.rest = np.maximum(self.rest - np.einsum("ij,ij->i", along, along), 0.0)
        self.c = self.x @ of.inverse
        self.grade = max(
            float(np.abs(self.c).max()), float(np.sqrt(self.rest.max())) / of.beyond
        )

    def join(self, wider: dict[str, np.ndarray], tolerance: float) -> None:
        """Makes the atoms part of the set: the directions outside the subspace, and
        the exchanges with the active rows."""
        of = self.of
        out = self.rest > of.beyond**2
        if out.any():
            new = _new_directions(of, self.rows[out], self.wider)
            if new is not None:
                known = [new] if self.wider is None else [self.wider, new]
                wider[of.name] = np.concatenate(known, axis=1)
        of.exchange(self.x, self.source.copy(), tolerance, self.c)


def _new_directions(
    of: _Element, rows: np.ndarray, wider: np.ndarray | None
) -> np.ndarray | None:
    """Orthonormal directions of rows outside the subspace and outside those taken
    before, or None."""
    known = [of.basis] if wider is None else [of.basis, wider]
    for basis in known:
        rows = rows - (rows @ basis) @ basis.T
    _, sizes, directions = np.linalg.svd(rows, full_matrices=False)
    new = directions[sizes > 1e-3 * of.beyond].T
    if not new.shape[1]:
        return None
    for basis in known:  # once more, against rounding
        new = new - basis @ (basis.T @ new)
    return np.linalg.qr(new)[0]


def _begin(
    of: _Element, gram: np.ndarray, atoms: int, rows: np.ndarray, source: np.ndarray
) -> None:
    """The subspace of an element from the products of its rows, and the first
    active rows from some of them."""
    values, vectors = np.linalg.eigh(gram)
    values, vectors = np.maximum(values[::-1], 0.0), vectors[:, ::-1]
    if not values[0] > 0:
        raise InvalidParameter(f"the training atoms of {of.name} span no direction")
    rank = int((np.sqrt(values / values[0]) > _SMALLEST).sum())
    rank = min(rank, len(rows))
    of.atoms = atoms
    of.basis = vectors[:, :rank].copy()
    of.scale = 1.0 / np.sqrt(values[:rank] / atoms)
    x, rest = of.project(rows)
    # the floor: what is left by rounding must not count as outside
    of.beyond = max(float(rest.max()), 1e-6 * float(np.sqrt(values[0] / atoms)))
    some = min(len(x), 4 * rank)
    keep = of.begin(x[:some], source[:some])
    of.exchange_above(x[:, keep], source.copy(), _TOLERANCE)


def _pass(
    of: list[_Element], rows: _Rows, most: int | None = None
) -> tuple[int, float, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """A pass over all training rows: the exchanges with those near or above the
    tolerance or, with ``most``, none, and for each element at most so many of these
    rows, of the largest grades. Returns the number of rows above it and the largest
    grade, as the pass found them, too."""
    above, highest = 0, 0.0
    hot: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for species, b, source in rows:
        for t in np.unique(species):
            element, mine = of[t], species == t
            x, rest = element.project(b[mine])
            element.beyond = max(element.beyond, float(rest.max()))
            grade = np.abs(x @ element.inverse).max(axis=1)
            above += int((grade > _TOLERANCE).sum())
            highest = max(highest, float(grade.max()))
            near = np.flatnonzero(grade > _NEAR * _TOLERANCE)
            if not len(near):
                continue
            found = grade[near], x[near], source[mine][near]
            if most is None:
                element.exchange_above(found[1], found[2], _TOLERANCE)
                continue
            if t in hot:
                found = tuple(np.concatenate(pair) for pair in zip(hot[t], found))
            if len(found[0]) > most:
                largest = np.argsort(-found[0])[:most]
                found = tuple(array[largest] for array in found)
            hot[t] = found
    return above, highest, hot
