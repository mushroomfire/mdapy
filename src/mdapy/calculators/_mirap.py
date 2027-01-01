# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""MIRAP potentials in the model files that mirap exports."""

import bz2
import copy
import gzip
import lzma
import math
import os
import shutil
import tempfile
import threading
import weakref
from collections.abc import Iterable
from typing import Any

import numpy as np

from mdapy._core import calculators as _native
from mdapy.calculators import _gpu
from mdapy.calculators._base import (
    MFORCES,
    PROPERTIES,
    Calculator,
    CalculatorResult,
    _changes_of,
    _element_indices,
    _exchanged,
    _Gas,
    _indices_of,
    _single_changes,
)
from mdapy.core.system import System
from mdapy.core.threads import _native_token
from mdapy.errors import (
    FileFormatError,
    InvalidParameter,
    MissingProperty,
    _MissingFile,
)
from mdapy.neighbor import NeighborList
from mdapy.neighbor._neighbor_list import _given_or_built

#: How the compressed model files open, by the extension of their names.
_OPENERS = {".xz": lzma.open, ".gz": gzip.open, ".bz2": bz2.open}


class MIRAP(Calculator):
    """MIRAP potential (Moment-Invariant Radial-Angular Potential) of a model
    file of mirap (``mirap 4``, ``mirap 5`` of a magnetic model, or ``mirap 6``
    of a MIRAP-X model, which runs on a GPU alone).

    A magnetic model takes the magnetic moments of the atoms too, the column
    ``magmoms`` of the system, (N, 3) in Bohr magnetons, and also computes
    ``mforces``, minus the derivative of the energy with them. The energy
    depends on the moments as vectors and stays the same when all of them turn
    together or change sign.

    Parameters
    ----------
    path : str or os.PathLike
        The model file, plain or compressed (``.xz``, ``.gz``, ``.bz2``).
    device : {"cpu", "cuda"}, optional
        Where energies, forces and virials are computed: on the processor, or
        on a GPU with a neighbor list of its own. Default "cpu".
    precision : {"mixed", "double"}, optional
        On the GPU: single precision for the terms of each pair and the
        network, and double for the positions and for the sums of energies,
        forces and virials, or double throughout. Default "mixed" on the GPU,
        "double" on the processor, which has no other.

    Attributes
    ----------
    elements : tuple of str
        The elements of the model, in the order of the file.
    cutoff : float64
        The largest cutoff radius in Å.
    magnetic : bool
        Whether the model takes the magnetic moments of the atoms.
    moment_range : dict of str to float64, or None
        Of a magnetic model, the largest moment of each element in its training
        data in Bohr magnetons; None where the file does not tell. An element
        with 0 never had a moment there, and is refused with one.
    """

    _takes_wider_lists = True
    _concurrent = True

    def __init__(
        self,
        path: str | os.PathLike,
        *,
        device: str = "cpu",
        precision: str | None = None,
    ):
        self.device, self.precision = _gpu.resolve(device, precision)
        self.path = os.fspath(path)
        if not os.path.isfile(self.path):
            raise _MissingFile(f"no MIRAP model file {self.path}")
        self.__file = self.path
        opener = _OPENERS.get(os.path.splitext(self.path)[1].lower())
        if opener is not None:
            # the GPU part reads the file too, at its first computation, so
            # it stays as long as the calculator
            directory = tempfile.mkdtemp(prefix="mdapy-mirap-")
            weakref.finalize(self, shutil.rmtree, directory, True)
            self.__file = os.path.join(directory, "model.txt")
            try:
                with opener(self.path, "rb") as packed, open(self.__file, "wb") as f:
                    shutil.copyfileobj(packed, f)
            except (OSError, EOFError, lzma.LZMAError) as error:
                raise FileFormatError(
                    f"cannot decompress the model: {error}", self.path
                ) from None
        try:
            self.__full = _native.read_mirap(self.__file)
        except ValueError as error:
            raise FileFormatError(str(error), self.path) from None
        self.elements = tuple(self.__full.names)
        self.cutoff = float(self.__full.cutoff)
        self.magnetic = bool(self.__full.magnetic)
        self.moment_range: dict[str, float] | None = None
        if self.magnetic:
            self.implemented = PROPERTIES | {MFORCES}
            if self.__full.spin_range:
                self.moment_range = dict(
                    zip(self.elements, self.__full.spin_range, strict=True)
                )
        if self.__full.equivariant and self.device != "cuda":
            raise InvalidParameter(
                'a MIRAP-X model runs on a GPU alone: MIRAP(path, device="cuda")'
            )
        self.__experts = int(self.__full.experts)
        # how much further than its descriptor the energy of an atom reaches:
        # through each message layer, the cutoff of that layer
        self._message_reach = float(sum(self.__full.message_cutoffs))
        # the count of each element of the whole system when this calculator
        # computes parts of it (_for_parts_of); none: each system is whole
        self.__whole: np.ndarray | None = None
        # the virials of the atoms give the heat flux with at most one
        # message layer, through which they are shared as mirap's; with more
        # they only add up to the virial, as with the layers of MIRAP-X
        self._heat_flux = self.__full.messages <= 1 and not self.__full.equivariant
        # the model of the last composition: the elements kept (none: all of
        # them) and the amounts of its experts (none: without experts)
        self.__key: tuple | None = None
        self.__selected: tuple[tuple, Any] = ((), self.__full)
        self.__model = self.__full
        self.__lock = threading.Lock()
        # the model of the file in the GPU part, for every composition, once
        # read, shared with the calculators of _for_parts_of
        self.__held: list = []
        # the model of the last swaps on the GPU, of (keep, amount)
        self.__swapped: tuple[tuple, Any] | None = None
        # the model of the last changes of element on the processor, of the
        # elements kept
        self.__exchanged: tuple[tuple, Any] | None = None
        self.__nothing: tuple[tuple, Any] | None = None  # the same for _gas
        # this potential in double precision, once _in_double made it
        self.__double: MIRAP | None = None
        self.__gpu: _gpu.OnDevice | None = None
        if self.device == "cuda":
            _gpu.cuda()  # the GPU part is installed
            # built for the elements and the composition of the first system
            self.__gpu = _gpu.OnDevice(None, self.cutoff)

    def __prepared(self, system: System) -> tuple[np.ndarray, Any]:
        """The species of the atoms in the model of their elements alone, in
        the order of the file, (N,) int32, and that model, its experts
        merged for the composition of the system, or of the whole system
        that it is a part of."""
        indices = _element_indices(system, self.elements, "MIRAP")
        counts = (
            np.bincount(indices, minlength=len(self.elements))
            if self.__whole is None
            else self.__whole
        )
        present = np.flatnonzero(counts)
        if len(present) in (0, len(self.elements)):
            present = np.arange(len(self.elements))
        keep = () if len(present) == len(self.elements) else tuple(present.tolist())
        amount: tuple = ()
        if self.__experts and counts.any():  # without atoms, equal amounts
            shares = counts[present]
            amount = tuple((shares // math.gcd(*shares.tolist())).tolist())
        lookup = np.full(len(self.elements), -1, dtype=np.int32)
        lookup[present] = np.arange(len(present), dtype=np.int32)
        species = lookup[indices]
        with self.__lock:
            if (keep, amount) != self.__key:
                self.__build(keep, amount)
                self.__key = (keep, amount)
            return species, self.__model

    def __moments(self, system: System) -> np.ndarray | None:
        """The magnetic moments of the atoms, (N, 3) float64, for a magnetic
        model; none for another."""
        if not self.magnetic:
            return None
        if "magmoms" not in system.table.columns:
            raise MissingProperty(
                "a magnetic model needs the moments of the atoms: a magmoms column"
            )
        magmoms = np.ascontiguousarray(system["magmoms"], dtype=np.float64)
        if magmoms.shape != (len(system), 3) or not np.isfinite(magmoms).all():
            raise InvalidParameter(
                "magmoms must be finite vectors (N, 3) in Bohr magnetons, not "
                f"{magmoms.shape}"
            )
        if self.moment_range is not None:
            never = [e for e, most in self.moment_range.items() if most == 0.0]
            if never:
                index = _element_indices(system, self.elements, "MIRAP")
                moving = np.unique(index[magmoms.any(axis=1)])
                wrong = [e for e in never if self.elements.index(e) in moving]
                if wrong:
                    raise InvalidParameter(
                        f"the training data of this model has no moment on {wrong}: "
                        "their magmoms must be 0"
                    )
        return magmoms

    @property
    def _file_model(self) -> Any:
        """The model of the file, with all its elements and experts."""
        return self.__full

    def __of_the_gpu(self) -> Any:
        """The model of the file in the GPU part, read once."""
        if not self.__held:
            self.__held.append(_gpu.cuda().MirapFile(self.__file))
        return self.__held[0]

    def __build(self, keep: tuple, amount: tuple) -> None:
        """The model of the elements keep with its experts merged for amount,
        on the GPU or on the processor."""
        weights = [float(a) for a in amount]
        if self.__gpu is not None:
            try:
                made = _gpu.cuda().make_mirap(
                    self.__of_the_gpu(), list(keep), weights, self.precision
                )
            except ValueError as error:  # too large for the GPU
                raise InvalidParameter(str(error)) from None
            self.__gpu.potential = made
            return
        if self.__selected[0] != keep:
            model = (
                _native.select_mirap_types(self.__full, list(keep))
                if keep
                else self.__full
            )
            self.__selected = (keep, model)
        model = self.__selected[1]
        if weights:
            model = _native.merge_mirap_experts(model, weights)[0]
        self.__model = model

    def _species(self, system: System) -> np.ndarray:
        """The index of each atom in the model of the elements of the system,
        (N,) int32; on the GPU, that model is built for the system."""
        return self.__prepared(system)[0]

    @property
    def _no_swaps(self) -> str | None:
        """Why the Monte Carlo of swaps does not take this model, or None."""
        if self.magnetic:
            return "swaps do not take a magnetic MIRAP model"
        if self.__full.messages:
            return "swaps need a MIRAP model without message layers"
        return None

    @property
    def _no_element_changes(self) -> str | None:
        """Why changes of element do not take this model, or None."""
        if self.magnetic:
            return "changes of element do not take a magnetic MIRAP model"
        if self.__full.messages:
            return "changes of element need a MIRAP model without message layers"
        if self.__experts:
            return (
                "changes of element do not take a MIRAP model with experts, "
                "whose energy depends on the composition of the whole system: train "
                "one with mole_experts = false"
            )
        return None

    def _element_changes(
        self,
        system: System,
        neighbors: NeighborList,
        elements: tuple[str, str],
        atoms: np.ndarray,
    ) -> np.ndarray:
        """The changes of the energy by virtual changes of element, as of EAM."""
        species, pair, keep = self.__with_elements(system, elements)
        to = _exchanged(species, pair, atoms)
        if self.__gpu is not None:
            given = {
                "chain": self._swap_chain_on_device(keep, (), [], 0, precision="double")
            }
        else:
            given = {"model": self.__changing(keep)}
        return _single_changes(system, species, neighbors, atoms, to, **given)

    def __with_elements(
        self, system: System, names: tuple[str, ...]
    ) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...]]:
        """For changes of element: the species of the atoms, (N,) int32, and those
        of the names in a model of the elements of the system and of the names,
        and which elements it keeps. A model of their own, as the dynamics may
        hold that of the system alone, whose indices differ; and of the names
        whether they have atoms or not, so that its cutoff does not depend on it."""
        wanted = _indices_of(names, self.elements)
        indices = _element_indices(system, self.elements, "MIRAP")
        kept = np.union1d(indices, wanted)
        keep = () if len(kept) == len(self.elements) else tuple(kept.tolist())
        species = np.searchsorted(kept, indices).astype(np.int32)
        return species, tuple(np.searchsorted(kept, wanted).tolist()), keep

    def __changing(self, keep: tuple[int, ...]) -> Any:
        """The model of the processor of the elements keep, for changes of
        element."""
        with self.__lock:
            if self.__exchanged is None or self.__exchanged[0] != keep:
                model = (
                    _native.select_mirap_types(self.__full, list(keep))
                    if keep
                    else self.__full
                )
                self.__exchanged = (keep, model)
            return self.__exchanged[1]

    def _change_chain(
        self,
        system: System,
        neighbors: NeighborList,
        names: tuple[str, ...],
        mask: np.ndarray | None,
        seed: int,
    ) -> Any:
        """The Monte Carlo of changes of element, as that of EAM."""
        species, indices, keep = self.__with_elements(system, names)
        if self.__gpu is None:
            given = {"model": self.__changing(keep)}
        else:
            given = {"chain": self._change_chain_on_device(names, seed, keep)}
        return _changes_of(system, species, neighbors, indices, mask, seed, **given)

    def _change_chain_on_device(
        self, names: tuple[str, ...], seed: int, keep: tuple = ()
    ) -> _gpu.Changes:
        """The same on the GPU, as that of EAM, in the precision of the
        potential."""
        wanted = _indices_of(names, self.elements)
        if keep:
            wanted = tuple(np.searchsorted(keep, wanted).tolist())
        return _gpu.Changes(self._swap_chain_on_device(keep, (), [], seed), wanted)

    def _change_species(
        self, system: System, names: tuple[str, ...]
    ) -> tuple[np.ndarray, tuple]:
        """As that of EAM: the model is of the elements of the system and of the
        names."""
        species, _, keep = self.__with_elements(system, names)
        return species, keep

    def _gas(self, system: System, element: str) -> _Gas:
        """This potential for atoms that come and go, as that of EAM: of the
        elements of the system and of this one."""
        species, (gas,), keep = self.__with_elements(system, (element,))
        model = self.__changing(keep)
        cutoff, count = float(model.cutoff), len(keep) or len(self.elements)
        if self.__gpu is not None:

            def on_device(seed: int) -> Any:
                return self._swap_chain_on_device(keep, (), [], seed, nothing=True)

            return _Gas(species, gas, count, None, cutoff, on_device, keep)
        with self.__lock:
            if self.__nothing is None or self.__nothing[0] != keep:
                self.__nothing = (keep, _native.with_nothing(model))
            return _Gas(
                species,
                gas,
                count,
                self.__nothing[1],
                cutoff,
            )

    def _swap_chain(
        self,
        system: System,
        neighbors: NeighborList,
        pairs: list[tuple[int, int]],
        mask: np.ndarray | None,
        seed: int,
        max_distance: float = 0.0,
    ) -> Any:
        """The Monte Carlo of swaps, as that of EAM."""
        species, model = self.__prepared(system)
        place = (
            species,
            np.ascontiguousarray(system["positions"]),
            np.ascontiguousarray(system.box.matrix),
        )
        with neighbors._reading():
            rows = (neighbors.offsets, neighbors.j, neighbors.shifts)
            if self.__gpu is None:
                return _native.SwapChain(
                    model, *place, *rows, pairs, mask, seed, max_distance
                )
            chain = self._swap_chain_on_device(
                *self._swap_model, pairs, seed, max_distance
            )
            chain.place(*place, *rows, mask)
            return chain

    @property
    def _swap_model(self) -> tuple:
        """The elements and their amounts that the model was last built for, for
        _swap_chain_on_device."""
        return self.__key

    def _swap_chain_on_device(
        self,
        keep: tuple,
        amount: tuple,
        pairs: list[tuple[int, int]],
        seed: int,
        max_distance: float = 0.0,
        precision: str | None = None,
        nothing: bool = False,
    ) -> Any:
        """The same on the GPU, as that of EAM, with the model of _swap_model; in the
        precision of the potential for None."""
        cuda, held = _gpu.cuda(), self.__swapped
        if held is None or held[0] != (keep, amount):
            model = cuda.SwapMirap(
                self.__of_the_gpu(), list(keep), [float(a) for a in amount]
            )
            self.__swapped = held = ((keep, amount), model)
        return cuda.SwapChain(
            held[1],
            pairs,
            seed,
            max_distance,
            precision or self.precision,
            nothing=nothing,
        )

    @property
    def _on_device(self) -> _gpu.OnDevice | None:
        """The potential on the GPU, for its molecular dynamics there; it
        holds the model of a system once _species has seen it."""
        return self.__gpu

    @property
    def _by_composition(self) -> bool:
        """Whether the energy of an atom depends on the composition of the
        whole system, by which the experts of the model are merged."""
        return self.__experts > 0

    def _for_parts_of(self, whole: Any) -> "MIRAP":
        """This potential for the parts of a system, its System or table
        whole, that processes compute, a brick of atoms with its ghosts each:
        the model of the elements of the whole system, its experts merged for
        the composition of the whole, whatever the part holds, as one process
        computes it."""
        part = self.__another()
        part.__whole = np.bincount(
            _element_indices(whole, self.elements, "MIRAP"),
            minlength=len(self.elements),
        )
        # the model of the GPU may still have to be read from the file of
        # this one, which goes with it
        part.__origin = self
        return part

    def __another(self) -> "MIRAP":
        """This potential with a model of its own to build."""
        other = copy.copy(self)
        other.__key = other.__double = None
        other.__lock = threading.Lock()
        if self.__gpu is not None:
            other.__gpu = _gpu.OnDevice(None, self.cutoff)
        return other

    def _in_double(self) -> "MIRAP":
        if self.precision == "double":
            return self
        if self.__double is None:
            # read before the file of this one can go, which the other shares
            self.__of_the_gpu()
            double = self.__another()
            double.precision = "double"
            self.__double = double
        return self.__double

    def compute(
        self,
        system: System,
        properties: Iterable[str] = ("energy", "forces"),
        *,
        neighbors: NeighborList | None = None,
        progress: Any = None,
        cancel: Any = None,
    ) -> CalculatorResult:
        return self.__computed(system, properties, neighbors, progress, cancel)

    def _compute_owned(
        self,
        system: System,
        properties: Iterable[str],
        owned: int,
        neighbors: NeighborList | None,
    ) -> CalculatorResult:
        """What compute gives of the atoms of a process and the ghosts after
        them, on the processor, but as virial the part of the first owned atoms,
        which sums over the processes to that of the whole system. The virials
        of the atoms, when not asked for, are not needed for it."""
        return self.__computed(system, properties, neighbors, None, None, owned)

    def __computed(
        self,
        system: System,
        properties: Iterable[str],
        neighbors: NeighborList | None,
        progress: Any,
        cancel: Any,
        owned: int | None = None,
    ) -> CalculatorResult:
        wanted = self._check_properties(properties)
        species, model = self.__prepared(system)
        moments = self.__moments(system)
        if self.__gpu is not None:  # with a neighbor list of its own on the GPU
            return self.__gpu.compute(system, species, wanted, moments=moments)
        neighbors = _given_or_built(system, self.cutoff, neighbors)
        virial = bool({"virial", "atomic_virials"} & wanted)
        # with message layers the virials of the atoms take more than their sum,
        # and are given only when asked for
        atomic = "atomic_virials" in wanted or not self.__full.messages
        with neighbors._reading():
            energies, forces, virials, *fields = _native.compute_mirap(
                model,
                species,
                np.ascontiguousarray(system["positions"]),
                np.ascontiguousarray(system.box.matrix),
                neighbors.offsets,
                neighbors.j,
                neighbors.shifts,
                virial,
                progress,
                _native_token(cancel),
                neighbors._reverse(),
                moments,
                atomic=atomic,
                owned=owned,
            )
        if virials is None or not atomic:
            total, virials = virials, None
        else:
            total = virials[:owned].sum(axis=0)
        return CalculatorResult(
            energy=float(energies.sum()),
            atomic_energies=energies,
            forces=forces,
            virial=total,
            atomic_virials=virials,
            volume=system.box.volume,
            mforces=fields[0] if MFORCES in wanted else None,
        )

    def descriptors(
        self,
        system: System,
        *,
        neighbors: NeighborList | None = None,
        progress: Any = None,
        cancel: Any = None,
    ) -> np.ndarray:
        """The descriptors of each atom, the input of the fitting net.

        Parameters
        ----------
        system : System
            The atoms, with an ``element`` column, and ``magmoms`` for a
            magnetic model.
        neighbors : NeighborList, optional
            A neighbor list of this system with at least ``cutoff``.

        Returns
        -------
        numpy.ndarray
            (N, D) float64 descriptors: the scaled invariants of each atom, then
            the features of each message layer.
        """
        if self.__full.equivariant:
            raise InvalidParameter("a MIRAP-X model gives no descriptors")
        species = _element_indices(system, self.elements, "MIRAP")
        moments = self.__moments(system)
        neighbors = _given_or_built(system, self.cutoff, neighbors)
        with neighbors._reading():
            return _native.mirap_descriptors(
                self.__full,
                species,
                np.ascontiguousarray(system["positions"]),
                np.ascontiguousarray(system.box.matrix),
                neighbors.offsets,
                neighbors.j,
                neighbors.shifts,
                progress,
                _native_token(cancel),
                moments,
            )

    def __repr__(self) -> str:
        return (
            f"MIRAP({self.path!r}, elements={self.elements}, cutoff={self.cutoff}"
            + (
                f", device='cuda', precision={self.precision!r})"
                if self.device == "cuda"
                else ")"
            )
        )
