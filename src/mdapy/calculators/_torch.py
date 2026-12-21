# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Potentials of PyTorch: a model compiled ahead of time by AOTInductor, a
``.pt2`` package, or a ``torch.nn.Module``, that computes the energies of the
atoms and their gradient with the vectors of the pairs."""

import os
import threading
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from mdapy.calculators._base import Calculator, CalculatorResult, _element_indices
from mdapy.core.system import System
from mdapy.core.threads import get_num_threads
from mdapy.elements import SYMBOLS
from mdapy.errors import FileFormatError, InvalidParameter
from mdapy.neighbor import NeighborList
from mdapy.neighbor._neighbor_list import _given_or_built

#: The dtypes a model may compute in, by the name in its metadata.
_DTYPES = ("float32", "float64")


def _torch() -> Any:
    try:
        import torch
    except ImportError:
        raise ImportError(
            "the Torch calculator needs PyTorch: pip install mdapy[torch], or "
            "PyTorch for your GPU from https://pytorch.org"
        ) from None
    return torch


class Torch(Calculator):
    """A machine-learning potential of PyTorch, compiled ahead of time by
    AOTInductor into a ``.pt2`` package, or a ``torch.nn.Module``.

    The model computes the energies of the atoms from the pairs of atoms
    within its cutoff::

        energies, gradient = model(rij, i, j, types)

    with ``rij`` (P, 3) the vectors from atom ``i`` to atom ``j`` in Å, in the
    dtype of the model, ``i`` and ``j`` (P,) int64, every pair both ways, and
    ``types`` (N,) int64 the index of the element of each atom in
    ``elements``; ``energies`` (N,) in eV and ``gradient`` (P, 3) the
    derivative of their sum with ``rij`` in eV/Å. The forces are
    F_i = sum g_ij - sum g_ji and the virial -sum rij (x) g_ij; half of the
    virial of each pair goes to each of its atoms.

    A package holds what the calculator needs in its metadata
    (``inductor_configs={"aot_inductor.metadata": {...}}`` of
    ``torch._inductor.aoti_compile_and_package``), all strings: ``elements``,
    the symbols separated by spaces; ``cutoff`` in Å; optionally ``reach``,
    in Å, how far the energy of an atom reaches through message layers (by
    default the cutoff), and ``dtype``, ``float32`` or ``float64`` (by
    default). It runs on the device it was compiled for. A module holds them
    as attributes of the same names, or they are given.

    Parameters
    ----------
    model : str, os.PathLike or torch.nn.Module
        The ``.pt2`` package, or the module.
    elements : sequence of str, optional
        The elements of the types of the model, in their order, in place of
        those of the model.
    cutoff : float64, optional
        The cutoff of the model in Å, in place of its own.
    reach : float64, optional
        How far the energy of an atom depends on others, in Å, at least the
        cutoff: the cutoff and those of the message layers. By default that
        of the model, or the cutoff.
    dtype : {"float32", "float64"}, optional
        The dtype of ``rij`` and of the results of the model, in place of its
        own.
    device : str, optional
        Of a module, where it computes: ``"cpu"`` (by default) or
        ``"cuda"``. A package computes where it was compiled for, which it
        must be if given.

    Attributes
    ----------
    elements : tuple of str
        The elements of the model.
    cutoff : float64
        The cutoff in Å.
    reach : float64
        How far the energy of an atom reaches, in Å.
    dtype : str
        ``"float32"`` or ``"float64"``.
    """

    _takes_wider_lists = True

    def __init__(
        self,
        model: Any,
        *,
        elements: Sequence[str] | None = None,
        cutoff: float | None = None,
        reach: float | None = None,
        dtype: str | None = None,
        device: str | None = None,
    ):
        torch = _torch()
        if isinstance(model, (str, os.PathLike)):
            self.path: str | None = os.fspath(model)
            if not os.path.isfile(self.path):
                raise FileNotFoundError(f"no model file {self.path}")
            try:
                loaded = torch._inductor.aoti_load_package(self.path)
                metadata = dict(loaded.get_metadata())
            except Exception as error:  # noqa: BLE001, any reason it does not load
                raise FileFormatError(
                    f"not a package of AOTInductor: {error}", self.path
                ) from None
            own = metadata.pop("AOTI_DEVICE_KEY", "cpu")
            if device is not None and device != own:
                raise InvalidParameter(
                    f"the package was compiled for {own!r}, not {device!r}"
                )
            device = own
        elif isinstance(model, torch.nn.Module):
            self.path = None
            loaded = model
            metadata = {
                name: getattr(model, name)
                for name in ("elements", "cutoff", "reach", "dtype")
                if getattr(model, name, None) is not None
            }
            device = "cpu" if device is None else device
        else:
            raise InvalidParameter(
                "model must be the path of a .pt2 package or a torch.nn.Module, "
                f"not {type(model).__name__}"
            )
        given = {"elements": elements, "cutoff": cutoff, "reach": reach, "dtype": dtype}
        metadata.update({k: v for k, v in given.items() if v is not None})
        self.elements, self.cutoff, self.reach, self.dtype = self.__read(metadata)
        if device not in ("cpu", "cuda"):
            raise InvalidParameter(f'device must be "cpu" or "cuda", not {device!r}')
        if device == "cuda" and not torch.cuda.is_available():
            raise InvalidParameter("PyTorch finds no GPU")
        self.device = device
        self.precision = "double" if self.dtype == "float64" else "mixed"
        if isinstance(loaded, torch.nn.Module):
            loaded = loaded.to(device)
        self.__model = loaded
        self.__device = torch.device(device)
        self.__dtype = getattr(torch, self.dtype)
        # how much further than its cutoff the energy of an atom reaches, for
        # the ghosts of each process (simulation/_domain.py)
        self._message_reach = self.reach - self.cutoff
        # the pairs of the last neighbor list on the device, by thread: the
        # processes of the tests are threads that share the calculator
        self.__kept = threading.local()
        self.__follow_threads(torch)

    def __follow_threads(self, torch: Any) -> None:
        """On the processor, PyTorch takes MDAPY's number of threads."""
        if self.device == "cpu" and torch.get_num_threads() != get_num_threads():
            torch.set_num_threads(get_num_threads())

    @staticmethod
    def __read(metadata: dict) -> tuple[tuple[str, ...], float, float, str]:
        """The elements, cutoff, reach and dtype of the metadata of a model."""
        missing = [k for k in ("elements", "cutoff") if k not in metadata]
        if missing:
            raise InvalidParameter(
                f"the model does not give {missing}: give them as parameters"
            )
        elements = metadata["elements"]
        if isinstance(elements, str):
            elements = elements.split()
        elements = tuple(str(e) for e in elements)
        unknown = [e for e in elements if e not in SYMBOLS]
        if not elements or unknown or len(set(elements)) != len(elements):
            raise InvalidParameter(
                f"the elements of the model must be distinct symbols, not {elements}"
            )
        try:
            cutoff = float(metadata["cutoff"])
            reach = float(metadata.get("reach", cutoff))
        except (TypeError, ValueError):
            raise InvalidParameter(
                "the cutoff and the reach of the model must be numbers"
            ) from None
        if not 0.0 < cutoff < np.inf:
            raise InvalidParameter(f"the cutoff must be positive, not {cutoff}")
        if not cutoff <= reach < np.inf:
            raise InvalidParameter(
                f"the reach must be at least the cutoff {cutoff}, not {reach}"
            )
        dtype = str(metadata.get("dtype", "float64")).replace("torch.", "")
        if dtype not in _DTYPES:
            raise InvalidParameter(
                f'the dtype of the model must be "float32" or "float64", not {dtype!r}'
            )
        return elements, cutoff, reach, dtype

    def __pairs(self, neighbors: NeighborList, matrix: np.ndarray) -> tuple:
        """The first and second atoms of the pairs and the vectors of the
        images of the second, (P,) int64 and (P, 3) float64 on the device:
        those of the last list as they were, while the list keeps its pairs
        and the box stays (the dynamics gives the same list with the atoms
        moved until it builds another)."""
        torch = _torch()
        key = (neighbors._sorted, matrix.tobytes())
        kept = getattr(self.__kept, "pairs", None)
        if (
            kept is not None
            and kept[0] is neighbors.j
            and kept[1] is neighbors.shifts
            and kept[2] == key
        ):
            return kept[3]
        with neighbors._reading():
            i = torch.as_tensor(neighbors.i.astype(np.int64), device=self.__device)
            j = torch.as_tensor(neighbors.j.astype(np.int64), device=self.__device)
            images = torch.as_tensor(
                neighbors.shifts.astype(np.float64) @ matrix, device=self.__device
            )
            self.__kept.pairs = (neighbors.j, neighbors.shifts, key, (i, j, images))
        return i, j, images

    def compute(
        self,
        system: System,
        properties: Iterable[str] = ("energy", "forces"),
        *,
        neighbors: NeighborList | None = None,
    ) -> CalculatorResult:
        torch = _torch()
        self.__follow_threads(torch)
        wanted = self._check_properties(properties)
        types = _element_indices(system, self.elements, "Torch")
        neighbors = _given_or_built(system, self.cutoff, neighbors)
        n = len(system)
        virial = bool({"virial", "atomic_virials"} & wanted)
        matrix = np.ascontiguousarray(system.box.matrix, dtype=np.float64)
        i, j, images = self.__pairs(neighbors, matrix)
        device = self.__device
        # a copy: the positions of a system are read-only
        x = torch.tensor(
            np.asarray(system["positions"], dtype=np.float64), device=device
        )
        rij = x[j] - x[i] + images
        if neighbors.cutoff > self.cutoff:
            # the pairs of a wider list, of the dynamics with its skin
            near = torch.nonzero((rij * rij).sum(dim=1) < self.cutoff**2).squeeze(1)
            i, j, rij = i[near], j[near], rij[near]
        t = torch.as_tensor(types.astype(np.int64), device=device)
        if n:
            energies, gradient = self.__model(
                rij.to(self.__dtype).contiguous(), i, j, t
            )
            energies = energies.detach().to(torch.float64)
            gradient = gradient.detach().to(torch.float64)
        else:  # a model of torch need not take no atoms
            energies = torch.zeros(0, dtype=torch.float64, device=device)
            gradient = torch.zeros((0, 3), dtype=torch.float64, device=device)
        if energies.shape != (n,) or gradient.shape != rij.shape:
            raise InvalidParameter(
                f"the model gave energies of shape {tuple(energies.shape)} and a "
                f"gradient of shape {tuple(gradient.shape)} for {n} atoms and "
                f"{len(rij)} pairs"
            )
        forces = torch.zeros((n, 3), dtype=torch.float64, device=device)
        forces.index_add_(0, i, gradient).index_add_(0, j, -gradient)
        atomic = None
        if virial:
            # [a][b] = -r_a g_b of each pair, half to each of its atoms
            half = -0.5 * rij.unsqueeze(2) * gradient.unsqueeze(1)
            atomic = torch.zeros((n, 3, 3), dtype=torch.float64, device=device)
            atomic.index_add_(0, i, half).index_add_(0, j, half)
            atomic = atomic.cpu().numpy()
        energies = energies.cpu().numpy()
        return CalculatorResult(
            energy=float(energies.sum()),
            atomic_energies=energies,
            forces=forces.cpu().numpy(),
            virial=None if atomic is None else atomic.sum(axis=0),
            atomic_virials=atomic,
            volume=system.box.volume,
        )

    def _gpu_heading(self) -> str:
        """The GPU of the model, its memory and compute capability, for the
        heading of a log."""
        found = _torch().cuda.get_device_properties(self.__device)
        return (
            f"{found.name}, {found.total_memory / 2**30:.1f} GB, compute capability "
            f"{found.major}.{found.minor}, {found.multi_processor_count} "
            "multiprocessors"
        )

    def __repr__(self) -> str:
        model = repr(self.path) if self.path is not None else "<module>"
        return (
            f"Torch({model}, elements={self.elements}, cutoff={self.cutoff}, "
            f"reach={self.reach}, dtype={self.dtype!r}, device={self.device!r})"
        )
