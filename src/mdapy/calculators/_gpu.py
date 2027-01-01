# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Calculators on a GPU, NVIDIA's with CUDA or AMD's with HIP: the potential
on the device, with the atoms and the neighbor list of its last computation
kept there."""

import functools
import importlib
import os
import platform
import threading
import warnings
from collections.abc import Set
from typing import Any, Callable

import numpy as np

from mdapy.calculators._base import MFORCES, CalculatorResult
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import InvalidParameter

DEVICES = ("cpu", "cuda")
PRECISIONS = ("mixed", "double")
# the skin of the neighbor list kept on the device, in Å
SKIN = 1.0


_NO_GPU_PART = (
    "this MDAPY has no GPU part: for an NVIDIA GPU on Windows x86-64 or Linux "
    'x86-64/ARM, pip install "mdapy[cuda12]"; for an AMD GPU on Linux x86-64 with '
    'ROCm 6, pip install "mdapy[rocm6]"; elsewhere, build MDAPY with the CUDA toolkit '
    "or ROCm, pip install mdapy --no-binary mdapy with -Ccmake.define.MDAPY_CUDA=ON or "
    "-Ccmake.define.MDAPY_HIP=ON"
)

# the packages of the GPU part: the name pip knows, and the module in each
PACKAGES = {"mdapy-cuda12": "_cuda", "mdapy-rocm6": "_hip"}


def _built_in() -> Any:
    """The GPU part built with MDAPY: mdapy._cuda with the CUDA toolkit, or
    mdapy._hip with ROCm; None without either."""
    try:
        from mdapy import _cuda

        return _cuda
    except ImportError:
        pass
    try:
        from mdapy import _hip

        return _hip
    except ImportError:
        return None


def module() -> Any:
    """The GPU part: mdapy._cuda or mdapy._hip of an MDAPY built with the
    CUDA toolkit or with ROCm, or that of the package mdapy-cuda12 or
    mdapy-rocm6 at the version of MDAPY, of the two the first that sees a
    device; None without any."""
    found = _built_in()
    if found is not None:
        return found
    import mdapy

    parts = []
    for name, part in PACKAGES.items():
        try:
            package = importlib.import_module(name.replace("-", "_"))
        except ImportError:
            continue
        if package.__version__ != mdapy.__version__:
            raise InvalidParameter(
                f"{name} {package.__version__} is not the GPU part of MDAPY "
                f'{mdapy.__version__}: pip install --upgrade "mdapy[{name[6:]}]"'
            )
        parts.append(importlib.import_module(f"{package.__name__}.{part}"))
    if len(parts) > 1:
        for part in parts:
            if part.device_count() > 0:
                return part
    return parts[0] if parts else None


def _local_rank() -> int | None:
    """The rank of this process among those of MPI on its node, as mpirun or
    srun give it; None outside MPI."""
    for name in (
        "OMPI_COMM_WORLD_LOCAL_RANK",
        "MPI_LOCALRANKID",
        "MV2_COMM_WORLD_LOCAL_RANK",
        "SLURM_LOCALID",
    ):
        value = os.environ.get(name)
        if value is not None:
            try:
                return int(value)
            except ValueError:
                continue
    return None


_chosen: list = []  # whether the device of this process was chosen


def cuda() -> Any:
    """The GPU part, with a device to run on: under MPI, the device of this
    process among those of its node, by its rank there, chosen before the
    first allocation."""
    found = module()
    if found is None:
        raise InvalidParameter(_NO_GPU_PART)
    try:
        found.device_name()
        if not _chosen:
            _chosen.append(True)
            rank, count = _local_rank(), int(found.device_count())
            if rank is not None and count > 1:
                found.use_device(rank % count)
    except RuntimeError as error:
        raise InvalidParameter(str(error)) from None
    return found


def _on_node() -> int:
    """The GPUs there are on this node for the processes of the run, as far as
    one can tell: those this process sees, or those Slurm gave the job step
    there, more when it hides some from the process."""
    given = os.environ.get("SLURM_GPUS_ON_NODE", "")
    count = int(cuda().device_count())
    return max(count, int(given)) if given.isdecimal() else count


def warn_if_shared(comm: Any) -> None:
    """Warns, on the first process of comm, when processes of a node compute
    on the same GPU while others there are idle. More processes than GPUs
    share them on purpose. Every process of comm calls it."""
    mine = (platform.node(), cuda().device_properties()["uuid"], _on_node())
    nodes: dict[str, list] = {}
    for rank, (node, uuid, count) in enumerate(comm.allgather(mine)):
        nodes.setdefault(node, []).append((rank, uuid, count))
    if comm.Get_rank() != 0:
        return
    for held in nodes.values():
        used = len({uuid for _, uuid, _ in held})
        there = max(count for _, _, count in held)
        wanted = min(len(held), there)
        if used >= wanted:
            continue
        ranks: dict[str, list[str]] = {}
        for rank, uuid, _ in held:
            ranks.setdefault(uuid, []).append(str(rank))
        shared = "; ".join(
            f"{', '.join(r)} on {uuid}" for uuid, r in ranks.items() if len(r) > 1
        )
        warnings.warn(
            f"{len(held)} processes of a node compute on {used} of its {there} GPUs and "
            f"share their time and memory: processes {shared}. Each process takes one "
            "of the GPUs it sees by its rank on the node. With Slurm, start them by "
            f"srun --ntasks-per-node={len(held)} --gpus-per-node={wanted}, without "
            "--gpu-bind=none, which can hide GPUs from them",
            UserWarning,
            stacklevel=2,
        )
        return  # the other nodes were started alike


def share(comm: Any, calculator: Any) -> None:
    """Before a run of calculator that the processes of comm share: warns as
    warn_if_shared, and divides the memory of each GPU evenly among those that
    compute on it, for what a potential may keep there to save time (MIRAP-X).
    Every process of comm calls it."""
    warn_if_shared(comm)
    part = cuda()
    on = getattr(calculator, "_on_device", None)
    if on is not None and on.potential is not None:
        on.potential.release_kept()  # of an earlier run
    here = (platform.node(), part.device_properties()["uuid"])
    comm.Barrier()  # nothing is taken or given back from here to the end
    memory = part.device_memory()
    mine = [
        (free, held)
        for where, free, held in comm.allgather((here, memory["free"], memory["held"]))
        if where == here
    ]
    part.share_memory(
        min(free for free, _ in mine), sum(held for _, held in mine), len(mine)
    )


def alone() -> None:
    """Before a run of this process alone: it has its GPU for itself again."""
    cuda().share_memory(0, 0, 1)


def advised(compute: Callable) -> Callable:
    """A computation of atoms on the device whose MemoryError, when the device
    has too little, says what takes less. The device tells only what was asked
    for and what is free, for others allocate there too, with advice of their
    own."""

    @functools.wraps(compute)
    def wrapped(*args: Any, **options: Any) -> Any:
        try:
            return compute(*args, **options)
        except MemoryError as error:
            if not str(error).startswith("the GPU ran out of memory"):
                raise  # of the host
            raise MemoryError(
                f"{error}. Fewer atoms on the GPU take less, by a smaller system or "
                "molecular dynamics on more GPUs, and so does the mixed precision"
            ) from None

    return wrapped


def resolve(device: str, precision: str | None) -> tuple[str, str]:
    """The device and the precision of a calculator: by default double on
    the processor, mixed on the GPU."""
    if device not in DEVICES:
        raise InvalidParameter(f"device must be one of {DEVICES}, not {device!r}")
    if precision is None:
        precision = "mixed" if device == "cuda" else "double"
    if precision not in PRECISIONS:
        raise InvalidParameter(
            f"precision must be one of {PRECISIONS}, not {precision!r}"
        )
    if device == "cpu" and precision != "double":
        raise InvalidParameter("the processor computes in double precision only")
    return device, precision


def box_arguments(box: Box) -> tuple[np.ndarray, np.ndarray, tuple[bool, bool, bool]]:
    pbc = tuple(bool(p) for p in box.pbc)
    return (
        np.ascontiguousarray(box.matrix, dtype=np.float64),
        np.ascontiguousarray(box.origin, dtype=np.float64),
        pbc,  # type: ignore[return-value]
    )


def copies_for(box: Box, reach: float) -> tuple[int, int, int]:
    """The copies of the box along each vector that make it thicker than
    reach along every periodic direction, 1 where it already is. A
    billionth to spare, as the device computes the thickness in its own way."""
    thickness = box.thickness
    reach = reach * (1.0 + 1e-9)
    return tuple(  # type: ignore[return-value]
        int(np.floor(reach / thickness[k])) + 1
        if box.pbc[k] and thickness[k] <= reach
        else 1
        for k in range(3)
    )


def _of_nothing(system: System, wanted: Set[str]) -> CalculatorResult:
    """What wanted names of a system without atoms."""

    def none(name: str, *shape: int) -> np.ndarray | None:
        return np.zeros(shape) if name in wanted else None

    return CalculatorResult(
        energy=0.0 if "energy" in wanted else None,
        atomic_energies=none("atomic_energies", 0),
        forces=none("forces", 0, 3),
        virial=none("virial", 3, 3),
        atomic_virials=none("atomic_virials", 0, 3, 3),
        volume=system.box.volume,
        mforces=none(MFORCES, 0, 3),
    )


class OnDevice:
    """A potential of mdapy._cuda, and the atoms and the neighbor list of its
    last computation, used again while the number of atoms stays. A box
    thinner than the cutoff and the skin along a periodic direction is
    computed as the supercell of the fewest copies thicker than them, its
    results folded back onto the atoms of the box."""

    def __init__(
        self,
        potential: Any,
        cutoff: float,
        make: Callable[[str], Any] | None = None,
    ):
        """make: of what the potential is made in a precision, for a second one
        in double precision."""
        self.potential = potential
        self.cutoff = float(cutoff)
        self.make = make
        self.__atoms: Any = None
        self.__neighbors: Any = None
        self.__lock = threading.Lock()

    @advised
    def compute(
        self,
        system: System,
        species: np.ndarray,
        wanted: Set[str],
        heat: bool = False,
        moments: np.ndarray | None = None,
    ) -> CalculatorResult:
        """What wanted names; heat: the atomic energies and virials of the
        heat flux, of the potential's compute_heat; moments: the magnetic
        moments of the atoms, (N, 3) in Bohr magnetons, for a potential of
        them."""
        module = cuda()
        if len(system) == 0:  # as on the processor: a process of MPI may hold none
            return _of_nothing(system, wanted)
        positions = np.ascontiguousarray(system["positions"], dtype=np.float64)
        species = np.ascontiguousarray(species, dtype=np.int32)
        h, lo, pbc = box_arguments(system.box)
        copies = copies_for(system.box, self.cutoff + SKIN)
        count = copies[0] * copies[1] * copies[2]
        if count > 1:  # the copies one after the other, the box first
            shifts = np.indices(copies).reshape(3, -1).T @ h
            positions = (shifts[:, None, :] + positions[None, :, :]).reshape(-1, 3)
            species = np.tile(species, count)
            if moments is not None:
                moments = np.tile(moments, (count, 1))
            h = np.ascontiguousarray(h * np.array(copies, dtype=np.float64)[:, None])

        def folded(values: np.ndarray) -> np.ndarray:
            """The mean of the copies of each atom of the box."""
            if count == 1:
                return values
            return values.reshape(count, -1, *values.shape[1:]).mean(axis=0)

        n = len(positions)
        with self.__lock:
            if self.__atoms is None or self.__atoms.size != n:
                self.__atoms = module.Atoms(n)
                self.__neighbors = module.Neighbors(self.cutoff, SKIN)
            atoms, neighbors = self.__atoms, self.__neighbors
            atoms.set_species(species)
            atoms.set_positions(positions)
            try:
                neighbors.update(atoms, h, lo, pbc)
            except ValueError as error:
                raise InvalidParameter(str(error)) from None
            if moments is not None:
                sizes = np.linalg.norm(moments, axis=1)
                directions = np.zeros_like(moments)
                np.divide(
                    moments, sizes[:, None], out=directions, where=sizes[:, None] > 0.0
                )
                # a rate for each: the field on every atom, with a moment or not
                atoms.set_spins(directions, sizes, np.ones(n))
            energy = bool({"energy", "atomic_energies"} & wanted)
            atomic = bool({"atomic_energies", "atomic_virials"} & wanted)
            virial = bool({"virial", "atomic_virials"} & wanted)
            if heat:
                self.potential.compute_heat(atoms, neighbors, h, lo, pbc)
            else:
                self.potential.compute(
                    atoms, neighbors, h, lo, pbc, energy, virial, atomic
                )
            fields = moments is not None and MFORCES in wanted
            if fields:
                self.potential.fields(atoms, neighbors, h, lo, pbc)
            result = CalculatorResult(
                energy=atoms.total_energy() / count if "energy" in wanted else None,
                atomic_energies=folded(atoms.energies())
                if "atomic_energies" in wanted
                else None,
                forces=folded(atoms.forces()) if "forces" in wanted else None,
                virial=atoms.total_virial() / count if "virial" in wanted else None,
                atomic_virials=folded(atoms.virials())
                if "atomic_virials" in wanted
                else None,
                volume=system.box.volume,
                mforces=folded(atoms.spin_fields()) if fields else None,
            )
            # (the copies have waited for the device)
            self.potential.check()
            return result


class Changes:
    """The Monte Carlo of changes of element on the GPU, with the interface of the
    native ChangeChain, from a chain of swaps without pairs of the potential,
    which holds the atoms and computes the energies, between the species
    indices."""

    def __init__(self, chain: Any, indices: tuple[int, ...]):
        self.__chain = chain
        self.__changes = cuda().ChangeChain(chain, list(indices))
        self.energy = chain.energy
        self.run = self.__changes.run

    def place(self, species: np.ndarray, *rest: Any) -> None:
        """The atoms and their pairs as SwapChain.place takes them, of a list of
        the host."""
        self.__chain.place(species, *rest)
        self.__changes.start(species, rest[-1])

    def place_atoms(
        self,
        atoms: Any,
        neighbors: Any,
        box: tuple,
        species: np.ndarray,
        mask: np.ndarray | None,
    ) -> None:
        """The atoms and the list of the dynamics on the GPU, the species those
        of this chain, which may differ from those of the dynamics."""
        self.__chain.place_atoms(atoms, neighbors, *box, species, mask)
        self.__changes.start(species, mask)

    @property
    def size(self) -> int:
        return self.__changes.size

    @size.setter
    def size(self, size: int) -> None:
        self.__changes.size = size

    @property
    def numbers(self) -> np.ndarray:
        return self.__changes.numbers

    @property
    def members(self) -> np.ndarray:
        return self.__changes.members
