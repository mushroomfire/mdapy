# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The atoms of MDAPY's dynamics on a GPU, NVIDIA's or AMD's: positions, velocities and
forces held on the device, where mdapy._cuda does the steps of the
integrator on every atom; each step copies back only the few numbers the
thermostats and the barostat need, and the atoms come back when asked.
Under MPI a subclass holds the atoms of one process on its GPU, with its
ghosts (simulation/_domain_device.py): the sums over the atoms then go
through _total and the arrays of all the atoms through _rows_of.

In a box thinner than the cutoff and the skin along a periodic direction the
steps are the same, on the same atoms, but the potentials compute in a
supercell of copies of them on the device (Supercell of src/cuda/cuda.h), whose
forces, energies and virials come back to the atoms. A box may become so thin,
or thick again, in the middle of a run."""

import math
from typing import Any, Callable

import numpy as np
import polars as pl

from mdapy import units
from mdapy.calculators import _gpu
from mdapy.calculators._base import Calculator
from mdapy.calculators._springs import Springs
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.neighbor import NeighborList

_MVV2E = units.AMU_A2_PER_PS2_TO_EV
_FTM2V = 1.0 / _MVV2E
_NOT_FINITE = "the energy or the forces are not finite: atoms may overlap"


class DeviceAtoms:
    """The interface of _HostAtoms of simulation/_integrator.py, on the GPU."""

    @_gpu.advised
    def __init__(
        self,
        calculator: Calculator,
        system: System,
        x: np.ndarray,
        v: np.ndarray,
        masses: np.ndarray,
        skin: float,
        movable: np.ndarray | None = None,
        rotation: np.ndarray | None = None,
    ):
        """movable, (N, 3) bool in the axes of the system, holds atoms along
        the directions where it is False; the vectors of the system are those
        of x and v times rotation transposed."""
        on = getattr(calculator, "_on_device", None)
        if on is None:
            raise InvalidParameter(
                f"{type(calculator).__name__} has no molecular dynamics on the GPU"
            )
        if len(system) == 0:
            raise InvalidParameter("the GPU needs atoms")
        self._module = _gpu.cuda()
        self._calculator = calculator
        self._system = system
        # of all the atoms
        self._species = np.ascontiguousarray(calculator._species(system))
        self._masses = np.asarray(masses, dtype=np.float64)
        self._count = len(system)
        # the rows of the atoms there are in arrays of every atom there has
        # been, by which they draw their noise; none before a Deposit
        self._rows: np.ndarray | None = None
        self._rotation = np.ascontiguousarray(
            np.eye(3) if rotation is None else rotation, dtype=np.float64
        )
        self._movable = movable  # the atoms the system itself holds
        self._free: np.ndarray | None = movable  # those of the run
        self._prescribed: np.ndarray | None = None
        self._added: np.ndarray | None = None
        self._watched = 0  # groups whose forces are summed: bits 0 to this
        self._baths: list = []  # (bit, seed, [counter]) of each bath
        self._masks: list = []  # the masks of the groups of the controls
        # the electronic stopping of a run: its table on the device, and
        # (least, needed, cutoff, bit of its group or -1, last) as set_stopping
        # makes them
        self._stopper: Any = None
        self._stopping: Any = None
        self._stopping_mask: np.ndarray | None = None
        self._tables: tuple = ()  # (energies, values) of set_stopping
        self._kinds: dict[int, int] = {}  # the table of each species
        self.electronic_power = 0.0
        # the electrons of a two-temperature model, as set_electrons takes them,
        # the bit of the group of the coupled atoms (-1 for all), and the losses
        # of each cell to the stopping at the last computation (eV/ps)
        self.electrons: Any = None
        self._electron_bit = -1
        self.electronic_cells: np.ndarray | None = None
        self.sums: list = []
        self._cutoff, self._skin = on.cutoff, skin
        self._neighbors = self._module.Neighbors(on.cutoff, skin)
        # the copies of the atoms while the box is thinner than the cutoff and
        # the skin, and how many along each vector
        self._supercell: Any = None
        self._copies = (1, 1, 1)
        self._potential = on.potential
        self._h = np.zeros((3, 3))  # the box, for the images of the wrapped atoms
        self._seed = 0
        self._counter = 0
        # a Switch: the other interaction (False for none, None for the ideal
        # gas), its potential on the device and its species, and λ
        self._target: Any = False
        self._other: Any = None
        self._other_species: np.ndarray | None = None
        self._sites: tuple | None = None  # (sites, constants) of Springs
        self.weight = 0.0
        self.parts = (math.nan, math.nan)
        self._field: np.ndarray | None = None  # of HNEMD, in the frame
        self._convective, self._kick = False, 0.0  # as on the processor
        self._spin_built: Any = None  # the build the order of the sweeps is of
        self._chain: Any = None  # of the last swaps
        # force-bias Monte Carlo, as set_force_bias takes it, and the bit of the
        # group of its atoms, -1 for all
        self._bias: Any = None
        self._bias_bit = -1
        self._atoms: Any = None
        self._new_atoms(x, v)

    def _new_atoms(self, x: np.ndarray, v: np.ndarray) -> None:
        """The atoms on the device, with their species and masses."""
        atoms = self._module.Atoms(len(x))
        atoms.set_species(self._rows_of(self._species))
        atoms.set_masses(np.ascontiguousarray(self._rows_of(self._masses)))
        atoms.set_positions(np.ascontiguousarray(x, dtype=np.float64))
        atoms.set_velocities(np.ascontiguousarray(v, dtype=np.float64))
        self._atoms = atoms
        self._set_free(self._free)

    # -- what a subclass of one process of MPI overrides ----------------------

    def _rows_of(self, values: np.ndarray) -> np.ndarray:
        """The rows of the atoms on the device of an array of all the atoms."""
        return np.ascontiguousarray(values)

    def _total(self, value: Any) -> Any:
        """The sum over the processes."""
        return value

    def _agreed(self, value: Any) -> Any:
        """What the main process has, on every process."""
        return value

    def _least(self, value: Any) -> Any:
        """The smallest over the processes."""
        return value

    def _update(self, box: Box, h: np.ndarray, lo: np.ndarray, pbc: Any) -> tuple:
        """The neighbor list built again when the atoms moved enough; the box
        the potentials compute in, that of the supercell of a thin one."""
        try:
            if self._supercell is None:
                try:
                    self._neighbors.update(self._atoms, h, lo, pbc)
                    return h, lo, pbc
                except ValueError:
                    if self.__copies(box) == (1, 1, 1):  # not for a thin box
                        raise
            return self.__update_supercell(box, h, lo, pbc)
        except ValueError as error:
            raise InvalidParameter(str(error)) from None
        except self._module.NotFinite:
            raise CalculationFailed(_NOT_FINITE) from None

    def __copies(self, box: Box) -> tuple[int, int, int]:
        return _gpu.copies_for(box, self._neighbors.cutoff + self._skin)

    def __update_supercell(
        self, box: Box, h: np.ndarray, lo: np.ndarray, pbc: Any
    ) -> tuple:
        """_update of a box that was thin at the last step or is now."""
        copies = self.__copies(box)
        if copies == (1, 1, 1):  # thick again
            self._supercell = None
            return self._update(box, h, lo, pbc)
        cells = self._supercell
        if cells is None or copies != self._copies or cells.size != self._atoms.size:
            self._supercell = None  # its memory first
            cells = self._module.Supercell(
                self._atoms.size, copies, self._neighbors.cutoff, self._skin
            )
            self._supercell, self._copies = cells, copies
        cells.update(self._atoms, h, lo, pbc)
        times = np.array(copies, dtype=np.float64)
        return np.ascontiguousarray(h * times[:, None]), lo, pbc

    @property
    def _computed(self) -> tuple[Any, Any]:
        """The atoms and the neighbor list a potential computes with."""
        cells = self._supercell
        if cells is None:
            return self._atoms, self._neighbors
        return cells.atoms, cells.neighbors

    def _finish_forces(self) -> None:
        """After a potential computed: the forces on the ghosts sent back."""

    # -- atoms that arrive and leave ---------------------------------------

    def beyond(
        self, normal: np.ndarray, offset: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """As _HostAtoms.beyond, found on the device."""
        rows = self._atoms.chosen(0, np.ascontiguousarray(normal), float(offset))
        return rows[:, 6].astype(np.int64), rows[:, :3], rows[:, 3:6]

    def beside(self, normal: np.ndarray, offset: float, reach: float) -> np.ndarray:
        """As _HostAtoms.beside, found on the device."""
        plane = np.ascontiguousarray(normal), float(offset)
        return self._atoms.chosen(1, *plane, float(reach))[:, :3]

    def erase(self, kept: np.ndarray) -> None:
        """The atoms of the mask kept alone."""
        rows = np.arange(self._count) if self._rows is None else self._rows
        self._atoms.erase(np.flatnonzero(~kept).astype(np.int32))
        self._species, self._masses = self._species[kept], self._masses[kept]
        self._rows = rows[kept]
        self._count = len(self._rows)

    def insert(
        self,
        x: np.ndarray,
        v: np.ndarray,
        masses: np.ndarray,
        first: int,
        kinds: np.ndarray | None,
        elements: Callable[[], System],
    ) -> None:
        """New atoms after the others, as _HostAtoms.insert; what the
        controls set on every atom stays, and _present fills it for them. The
        potential may be another with their elements, and count the species
        in another way."""
        n, count = self._count, len(x)
        rows = np.arange(n) if self._rows is None else self._rows
        old = self._species
        species = np.ascontiguousarray(self._calculator._species(elements()))
        self._potential = self._calculator._on_device.potential
        self._atoms.insert(
            np.ascontiguousarray(x, dtype=np.float64),
            np.ascontiguousarray(v, dtype=np.float64),
            masses, species[n:], first, self.__groups_of_arrivals(),
        )  # fmt: skip
        self._species, self._masses = species, np.concatenate([self._masses, masses])
        self._rows = np.append(rows, np.arange(first, first + count))
        self._count = n + count
        counted_anew = not np.array_equal(species[:n], old)
        if counted_anew:
            self._atoms.set_species(species)
        if kinds is not None:
            if counted_anew:
                was = zip(*np.unique(old, return_index=True))
                self._kinds = {
                    int(species[k]): self._kinds[int(s)]
                    for s, k in was
                    if int(s) in self._kinds
                }
            new = dict(zip(species[n:].tolist(), kinds.tolist()))
            if counted_anew or not new.keys() <= self._kinds.keys():
                self._kinds |= new
                self.__make_stopper()

    def __groups_of_arrivals(self) -> int:
        """The bits of the groups of an atom that arrives: that of the atoms
        an electronic stopping may slow, and of those a ForceBias moves."""
        bits = 0
        if self._stopping is not None and self._stopping[3] >= 0:
            bits |= 1 << self._stopping[3]
        if self._bias_bit >= 0:
            bits |= 1 << self._bias_bit
        return bits

    def _present(self, values: np.ndarray, fill: Any) -> np.ndarray:
        """The rows of the atoms on the device of an array of every atom
        there had been when it was made, fill for those that came since."""
        rows = self._rows
        if rows is None:
            return self._rows_of(values)
        out = np.full((len(rows), *values.shape[1:]), fill, dtype=values.dtype)
        there = rows < len(values)
        out[there] = values[rows[there]]
        return self._rows_of(out)

    # the module, the atoms and the neighbor list on the device, the
    # potentials there, and the system: given again or built again, not kept
    # in a restart, whose system holds the positions, the velocities and the
    # elements, which a potential may count in another way by then
    _TRANSIENT = (
        "_module",
        "_calculator",
        "_atoms",
        "_species",
        "_kinds",
        "_system",
        "_neighbors",
        "_supercell",
        "_copies",
        "_potential",
        "_other",
        "_target",
        "_stopper",
        "_chain",
    )

    def state(self) -> dict[str, Any]:
        """What a restart keeps of the atoms on the device, besides their
        velocities: the forces of the last step too, those of the atoms
        before a deformation carried them, which the next step uses, and the
        positions unwrapped, for the boxes each atom crossed, which the
        wrapped positions of the system do not tell."""
        kept = {k: v for k, v in vars(self).items() if k not in self._TRANSIENT}
        kept["forces"] = self.forces
        kept["positions"] = self.positions
        return kept

    def restore(self, state: dict[str, Any]) -> None:
        """The counters, baths and controls as a restart kept them, the
        forces and the unwrapped positions, which the device wraps at its
        next build; the controls of a run are set on the device by its
        start."""
        state = dict(state)
        forces = state.pop("forces")
        positions = state.pop("positions", None)
        vars(self).update({k: v for k, v in state.items() if k not in self._TRANSIENT})
        if self._rows is not None:
            self._atoms.set_ids(self._rows)
        if positions is not None:
            self._atoms.set_positions(
                np.ascontiguousarray(self._rows_of(positions), dtype=np.float64)
            )
        self._atoms.set_forces(
            np.ascontiguousarray(self._rows_of(forces), dtype=np.float64)
        )

    @property
    def positions(self) -> np.ndarray:
        """Unwrapped: the GPU wraps the atoms into the box when it builds a
        neighbor list and counts the boxes it moved them by."""
        self._potential.check()
        return self._atoms.positions() + self._atoms.images() @ self._h

    @property
    def velocities(self) -> np.ndarray:
        return self._atoms.velocities()

    @velocities.setter
    def velocities(self, v: np.ndarray) -> None:
        self._atoms.set_velocities(np.ascontiguousarray(v, dtype=np.float64))

    @property
    def forces(self) -> np.ndarray:
        self._potential.check()
        return self._atoms.forces()

    def twice_kinetic(self) -> float:
        return float(np.trace(self._total(self._atoms.kinetic()))) * _MVV2E

    def step_limit(self, distance: float) -> float:
        """As on the processor."""
        self._potential.check()
        return self._atoms.step_limit(float(distance), _FTM2V)

    def extent(self, lo: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """As on the processor, from the positions copied back."""
        s = (self.positions - lo) @ np.linalg.inv(h)
        return s.min(axis=0), s.max(axis=0)

    def mvv(self) -> np.ndarray:
        return self._total(self._atoms.kinetic()) * _MVV2E

    @_gpu.advised
    def compute(
        self, table: pl.DataFrame, box: Box, energy: bool, virial: bool
    ) -> tuple[float, np.ndarray]:
        """The forces, and the energy and the virial when asked; the
        neighbor list built again when the atoms have moved enough."""
        h, lo, pbc = _gpu.box_arguments(box)
        self._h = h
        sub = self._update(box, h, lo, pbc)
        driven = self._field is not None
        # with the field, the energies and virials of the heat flux
        self._evaluate(self._potential, sub, energy, virial, driven)
        self._finish_forces()
        if driven:
            self._drive(self._field)
            if self._convective:
                self._convect(self._field, self._kick)
        if self._target is not False:
            e, w = self._switched(sub, energy, virial)
        if self._watched:
            self.sums = list(
                np.asarray(self._total(self._atoms.group_forces(self._watched)))
            )
        self.indented = []
        for (kind, axis, sign, k, radius), at in zip(self.indenters, self.indenter_at):
            where = np.zeros(3)
            where[:] = at if np.ndim(at) else (float(at), 0.0, 0.0)
            out = self._total(
                np.asarray(
                    self._atoms.indent(
                        kind, axis, sign, k, radius, where, np.ascontiguousarray(h), pbc
                    ),
                    dtype=float,
                )
            )
            self.indented.append((float(out[0]), np.asarray(out[1:], dtype=float)))
        if self._stopping is not None:
            least, needed, cutoff, bit, last = self._stopping
            grid = None if self.electrons is None else self.electrons[1:]
            out = self._stopper.apply(
                self._atoms, self._computed[1], *sub, least, needed, cutoff, bit, _MVV2E,
                grid, self._supercell,
            )  # fmt: skip
            if grid is not None:
                out, cells = out
                self.electronic_cells = np.asarray(self._total(cells), dtype=float)
            power, beyond = self._total(np.array(out, dtype=float))
            if beyond:
                raise CalculationFailed(
                    "an atom is faster than the stopping table reaches: its kinetic "
                    f"energy is beyond {last!r} eV, the last energy of the table"
                )
            self.electronic_power = float(power)
        self._atoms.add_forces()
        if self._free is not None:
            self._atoms.restrict_forces()
        if self._target is False:
            e = self._total(self._atoms.total_energy()) if energy else math.nan
            w = (
                self._total(self._atoms.total_virial())
                if virial
                else np.full((3, 3), np.nan)
            )
        if energy:  # (the energy has waited for the device)
            self._potential.check()  # an error it recorded first: it may be the cause
            if not math.isfinite(e):
                raise CalculationFailed(_NOT_FINITE)
        return e, w

    def _evaluate(
        self, potential: Any, sub: tuple, energy: bool, virial: bool, heat: bool
    ) -> None:
        """A potential on the device computes the atoms."""
        atoms, neighbors = self._computed
        if heat:
            potential.compute_heat(atoms, neighbors, *sub)
        else:
            potential.compute(atoms, neighbors, *sub, energy, virial, False)
        if self._supercell is not None:
            self._supercell.fold(self._atoms)

    def _evaluate_fields(self, sub: tuple) -> None:
        """The potential computes the fields of the moments as they are now."""
        cells = self._supercell
        if cells is not None:
            cells.set_moments(self._atoms)
        self._potential.fields(*self._computed, *sub)
        if cells is not None:
            cells.fold_fields(self._atoms)

    def _set_species(self, species: np.ndarray) -> None:
        """Other species of the atoms, of its copies too."""
        self._atoms.set_species(self._rows_of(species))
        if self._supercell is not None:
            self._supercell.set_species(self._atoms)

    def _drive(self, field: np.ndarray) -> None:
        self._atoms.drive(field)

    def _convect(self, field: np.ndarray, kick: float) -> None:
        self._atoms.convect(field, kick, _MVV2E)

    def _switched(
        self, sub: tuple, energy: bool, virial: bool
    ) -> tuple[float, np.ndarray]:
        """(1 - λ) times the potential plus λ times the other interaction of a
        Switch: the energy and the virial, the forces mixed on the device; the
        energies of the two kept."""
        atoms, weight = self._atoms, self.weight
        first = self._total(atoms.total_energy()) if energy else math.nan
        work = self._total(atoms.total_virial()) if virial else np.full((3, 3), np.nan)
        other, push = 0.0, np.zeros((3, 3))
        if self._target is None:  # the ideal gas
            atoms.mix_forces(weight, False)
        elif isinstance(self._target, Springs):
            atoms.stash_forces()
            other = self._total(atoms.springs(np.ascontiguousarray(self._h)))
            atoms.mix_forces(weight, True)
        else:
            atoms.stash_forces()
            if self._other_species is not None:
                self._set_species(self._other_species)
            with_virial = virial and "virial" in self._target.implemented
            self._evaluate(self._other.potential, sub, energy, with_virial, False)
            self._finish_forces()
            other = self._total(atoms.total_energy()) if energy else math.nan
            if with_virial:
                push = self._total(atoms.total_virial())
            if self._other_species is not None:
                self._set_species(self._species)
            atoms.mix_forces(weight, True)
        self.parts = (first, other)
        return (1.0 - weight) * first + weight * other, (
            1.0 - weight
        ) * work + weight * push

    def set_switch(self, target: Any) -> None:
        """The other interaction of a Switch, None for none, or False for no
        switch; a calculator on the GPU, or Springs."""
        if isinstance(self._target, Springs):
            self._atoms.clear_springs()
        self._sites = None
        if self._other is not None and self._other.cutoff > self._cutoff:
            self._set_neighbors(self._cutoff)
        self._target, self._other, self._other_species = target, None, None
        self.weight = 0.0
        self.parts = (math.nan, math.nan)
        if target is False or target is None:
            return
        if isinstance(target, Springs):
            self._sites = (
                np.asarray(target.sites, dtype=np.float64),
                np.asarray(target.constants, dtype=np.float64),
            )
            self._set_springs()
            return
        on = getattr(target, "_on_device", None)
        if on is None:
            self._target = False
            raise InvalidParameter(
                "the target of a Switch on the GPU must compute on the GPU too: "
                f'{type(target).__name__} with device="cuda"'
            )
        self._other = on
        species = np.ascontiguousarray(target._species(self._system))
        if not np.array_equal(species, self._species):
            self._other_species = species
        if on.cutoff > self._cutoff:  # one list for both, as each sorts the atoms
            self._set_neighbors(on.cutoff)

    def _set_neighbors(self, cutoff: float) -> None:
        """A neighbor list of another cutoff, built at the next computation."""
        self._neighbors = self._module.Neighbors(cutoff, self._skin)
        self._supercell = None

    def _set_springs(self) -> None:
        sites, constants = self._sites
        self._atoms.set_springs(
            np.ascontiguousarray(self._rows_of(sites)),
            np.ascontiguousarray(self._rows_of(constants)),
        )

    def set_field(
        self, field: np.ndarray | None, convective: bool = False, kick: float = 0.0
    ) -> None:
        """The driving field of HNEMD in the frame, or None for none;
        convective: with the energies each atom carries, at the velocities
        kick times the force over the mass on."""
        self._field = (
            None if field is None else np.ascontiguousarray(field, dtype=np.float64)
        )
        self._convective, self._kick = bool(convective), float(kick)

    def heat_flux(self) -> np.ndarray:
        """(3,) the heat flux times the volume in the frame, of the energies
        and virials of the last computation and the velocities now: its
        potential part, and with the energies each atom carries that too."""
        flux = np.asarray(self._atoms.heat_flux(), dtype=float)
        if self._convective:
            flux = flux + np.asarray(self._atoms.energy_flux(_MVV2E), dtype=float)
        return self._total(flux)

    def swap_chain(self, swaps: Any, table: pl.DataFrame, box: Box) -> Any:
        """As on the processor, of the atoms and the list on the device; in a
        thin box, where a swap moves every image of its two atoms, of the
        atoms of the box and a list of their images made for it, not of the
        copies, which would swap apart."""
        sub = self._update(box, *_gpu.box_arguments(box))
        if self._supercell is not None:
            self._chain = None
            current = self.__placed(table, box)
            return swaps.chain(
                current, NeighborList.build(current, self._calculator.cutoff)
            )
        self._chain = swaps.chain_on_device(
            self._atoms, self._neighbors, sub, self._species
        )
        return self._chain

    def change_chain(self, changes: Any, table: pl.DataFrame, box: Box) -> Any:
        """As swap_chain, of changes of element."""
        sub = self._update(box, *_gpu.box_arguments(box))
        if self._supercell is not None:
            current = self.__placed(table, box)
            return changes.chain(
                current, NeighborList.build(current, self._calculator.cutoff)
            )
        # the system for its elements alone, as the atoms are on the device
        origin = pl.Series(
            "positions", np.zeros((len(table), 3)), dtype=pl.Array(pl.Float64, 3)
        )
        elements = System(table=table.with_columns(origin), box=box)
        return changes.chain_on_device(self._atoms, self._neighbors, sub, elements)

    def change(
        self, masses: np.ndarray, free: bool, elements: Callable[[], System]
    ) -> None:
        """As _HostAtoms.change. The potential may be another with the elements
        there are now, and count the species in another way."""
        self._atoms.change_masses(np.ascontiguousarray(masses, dtype=np.float64), free)
        self._masses = masses
        self._species = np.ascontiguousarray(self._calculator._species(elements()))
        self._potential = self._calculator._on_device.potential
        self._set_species(self._species)

    def trade(self, origin: np.ndarray) -> None:
        """At each place the atom that was at the place origin, with its
        species, mass and velocity, as the last chain has them."""
        self._species = self._species[origin]
        self._masses = self._masses[origin]
        if self._chain is None:  # of a thin box
            self.velocities = self.velocities[origin]
            self._atoms.set_masses(np.ascontiguousarray(self._masses))
            self._set_species(self._species)
            return
        self._chain.trade(self._atoms)

    def __placed(self, table: pl.DataFrame, box: Box) -> System:
        """The atoms of the table where they are now on the device."""
        x = pl.Series(
            "positions", self._atoms.positions(), dtype=pl.Array(pl.Float64, 3)
        )
        return System(table=table.with_columns(x), box=box)

    # -- the magnetic moments -----------------------------

    def set_spins(self, spins: Any) -> None:
        """The moments (simulation/_spins.py) onto the device."""
        self._atoms.set_spins(
            np.ascontiguousarray(self._rows_of(spins.directions)),
            np.ascontiguousarray(self._rows_of(spins.sizes)),
            np.ascontiguousarray(self._rows_of(spins.rates)),
        )
        self._spin_built = None

    def set_spin_terms(self, terms: dict[str, np.ndarray | None]) -> None:
        """The terms of the moments that each atom has of its own, as
        SpinHamiltonian._terms_of_atoms gives them, onto the device, which
        keeps them with the atoms as it sorts them."""
        self._atoms.set_spin_terms(**terms)

    def spin_directions(self) -> np.ndarray:
        """(N, 3) the directions of the moments as they are on the device."""
        return self._atoms.spins()

    def spin_half(
        self,
        spins: Any,
        model: Any,
        table: pl.DataFrame,
        box: Box,
        dt: float,
        kt: float,
    ) -> None:
        """Half a time step of the moments on the device, as Spins.half on
        the processor: the sweeps go by the checkerboard of the cells, its
        order found again whenever the neighbor list was built. In a thin box
        the processor turns them, one after the other: a moment turns with
        all its images, which the copies of a supercell would not."""
        from mdapy.simulation import _spins

        h, lo, pbc = _gpu.box_arguments(box)
        self._h = h
        sub = self._update(box, h, lo, pbc)
        if self._supercell is not None:
            spins.directions[:] = self.spin_directions()
            if spins.terms is None or not spins.fixed:
                table = table.with_columns(
                    pl.Series("magmoms", spins.magmoms, dtype=pl.Array(pl.Float64, 3))
                )
                spins.terms = self.spin_terms(model, table, box)
            spins.half(dt, kt)
            self.set_spins(spins)
            return
        device = model._on_device.potential
        built = (id(self._neighbors), self._neighbors.builds)
        if built != self._spin_built:
            device.set_order(
                self._atoms,
                self._neighbors,
                *_spins.checkerboard(
                    self._atoms.positions(), h, lo, pbc, model.cutoff + self._skin
                ),
            )
            self._spin_built = built
        for backward in (False, True):
            seed, draw = spins.draw(kt)
            device.sweep(
                self._atoms, self._neighbors, *sub, 0.25 * dt, backward, _spins.CAYLEY,
                _spins.PASSES, spins.damping, kt, seed, draw,
            )  # fmt: skip

    def spin_moments(self) -> np.ndarray:
        """(N, 3) the moments as they are on the device, in Bohr magnetons."""
        return self._atoms.spins() * self._atoms.spin_sizes()[:, None]

    def spin_fields(self, box: Box) -> None:
        """The fields of the moments as they and the atoms are, computed on
        the device and kept there for the next step of the moments."""
        h, lo, pbc = _gpu.box_arguments(box)
        self._h = h
        sub = self._update(box, h, lo, pbc)
        self._evaluate_fields(sub)

    def spin_fields_read(self) -> np.ndarray:
        """(N, 3) the fields kept on the device, in eV per Bohr magneton."""
        return self._atoms.spin_fields()

    def spin_together(self, spins: Any, box: Box, dt: float, kt: float) -> None:
        """A time step of all the moments on the device, as Spins.together
        on the processor: the bath of the sizes, the turn about the field
        at the start, and the turns about the fields at the middle until it
        settles."""
        from mdapy.simulation import _spins

        h, lo, pbc = _gpu.box_arguments(box)
        self._h = h
        sub = self._update(box, h, lo, pbc)
        device = self._module
        gamma = spins.constant
        if gamma > 0.0:
            seed, kick = spins.kick(kt, False)
            width = 0.5 * math.sqrt(2.0 * gamma * kt * dt)
            device.bathe_moments(self._atoms, dt * gamma, width, seed, kick, spins.held)
        if not spins.precession:
            return
        alpha = spins.damping
        seed, draw = spins.draw(kt)
        width2 = 0.0
        if alpha > 0.0 and kt > 0.0:
            width2 = (
                2.0 * alpha * (1.0 + alpha * alpha) * kt * _spins.G / (_spins.HBAR * dt)
            )
        turn = (0.5 * dt, _spins.G / _spins.HBAR, alpha, width2, seed, draw)
        device.turn_moments(self._atoms, True, *turn)
        for _ in range(_spins.MOST):
            self._evaluate_fields(sub)
            rest, *products = device.turn_moments(self._atoms, False, *turn)
            if not rest > _spins.SETTLED:
                break
            device.mix_moments(self._atoms, *_spins.mixture(products))
        else:
            _spins.unsettled()
        device.end_turn(self._atoms)

    def spin_jolt(self, spins: Any, dt: float, kt: float) -> None:
        """The first half of the random motion of the sizes of the next
        step, as Spins.jolt on the processor."""
        gamma = spins.constant
        if gamma > 0.0 and kt > 0.0:
            seed, kick = spins.kick(kt, True)
            width = 0.5 * math.sqrt(2.0 * gamma * kt * dt)
            self._module.bathe_moments(self._atoms, 0.0, width, seed, kick, spins.held)

    def spin_terms(self, model: Any, table: pl.DataFrame, box: Box) -> Any:
        """The terms of the moments of the table at the places of the atoms
        now, on the processor, for what is recorded of them."""
        return model._spin_terms(self.__placed(table, box), None)

    def kick(self, c: float) -> None:
        self._atoms.kick(c)

    def drift(self, dt: float) -> None:
        self._atoms.drift(dt)

    def kick_drift(self, c: float, dt: float) -> None:
        self._atoms.kick_drift(c, dt)

    indenters: tuple = ()  # (kind, axis, sign, k, radius) of each indenter
    indenter_at: tuple = ()  # their centers or planes at the step
    indented: list = []  # (energy, force on it) of each, of the last computation

    def speed_squares(self) -> float:
        """The sum of the squares of the velocities."""
        return float(self._total(self._atoms.speed_squares()))

    def msst_kick(
        self,
        half: float,
        base: float,
        axial: float,
        axis: int,
        trial: bool,
        ftm2v: float,
    ) -> float:
        """The velocities of fix msst half a step on, kept unless trial; the
        sum of their squares."""
        return float(
            self._total(
                self._atoms.msst_kick(
                    float(half),
                    float(base),
                    float(axial),
                    int(axis),
                    bool(trial),
                    ftm2v,
                )
            )
        )

    def reflect(self, normal: np.ndarray, offset: float, speed: float) -> None:
        """A flat wall: each atom with x . normal < offset put back by as
        much, its velocity along the normal made 2 speed - v . normal."""
        self._atoms.reflect(
            np.ascontiguousarray(normal, dtype=np.float64), float(offset), float(speed)
        )

    def scale(self, factor: Any) -> None:
        f = np.broadcast_to(np.asarray(factor, dtype=np.float64), (3,))
        self._atoms.scale(float(f[0]), float(f[1]), float(f[2]))

    def shear(self, half: float, w: np.ndarray) -> None:
        self._atoms.shear(half, float(w[3]), float(w[4]), float(w[5]))

    def restrict(self) -> None:
        self._atoms.restrict_velocities()

    def _set_free(self, free: np.ndarray | None) -> None:
        self._free = free
        if free is not None:
            self._atoms.set_movable(
                np.ascontiguousarray(self._present(free, True), dtype=bool),
                self._rotation,
            )
        else:
            self._atoms.clear_movable()

    def set_controls(
        self,
        free: np.ndarray | None,
        prescribed: np.ndarray | None,
        added: np.ndarray | None,
        watched: tuple,
        baths: tuple,
    ) -> None:
        """The controls of a run, as _HostAtoms.set_controls takes them: the
        groups whose forces are summed and the baths as bits of a word of
        each atom."""
        self._prescribed, self._added = prescribed, added
        self._masks = [*watched, *(mask for mask, _, _ in baths)]
        if len(self._masks) > 31:
            raise InvalidParameter("the GPU takes at most 31 groups moved or bathed")
        self._watched = len(watched)
        self._baths = [
            (len(watched) + k, seed, [draws])
            for k, (_, seed, draws) in enumerate(baths)
        ]
        self._set_free(free)
        self._set_run_arrays()
        self.sums = []

    def _set_run_arrays(self) -> None:
        """The prescribed velocities, the forces added and the groups of the
        run on the device."""
        atoms = self._atoms
        if self._prescribed is None:
            atoms.clear_prescribed()
        else:
            atoms.set_prescribed(
                np.ascontiguousarray(
                    self._present(self._prescribed, 0.0), dtype=np.float64
                )
            )
        if self._added is None:
            atoms.clear_added()
        else:
            atoms.set_added(
                np.ascontiguousarray(self._present(self._added, 0.0), dtype=np.float64)
            )
        self._set_groups()

    def _set_groups(self) -> None:
        """The bits of the groups of the controls on the device, and after
        them that of the atoms an electronic stopping may slow, that of
        the atoms coupled to electrons and that of the atoms a ForceBias moves."""
        masks = list(self._masks)
        if self._stopping is not None and self._stopping[3] >= 0:
            masks.append(self._stopping_mask)
        self._electron_bit = -1
        if self.electrons is not None and self.electrons[0] is not None:
            if len(masks) > 30:
                raise InvalidParameter(
                    "the GPU takes at most 31 groups moved, bathed, stopped or coupled"
                )
            self._electron_bit = len(masks)
            masks.append(self.electrons[0])
        self._bias_bit = -1
        if self._bias is not None and self._bias[2] is not None:
            if len(masks) > 30:
                raise InvalidParameter(
                    "the GPU takes at most 31 groups moved, bathed or of a ForceBias"
                )
            self._bias_bit = len(masks)
            masks.append(self._bias[2])
        if masks:
            bits = np.zeros(len(masks[0]), dtype=np.int32)
            for k, mask in enumerate(masks):
                bits[mask] |= np.int32(1 << k)
            self._atoms.set_groups(self._present(bits, self.__groups_of_arrivals()))
        else:
            self._atoms.clear_groups()

    def set_force_bias(self, spec: Any) -> None:
        """As _HostAtoms.set_force_bias; the axes along which each atom moves are
        on the device already."""
        self._bias = spec
        self._set_groups()

    def force_bias(self, kt: float, seed: int, draw: int) -> None:
        most, lightest, _, _, rotation = self._bias
        self._atoms.force_bias(self._bias_bit, rotation, most, lightest, kt, seed, draw)

    def force_bias_squares(self) -> float:
        most, lightest, _, _, rotation = self._bias
        return float(
            self._total(
                self._atoms.force_bias_squares(self._bias_bit, rotation, most, lightest)
            )
        )

    def set_stopping(self, spec: Any) -> None:
        """The electronic stopping of a run, as _HostAtoms.set_stopping takes
        it, or None: the table of each species of the potential that of the
        element of its atoms."""
        had = self._stopping is not None
        self._stopper = self._stopping = None
        self.electronic_power = 0.0
        if spec is None:
            if had:
                self._set_groups()
            return
        energies, values, kinds, least, needed, mask, cutoff = spec
        species = self._species
        rows = slice(None) if self._rows is None else self._rows
        feel = np.ones(len(species), dtype=bool) if mask is None else mask[rows]
        # MDAPY's potentials give each element its own species
        there, at = np.unique(species[feel], return_index=True)
        self._kinds = dict(zip(there.tolist(), kinds[rows][feel][at].tolist()))
        self._tables = (energies, values)
        self.__make_stopper()
        if mask is not None and len(self._masks) > 30:
            raise InvalidParameter(
                "the GPU takes at most 31 groups moved, bathed or stopped"
            )
        self._stopping_mask = mask
        bit = -1 if mask is None else len(self._masks)
        self._stopping = (float(least), int(needed), float(cutoff), bit,
                          float(energies[-1]))  # fmt: skip
        self._set_groups()

    def __make_stopper(self) -> None:
        """The table of each species on the device, zero for one whose atoms
        do not feel the stopping."""
        energies, values = self._tables
        table = np.zeros((int(self._species.max(initial=0)) + 1, len(energies)))
        for species, kind in self._kinds.items():
            table[species] = values[kind]
        self._stopper = self._module.Stopping(
            np.ascontiguousarray(energies, dtype=np.float64), table
        )

    def clear_controls(self) -> None:
        self._prescribed = self._added = None
        self._masks = []
        self._watched = 0
        self._baths = []
        self.sums = []
        self._set_free(self._movable)
        self._set_run_arrays()

    def twice_kinetic_free(self) -> float:
        return float(self._total(self._atoms.kinetic_free())) * _MVV2E

    def set_electrons(self, spec: Any) -> None:
        """The atoms coupled to the electrons of a two-temperature model and
        its grid, as _HostAtoms.set_electrons takes them, or None."""
        had = self.electrons is not None
        self.electrons = spec
        self.electronic_cells = None
        if spec is not None or had:
            self._set_groups()

    def electron_counts(self, coupled: bool = False) -> np.ndarray:
        """(cells,) flat, the number of all the atoms in each cell of the
        electrons, or of those coupled to them."""
        _, lo, step, cells = self.electrons
        counts = self._atoms.cell_counts(
            self._electron_bit if coupled else -1,
            np.ascontiguousarray(lo, dtype=np.float64),
            np.ascontiguousarray(step, dtype=np.float64), tuple(cells),
        )  # fmt: skip
        return np.asarray(self._total(counts), dtype=float)

    def electron_bath(
        self, c1: np.ndarray, c2: np.ndarray, kt: np.ndarray, seed: int, draws: int
    ) -> np.ndarray:
        """Half a step of the coupling to the electrons, as
        _HostAtoms.electron_bath: the kinetic energy the atoms of each cell
        gained, in eV."""
        _, lo, step, cells = self.electrons
        gained = self._atoms.electron_bath(
            self._electron_bit, np.ascontiguousarray(c1, dtype=np.float64),
            np.ascontiguousarray(c2, dtype=np.float64),
            np.ascontiguousarray(kt, dtype=np.float64),
            np.ascontiguousarray(lo, dtype=np.float64),
            np.ascontiguousarray(step, dtype=np.float64), tuple(cells), seed, draws,
        )  # fmt: skip
        return np.asarray(self._total(gained), dtype=float) * _MVV2E

    def bath(self, k: int, c1: float, c2: float, kt: float) -> float:
        """Bath k for half a step: the kinetic energy it added, in eV."""
        bit, seed, counter = self._baths[k]
        heat = self._atoms.bath(bit, c1, c2, kt, seed, counter[0])
        counter[0] += 1
        return float(self._total(heat)) * _MVV2E

    def remap(
        self, old_lo: np.ndarray, old: np.ndarray, lo: np.ndarray, new: np.ndarray
    ) -> None:
        self._atoms.remap(
            np.ascontiguousarray(old_lo, dtype=np.float64),
            np.ascontiguousarray(np.linalg.inv(old)),
            np.ascontiguousarray(lo, dtype=np.float64),
            np.ascontiguousarray(new, dtype=np.float64),
        )
        self._h = np.array(new, dtype=np.float64)

    def seed(self, seed: int, draws: int) -> None:
        self._seed, self._counter = int(seed), int(draws)

    def drawn(self) -> tuple[tuple[int, int], list[tuple[int, int]]]:
        """As _HostAtoms.drawn."""
        return (self._seed, self._counter), [
            (seed, counter[0]) for _, seed, counter in self._baths
        ]

    def langevin(self, c1: float, c2: float, kt: float, keep: bool = False) -> None:
        """v = c1 v + c2 sqrt(kt / m) g, g Gaussian of the seed and a counter,
        with the noise of held directions removed; with keep, as
        _HostAtoms.langevin."""
        self._atoms.langevin(c1, c2, kt, self._seed, self._counter, keep)
        self._counter += 1
        if self._free is not None:
            self._atoms.restrict_velocities()
