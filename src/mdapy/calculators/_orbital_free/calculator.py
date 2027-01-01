# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""MDAPY's orbital-free DFT as a calculator: the density alone, minimized with a
functional of the kinetic energy, on the processor or a GPU
(dft/orbital_free/solver.h, written once for both)."""

import math
import os
import warnings
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from mdapy import units
from mdapy.calculators import _gpu
from mdapy.calculators._base import WITHOUT_VIRIAL, Calculator, CalculatorResult
from mdapy.calculators._dft import loader
from mdapy.calculators._dft import log as logs
from mdapy.calculators._dft.calculator import (
    BOHR,
    HARTREE,
    _find_pseudopotential,
    _with_images,
)
from mdapy.calculators._orbital_free import carter, gas
from mdapy.core.system import System
from mdapy.errors import CalculationFailed, InvalidParameter, MissingProperty

# the functionals of the kinetic energy, as Kinetic of pointwise.h numbers them
_KINETIC = {"tf-vw": 0, "wt": 1, "wgc": 2, "lkt": 3, "ext-wt": 4}
_REFERRING = ("wt", "wgc")  # those that take a reference density
_WITH_TEMPERATURE = ("tf-vw", "lkt")
_FUNCTIONALS = (
    "lda_pw",
    "lda_pw_mod",
    "pbe",
    "pbe_pw",
    "pbesol",
    "pbesol_pw",
    "lda_gdsmfb",
    "kdt16",
)
# the least density over the reference density N / V below which there is vacuum
_VACUUM = 1e-3
# the density over the reference density above which "wgc" has run away: minima that
# were found stay below 10 on the way, and one that is lost passes 100 at once
_RUN_AWAY = 30.0
# k_B T in eV above which the frozen cores are told of, as DFT does
_HOT_WARN = 5.0
# Å: with every atom nearer than this to where the last densities put it, the
# minimization starts from them
_FOLLOWS = 0.5
_COLUMNS = (
    ("calculation", "{:d}", 13),
    ("step", "{:d}", 6),
    ("free_energy", "{:.8f}", 20),
    ("change", "{:.2e}", 11),
    ("residual", "{:.2e}", 11),
    ("chemical_potential", "{:.4f}", 20),
)


def _size(least: float) -> int:
    """The least even product of powers of 2, 3, 5 and 7 from a number on."""
    n = 2 * max(1, math.ceil(least / 2 - 1e-9))
    while True:
        rest = n
        for p in (2, 3, 5, 7):
            while rest % p == 0:
                rest //= p
        if rest == 1:
            return n
        n += 2


class OrbitalFreeDFT(Calculator):
    """Energies, forces and virials from orbital-free density functional
    theory: the density of the electrons is minimized alone, without orbitals,
    with a functional of the density for their kinetic energy, on the processor or
    a GPU. The time and the memory grow in proportion to the atoms.

    Parameters
    ----------
    encut : float64
        The kinetic energy in eV of the shortest wave that the grid of the density
        holds along each vector of the box. Not the ``encut`` of ``DFT``,
        whose density holds waves of twice the length of its cutoff.
    kinetic : {"wt", "ext-wt", "wgc", "lkt", "tf-vw"}, optional
        The functional of the kinetic energy: ``"wt"`` of Wang and Teter, with
        the linear response of the uniform electron gas; ``"ext-wt"`` of Sun and
        Chen, the same with a reference density that follows from the density
        itself, for cells with vacuum and large changes of volume; ``"wgc"`` of Wang,
        Govind and Carter, whose kernel depends on the density, for defects and
        surfaces of crystals of simple metals; ``"lkt"`` of Luo,
        Karasiev and Trickey, a generalized gradient approximation; ``"tf-vw"``
        of Thomas and Fermi with ``gradient_weight`` times the term of von
        Weizsäcker. Default ``"wt"``.
    gradient_weight : float64, optional
        The share of von Weizsäcker's term in ``"tf-vw"``, only with it.
        Default 1.
    pseudopotentials : mapping or str or path-like, optional
        Local pseudopotentials in psp8 or UPF by element, or a folder with one
        UPF file of each element, as those of ``DFT``. Default the environment
        variable ``MDAPY_PSEUDO_DIR``.
    functional : str, optional
        Exchange and correlation: ``"lda_pw"``, ``"lda_pw_mod"``, ``"pbe"``,
        ``"pbe_pw"``, ``"pbesol"``, ``"pbesol_pw"``, or for electrons at an
        ``electron_temperature``, which they need, ``"lda_gdsmfb"`` or
        ``"kdt16"``, as in ``DFT``. Default that of the pseudopotentials.
    electron_temperature : float64, optional
        The temperature of the electrons in K, with ``"lkt"`` and ``"tf-vw"``:
        the energy is then their free energy, and the forces and the virial its
        derivatives. Default none, the ground state.
    reference_density : float64, optional
        The density in electrons/Å³ of the uniform gas whose response
        ``"wt"`` and ``"wgc"`` have. Default the electrons of the cell over its volume; a
        cell with vacuum needs one, that of the solid. ``"ext-wt"`` takes none.
    tolerance : float64, optional
        The minimization stops when its estimate of the error of the energy
        is below this, in eV per electron. Default 1e-7.
    max_iterations : int32, optional
        The iterations of the minimization before it fails. Default 200.
    restart : bool, optional
        Whether a computation starts from the densities of the last ones,
        extrapolated, where the atoms moved little, as in dynamics. Default
        True.
    device : {"cpu", "cuda"}, optional
        Where to compute; ``"cuda"`` is a GPU of NVIDIA or AMD. Default
        ``"cpu"``.
    gpu : int32, optional
        The number of the GPU. Default the current one.
    log : str or path-like or stream, optional
        A file or a stream with ``write`` that takes a row for each iteration.
        Default none.

    Attributes
    ----------
    last : dict
        What the last computation gave besides its result: ``grid``; ``parts``
        of the energy in eV; ``chemical_potential`` in eV; ``least_density``
        and ``largest_density`` in electrons/Å³; ``reference_density``;
        ``residual``, the estimated error in eV per electron; ``iterations``;
        ``transforms``, the Fourier transforms of the minimization;
        ``started_from``, the number of earlier densities it started from;
        and ``net_force`` in eV/Å, the sum of the forces that was taken away.

    Raises
    ------
    InvalidParameter
        For arguments that do not go together or are out of range.
    """

    implemented = frozenset({"energy", "forces", "virial"})

    def __init__(
        self,
        encut: float,
        *,
        kinetic: str = "wt",
        gradient_weight: float | None = None,
        pseudopotentials: Mapping[str, str | os.PathLike]
        | str
        | os.PathLike
        | None = None,
        functional: str | None = None,
        electron_temperature: float | None = None,
        reference_density: float | None = None,
        tolerance: float = 1e-7,
        max_iterations: int = 200,
        restart: bool = True,
        device: str = "cpu",
        gpu: int | None = None,
        log: Any = None,
    ):
        def positive(name: str, value: Any) -> float:
            if (
                isinstance(value, (bool, str))
                or np.ndim(value) != 0
                or not (math.isfinite(value) and value > 0)
            ):
                raise InvalidParameter(f"{name} must be positive, not {value!r}")
            return float(value)

        self.encut = positive("encut", encut)
        if kinetic not in _KINETIC:
            raise InvalidParameter(
                f"kinetic must be one of {list(_KINETIC)}, not {kinetic!r}"
            )
        self.kinetic = kinetic
        if gradient_weight is not None and kinetic != "tf-vw":
            raise InvalidParameter(
                "gradient_weight is of kinetic='tf-vw'; the others hold von "
                "Weizsäcker's term whole"
            )
        self.gradient_weight = (
            1.0
            if gradient_weight is None
            else positive("gradient_weight", gradient_weight)
        )
        if functional is not None and functional not in _FUNCTIONALS:
            raise InvalidParameter(
                f"functional must be one of {list(_FUNCTIONALS)}, not {functional!r}"
            )
        self.functional = functional
        self.electron_temperature = None
        if electron_temperature is not None:
            if kinetic not in _WITH_TEMPERATURE:
                raise InvalidParameter(
                    f"kinetic={kinetic!r} is of the ground state: electrons at a "
                    "temperature take 'lkt' or 'tf-vw'"
                )
            self.electron_temperature = positive(
                "electron_temperature", electron_temperature
            )
        elif functional in ("lda_gdsmfb", "kdt16"):
            raise InvalidParameter(
                f"the functional {functional!r} is a free energy at the temperature of "
                "the electrons: give electron_temperature"
            )
        self.reference_density = None
        if reference_density is not None:
            if kinetic not in _REFERRING:
                raise InvalidParameter(
                    "reference_density is of kinetic='wt' and 'wgc'"
                    + (
                        ": 'ext-wt' finds it from the density itself"
                        if kinetic == "ext-wt"
                        else ""
                    )
                )
            self.reference_density = positive("reference_density", reference_density)
        self.tolerance = positive("tolerance", tolerance)
        if max_iterations < 1:
            raise InvalidParameter("max_iterations must be at least 1")
        self.max_iterations = int(max_iterations)
        self.restart = bool(restart)
        if pseudopotentials is None:
            pseudopotentials = os.environ.get("MDAPY_PSEUDO_DIR")
            if pseudopotentials is None:
                raise InvalidParameter(
                    "give pseudopotentials, or set MDAPY_PSEUDO_DIR to their folder"
                )
        self.__folder: Path | None = None
        self.pseudopotentials: dict[str, Path] = {}
        if isinstance(pseudopotentials, Mapping):
            self.pseudopotentials = {
                str(k): Path(v) for k, v in pseudopotentials.items()
            }
        else:
            self.__folder = Path(pseudopotentials)
            if not self.__folder.is_dir():
                raise InvalidParameter(f"{self.__folder} is not a folder")
        if device not in _gpu.DEVICES:
            raise InvalidParameter(
                f"device must be one of {_gpu.DEVICES}, not {device!r}"
            )
        self.device = device
        if gpu is not None and (device == "cpu" or int(gpu) < 0):
            raise InvalidParameter("gpu is the number of a GPU, with device='cuda'")
        self.gpu = None if gpu is None else int(gpu)
        if device == "cuda":
            loader.module()  # the GPU part with the DFT, or why there is none
        logs.check_target(log)
        self.log = log
        self.cutoff = 0.0
        self.elements = None
        self.last: dict[str, Any] = {}
        self.__read: dict[str, Any] = {}
        self.__writer: Any = None
        self.__calculations = [0]  # shared with the copies for small strains
        self.__hot_told = False
        self.__fixed_grid: tuple[int, int, int] | None = None
        self.__solver: Any = None
        self.__solver_of: Any = None  # what the solver was made for
        self.__box: Any = None  # of the last computation
        self.__kept: list[np.ndarray] = []  # fractional positions, the newest first
        self.__kept_of: Any = None

    def __repr__(self) -> str:
        text = f"OrbitalFreeDFT({self.encut:g}, kinetic={self.kinetic!r}"
        if self.electron_temperature is not None:
            text += f", electron_temperature={self.electron_temperature:g}"
        return text + (f", device={self.device!r})" if self.device != "cpu" else ")")

    def __getstate__(self) -> dict[str, Any]:
        # another process starts anew: neither the solver nor an open log
        state = self.__dict__.copy()
        prefix = f"_{type(self).__name__}"
        for name in ("solver", "solver_of", "writer", "box", "kept_of"):
            state[f"{prefix}__{name}"] = None
        state[f"{prefix}__kept"] = []
        return state

    def __pseudopotential(self, element: str) -> Any:
        from mdapy.calculators._dft.psp8 import read_pseudopotential

        if element not in self.__read:
            if element in self.pseudopotentials:
                path = self.pseudopotentials[element]
            elif self.__folder is None:
                raise InvalidParameter(f"no pseudopotential of {element}")
            else:
                path = _find_pseudopotential(self.__folder, element)
            pp = read_pseudopotential(path)
            if pp.element != element:
                raise InvalidParameter(
                    f"{path} is a pseudopotential of {pp.element}, not {element}"
                )
            if pp.projectors or pp.core is not None or pp.ultrasoft:
                what = "a core charge" if not pp.projectors else "projectors"
                raise InvalidParameter(
                    f"{path} has {what}: without orbitals there is only a local "
                    "potential. Take a local pseudopotential, such as those of the "
                    "BLPS library (see the guide)"
                )
            self.__read[element] = pp
        return self.__read[element]

    def __grid(self, cell: np.ndarray) -> tuple[int, int, int]:
        """The points along each vector of the cell in bohr, whose shortest
        wave along it has the energy encut."""
        if self.__fixed_grid is not None:
            return self.__fixed_grid
        wave = math.sqrt(2 * self.encut / HARTREE)
        return tuple(  # type: ignore[return-value]
            _size(max(10.0, wave * float(np.linalg.norm(a)) / math.pi)) for a in cell
        )

    def _for_small_strains(self, system: System) -> "OrbitalFreeDFT":
        out = OrbitalFreeDFT.__new__(OrbitalFreeDFT)
        out.__dict__.update(self.__getstate__())
        out.__writer = self.__log_writer()  # one file
        out.last = {}
        out.__fixed_grid = self.__grid(system.box.matrix / BOHR)
        return out

    def __make(self, grid, species, cell, functional: str) -> Any:
        """The solver of a grid and species; that of the last computation
        where it serves."""
        from mdapy.calculators._dft import radial

        n = np.asarray(grid)
        waves = np.linalg.norm(2 * math.pi * np.linalg.inv(cell).T, axis=1)
        largest = float((n // 2) @ waves)  # of any wave of the box, at most
        kt = (
            0.0
            if self.electron_temperature is None
            else units.BOLTZMANN * self.electron_temperature / HARTREE
        )
        of = (tuple(grid), tuple(species), functional, kt)
        points = int(largest / radial.DQ) + 6
        if self.__solver is not None and self.__solver_of[0] == of:
            if points <= self.__solver_of[1]:
                return self.__solver
        points = int(1.1 * largest / radial.DQ) + 6
        tables = []
        for element in species:
            pp = self.__pseudopotential(element)
            table = radial.local_table(pp, points, 1.0)
            tables.append((table.tolist(), pp.valence, radial.alpha(pp, 1.0)))
        if self.device == "cuda":
            native = loader.module()
            if self.gpu is not None:
                native.set_device(self.gpu)
        else:
            from mdapy._core import orbital_free as native
        reference = self.reference_density
        of_table = carter if self.kinetic == "wgc" else gas
        table = of_table.table() if kt > 0 or self.kinetic == "wgc" else np.empty(0)
        self.__solver = None  # its memory first
        self.__solver = native.OrbitalFree(
            grid=list(grid),
            kinetic=_KINETIC[self.kinetic],
            functional=functional,
            species=tables,
            kt=kt,
            weight=self.gradient_weight,
            reference=0.0 if reference is None else reference * BOHR**3,
            table=table.ravel().tolist(),
            table_first=of_table.FIRST,
            table_step=of_table.STEP,
            most=_RUN_AWAY if self.kinetic == "wgc" else 0.0,
        )
        self.__solver_of = (of, points)
        self.__kept = []
        return self.__solver

    def __order(self, elements, fractional: np.ndarray, matrix: np.ndarray) -> int:
        """The number of the kept densities to start from: that whose
        extrapolation puts the atoms nearest to where they are."""
        if not self.__kept or self.__kept_of != elements:
            self.__kept = []
            return 0

        def apart(guess: np.ndarray) -> float:
            d = fractional - guess
            return float(np.linalg.norm((d - np.round(d)) @ matrix, axis=1).max())

        # unwrapped along the kept ones, so that their differences are moves
        first = self.__kept[0]
        x = [first]
        for each in self.__kept[1:]:
            x.append(each - np.round(each - x[-1]))
        guesses = [first]
        if len(x) > 1:
            guesses.append(2 * x[0] - x[1])
        if len(x) > 2:
            guesses.append(3 * x[0] - 3 * x[1] + x[2])
        errors = [apart(g) for g in guesses]
        best = int(np.argmin(errors))
        return best + 1 if errors[best] < _FOLLOWS else 0

    def __log_writer(self) -> Any:
        if self.__writer is None:
            if self.log is None:
                self.__writer = logs.Writer(None, [])
            else:
                from mdapy.simulation._log import _machine

                where = (
                    "the processor"
                    if self.device == "cpu"
                    else loader.module().device_name()
                )
                self.__writer = logs.Writer(
                    self.log,
                    [f"engine: MDAPY on {where}", f"machine: {_machine()}"],
                    title="orbital-free DFT",
                    columns=_COLUMNS,
                )
        return self.__writer

    def __record(self, species, functional: str) -> dict[str, Any]:
        """The parameters of a computation, the defaults resolved."""
        from mdapy import __version__

        return {
            "mdapy": __version__,
            "arguments": {
                "encut": self.encut,
                "kinetic": self.kinetic,
                "gradient_weight": self.gradient_weight,
                "functional": functional,
                "electron_temperature": self.electron_temperature,
                "reference_density": self.reference_density,
                "tolerance": self.tolerance,
                "max_iterations": self.max_iterations,
                "restart": self.restart,
            },
            "pseudopotentials": {
                e: {"file": self.__file(e), "sha256": self.__read[e].digest}
                for e in species
            },
        }

    def __file(self, element: str) -> str:
        if element in self.pseudopotentials:
            return self.pseudopotentials[element].name
        return _find_pseudopotential(self.__folder, element).name  # type: ignore[arg-type]

    def compute(
        self,
        system: System,
        properties: Iterable[str] = ("energy", "forces"),
        *,
        neighbors: Any = None,
    ) -> CalculatorResult:
        """Computes the energy, the forces and the virial of a cell.

        Parameters
        ----------
        system : System
            With an ``element`` column. Along a vector of the box that is not
            periodic, at least 10 Å must be empty.
        properties : iterable of str, optional
            Of ``energy``, ``forces`` and ``virial``; the energy and the forces
            always come.
        neighbors : NeighborList, optional
            Not used.

        Returns
        -------
        CalculatorResult
            The energy in eV, with an electron temperature the free energy and
            its ``entropy_term``; the forces in eV/Å, and the virial in eV when
            asked; its ``info`` holds the parameters as ``orbital_free``.

        Warns
        -----
        UserWarning
            Once, if the electrons are hotter than the frozen cores of the
            pseudopotentials allow for.

        Raises
        ------
        InvalidParameter
            If the box has too little empty space along a vector that is not
            periodic, or a pseudopotential is missing or has projectors.
        MissingProperty
            If the system lacks the element column.
        CalculationFailed
            If the minimization does not converge, if the energy of ``"wgc"`` has
            no minimum, or if there is vacuum in the cell and no
            ``reference_density``.
        """
        from mdapy.calculators._dft import scf

        properties = tuple(properties)
        wanted = self._check_properties(properties)
        if "element" not in system.table.columns:
            raise MissingProperty("OrbitalFreeDFT needs the element column")
        system = _with_images(system, "OrbitalFreeDFT")
        elements = system.table["element"].cast(str).to_list()
        species = list(dict.fromkeys(elements))
        pseudos = [self.__pseudopotential(e) for e in species]
        self.__tell_of_cores(pseudos)
        try:
            functional = self.functional or scf.functional_of(pseudos)
        except ValueError as error:
            raise InvalidParameter(f"{error}: give functional") from None
        matrix = system.box.matrix
        cell = matrix / BOHR
        fractional = system.box.to_fractional(system["positions"])
        fractional = np.ascontiguousarray(fractional - np.floor(fractional))
        electrons = float(sum(pseudos[species.index(e)].valence for e in elements))
        density = electrons / abs(float(np.linalg.det(cell)))

        solver = self.__make(self.__grid(cell), species, cell, functional)
        kt = self.__solver_of[0][3]
        solver.place(
            np.ascontiguousarray(cell),
            fractional,
            [species.index(e) for e in elements],
            gas.response(density, kt),
        )
        order = self.__order(elements, fractional, matrix) if self.restart else 0
        self.__calculations[0] += 1
        writer = self.__log_writer()
        record = self.__record(species, functional)
        grid = self.__solver_of[0][0]
        step = None
        if writer.on:
            formula = " ".join(f"{e} {elements.count(e)}" for e in species)
            start = f"the last {order} densities" if order > 1 else "the last density"
            writer.start(
                self.__calculations[0],
                f"{len(elements)} atoms, {formula}; grid {' '.join(map(str, grid))}; "
                f"from {start if order else 'the atoms'}",
                record,
            )

            def step(iteration, energy, residual, level):
                writer.row(
                    iteration, energy * HARTREE, residual * HARTREE, level * HARTREE
                )

        r = solver.minimize(order, self.tolerance / HARTREE, self.max_iterations, step)
        if order and not r["converged"]:  # the last densities led astray
            writer.note("not converged from the last densities: from the atoms")
            order = 0
            r = solver.minimize(0, self.tolerance / HARTREE, self.max_iterations, step)
        self.__check(r, density, writer)
        forces = solver.forces() * (HARTREE / BOHR)
        net = forces.sum(axis=0)
        forces = forces - net / len(forces)
        virial = None
        if "virial" in wanted and WITHOUT_VIRIAL not in properties:
            xx, yy, zz, yz, xz, xy = np.array(solver.strain()) * -HARTREE
            virial = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        if self.restart:
            solver.keep()
            self.__kept = [fractional, *self.__kept[:2]]
            self.__kept_of = elements
        self.__box = system.box
        parts = {
            name: r[name] * HARTREE
            for name in ("gradient", "local", "nonlocal", "external", "hartree",
                         "exchange_correlation", "ions")
        }  # fmt: skip
        energy = r["energy"] * HARTREE
        self.last = {
            "grid": tuple(grid),
            "electrons": electrons,
            "parts": {
                "von_weizsacker": parts.pop("gradient"),
                "local_kinetic": parts.pop("local"),
                "nonlocal_kinetic": parts.pop("nonlocal"),
                **parts,
            },
            "chemical_potential": r["chemical_potential"] * HARTREE,
            "least_density": r["least"] / BOHR**3,
            "largest_density": r["most"] / BOHR**3,
            "reference_density": r["reference"] / BOHR**3
            if self.kinetic == "ext-wt"
            else (self.reference_density or density / BOHR**3)
            if self.kinetic in _REFERRING
            else None,
            "residual": r["residual"] * HARTREE,
            "iterations": r["iterations"],
            "transforms": r["transforms"],
            "started_from": order,
            "net_force": net,
        }
        writer.end(
            f"converged in {r['iterations']} iterations, energy {energy:.8f} eV, "
            f"{r['transforms']} transforms"
        )
        return CalculatorResult(
            energy=energy,
            forces=forces,
            virial=virial,
            volume=system.box.volume,
            info={"orbital_free": record},
            entropy_term=None if kt == 0 else r["entropy_term"] * HARTREE,
        )

    def __check(self, r: dict[str, Any], density: float, writer: Any) -> None:
        """Raises unless a minimization found the ground state of a cell that the
        kinetic functional is for."""
        problem = None
        if (
            self.kinetic in _REFERRING
            and self.reference_density is None
            and (r["vacuum"] if r["ran_away"] else r["least"] < _VACUUM * density)
        ):
            problem = (
                f"the least density is {r['least'] / density:.1e} of the mean: there is "
                "vacuum in the cell, and the electrons of the cell over its volume are not "
                f"the density of the uniform gas that kinetic={self.kinetic!r} refers to. "
                "Give reference_density, the valence electrons per Å³ of the solid"
            )
        elif r["ran_away"]:
            problem = (
                f"the energy has no minimum that the minimization could find: after "
                f"{r['iterations']} iterations the largest density is above {_RUN_AWAY:g} "
                "times the reference density. kinetic='wgc' is an expansion about that "
                "density and has no lower bound where the density is far above it, as "
                "between close atoms, in a liquid or in a semiconductor. Take kinetic='wt' or "
                "'lkt'"
            )
        elif not r["converged"]:
            problem = (
                f"the minimization of the density did not converge in {r['iterations']} "
                f"iterations: its estimated error is {r['residual'] * HARTREE:.1e} eV per "
                f"electron, the tolerance {self.tolerance:g}. Raise max_iterations, or "
                "tolerance where the error no longer falls"
            )
        if problem is not None:
            self.__kept = []
            writer.end(problem)
            raise CalculationFailed(problem)

    def __tell_of_cores(self, pseudos) -> None:
        from mdapy.elements import SYMBOLS

        if self.electron_temperature is None or self.__hot_told:
            return
        kt = units.BOLTZMANN * self.electron_temperature
        frozen = [
            p.element for p in pseudos if p.valence < SYMBOLS.index(p.element) - 1e-6
        ]
        if kt > _HOT_WARN and frozen:
            self.__hot_told = True
            warnings.warn(
                f"an electron temperature of {self.electron_temperature:g} K, k_B T above "
                f"{_HOT_WARN:g} eV: the frozen cores of {', '.join(frozen)} are outside "
                "the range their pseudopotentials are made for",
                stacklevel=3,
            )

    def density(self) -> Any:
        """The density of the electrons of the last computation.

        Returns
        -------
        VolumetricField
            Electrons per Å³ on the grid; its integral is the number of
            valence electrons.

        Raises
        ------
        InvalidParameter
            Before a computation.
        """
        from mdapy.properties.electronic import VolumetricField

        if self.__box is None:
            raise InvalidParameter("no computation yet: there is no density")
        grid = self.__solver_of[0][0]
        return VolumetricField(
            values=self.__solver.density(list(grid)) / BOHR**3,
            box=self.__box,
            unit="e/Å^3",
        )
