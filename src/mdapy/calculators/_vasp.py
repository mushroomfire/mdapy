# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""VASP as a calculator: single points run by a command, as on a cluster."""

import os
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mdapy.calculators._base import Calculator, CalculatorResult
from mdapy.core.system import System
from mdapy.errors import CalculationFailed, InvalidParameter, MissingProperty

# INCAR tags that make every run a single point with the stress
_SINGLE_POINT = {"NSW": 0, "IBRION": -1, "ISIF": 2}


# INCAR tags with values for each atom, in the order of the POSCAR, and how many
# https://www.vasp.at/wiki/index.php/Category:INCAR_tag
_PER_ATOM = {
    "MAGMOM": (1, 3),
    "M_CONSTR": (3,),
    "EFOR": (3,),
    "PHON_BORN_CHARGES": (9,),
}


# INCAR tags that go by the lattice vectors: three numbers, or one of b and
# one of c. EFOR, M_CONSTR, SAXIS and EFIELD_PEAD are along x, y and z
_THREE_VECTORS = ("DIPOL", "QSPIRAL")
_OF_B_AND_C = (("NGY", "NGZ"), ("NGYF", "NGZF"), ("NKREDY", "NKREDZ"))


def _numbers(tag: str, value: Any, why: str) -> list[str]:
    """The numbers of a tag, also from text with 2*1.0 for 1.0 1.0."""
    values: list[str] = []
    for word in _incar_value(value).split():
        times, star, number = word.rpartition("*")
        try:
            float(number)
            values += [number] * (int(times) if star else 1)
        except ValueError:
            raise InvalidParameter(
                f"{tag} must be numbers, {why}, not {value!r}"
            ) from None
    return values


def _in_order(tag: str, value: Any, order: np.ndarray) -> Any:
    """The values of a tag of each atom in the order of the POSCAR."""
    values = _numbers(
        tag,
        value,
        "to follow the atoms into the POSCAR, which holds those of each element "
        "together",
    )
    if len(values) not in [k * len(order) for k in _PER_ATOM[tag]]:
        raise InvalidParameter(
            f"{tag} has {len(values)} values for {len(order)} atoms: it needs "
            + " or ".join(str(k) for k in _PER_ATOM[tag])
            + " for each"
        )
    return np.reshape(values, (len(order), -1))[order]


def _with_b_and_c_swapped(tags: dict[str, Any]) -> dict[str, Any]:
    """The tags for a POSCAR whose b and c are the c and b of the system."""
    tags = dict(tags)
    why = "to follow the lattice vectors of a left-handed box into the POSCAR"
    for tag in _THREE_VECTORS:
        if tag in tags:
            values = _numbers(tag, tags[tag], why)
            if len(values) != 3:
                raise InvalidParameter(f"{tag} needs 3 values, not {len(values)}")
            tags[tag] = [values[0], values[2], values[1]]
    if "IDIPOL" in tags:  # 1, 2 or 3: along a, b or c; 4: all
        direction = _numbers("IDIPOL", tags["IDIPOL"], why)
        tags["IDIPOL"] = [{"2": "3", "3": "2"}.get(v, v) for v in direction]
    for b, c in _OF_B_AND_C:
        of_b, of_c = tags.pop(b, None), tags.pop(c, None)
        if of_c is not None:
            tags[b] = of_c
        if of_b is not None:
            tags[c] = of_b
    return tags


def _incar_value(value: Any) -> str:
    if isinstance(value, bool):
        return ".TRUE." if value else ".FALSE."
    if isinstance(value, (list, tuple, np.ndarray)):
        return " ".join(_incar_value(v) for v in value)
    return str(value)


class VASP(Calculator):
    """Energies, forces and virials from VASP: each call writes POSCAR,
    INCAR, KPOINTS and POTCAR, runs VASP with a command and reads its
    OUTCAR.

    Parameters
    ----------
    incar : mapping, optional
        INCAR tags, such as ``{"ENCUT": 520, "EDIFF": 1e-6, "ISMEAR": 1,
        "SIGMA": 0.1}``. NSW, IBRION and ISIF are set for a single point
        with the stress and may not be given. Tags with values for each atom,
        MAGMOM, M_CONSTR, EFOR and PHON_BORN_CHARGES, take them in the order
        of the atoms of the system.
    kpoints : sequence of int32, optional
        A Gamma-centered mesh of k-points, three numbers. Default none: VASP
        then takes KSPACING from the INCAR.
    potcars : str or path-like, optional
        The folder of the POTCARs, one folder per element or setup, such as
        ``potpaw_PBE``. Default the environment variable ``VASP_PP_PATH``,
        or its ``potpaw_PBE`` folder.
    setups : mapping, optional
        The POTCAR of an element when not its symbol, such as
        ``{"Ti": "Ti_sv"}``.
    command : str, optional
        The shell command that runs VASP in the directory, as in a job
        script, such as
        ``"mpirun -np 128 vasp_std"`` or ``"srun vasp_std"``. Default the
        environment variable ``MDAPY_VASP_COMMAND``, else
        ``ASE_VASP_COMMAND``, else ``vasp_std``.
    directory : str or path-like, optional
        Where VASP runs, made when missing. Default ``vasp``.
    restart : bool, optional
        Keep WAVECAR and CHGCAR between calls, so that VASP starts from
        the last wave functions, as in a minimization. Default True.

    Attributes
    ----------
    cutoff : float64
        0: VASP needs no neighbor list.
    """

    def __init__(
        self,
        incar: Mapping[str, Any] | None = None,
        *,
        kpoints: Sequence[int] | None = None,
        potcars: str | os.PathLike | None = None,
        setups: Mapping[str, str] | None = None,
        command: str | None = None,
        directory: str | os.PathLike = "vasp",
        restart: bool = True,
    ):
        self.incar = {str(k).upper(): v for k, v in dict(incar or {}).items()}
        fixed = sorted(set(self.incar) & set(_SINGLE_POINT))
        if fixed:
            raise InvalidParameter(
                f"{', '.join(fixed)} make each call a single point and may not be given"
            )
        self.kpoints = None
        if kpoints is not None:
            mesh = np.asarray(kpoints)
            if mesh.shape != (3,) or not np.issubdtype(mesh.dtype, np.integer):
                raise InvalidParameter("kpoints must be three integers")
            if (mesh < 1).any():
                raise InvalidParameter("kpoints must be at least 1")
            self.kpoints = tuple(int(k) for k in mesh)
        if potcars is None:
            found = os.environ.get("VASP_PP_PATH")
            potcars = None if found is None else Path(found)
            if potcars is not None and (potcars / "potpaw_PBE").is_dir():
                potcars = potcars / "potpaw_PBE"
        self.potcars = None if potcars is None else Path(potcars)
        self.setups = dict(setups or {})
        self.command = (
            command
            or os.environ.get("MDAPY_VASP_COMMAND")
            or os.environ.get("ASE_VASP_COMMAND")
            or "vasp_std"
        )
        self.directory = Path(directory).absolute()
        self.restart = bool(restart)
        self.cutoff = 0.0
        self.elements = None
        self.implemented = frozenset({"energy", "forces", "virial"})

    def compute(
        self,
        system: System,
        properties: Iterable[str] = ("energy", "forces"),
        *,
        neighbors: Any = None,
    ) -> CalculatorResult:
        """Runs VASP on a system.

        Parameters
        ----------
        system : System
            The atoms, with an ``element`` column.
        properties : iterable of str, optional
            The properties to return: energy (the free energy TOTEN),
            forces and virial; VASP computes them all.
        neighbors : NeighborList, optional
            Not used.

        Returns
        -------
        CalculatorResult
            The energy, forces and virial of the system, its atoms in their
            order.

        Raises
        ------
        CalculationFailed
            If VASP stops with an error or leaves no converged result.
        """
        from mdapy.io import read_trajectory, write

        self._check_properties(properties)
        if "element" not in system.table.columns:
            raise MissingProperty("VASP needs the element column")
        elements = system.table["element"].cast(str).to_list()
        # VASP holds the atoms of an element together, in order of appearance
        species = list(dict.fromkeys(elements))
        rank = {e: k for k, e in enumerate(species)}
        order = np.argsort([rank[e] for e in elements], kind="stable")
        here = self.directory
        here.mkdir(parents=True, exist_ok=True)
        write(here / "POSCAR", system.gather(order), format="poscar")
        # the POSCAR of a left-handed box has b and c swapped
        swapped = np.linalg.det(system.box.matrix) < 0
        self.__write_incar(here / "INCAR", order, swapped)
        if self.kpoints is not None:
            a, b, c = self.kpoints
            if swapped:
                b, c = c, b
            mesh = f"{a} {b} {c}"
            (here / "KPOINTS").write_text(f"MDAPY\n0\nGamma\n{mesh}\n0 0 0\n")
        else:
            (here / "KPOINTS").unlink(missing_ok=True)
        self.__write_potcar(here / "POTCAR", species)
        if not self.restart:
            for name in ("WAVECAR", "CHGCAR"):
                (here / name).unlink(missing_ok=True)
        (here / "OUTCAR").unlink(missing_ok=True)
        # through the shell, as in a job script
        run = subprocess.run(
            self.command, shell=True, cwd=here, capture_output=True, text=True
        )
        frames = []
        if (here / "OUTCAR").exists():
            # the steps whose electronic loop converged
            with read_trajectory(here / "OUTCAR", format="outcar") as steps:
                frames = [f for f in steps if f.info["converged"]]
        if run.returncode != 0 or not frames:
            told = (run.stdout + run.stderr).strip().splitlines()[-20:]
            reason = f"exit status {run.returncode}" if run.returncode else "no result"
            raise CalculationFailed(f"VASP in {here} gave {reason}: " + "\n".join(told))
        frame = frames[-1]
        forces = np.empty((len(system), 3))
        forces[order] = frame.table["forces"].to_numpy()
        return CalculatorResult(
            energy=float(frame.info["energy"]),
            forces=forces,
            virial=np.asarray(frame.info.get("virial"), dtype=float)
            if "virial" in frame.info
            else None,
            volume=system.box.volume,
        )

    def __write_incar(self, path: Path, order: np.ndarray, swapped: bool) -> None:
        tags = {**self.incar, **_SINGLE_POINT}
        if swapped:
            tags = _with_b_and_c_swapped(tags)
        if (np.diff(order) < 0).any():  # the POSCAR has the atoms in another order
            for tag in _PER_ATOM.keys() & tags.keys():
                tags[tag] = _in_order(tag, tags[tag], order)
        path.write_text(
            "".join(f"{tag} = {_incar_value(value)}\n" for tag, value in tags.items())
        )

    def __write_potcar(self, path: Path, species: list[str]) -> None:
        if self.potcars is None:
            raise InvalidParameter(
                "no POTCARs: give potcars= or set the environment variable VASP_PP_PATH"
            )
        parts = []
        for element in species:
            setup = self.setups.get(element, element)
            source = self.potcars / setup / "POTCAR"
            if not source.is_file():
                raise InvalidParameter(f"no POTCAR for {element} at {source}")
            parts.append(source.read_text())
        path.write_text("".join(parts))

    def __repr__(self) -> str:
        return f"VASP(command={self.command!r}, directory={str(self.directory)!r})"
