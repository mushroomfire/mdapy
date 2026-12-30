# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""What the checks of a validation gave, of a potential or of the reference: a
calculator, the files that keep its numbers, and the computation of those that are
not there.

A file is named after a hash of all its numbers depend on and written under another
name first, so that one which is there under the right name is whole. It holds a
hash of itself; one that does not agree is made again. No lock is needed: two
processes may compute a number twice, but each writes a whole file.
"""

import hashlib
import inspect
import json
import math
import os
import re
import time
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import polars as pl

from mdapy.calculators import DFT, VASP, Calculator, CalculatorResult
from mdapy.calculators._base import for_small_strains, in_double
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import Cancelled, InvalidParameter, MdapyError
from mdapy.mlip._active import _settings
from mdapy.mlip._jobs import _read_json, _write_json
from mdapy.mlip.checks import Check, Quantity, _became, _relaxed
from mdapy.transform import replicate

# raised by a potential that cannot describe a structure, and no mistake of the
# script
_FAILURES = (MdapyError, ArithmeticError, np.linalg.LinAlgError, MemoryError)
_MISSING = "no reference: it is not among the stored numbers"
# how far the energy, in eV per atom, and the forces, in eV/Å, of a shaken crystal
# may be from those stored for the calculator to count as the same
_SAME_ENERGY, _SAME_FORCES = 1e-5, 1e-3


class _State(NamedTuple):
    """A temperature in K and a pressure in GPa, and whether of the crystal or of
    its liquid."""

    temperature: float
    pressure: float
    phase: str = "crystal"

    def __str__(self) -> str:
        text = f"{self.temperature:g} K, {self.pressure:g} GPa"
        return text if self.phase == "crystal" else f"{text}, {self.phase}"


class _Moments(Calculator):
    """A calculator that starts from the column ``magmoms`` of each system it gets,
    whichever way it takes its moments."""

    def __init__(self, calculator: Any):
        self.__calculator = calculator
        for name in ("cutoff", "elements", "implemented", "device", "precision"):
            setattr(self, name, getattr(calculator, name, getattr(self, name, None)))
        self._takes_wider_lists = getattr(calculator, "_takes_wider_lists", False)

    def _for_small_strains(self, system: System) -> Calculator:
        return _Moments(for_small_strains(self.__calculator, system))

    def _in_double(self) -> Calculator:
        return _Moments(in_double(self.__calculator))

    def _first_moments(self, system: System) -> np.ndarray | None:
        """The moments the calculator starts from: vectors where their direction
        counts, None without the column."""
        inner = self.__calculator
        if "magmoms" not in system.table.columns:
            own = getattr(inner, "_first_moments", None)
            return None if own is None else own(system)
        moments = np.asarray(system["magmoms"], dtype=np.float64)
        turning = getattr(inner, "magnetic", False) or getattr(
            inner, "spin_orbit", False
        )
        if moments.ndim == 1 and turning:
            return np.outer(moments, (0.0, 0.0, 1.0))
        if moments.ndim == 2 and not turning and not moments[:, :2].any():
            return moments[:, 2]
        return moments

    def compute(
        self,
        system: System,
        properties: Iterable[str] = ("energy", "forces"),
        *,
        neighbors: Any = None,
    ) -> CalculatorResult:
        """Computes properties of a system with its moments."""
        inner = self.__calculator
        if "magmoms" not in system.table.columns:
            return inner.compute(system, properties, neighbors=neighbors)
        moments = np.asarray(system["magmoms"], dtype=np.float64)
        if getattr(inner, "magnetic", False) and moments.ndim == 1:
            vectors = np.zeros((len(moments), 3))
            vectors[:, 2] = moments
            system = system.with_columns(magmoms=vectors)
        if not hasattr(inner, "magmoms"):
            return inner.compute(system, properties, neighbors=neighbors)
        if (
            moments.ndim == 2
            and not moments[:, :2].any()
            and not getattr(inner, "spin_orbit", False)
        ):
            moments = moments[:, 2]  # along z: collinear spin, at half the cost
        kept = inner.magmoms
        inner.magmoms = moments
        try:
            return inner.compute(system, properties, neighbors=neighbors)
        finally:
            inner.magmoms = kept


def _ready(calculator: Any, *systems: System) -> Any:
    """The calculator, which takes the moments of the systems if they have any."""
    kept = [s.table["magmoms"] for s in systems if "magmoms" in s.table.columns]
    if not kept:
        return calculator
    vectors = all(isinstance(m.dtype, pl.Array) for m in kept)
    if vectors and getattr(calculator, "magnetic", False):
        return calculator  # it reads the column itself
    return _Moments(calculator)


def _made(given: Any, what: str) -> Any:
    """The calculator, or that which a function of nothing gives."""
    made = given if hasattr(given, "compute") else given()
    if not hasattr(made, "compute"):
        raise InvalidParameter(
            f"{what} must be a calculator or a function that gives one, not "
            f"{type(made).__name__}"
        )
    return made


def _hash(value: Any) -> str:
    return hashlib.sha1(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _file_hash(path: str | os.PathLike) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def _known(value: Any) -> Any:
    """An option as JSON holds it, whole, so that another has another hash."""
    if isinstance(value, System):
        columns = {
            name: value.table[name].cast(pl.String).to_list()
            if name == "element"
            else value[name].tolist()
            for name in value.table.columns
            if name != "id"
        }
        return {
            "box": value.box.matrix.tolist(),
            "pbc": [bool(p) for p in value.box.pbc],
            "columns": columns,
        }
    if isinstance(value, Mapping):
        return {str(k): _known(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_known(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise InvalidParameter(
        "the options of a check are numbers, texts, Systems, and lists and dicts of "
        f"them, not {type(value).__name__}"
    )


def _identity(calculator: Any, elements: Sequence[str]) -> dict[str, Any]:
    """What tells a calculator from others: its public settings, files by what
    they hold."""
    found = _settings(calculator)
    for name, value in found.items():
        if isinstance(value, str) and name in ("path", "model", "file"):
            if os.path.isfile(value):
                found[name] = _file_hash(value)
    if isinstance(calculator, DFT):
        found["pseudopotentials"] = {
            e: _file_hash(calculator._pseudopotential_file(e)) for e in elements
        }
    return found


def _probe(crystal: System) -> System:
    """The crystal sheared and shaken, on which two calculators of the same public
    settings give different numbers."""
    cell = crystal if len(crystal) > 1 else replicate(crystal, (2, 1, 1))
    strain = np.array([[1.02, 0.01, 0.0], [0.0, 0.99, 0.015], [0.0, 0.0, 1.01]])
    box = Box(cell.box.matrix @ strain, origin=cell.box.origin, pbc=cell.box.pbc)
    cell = cell.with_box(box, scale_positions=True)
    shift = np.random.default_rng(1).uniform(-0.06, 0.06, (len(cell), 3))
    return cell.with_columns(positions=cell["positions"] + shift)


class _Store:
    """The numbers of a calculator, a file each."""

    def __init__(self, folder: Path):
        self.__folder = folder

    @staticmethod
    def __stem(name: str, key: Any) -> str:
        return f"{re.sub(r'[^A-Za-z0-9_.-]+', '-', name)}-{_hash(key)[:16]}"

    def __path(self, name: str, key: Any, calculator: Any) -> Path:
        return self.__folder / f"{self.__stem(name, key)}-{_hash(calculator)[:8]}.json"

    @staticmethod
    def __read(path: Path) -> dict[str, Any] | None:
        """What a file holds, None where it is not whole."""
        try:
            found = _read_json(path)
            if found["sha1"] == _hash([found["key"], found["content"]]):
                return found
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None

    def get(self, name: str, key: Any, calculator: Any) -> dict[str, Any] | None:
        """What a calculator of these settings gave, None where there is no whole
        file of it."""
        found = self.__read(self.__path(name, key, calculator))
        same = found is not None and found["key"] == _hash([key, calculator])
        return found["content"] if same else None

    def find(self, name: str, key: Any) -> dict[str, Any] | None:
        """What is stored, whatever the calculator, for a folder of one."""
        every = [
            found["content"]
            for path in sorted(self.__folder.glob(f"{self.__stem(name, key)}-*.json"))
            if (found := self.__read(path)) is not None
        ]
        if any(one["calculator"] != every[0]["calculator"] for one in every):
            raise InvalidParameter(
                f"{self.__folder} holds the numbers of two calculators for {name}; "
                "keep each in a folder of its own"
            )
        return every[0] if every else None

    def put(self, name: str, key: Any, calculator: Any, content: dict) -> None:
        self.__folder.mkdir(parents=True, exist_ok=True)
        content = {
            **content,
            "name": name,
            "calculator": calculator,
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        whole = _hash([key, calculator])
        _write_json(
            self.__path(name, key, calculator),
            {"key": whole, "sha1": _hash([whole, content]), "content": content},
        )

    def calculator(self) -> dict[str, Any]:
        """The settings of the one calculator that gave all numbers of the folder."""
        kept: dict[str, Any] | None = None
        files: dict[str, Any] = {}
        probes: dict[str, Any] = {}
        for path in sorted(self.__folder.glob("*.json")):
            found = self.__read(path)
            if found is None or found["content"].get("kind") == "labels":
                continue
            content = found["content"]
            settings = dict(content["calculator"])
            # each element of the crystals has its own
            own = settings.pop("pseudopotentials", None) or {}
            differ = [e for e, f in own.items() if files.setdefault(e, f) != f]
            if kept is None:
                kept = settings
            differ += [
                k for k in sorted({*kept, *settings}) if kept.get(k) != settings.get(k)
            ]
            probe = probes.setdefault(content["crystal"], content["probe"])
            if not _same_probe(probe, content["probe"]):
                differ.append("the energy of a shaken crystal")
            if differ:
                raise InvalidParameter(
                    f"{self.__folder} holds the numbers of two calculators, which "
                    f"differ in {', '.join(differ)}: {path.name} is not of the one "
                    "that gave the files before it; keep each in a folder of its own"
                )
        if kept is None:
            raise InvalidParameter(f"{self.__folder} holds no numbers of a reference")
        return {**kept, "pseudopotentials": files} if files else kept


def _same_probe(stored: Any, now: Any) -> bool:
    """Whether two calculators gave a shaken crystal the same energy and forces."""
    if stored is None or now is None or "energy" not in stored or "energy" not in now:
        return stored == now
    return (
        abs(stored["energy"] - now["energy"]) < _SAME_ENERGY
        and np.abs(np.subtract(stored["forces"], now["forces"])).max() < _SAME_FORCES
    )


@dataclass(frozen=True)
class _Outcome:
    """What a function gave of a crystal: numbers, or why there are none."""

    numbers: dict[str, Quantity]
    failure: str | None = None
    seconds: float = 0.0
    frames: list[dict[str, Any]] = field(default_factory=list)


def _evaluate(check: Check, calculator: Any, crystal: System) -> _Outcome:
    begun = time.perf_counter()

    def failed(why: str) -> _Outcome:
        return _Outcome({}, why, time.perf_counter() - begun)

    try:
        found = check.function(calculator, crystal, **check.options)
    except Cancelled:
        raise
    except _FAILURES as error:
        return failed(_told(error))
    if check.reference == "frames":
        if isinstance(found, System) or not isinstance(found, Iterable):
            found = [None]
        frames = list(found)
        if not all(isinstance(f, System) for f in frames):
            raise InvalidParameter(
                f"the check {check.name} must give a list of Systems"
            )
        try:
            kept = [_labelled(f, calculator) for f in frames]
        except Cancelled:
            raise
        except _FAILURES as error:
            return failed(_told(error))
        return _Outcome({}, None, time.perf_counter() - begun, kept)
    if not isinstance(found, Mapping):
        found = {check.name: found}
    numbers = {}
    for name, value in found.items():
        try:
            numbers[str(name)] = (
                value if isinstance(value, Quantity) else Quantity(value)
            )
        except InvalidParameter:
            raise InvalidParameter(
                f"the check {check.name} must give a number, a Quantity or a dict of "
                f"them, not {type(value).__name__}"
            ) from None
    bad = [n for n, q in numbers.items() if not math.isfinite(q.value + q.error)]
    if bad:
        return failed(f"{', '.join(bad)} is not a finite number")
    return _Outcome(numbers, None, time.perf_counter() - begun)


def _told(error: BaseException) -> str:
    return f"{type(error).__name__}: {' '.join(str(error).split())}"[:300]


def _labelled(frame: System, calculator: Any) -> dict[str, Any]:
    """A frame as JSON holds it, with the energy, forces and virial that a
    calculator gives it."""
    drop = [c for c in ("forces", "velocities", "image") if c in frame.table.columns]
    frame = System(
        table=frame.table.drop(drop),
        box=frame.box,
        info={k: v for k, v in frame.info.items() if isinstance(v, (int, float))},
    )
    return {
        "system": _known(frame) | {"origin": frame.box.origin.tolist()},
        "info": dict(frame.info),
        **_label(frame, calculator),
    }


def _label(frame: System, calculator: Any) -> dict[str, Any]:
    made = _ready(calculator, frame).compute(frame, ("energy", "forces", "virial"))
    return {
        "energy": float(made.energy),
        "forces": np.asarray(made.forces, dtype=np.float64).tolist(),
        "virial": np.asarray(made.virial, dtype=np.float64).tolist(),
    }


def _frame(kept: Mapping[str, Any]) -> System:
    """The frame of what _labelled gave."""
    system = kept["system"]
    columns = {k: v for k, v in system["columns"].items() if k != "element"}
    box = Box(np.array(system["box"]), origin=system["origin"], pbc=system["pbc"])
    positions = np.array(columns.pop("positions"))
    made = System(positions, box, elements=system["columns"]["element"])
    if columns:
        made = made.with_columns(**{k: np.array(v) for k, v in columns.items()})
    return made


class _Source:
    """A calculator, and what it gave of the crystals."""

    def __init__(
        self,
        name: str,
        given: Any,
        store: _Store,
        crystals: Mapping[str, System],
        relax: Mapping[str, Any],
        log: Callable[[str], None],
        *,
        only_stored: bool = False,
        made: Callable[[], None] = lambda: None,
    ):
        self.name = name
        self.store = store
        self.only_stored = only_stored
        # by file, whether its numbers were stored or computed
        self.origins: dict[str, str] = {}
        self.__given = given
        self.__crystals = crystals
        self.__relax = dict(relax)
        self.__log = log
        self.__on_made = made
        self.__calculator: Any = None
        self.__relaxations: dict[str, Any] = {}
        self.__probes: dict[str, Any] = {}
        self.__kept: dict[str, Any] | None = None

    # what is not known yet, for jobs to compute: here all is computed at once
    wanted: tuple = ()

    @property
    def is_made(self) -> bool:
        return self.__calculator is not None

    @property
    def calculator(self) -> Any:
        """The calculator, made when it is needed first."""
        if self.__calculator is None:
            self.__calculator = _made(self.__given, self.name)
            self.__on_made()
        return self.__calculator

    def release(self) -> None:
        """Lets the calculator go, and its memory on a GPU with it."""
        self.__calculator = None

    def test_rows(self, compute: Callable[[Any], list[dict]]) -> list[dict]:
        """What a function gives of the calculator: its errors on the test frames."""
        return compute(self.calculator)

    def compared(self, compute: Callable[[], str]) -> str:
        """What a function says of the labels of the test frames."""
        return compute()

    def settings(self) -> dict[str, Any]:
        """The settings of the calculator, or of that which gave what is stored."""
        if self.__kept is None:
            if self.only_stored:
                self.__kept = self.store.calculator()
            else:
                elements = {e for s in self.__crystals.values() for e in _elements(s)}
                self.__kept = _identity(self.calculator, sorted(elements))
        return self.__kept

    def __probe(self, name: str) -> dict[str, Any] | None:
        """Numbers that show whether a calculator is the one of a file, for those
        whose settings do not say all; None for a DFT, whose settings do."""
        if isinstance(self.calculator, (DFT, VASP)):
            return None
        if name not in self.__probes:
            shaken = _probe(self.__crystals[name])
            try:
                r = _ready(self.calculator, shaken).compute(
                    shaken, ("energy", "forces")
                )
                self.__probes[name] = {
                    "energy": float(r.energy) / len(shaken),
                    "forces": np.asarray(r.forces, dtype=np.float64).tolist(),
                }
            except Cancelled:
                raise
            except _FAILURES as error:
                self.__probes[name] = {"failure": _told(error)}
        return self.__probes[name]

    def __key(self, name: str) -> dict[str, Any]:
        """What every number on a crystal depends on besides the calculator."""
        return {
            "format": 1,
            "crystal": _known(self.__crystals[name]),
            "relaxation": self.__relax,
        }

    def __stored(
        self, file: str, crystal: str, key: Any, compute: Callable[[], dict | None]
    ) -> dict[str, Any] | None:
        """The content of a file, computed if there is none; None, and nothing
        stored, where the computation gives none."""
        elements = sorted(_elements(self.__crystals[crystal]))
        calculator = _identity(self.calculator, elements)
        probe = self.__probe(crystal)
        found = self.store.get(file, key, calculator)
        if found is not None and _same_probe(found["probe"], probe):
            self.origins[file] = f"stored {found['written']}"
            return found
        made = compute()
        if made is None:
            return None
        made = {**made, "probe": probe, "crystal": _hash(key["crystal"])}
        self.store.put(file, key, calculator, made)
        self.origins[file] = "computed in this run"
        return made

    def crystal(self, name: str) -> tuple[System | None, str | None]:
        """A crystal relaxed by the calculator, and what became of it; None and the
        reason where that failed."""
        if name in self.__relaxations:
            return self.__relaxations[name]
        crystal = self.__crystals[name]
        why = [""]

        def compute():
            begun = time.perf_counter()
            try:
                relaxed = _relaxed(
                    crystal, _ready(self.calculator, crystal), "full", **self.__relax
                )
            except Cancelled:
                raise
            except _FAILURES as error:
                why[0] = f"the crystal did not relax: {_told(error)}"
                self.__log(f"{self.name} {name}: {why[0]}")
                return None
            seconds = time.perf_counter() - begun
            self.__log(f"{self.name} {name} relaxed in {seconds:.1f} s")
            return {
                "box": relaxed.box.matrix.tolist(),
                "origin": relaxed.box.origin.tolist(),
                "positions": relaxed["positions"].tolist(),
                "energy": relaxed.info["energy"],
                "became": _became(crystal, relaxed),
                "seconds": seconds,
            }

        key = {**self.__key(name), "check": "relaxation of the crystal"}
        found = self.__stored(f"{name}-relaxed", name, key, compute)
        if found is None:
            made = (None, why[0])
        else:
            box = Box(np.array(found["box"]), origin=found["origin"])
            table = crystal.with_columns(positions=np.array(found["positions"])).table
            info = {"energy": found["energy"]}
            made = (System(table=table, box=box, info=info), found["became"])
        self.__relaxations[name] = made
        return made

    @staticmethod
    def file(check: str, name: str, state: _State | None) -> str:
        """The name of the file of a check, without its hash."""
        at = (
            ""
            if state is None
            else f"-{str(state).replace(', ', '-').replace(' ', '')}"
        )
        return f"{name}-{check}{at}"

    def outcome(self, check: Check, name: str, state: _State | None) -> _Outcome:
        """What a check gives of a crystal, at a state or at rest."""
        source = None
        if not str(getattr(check.function, "__module__", "")).startswith("mdapy."):
            try:
                source = _hash(inspect.getsource(check.function))
            except (OSError, TypeError):
                pass
        failure = ["", 0.0]

        def compute():
            crystal, became = self.crystal(name)
            if crystal is None:
                failure[0] = became
                return None
            if state is not None:
                crystal = crystal.with_info(**state._asdict())
            made = _evaluate(check, _ready(self.calculator, crystal), crystal)
            self.__log(
                f"{self.name} {self.file(check.name, name, state)} in {made.seconds:.1f} s"
                + (f" {made.failure}" if made.failure else "")
            )
            if made.failure is not None:
                failure[:] = made.failure, made.seconds
                return None
            return {
                "numbers": {
                    n: [q.value, q.error, q.became or became]
                    for n, q in made.numbers.items()
                },
                "frames": made.frames,
                "function": source,
                "seconds": made.seconds,
            }

        key = {
            **self.__key(name),
            "check": check.name,
            "version": check.version,
            "options": _known(check.options),
        }
        if state is not None:
            key["state"] = list(state)
        file = self.file(check.name, name, state)
        if self.only_stored:
            self.settings()  # refuses a folder of two calculators
            found = self.store.find(file, key)
            if found is None:
                return _Outcome({}, _MISSING)
            self.origins[file] = f"stored {found['written']}"
        else:
            found = self.__stored(file, name, key, compute)
        if found is None:
            return _Outcome({}, *failure)
        if found["function"] != source:
            warnings.warn(
                f"the function of the check {check.name} is not the one that gave the "
                f"stored numbers of {name} with {self.name}; if it gives other numbers, "
                "raise its version",
                stacklevel=4,
            )
        numbers = {
            n: Quantity(value, error, became=became)
            for n, (value, error, became) in found["numbers"].items()
        }
        return _Outcome(numbers, None, found["seconds"], found["frames"])

    def labels(
        self, item: Sequence[Any], frames: Sequence[Mapping], only: int | None = None
    ) -> list[dict] | str:
        """The energy, forces and virial of frames that a potential gave in a check
        of a crystal at a state, each a file of its own; or why there are none."""
        potential, *of = item
        file = f"{potential}-{self.file(*of)}"
        made = []
        fresh = False
        for k, kept in enumerate(frames):
            if only not in (None, k):
                continue
            key = {"format": 1, "frame": kept["system"]}
            name = f"{file}-label-{k}"
            if self.only_stored:
                found = self.store.find(name, key)
                if found is None:
                    return _MISSING
                self.origins[name] = f"stored {found['written']}"
                made.append(found)
                continue
            frame = _frame(kept)
            calculator = _identity(self.calculator, sorted(_elements(frame)))
            found = self.store.get(name, key, calculator)
            surely = isinstance(self.calculator, (DFT, VASP))
            if found is not None and not surely and not made:
                # the first tells whether it is the same potential
                again = _label(frame, self.calculator)
                per = len(frame)
                one = {"energy": found["energy"] / per, "forces": found["forces"]}
                two = {"energy": again["energy"] / per, "forces": again["forces"]}
                if not _same_probe(one, two):
                    fresh = True
            if found is None or fresh:
                begun = time.perf_counter()
                try:
                    found = _label(frame, self.calculator)
                except Cancelled:
                    raise
                except _FAILURES as error:
                    return _told(error)
                found["kind"] = "labels"
                self.store.put(name, key, calculator, found)
                seconds = time.perf_counter() - begun
                self.__log(f"{self.name} {name} in {seconds:.1f} s")
                self.origins[name] = "computed in this run"
            else:
                self.origins[name] = f"stored {found['written']}"
            made.append(found)
        return made


class _FromJobs:
    """In the place of a _Source where jobs compute: what the files of the items hold.
    An item without a file is noted in ``wanted``."""

    only_stored = False
    is_made = True

    def __init__(
        self,
        name: str,
        read: Callable[[list], dict[str, Any] | None],
        kind: str = "check",
    ):
        self.name = name
        self.__kind = kind
        self.wanted: list[list] = []
        self.origins: dict[str, str] = {}
        self.__read = read
        self.__settings: dict[str, Any] | None = None

    def __get(self, item: list) -> tuple[Any, str | None]:
        """What an item gave, or why there is nothing."""
        found = self.__read(item)
        if found is None:
            self.wanted.append(item)
            return None, "a job is to compute it"
        if "lost" in found:
            return None, found["lost"]
        self.origins |= found["origins"]
        if self.__settings not in (None, found["settings"]):
            raise InvalidParameter(
                f"{self.name} is not the same calculator in all jobs of this run: "
                "delete the folder jobs and run the script again"
            )
        self.__settings = found["settings"]
        return found["result"], None

    def settings(self) -> dict[str, Any]:
        return self.__settings or {"calculator": self.name}

    def release(self) -> None:
        pass

    def test_rows(self, compute: Callable[[Any], list[dict]]) -> list[dict]:
        rows, why = self.__get(["errors", self.name])
        if why is None:
            return rows
        row = {"potential": self.name, "level": 0, "check": "errors", "crystal": "all"}
        return [{**row, "quantity": "errors", "passed": False, "note": why}]

    def compared(self, compute: Callable[[], str]) -> str:
        text, why = self.__get(["labels of the test"])
        return text if why is None else f"not compared: {why}"

    def outcome(self, check: Check, name: str, state: _State | None) -> _Outcome:
        found, why = self.__get([self.__kind, self.name, check.name, name, state])
        return _Outcome({}, why) if why is not None else _outcome_of(found)

    def labels(
        self, item: Sequence[Any], frames: Sequence[Mapping]
    ) -> list[dict] | str:
        found = [self.__get(["label", *item, k]) for k in range(len(frames))]
        missing = [why for _, why in found if why is not None]
        missing += [text for text, _ in found if isinstance(text, str)]
        return missing[0] if missing else [labels[0] for labels, _ in found]


def _kept(outcome: _Outcome) -> dict[str, Any]:
    """An outcome as JSON holds it."""
    numbers = {n: [q.value, q.error, q.became] for n, q in outcome.numbers.items()}
    return {**vars(outcome), "numbers": numbers}


def _outcome_of(kept: Mapping[str, Any]) -> _Outcome:
    numbers = {n: Quantity(v, e, became=b) for n, (v, e, b) in kept["numbers"].items()}
    return _Outcome(**{**kept, "numbers": numbers})


def _elements(frame: System) -> dict[str, int]:
    """The number of atoms of each element."""
    counts = frame.table["element"].cast(pl.String).value_counts()
    return dict(sorted(counts.rows()))
