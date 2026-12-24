# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The validation of potentials: properties of crystals computed with each and
with a reference, compared with tolerances.

A number of the reference is a file, named after a hash of all it depends on and
written under another name first, so that one which is there under the right name
is whole. It holds a hash of itself; one that does not agree is made again. No lock
is needed: two processes may compute a number twice, but write the same file.
"""

import base64
import hashlib
import html
import inspect
import io
import json
import math
import os
import re
import time
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from mdapy.calculators import DFT, VASP, Calculator, CalculatorResult
from mdapy.core.box import Box
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import Cancelled, InvalidParameter, MdapyError
from mdapy.io import read_trajectory
from mdapy.io._files import open_output
from mdapy.mlip._active import _bare, _read_json, _settings, _write_json
from mdapy.mlip._training import predict
from mdapy.mlip.checks import (
    METALS,
    Check,
    Quantity,
    _became,
    _is_number,
    _relaxed,
)
from mdapy.transform import replicate

# raised by a potential that cannot describe a structure, and no mistake of the
# script
_FAILURES = (MdapyError, ArithmeticError, np.linalg.LinAlgError, MemoryError)
# given as the reference: its stored numbers and nothing else
_STORED = "stored"
_MISSING = "no reference: it is not among the stored numbers"
# the name of the file that tells whether the labels are those of the calculator
_LABELS = "labels"
# the check of the errors on the test frames
_ERRORS = "errors"
# how far the energy, in eV per atom, and the forces, in eV/Å, of a shaken crystal
# may be from those stored for the calculator to count as the same
_SAME_ENERGY, _SAME_FORCES = 1e-5, 1e-3
# the same for the test frames, whose labels another code or mesh may have made
_LABEL_ENERGY, _LABEL_FORCES = 1e-3, 1e-2
# what the calculator of the labels and that of the references must share
_SHARED = (
    *("encut", "ecutrho", "functional", "smearing", "sigma", "hubbard", "charge"),
    *("electron_temperature", "spin_orbit", "total_magnetization"),
)
_COLUMNS = {
    "potential": pl.String,
    "level": pl.Int32,
    "check": pl.String,
    "crystal": pl.String,
    "quantity": pl.String,
    "unit": pl.String,
    "value": pl.Float64,
    "value_error": pl.Float64,
    "reference": pl.Float64,
    "reference_error": pl.Float64,
    "source": pl.String,
    "error": pl.Float64,
    "tolerance": pl.Float64,
    "passed": pl.Boolean,
    "became": pl.String,
    "note": pl.String,
    "seconds": pl.Float64,
}


class _Moments(Calculator):
    """A calculator that starts from the column ``magmoms`` of each system it gets,
    whichever way it takes its moments."""

    def __init__(self, calculator: Any):
        self.__calculator = calculator
        for name in ("cutoff", "elements", "implemented", "device", "precision"):
            setattr(self, name, getattr(calculator, name, getattr(self, name, None)))
        self._takes_wider_lists = getattr(calculator, "_takes_wider_lists", False)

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
    if any("magmoms" in s.table.columns for s in systems):
        return _Moments(calculator)
    return calculator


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


def _told_options(value: Any) -> Any:
    """The options for a reader: of a System how it prints."""
    if isinstance(value, System):
        return str(value).splitlines()[0]
    if isinstance(value, Mapping):
        return {str(k): _told_options(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_told_options(v) for v in value]
    return _known(value)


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
    """The numbers of the reference, a file each."""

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
        for path in sorted(self.__folder.glob(f"{self.__stem(name, key)}-*.json")):
            found = self.__read(path)
            if found is not None:
                return found["content"]
        return None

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
            if found is None or found["content"]["name"] == _LABELS:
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


def _verdict(error: float, noise: float, tolerance: float) -> bool | None:
    """Whether an error with a standard error is within a tolerance, None where
    the noise does not tell."""
    if abs(error) + 2 * noise <= tolerance:
        return True
    return False if abs(error) - 2 * noise > tolerance else None


def _reversed(value: Quantity, reference: Quantity, limit: float) -> bool | None:
    """Whether two numbers have opposite signs, the reference and the difference
    beyond a limit; None where the noise does not tell."""
    if value.value * reference.value >= 0:
        return False
    noise = math.hypot(value.error, reference.error)
    error = abs(value.value - reference.value)
    if abs(reference.value) <= limit or error <= limit:
        return False
    certain = (
        abs(value.value) > 2 * value.error
        and abs(reference.value) - 2 * reference.error > limit
        and error - 2 * noise > limit
    )
    return True if certain else None


@dataclass(frozen=True)
class ValidationResult(Result):
    """The numbers of potentials beside those of a reference. ``print`` shows them
    potential by potential.

    Attributes
    ----------
    table : polars.DataFrame
        One row per potential, check, crystal and quantity: potential (String),
        level (Int32), check, crystal, quantity, unit (String), value, value_error,
        reference, reference_error (Float64), source (String), error, tolerance
        (Float64), passed (Boolean), became, note (String) and seconds (Float64).
        ``error`` is the value less the reference; ``passed`` is null where there is
        no verdict, for which ``note`` gives the reason; ``became`` is what the
        structure turned into; ``seconds`` is the time of the potential for all
        numbers of the check on the crystal.
    settings : dict
        How the numbers were made: the version of MDAPY, the settings of the
        reference and whether each of its numbers was computed or stored, whether the
        labels of the test frames were compared with it, the settings of each potential, the limits of the relaxations, and the
        options and versions of the checks.
    """

    table: pl.DataFrame
    settings: dict[str, Any]

    @property
    def failed(self) -> pl.DataFrame:
        """The rows that did not pass, of the same columns."""
        return self.table.filter(pl.col("passed").eq(False).fill_null(False))

    def __str__(self) -> str:
        blocks = []
        for (name,), rows in self.table.group_by("potential", maintain_order=True):
            passed = rows["passed"]
            none = int(passed.is_null().sum())
            blocks.append(
                f"{name}: {int(passed.sum() or 0)} passed, "
                f"{int((~passed).sum() or 0)} failed, {none} without a verdict"
            )
            blocks.append(_text(rows))
        return "\n".join(blocks)

    def report(self, path: str | os.PathLike) -> None:
        """Writes the results as one HTML file with its pictures inside: how many
        numbers passed and failed, the errors over their tolerances, what failed,
        what has no verdict, all numbers, and the settings.

        Parameters
        ----------
        path : str or os.PathLike
            The file, such as ``report.html``; it is replaced if it exists.
        """
        undecided = pl.col("passed").is_null()
        parts = [
            _counts(self.table),
            *(
                f'<h2>{html.escape(name)}</h2><img src="data:image/png;base64,'
                f'{picture}" alt="error over tolerance of each number">'
                for name, picture in _pictures(self.table)
            ),
            "<h2>Failed</h2>",
            _html_table(self.failed),
            "<h2>Without a verdict</h2>",
            _html_table(self.table.filter(undecided)),
            "<h2>All numbers</h2>",
            _html_table(self.table),
            "<h2>Settings</h2><pre>",
            html.escape(json.dumps(self.settings, indent=1, ensure_ascii=False)),
            "</pre>",
        ]
        with open_output(path) as file:
            file.write(_PAGE.replace("BODY", "\n".join(parts)).encode())


_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Validation</title><style>
body { font: 15px/1.5 system-ui, sans-serif; color: #222; margin: 2em auto;
  max-width: 72em; padding: 0 1em; }
table { border-collapse: collapse; margin: 1em 0; display: block; overflow-x: auto; }
th, td { text-align: left; padding: .2em .8em; border-bottom: 1px solid #ddd; }
td.failed { font-weight: 600; }
img { max-width: 100%; }
pre { background: #f5f5f5; padding: 1em; overflow-x: auto; }
</style></head><body><h1>Validation</h1>
BODY
</body></html>
"""


def _cells(names: Iterable[str], tag: str = "td") -> str:
    cells = "".join(
        f"<{tag}{' class=failed' if name.startswith('FAILED') else ''}>{html.escape(name)}</{tag}>"
        for name in names
    )
    return f"<tr>{cells}</tr>"


def _html_table(rows: pl.DataFrame) -> str:
    if not len(rows):
        return "<p>None.</p>"
    potentials = [("potential",), *((name,) for name in rows["potential"])]
    lines = [p + line for p, line in zip(potentials, _lines(rows))]
    return f"<table>{_cells(lines[0], 'th')}{''.join(map(_cells, lines[1:]))}</table>"


def _counts(table: pl.DataFrame) -> str:
    """How many numbers of each check passed, by potential; no sum of them, as
    that would be a score."""
    checks = list(dict.fromkeys(table["check"]))
    lines = [_cells(["passed of those with a verdict", *checks], "th")]
    for (name,), rows in table.group_by("potential", maintain_order=True):
        cells = [str(name)]
        for check in checks:
            judged = rows.filter(pl.col("check") == check)["passed"].drop_nulls()
            cells.append(
                f"{int(judged.sum())} of {len(judged)}" if len(judged) else "-"
            )
        lines.append(_cells(cells))
    return f"<table>{''.join(lines)}</table>"


def _pictures(table: pl.DataFrame) -> Iterable[tuple[str, str]]:
    """For each crystal, the errors over the tolerances as a PNG in base 64."""
    from matplotlib import pyplot as plt

    from mdapy.visualization import plot

    shown = table.filter(
        pl.col("error").is_not_null() & (pl.col("tolerance") > 0)
    ).with_columns(ratio=pl.col("error") / pl.col("tolerance"))
    for (crystal,), rows in shown.group_by("crystal", maintain_order=True):
        names = list(dict.fromkeys(rows.select("check", "quantity").iter_rows()))
        place = {name: -k for k, name in enumerate(names)}
        with plot.style():
            fig, ax = plot.figure("double", 25 + 5 * len(names))
            ax.axvspan(-1, 1, color="0.9", lw=0)
            markers = "osD^vP*X"
            for k, ((name,), own) in enumerate(
                rows.group_by("potential", maintain_order=True)
            ):
                y = [place[n] for n in own.select("check", "quantity").iter_rows()]
                ax.plot(own["ratio"], y, markers[k % len(markers)], label=name)
            ax.set_xscale("symlog", linthresh=1)
            ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}")
            ax.set_ylim(-len(names) + 0.4, 0.6)
            ax.set_yticks(
                list(place.values()), [f"{c}: {q}".replace("_", " ") for c, q in names]
            )
            ax.set_xlabel("error / tolerance")
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=4)
            data = io.BytesIO()
            fig.savefig(data, format="png", dpi=150, bbox_inches="tight")
            plt.close(fig)
        yield str(crystal), base64.b64encode(data.getvalue()).decode()


def _lines(rows: pl.DataFrame) -> list[tuple[str, ...]]:
    """The names of the columns and the rows as texts."""

    def number(value: float | None, spread: float | None = None) -> str:
        if value is None:
            return "-"
        text = f"{value:.4g}"
        return f"{text} ± {spread:.1g}" if spread else text

    lines = [
        (
            "crystal",
            "check",
            "quantity",
            "value",
            "reference",
            "error",
            "within",
            "verdict",
        )
    ]
    for r in rows.iter_rows(named=True):
        verdict = {True: "passed", False: "FAILED", None: "-"}[r["passed"]]
        told = "; ".join(
            t for t in (r["became"] and f"became {r['became']}", r["note"]) if t
        )
        unit = f" {r['unit']}" if r["unit"] and r["value"] is not None else ""
        lines.append(
            (
                r["crystal"],
                r["check"],
                r["quantity"],
                number(r["value"], r["value_error"]) + unit,
                number(r["reference"], r["reference_error"]),
                "-" if r["error"] is None else f"{r['error']:+.3g}",
                number(r["tolerance"]),
                f"{verdict}  {told}".rstrip(),
            )
        )
    return lines


def _text(rows: pl.DataFrame) -> str:
    """Rows as lines of text in columns."""
    lines = _lines(rows)
    widths = [max(len(line[k]) for line in lines) for k in range(7)]
    return "\n".join(
        "  "
        + "  ".join([*(t.ljust(w) for t, w in zip(line, widths)), line[7]]).rstrip()
        for line in lines
    )


class Validation:
    """Compares potentials with a reference in the properties of crystals, such as
    their phases, elastic constants, defects and phonons.

    Each potential relaxes each crystal and computes the properties at its own
    lattice constants, as the reference does. The numbers of the reference are
    computed once and kept in files, for every potential and every later run.

    Parameters
    ----------
    folder : str or os.PathLike
        The folder of the log, the table and the references, made if it is not
        there.
    crystals : dict of str to System
        The crystals by name, with the column ``element``. A column ``magmoms``, the
        initial moments in Bohr magnetons, (N,) or (N, 3) float64, goes with the
        atoms into every structure made of them.
    reference : Calculator, callable or "stored", optional
        The calculator of the references, or a function of nothing that gives it,
        called when a number is needed. ``"stored"`` takes the numbers that are in the
        folder of the references and computes none, as where the calculator cannot
        run; they must be of one calculator. Default None: only ``values``.
    label : Calculator or callable, optional
        The calculator that made the labels of ``test``, where it is not
        ``reference``.
    values : dict, optional
        Known numbers that take the place of the reference:
        ``{crystal: {check: {quantity: number}}}``, a number or a ``Quantity`` with
        its error and source; ``{crystal: {check: number}}`` for a check of one number.
    test : str, os.PathLike or sequence of System, optional
        Labelled frames never trained on, or their file, for the errors of energy,
        forces and virial.
    checks : sequence of Check, optional
        The checks, in their order; of two of the same name the later counts.
        Default ``checks.METALS``.
    tolerances : dict, optional
        Tolerances that take the place of those of the checks, in their units:
        ``{check: number}`` or ``{check: {quantity: number}}``; those of the test
        frames are ``{"errors": {"energy": ..., "forces": ..., "virial": ...}}``.
    atom_energies : dict of str to float64, optional
        The energy of each element in eV that was taken off the labels for the
        training.
    references : str or os.PathLike, optional
        The folder of the numbers of the reference, to share it between validations.
        Default ``references`` in ``folder``.
    max_force : float64, optional
        Convergence of the relaxations in eV/Å, of potential and reference alike.
        Default 0.01.
    max_stress : float64, optional
        Convergence of the stress of the crystals in GPa. Default 0.05.
    max_steps : int32, optional
        Largest number of steps of each relaxation. Default 500.

    Raises
    ------
    InvalidParameter
        If a parameter is not valid.
    """

    def __init__(
        self,
        folder: str | os.PathLike,
        crystals: Mapping[str, System],
        *,
        reference: Any = None,
        label: Any = None,
        values: Mapping[str, Mapping[str, Any]] | None = None,
        test: str | os.PathLike | Iterable[System] | None = None,
        checks: Sequence[Check] = METALS,
        tolerances: Mapping[str, Any] | None = None,
        atom_energies: Mapping[str, float] | None = None,
        references: str | os.PathLike | None = None,
        max_force: float = 0.01,
        max_stress: float = 0.05,
        max_steps: int = 500,
    ):
        if not isinstance(crystals, Mapping):
            raise InvalidParameter("crystals must be a dict of Systems by name")
        self.__crystals = {}
        for name, crystal in crystals.items():
            crystal = _bare(crystal)
            if not len(crystal) or "element" not in crystal.table.columns:
                raise InvalidParameter(
                    f"the crystal {name} needs atoms with the column element"
                )
            if not crystal.box.pbc.all():
                raise InvalidParameter(f"the crystal {name} must be periodic")
            self.__crystals[str(name)] = System(table=crystal.table, box=crystal.box)
        self.__relax = {"max_force": max_force, "max_steps": max_steps}
        for name, value in (*self.__relax.items(), ("max_stress", max_stress)):
            if not _is_number(value) or not value > 0:
                raise InvalidParameter(f"{name} must be positive, not {value!r}")
        self.__max_stress = max_stress
        self.__checks = {}
        for check in checks:
            if not isinstance(check, Check):
                raise InvalidParameter(
                    f"checks holds Check objects, not {type(check).__name__}"
                )
            if check.name == _ERRORS:
                raise InvalidParameter(f"the name {_ERRORS} is that of the test frames")
            options = {
                k: self.__relax[k] if v is None and k in self.__relax else v
                for k, v in check.options.items()
            }
            _known(options)
            self.__checks[check.name] = replace(check, options=options)
        self.__tolerances = {} if tolerances is None else tolerances
        self.__no_strangers(self.__tolerances, "tolerances", {*self.__checks, _ERRORS})
        self.__values = {}
        self.__no_strangers(values or {}, "values", self.__crystals)
        for crystal, of_checks in (values or {}).items():
            self.__no_strangers(of_checks, f"values of {crystal}", self.__checks)
            for name, given in of_checks.items():
                if not isinstance(given, Mapping):
                    given = {name: given}
                self.__values[crystal, name] = {
                    k: v if isinstance(v, Quantity) else Quantity(v)
                    for k, v in given.items()
                }
        self.__atom_energies = dict(atom_energies or {})
        if test is None:
            self.__test = []
        elif isinstance(test, (str, os.PathLike)):
            with read_trajectory(test) as frames:
                self.__test = list(frames)
        else:
            self.__test = list(test)
        self.__only_stored = isinstance(reference, str)
        if self.__only_stored and reference != _STORED:
            raise InvalidParameter(
                f'reference must be a calculator, a function that gives one, "{_STORED}" '
                f"or None, not {reference!r}"
            )
        self.__given = {"reference": reference, "label": label}
        self.__labels = None
        self.__origins: dict[str, str] = {}
        self.__calculators: dict[str, Any] = {}
        self.__folder = Path(folder)
        self.__folder.mkdir(parents=True, exist_ok=True)
        self.__store = _Store(
            self.__folder / "references" if references is None else Path(references)
        )
        self.__relaxations: dict[str, Any] = {}
        self.__same: dict[str, Any] = {}
        self.__kept: dict[str, Any] | None = None

    @staticmethod
    def __no_strangers(given: Mapping, what: str, known: Iterable[str]) -> None:
        if not isinstance(given, Mapping):
            raise InvalidParameter(f"{what} must be a dict")
        strange = [name for name in given if name not in known]
        if strange:
            raise InvalidParameter(f"{what}: {strange} is none of {sorted(known)}")

    def __log(self, text: str) -> None:
        with open(self.__folder / "log.txt", "a", encoding="utf-8") as file:
            file.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")

    def __calculator(self, which: str) -> Any:
        """The reference or the calculator of the labels, made when needed."""
        if which not in self.__calculators:
            self.__calculators[which] = _made(self.__given[which], which)
            both = [self.__calculators.get(n) for n in ("label", "reference")]
            if all(isinstance(c, DFT) for c in both):
                self.__must_agree(*both)
        return self.__calculators[which]

    def __must_agree(self, label: Any, reference: Any) -> None:
        differ = [
            name for name in _SHARED if getattr(label, name) != getattr(reference, name)
        ]
        systems = (*self.__crystals.values(), *self.__test)
        elements = sorted({e for s in systems for e in _elements(s)})
        files = [
            {e: _file_hash(c._pseudopotential_file(e)) for e in elements}
            for c in (label, reference)
        ]
        if files[0] != files[1]:
            differ.append("pseudopotentials")
        if differ:
            raise InvalidParameter(
                f"label and reference differ in {', '.join(differ)}, so the potential "
                "would be blamed for the difference of the two; only the mesh of k "
                "points may differ"
            )

    # -- the reference

    def __reference_key(self, name: str) -> dict[str, Any]:
        """What every number of the reference on a crystal depends on besides its
        calculator."""
        return {
            "format": 1,
            "crystal": _known(self.__crystals[name]),
            "relaxation": {**self.__relax, "max_stress": self.__max_stress},
        }

    def __probed(self, name: str) -> dict[str, Any] | None:
        """Numbers that show whether a calculator is the one of a file, for those
        whose settings do not say all; None for a DFT, whose settings do."""
        calculator = self.__calculator("reference")
        if isinstance(calculator, (DFT, VASP)):
            return None
        if name not in self.__same:
            shaken = _probe(self.__crystals[name])
            try:
                r = _ready(calculator, shaken).compute(shaken, ("energy", "forces"))
                self.__same[name] = {
                    "energy": float(r.energy) / len(shaken),
                    "forces": np.asarray(r.forces, dtype=np.float64).tolist(),
                }
            except Cancelled:
                raise
            except _FAILURES as error:
                self.__same[name] = {"failure": _told(error)}
        return self.__same[name]

    def __stored(
        self, name: str, crystal: str, key: Any, compute: Callable[[], dict | None]
    ) -> dict[str, Any] | None:
        """The content of a file of the reference, computed if there is none;
        None, and nothing stored, where the computation gives none."""
        elements = sorted(_elements(self.__crystals[crystal]))
        calculator = _identity(self.__calculator("reference"), elements)
        probe = self.__probed(crystal)
        found = self.__store.get(name, key, calculator)
        if found is not None and _same_probe(found["probe"], probe):
            self.__origins[name] = f"stored {found['written']}"
            return found
        made = compute()
        if made is None:
            return None
        made = {**made, "probe": probe, "crystal": _hash(key["crystal"])}
        self.__store.put(name, key, calculator, made)
        self.__origins[name] = "computed in this run"
        return made

    def __reference_crystal(self, name: str) -> tuple[System | None, str | None]:
        """The crystal relaxed by the reference, and what became of it; None and
        the reason where that failed."""
        if name in self.__relaxations:
            return self.__relaxations[name]
        crystal = self.__crystals[name]
        why = [""]

        def compute():
            begun = time.perf_counter()
            relaxed, became = self.__relaxed(self.__calculator("reference"), crystal)
            seconds = time.perf_counter() - begun
            self.__log(f"reference {name} relaxed in {seconds:.1f} s")
            if relaxed is None:
                why[0] = became
                return None
            return {
                "box": relaxed.box.matrix.tolist(),
                "origin": relaxed.box.origin.tolist(),
                "positions": relaxed["positions"].tolist(),
                "energy": relaxed.info["energy"],
                "became": became,
                "seconds": seconds,
            }

        key = {**self.__reference_key(name), "check": "relaxation of the crystal"}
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

    def __relaxed(
        self, calculator: Any, crystal: System
    ) -> tuple[System | None, str | None]:
        """A crystal relaxed by a calculator and what it became; None and the
        reason where it failed."""
        try:
            end = _relaxed(
                crystal,
                _ready(calculator, crystal),
                "full",
                max_stress=self.__max_stress,
                **self.__relax,
            )
            return end, _became(crystal, end)
        except Cancelled:
            raise
        except _FAILURES as error:
            return None, _told(error)

    def __reference_numbers(self, check: Check, name: str) -> _Outcome:
        """The numbers of a check with the reference."""
        source = None
        if not str(getattr(check.function, "__module__", "")).startswith("mdapy."):
            try:
                source = _hash(inspect.getsource(check.function))
            except (OSError, TypeError):
                pass
        failure = [""]

        def compute():
            crystal, became = self.__reference_crystal(name)
            if crystal is None:
                failure[0] = became
                return None
            made = _evaluate(
                check, _ready(self.__calculator("reference"), crystal), crystal
            )
            self.__log(
                f"reference {name} {check.name} in {made.seconds:.1f} s"
                + (f" {made.failure}" if made.failure else "")
            )
            if made.failure is not None:
                failure[0] = made.failure
                return None
            return {
                "numbers": {
                    n: [q.value, q.error, q.became or became]
                    for n, q in made.numbers.items()
                },
                "function": source,
                "seconds": made.seconds,
            }

        key = {
            **self.__reference_key(name),
            "check": check.name,
            "version": check.version,
            "options": _known(check.options),
        }
        file = f"{name}-{check.name}"
        if self.__only_stored:
            found = self.__store.find(file, key)
            if found is None:
                return _Outcome({}, _MISSING)
            self.__origins[file] = f"stored {found['written']}"
        else:
            found = self.__stored(file, name, key, compute)
        if found is None:
            return _Outcome({}, failure[0])
        if found["function"] != source:
            warnings.warn(
                f"the function of the check {check.name} is not the one that gave the "
                f"stored reference of {name}; if it gives other numbers, raise its "
                "version",
                stacklevel=3,
            )
        numbers = {
            n: Quantity(value, error, became=became)
            for n, (value, error, became) in found["numbers"].items()
        }
        return _Outcome(numbers)

    # -- the test frames

    def __check_labels(self) -> None:
        """Computes two of the test frames again: labels of another method than the
        reference would be taken for errors of the potentials."""
        which = "label" if self.__given["label"] is not None else "reference"
        if self.__given[which] is None:
            self.__labels = "not compared with a calculator"
            return
        frames = sorted(
            (f for f in self.__test if "forces" in f.table.columns and len(f)), key=len
        )
        pair = frames[:1]
        for k, frame in enumerate(frames):
            other = [f for f in frames[k + 1 :] if _elements(f) == _elements(frame)]
            if other:
                pair = [frame, other[0]]
                break
        if not pair:
            return
        elements = sorted({e for f in pair for e in _elements(f)})
        key = {
            "format": 1,
            "frames": [_known(System(table=f.table, box=f.box)) for f in pair],
            "energies": [f.info.get("energy") for f in pair],
        }
        if self.__given[which] == _STORED:
            stored = self.__store.find(_LABELS, key)
            if stored is None:
                self.__labels = "not compared: there are no stored numbers of them"
                return
            calculator = None
        else:
            calculator = self.__calculator(which)
            settings = _identity(calculator, elements)
            stored = self.__store.get(_LABELS, key, settings)
        if calculator is not None and not (
            stored is not None and isinstance(calculator, (DFT, VASP))
        ):
            begun = time.perf_counter()
            energies, squares = [], []
            for frame in pair:
                made = _ready(calculator, frame).compute(
                    _bare(frame), ("energy", "forces")
                )
                energies.append(float(made.energy))
                squares.append(np.mean((made.forces - frame["forces"]) ** 2))
            stored = {"energies": energies, "forces": float(np.sqrt(max(squares)))}
            self.__store.put(_LABELS, key, settings, stored)
            self.__log(f"two test frames again in {time.perf_counter() - begun:.1f} s")
        shift = 0.0
        labels = [f.info.get("energy") for f in pair]
        if len(pair) == 2 and None not in labels:
            shift = np.diff(stored["energies"])[0] - np.diff(labels)[0]
            shift = abs(float(shift)) / len(pair[0])
        self.__labels = f"two frames compared with {which}"
        if stored["forces"] > _LABEL_FORCES or shift > _LABEL_ENERGY:
            raise InvalidParameter(
                f"{which} does not give the labels of the test frames: forces differ by "
                f"{1e3 * stored['forces']:.3g} meV/Å and energies of two frames by "
                f"{1e3 * shift:.3g} meV/atom, so that the potentials would be blamed for "
                "the difference; give label= the calculator that made them"
            )

    def __test_rows(self, name: str, calculator: Any) -> list[dict[str, Any]]:
        """The errors on the test frames, of all and by ``config_type``."""
        begun = time.perf_counter()
        row = {"potential": name, "level": 0, "check": _ERRORS, "crystal": "all"}
        try:
            found = predict(self.__test, _ready(calculator, *self.__test))
        except Cancelled:
            raise
        except _FAILURES as error:
            return [{**row, "quantity": _ERRORS, "passed": False, "note": _told(error)}]
        shift = np.array(
            [
                sum(self.__atom_energies.get(e, 0.0) * n for e, n in of.items())
                / len(f)
                for f in self.__test
                for of in [_elements(f)]
            ]
        )
        energy = (found.energy[:, 1] - found.energy[:, 0] + shift) ** 2
        forces = ((found.forces[:, 1] - found.forces[:, 0]) ** 2).mean(axis=1)
        virial = ((found.virial[:, 1] - found.virial[:, 0]) ** 2).mean(axis=(1, 2))
        kinds = np.array([str(f.info.get("config_type", "")) for f in self.__test])
        groups = {"all": np.full(len(kinds), True)}
        if len(set(kinds)) > 1:
            groups |= {k or "no config_type": kinds == k for k in sorted(set(kinds))}
        seconds = time.perf_counter() - begun
        wanted = self.__tolerances.get(_ERRORS, {})
        if not isinstance(wanted, Mapping):
            raise InvalidParameter(
                'the tolerance of "errors" is a dict by quantity: energy, forces, virial'
            )
        rows = []
        for group, chosen in groups.items():
            for quantity, unit, squares in (
                ("energy", "meV/atom", energy[chosen]),
                ("forces", "meV/Å", forces[chosen[found.frame_of_atom]]),
                ("virial", "meV/atom", virial[chosen]),
            ):
                squares = squares[np.isfinite(squares)]
                if not len(squares):
                    continue
                rmse = 1e3 * float(np.sqrt(squares.mean()))
                limit = wanted.get(quantity)
                rows.append(
                    {
                        **row,
                        "crystal": group,
                        "quantity": quantity,
                        "unit": unit,
                        "value": rmse,
                        "value_error": 0.0,
                        "error": rmse,
                        "tolerance": limit,
                        "passed": None if limit is None else rmse <= limit,
                        "source": "labels",
                        "note": "root mean square error",
                        "seconds": seconds,
                    }
                )
        return rows

    # -- the potentials

    def run(self, potentials: Mapping[str, Any]) -> ValidationResult:
        """Computes the checks with potentials and compares them.

        A potential that cannot describe a structure fails that check, and the
        others go on. The table is also written to ``table.csv`` in the folder, and
        a line for each step to ``log.txt``.

        Parameters
        ----------
        potentials : dict
            The calculators by name, or functions of nothing that give them.

        Returns
        -------
        ValidationResult
            The table of all numbers.

        Raises
        ------
        InvalidParameter
            If a check gives something else than numbers, or the calculator of the
            labels does not give those of the test frames.
        """
        if not isinstance(potentials, Mapping) or not potentials:
            raise InvalidParameter("potentials must be a dict of calculators by name")
        if self.__test:
            self.__check_labels()
        rows: list[dict[str, Any]] = []
        kept: dict[str, Any] = {}
        outcomes: dict[tuple[str, str, str], _Outcome] = {}
        for name, given in potentials.items():
            calculator = _made(given, f"the potential {name}")
            if self.__test:
                rows += self.__test_rows(name, calculator)
            for crystal_name, crystal in self.__crystals.items():
                relaxed, became = self.__relaxed(calculator, crystal)
                for check in self.__checks.values():
                    if relaxed is None:
                        made = _Outcome({}, f"the crystal did not relax: {became}")
                    else:
                        made = _evaluate(check, _ready(calculator, relaxed), relaxed)
                        if became is not None:
                            numbers = {
                                n: replace(q, became=q.became or became)
                                for n, q in made.numbers.items()
                            }
                            made = replace(made, numbers=numbers)
                    outcomes[name, crystal_name, check.name] = made
                    self.__log(
                        f"{name} {crystal_name} {check.name} in {made.seconds:.1f} s"
                        + (f" {made.failure}" if made.failure else "")
                    )
            kept[name] = _settings(calculator)
            del calculator
        references = {
            (crystal, check.name): self.__references(
                check, crystal, [outcomes[p, crystal, check.name] for p in potentials]
            )
            for crystal in self.__crystals
            for check in self.__checks.values()
        }
        for name in potentials:
            for crystal in self.__crystals:
                for check in self.__checks.values():
                    rows += self.__rows(
                        name,
                        check,
                        crystal,
                        outcomes[name, crystal, check.name],
                        references[crystal, check.name],
                    )
        from mdapy import __version__

        settings = {
            "mdapy": __version__,
            "relaxations": {**self.__relax, "max_stress": self.__max_stress},
            "reference": {**self.__told_reference(), "numbers": self.__origins}
            if self.__origins
            else None,
            "labels": self.__labels,
            "potentials": kept,
            "checks": {
                name: {"version": c.version, "options": _told_options(c.options)}
                for name, c in self.__checks.items()
            },
        }
        order = {name: k for k, name in enumerate(potentials)}
        rows.sort(key=lambda r: (order[r["potential"]], r["level"]))
        table = pl.DataFrame(
            {c: [r.get(c) for r in rows] for c in _COLUMNS}, schema=_COLUMNS
        )
        with open_output(self.__folder / "table.csv") as file:
            file.write(table.write_csv().encode())
        return ValidationResult(table, settings)

    def __references(
        self, check: Check, crystal: str, made: Sequence[_Outcome]
    ) -> _Outcome:
        """The known numbers of a check on a crystal, those of the user first,
        each with where it comes from."""
        known = dict(self.__values.get((crystal, check.name), {}))
        known = {
            n: q if q.source else replace(q, source="given") for n, q in known.items()
        }
        if _is_number(check.reference):
            for name in {n for m in made for n in m.numbers}:
                known.setdefault(name, Quantity(check.reference, source="exact"))
            return _Outcome(known)
        if check.reference is None or self.__given["reference"] is None:
            return _Outcome(known)
        asked = {n for m in made for n in m.numbers}
        unknown = any(m.failure is not None for m in made) and not known
        if not unknown and asked <= set(known):
            return _Outcome(known)
        found = self.__reference_numbers(check, crystal)
        source = self.__told_reference()["calculator"]
        if self.__only_stored:
            source += ", stored"
        for name, q in found.numbers.items():
            known.setdefault(name, replace(q, source=source))
        return _Outcome(known, found.failure)

    def __told_reference(self) -> dict[str, Any]:
        """The settings of the reference: of the calculator, or those stored."""
        if self.__only_stored:
            if self.__kept is None:
                self.__kept = self.__store.calculator()
            return self.__kept
        elements = {e for s in self.__crystals.values() for e in _elements(s)}
        return _identity(self.__calculator("reference"), sorted(elements))

    def __limits(self, check: Check, quantity: str, reference: float) -> float | None:
        """The tolerance of a number, None where it has none."""

        def of(given: Any, default: Any) -> Any:
            return given.get(quantity, default) if isinstance(given, Mapping) else given

        own = of(self.__tolerances.get(check.name, {}), None)
        if own is not None:
            return float(own)
        absolute, relative = of(check.tolerance, None), of(check.relative, 0.0)
        if absolute is None and not relative:
            return None
        return max(float(absolute or 0.0), float(relative) * abs(reference))

    def __rows(
        self, name: str, check: Check, crystal: str, made: _Outcome, known: _Outcome
    ) -> list[dict[str, Any]]:
        """The rows of a check with a potential on a crystal."""
        rows = []
        common = {
            "potential": name,
            "level": check.level,
            "check": check.name,
            "crystal": crystal,
            "seconds": made.seconds,
        }
        for quantity in [
            *made.numbers,
            *(n for n in known.numbers if n not in made.numbers),
        ]:
            unit = check.unit
            if isinstance(unit, Mapping):
                unit = unit.get(quantity, "")
            row = {**common, "quantity": quantity, "unit": unit}
            value, reference = made.numbers.get(quantity), known.numbers.get(quantity)
            if value is not None:
                row |= {"value": value.value, "value_error": value.error}
                row["became"] = value.became
            if reference is not None:
                row |= {"reference": reference.value, "source": reference.source}
                row["reference_error"] = reference.error
                limit = self.__limits(check, quantity, reference.value)
                row["tolerance"] = limit
            row["passed"], row["note"] = self.__judged(
                check, made, value, reference, known, row
            )
            if value is not None and reference is not None:
                row["error"] = value.value - reference.value
            rows.append(row)
        if rows:
            return rows
        row = {**common, "quantity": check.name}
        if made.failure is None:
            return [{**row, "note": "does not apply to this crystal"}]
        if known.failure not in (None, _MISSING):
            note = f"{made.failure}; the reference failed too: {known.failure}"
            return [{**row, "note": note}]
        return [{**row, "passed": False, "note": made.failure}]

    @staticmethod
    def __judged(
        check: Check,
        made: _Outcome,
        value: Quantity | None,
        reference: Quantity | None,
        known: _Outcome,
        row: Mapping[str, Any],
    ) -> tuple[bool | None, str | None]:
        """The verdict on a number, and what is to be said of it."""
        if made.failure is not None:
            return False, made.failure
        if value is None:
            if made.numbers and reference.source != "given":
                return False, "the reference has this number, the potential does not"
            return None, "the check gives no such number"
        if reference is None:
            if known.failure == _MISSING:
                return None, _MISSING
            if known.failure is not None:
                return None, f"the reference failed: {known.failure}"
            return None, "no reference"
        if reference.became is not None:
            return None, f"with the reference it became {reference.became}"
        if value.became is not None:
            return False, "the structure did not stay what it was"
        turned = False
        if check.sign is not None:
            turned = _reversed(value, reference, check.sign)
        if turned:
            return False, "the order is reversed"
        limit = row["tolerance"]
        if limit is None:
            return None, "no tolerance"
        noise = math.hypot(value.error, reference.error)
        passed = _verdict(value.value - reference.value, noise, limit)
        if passed and turned is None:
            passed = None
        return passed, None if passed is not None else "the noise is too large to tell"


def _elements(frame: System) -> dict[str, int]:
    """The number of atoms of each element."""
    counts = frame.table["element"].cast(pl.String).value_counts()
    return dict(sorted(counts.rows()))
