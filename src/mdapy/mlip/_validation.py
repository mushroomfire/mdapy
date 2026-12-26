# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The validation of potentials: properties of crystals computed with each and
with a reference, compared with tolerances."""

import base64
import html
import io
import json
import math
import os
import re
import shutil
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from mdapy import units
from mdapy.calculators import DFT, VASP
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import Cancelled, InvalidParameter
from mdapy.io import read_trajectory
from mdapy.io._files import open_output
from mdapy.mlip._active import _bare
from mdapy.mlip._jobs import (
    _do_items,
    _do_part,
    _Jobs,
    _Lock,
    _read_json,
    _started,
    _Step,
    _this_script,
    _write_json,
)
from mdapy.mlip._slurm import Slurm
from mdapy.mlip._training import _root_mean_square, predict
from mdapy.mlip._validation_sources import (
    _FAILURES,
    _MISSING,
    _elements,
    _FromJobs,
    _hash,
    _identity,
    _kept,
    _known,
    _Outcome,
    _ready,
    _Source,
    _State,
    _Store,
    _told,
)
from mdapy.mlip.checks import METALS, Check, Quantity, _is_number

# what a job is to do: <folder>:<run>/<step>-<attempt>
_VARIABLE = "MDAPY_VALIDATION"
# given as the reference: its stored numbers and nothing else
_STORED = "stored"
# the source of a number of the user who names none
_GIVEN = "given"
# what is said where frames have no calculator to label them
_UNLABELLED = "no reference to label the frames"
# the second order of a free energy difference, in meV per atom, up to which the
# first order tells the shift of a volume or a melting point
_FIRST_ORDER = 1.0
# the name of the file that tells whether the labels are those of the calculator
_LABELS = "labels"
# the check of the errors on the test frames
_ERRORS = "errors"
# how far the energies, in eV per atom, and the forces, in eV/Å, of two test frames
# may be from their labels, which another code or mesh may have made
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
    "state": pl.String,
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


def _told_options(value: Any) -> Any:
    """The options for a reader: of a System how it prints."""
    if isinstance(value, System):
        return str(value).splitlines()[0]
    if isinstance(value, Mapping):
        return {str(k): _told_options(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_told_options(v) for v in value]
    return _known(value)


def _state(given: Any) -> _State:
    """A state from (temperature, pressure) or (temperature, pressure, "liquid")."""
    try:
        state = _State(*given)
        state = state._replace(
            temperature=float(state.temperature), pressure=float(state.pressure)
        )
    except (TypeError, ValueError):
        raise InvalidParameter(
            f'a state is (temperature in K, pressure in GPa) or these and "liquid", not '
            f"{given!r}"
        ) from None
    if not state.temperature > 0 or not math.isfinite(sum(state[:2])):
        raise InvalidParameter(f"the temperature must be positive, not {given!r}")
    if state.phase not in ("crystal", "liquid"):
        raise InvalidParameter(
            f'a state is of a "crystal" or a "liquid", not {given!r}'
        )
    return state


class _Frames:
    """What labels tell of frames of the dynamics of a potential. The free energy of
    the reference less that of the potential is the mean of dU less its variance over
    2kT, over the frames of the potential, dU the difference of the energies; the
    derivative with the volume gives the shift of the pressure."""

    def __init__(self, frames: Sequence[Mapping], labels: Sequence[Mapping]):
        def of(name: str, given: Sequence[Mapping]) -> list[np.ndarray]:
            return [np.asarray(f[name], dtype=np.float64) for f in given]

        self.info = frames[0]["info"]
        self.atoms = np.array([len(f["forces"]) for f in frames])
        volume = np.array([abs(np.linalg.det(f["system"]["box"])) for f in frames])
        self.energy = np.array(of("energy", labels)) - np.array(of("energy", frames))
        errors = [a - b for a, b in zip(of("forces", labels), of("forces", frames))]
        self.squares = np.array([(e**2).mean() for e in errors])
        self.sizes = np.array([(f**2).mean() for f in of("forces", labels)])
        traces = [
            np.trace(np.array(of("virial", g)), axis1=1, axis2=2) / (3 * volume)
            for g in (labels, frames)
        ]
        self.pressure = (traces[0] - traces[1]) * units.EV_PER_A3_TO_GPA
        self.own_pressure = traces[1] * units.EV_PER_A3_TO_GPA

    def estimate(self, function: Any) -> tuple[float, float]:
        """A number of all frames, and its standard error by leaving out each."""
        every = np.arange(len(self.energy))
        value = float(function(every))
        if len(every) < 3:
            return value, math.inf
        less = np.array([function(np.delete(every, k)) for k in every])
        spread = np.sqrt((len(every) - 1) * np.mean((less - less.mean()) ** 2))
        return value, float(spread)

    def second_order(self) -> float:
        """The second order of the free energy in meV per atom."""
        kt = units.BOLTZMANN * self.info["temperature"]
        return 1e3 * float(np.var(self.energy, ddof=1)) / (2 * kt) / self.atoms[0]

    def first_order(self) -> str | None:
        """Why the frames tell no shift of a volume or a free energy, None where they
        do."""
        if len(self.energy) < 3:
            return "a shift takes three frames or more"
        if (second := self.second_order()) > _FIRST_ORDER:
            return (
                f"potential and reference differ too much for the first order ("
                f"{second:.2g} meV/atom of the second)"
            )
        if not self.info.get("bulk_modulus", 1.0) > 0:
            return "the pressure of the potential does not rise under compression"
        return None

    def __strain(self, k: np.ndarray) -> float:
        """The volume of the reference over that of the potential, less one."""
        kt = units.BOLTZMANN * self.info["temperature"]
        covariance = np.cov(self.energy[k], self.own_pressure[k])[0, 1] / kt
        return (self.pressure[k].mean() - covariance) / self.info["bulk_modulus"]

    def strain_energy(self) -> float:
        """What the free energy at the volume of the potential lies above that at
        the volume of the reference, in meV per atom."""
        modulus = self.info["bulk_modulus"] / units.EV_PER_A3_TO_GPA
        strain = self.__strain(np.arange(len(self.energy)))
        return 1e3 * modulus * self.info["volume"] * strain**2 / 2

    def free_energy(self) -> tuple[float, float]:
        """The free energy of the reference less that of the potential, in eV per
        atom, and its error."""
        kt = units.BOLTZMANN * self.info["temperature"]

        def shift(k: np.ndarray) -> float:
            e = self.energy[k]
            return (e.mean() - np.var(e, ddof=1) / (2 * kt)) / self.atoms[0]

        return self.estimate(shift)

    def numbers(self, source: str) -> tuple[dict, dict, str | None]:
        """The numbers of the potential, those of the reference, and why some of the
        latter are missing."""
        per_atom = 1e3 * self.energy / self.atoms
        forces = self.estimate(
            lambda k: 100 * math.sqrt(self.squares[k].mean() / self.sizes[k].mean())
        )
        # the energies without their mean, which holds an arbitrary constant
        energy = self.estimate(lambda k: per_atom[k].std())
        made = {"forces": Quantity(*forces), "energy": Quantity(*energy)}
        known = {n: Quantity(0.0, source=source) for n in made}
        if not {"volume", "bulk_modulus", "temperature"} <= set(self.info):
            return made, known, None
        volume = self.info["volume"]
        made["volume"] = Quantity(volume)
        why = self.first_order()
        if why is not None:
            return made, known, why
        value, error = self.estimate(self.__strain)
        known["volume"] = Quantity(volume * (1 + value), volume * error, source=source)
        return made, known, None


def _melting(
    solid: _Frames, liquid: _Frames, temperature: float
) -> tuple[Quantity | None, Quantity, str | None]:
    """The melting point of a potential less that of the reference, in K."""
    zero = Quantity(0.0, source="labels")
    why = solid.first_order() or liquid.first_order()
    if why is not None:
        return None, zero, why
    strain = max(solid.strain_energy(), liquid.strain_energy())
    if strain > _FIRST_ORDER:
        return (
            None,
            zero,
            "the volumes of potential and reference differ too much for the first "
            f"order ({strain:.2g} meV/atom)",
        )
    heat = liquid.info["enthalpy"] - solid.info["enthalpy"]
    if not heat > 0:
        return None, zero, "the liquid has no higher enthalpy than the crystal"
    (a, da), (b, db) = solid.free_energy(), liquid.free_energy()
    to_kelvin = temperature / heat
    return Quantity(-(b - a) * to_kelvin, math.hypot(da, db) * to_kelvin), zero, None


def _verdict(error: float, noise: float, tolerance: float) -> bool | None:
    """Whether an error with a standard error is within a tolerance, None where
    the noise does not tell."""
    if abs(error) + 2 * noise <= tolerance:
        return True
    return False if abs(error) - 2 * noise > tolerance else None


def _why(failure: str | None) -> str | None:
    """What is said of the numbers that a calculator of the reference did not give."""
    if failure in (None, _MISSING):
        return failure
    return f"the reference failed: {failure}"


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
        One row per potential, check, crystal, state and quantity: potential
        (String), level (Int32), check, crystal, state, quantity, unit (String), value, value_error,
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
        if self.settings["not run"]:
            blocks.append(
                f"no states were given, so these did not run: "
                f"{', '.join(self.settings['not run'])}"
            )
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
    ).with_columns(
        ratio=pl.col("error") / pl.col("tolerance"),
        name=pl.format("{}: {}", "check", "quantity").str.replace_all("_", " ")
        + pl.coalesce(pl.format(" ({})", "state"), pl.lit("")),
    )
    for (crystal,), rows in shown.group_by("crystal", maintain_order=True):
        names = list(dict.fromkeys(rows["name"]))
        place = {name: -k for k, name in enumerate(names)}
        with plot.style():
            fig, ax = plot.figure("double", 25 + 5 * len(names))
            ax.axvspan(-1, 1, color="0.9", lw=0)
            markers = "osD^vP*X"
            for k, ((name,), own) in enumerate(
                rows.group_by("potential", maintain_order=True)
            ):
                y = [place[n] for n in own["name"]]
                ax.plot(own["ratio"], y, markers[k % len(markers)], label=name)
            ax.set_xscale("symlog", linthresh=1)
            ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}")
            ax.set_ylim(-len(names) + 0.4, 0.6)
            ax.set_yticks(list(place.values()), names)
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
                " ".join(x for x in (r["crystal"], r["state"]) if x),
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
        ``reference``. It also computes the frames of ``checks.frames``.
    values : dict, optional
        Known numbers that take the place of the reference:
        ``{crystal: {check: {quantity: number}}}``, a number or a ``Quantity`` with
        its error and source; ``{crystal: {check: number}}`` for a check of one number;
        ``{crystal: {check: {state: {quantity: number}}}}`` for one that runs at
        states.
    test : str, os.PathLike or sequence of System, optional
        Labelled frames never trained on, or their file, for the errors of energy,
        forces and virial.
    states : sequence of tuple, optional
        Where the potential will be used, for the checks that run molecular dynamics:
        ``(temperature, pressure)`` in K and GPa, of the crystal, or ``(temperature,
        pressure, "liquid")`` of its liquid. Default none: these checks do not run.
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
    slurm : Slurm, optional
        The job scripts, to compute the numbers as jobs of a cluster. By default
        everything runs in this process.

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
        states: Sequence[tuple] = (),
        checks: Sequence[Check] = METALS,
        tolerances: Mapping[str, Any] | None = None,
        atom_energies: Mapping[str, float] | None = None,
        references: str | os.PathLike | None = None,
        max_force: float = 0.01,
        max_stress: float = 0.05,
        max_steps: int = 500,
        slurm: Slurm | None = None,
    ):
        if slurm is not None and not isinstance(slurm, Slurm):
            raise InvalidParameter(f"slurm must be a Slurm, not {slurm!r}")
        self.__slurm = slurm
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
        relax = {**self.__relax, "max_stress": max_stress}
        self.__limits_of_relaxation = relax
        self.__states = [_state(s) for s in states]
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
                if self.__checks[name].states:
                    if not isinstance(given, Mapping):
                        raise InvalidParameter(
                            f"values of {name} are given by state: {{(300, 0): ...}}"
                        )
                    by_state = {_state(k): v for k, v in given.items()}
                else:
                    by_state = {None: given}
                for state, known in by_state.items():
                    if not isinstance(known, Mapping):
                        known = {name: known}
                    self.__values[crystal, name, state] = {
                        k: v if isinstance(v, Quantity) else Quantity(v)
                        for k, v in known.items()
                    }
        self.__atom_energies = dict(atom_energies or {})
        if test is None:
            self.__test = []
        elif isinstance(test, (str, os.PathLike)):
            with read_trajectory(test) as frames:
                self.__test = list(frames)
        else:
            self.__test = list(test)
        if self.__atom_energies:
            missing = {e for f in self.__test for e in _elements(f)}
            missing = sorted(missing - set(self.__atom_energies))
            if missing:
                raise InvalidParameter(
                    f"atom_energies lack the elements {missing} of the test frames"
                )
        only_stored = isinstance(reference, str)
        if only_stored and reference != _STORED:
            raise InvalidParameter(
                f'reference must be a calculator, a function that gives one, "{_STORED}" '
                f"or None, not {reference!r}"
            )
        # by potential, check, crystal and state, what the labelled frames tell
        self.__shifts: dict[tuple, _Frames] = {}
        self.__folder = Path(folder)
        self.__folder.mkdir(parents=True, exist_ok=True)
        store = _Store(
            self.__folder / "references" if references is None else Path(references)
        )

        def source(name: str, given: Any) -> _Source | None:
            if given is None:
                return None
            return _Source(
                name,
                given,
                store,
                self.__crystals,
                relax,
                self.__log,
                only_stored=only_stored and given is reference,
                made=self.__compare_settings,
            )

        self.__reference = source("reference", reference)
        self.__label = source("label", label) or self.__reference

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

    def __compare_settings(self) -> None:
        """Refuses a DFT of the labels that is not that of the reference."""
        both = (self.__label, self.__reference)
        if None in both or both[0] is both[1] or not all(s.is_made for s in both):
            return
        label, reference = (source.settings() for source in both)
        if not all(
            "ecutrho" in s and "pseudopotentials" in s for s in (label, reference)
        ):
            return  # not two DFT calculators
        differ = [
            name
            for name in (*_SHARED, "pseudopotentials")
            if label.get(name) != reference.get(name)
        ]
        if differ:
            raise InvalidParameter(
                f"label and reference differ in {', '.join(differ)}, so the potential "
                "would be blamed for the difference of the two; only the mesh of k "
                "points may differ"
            )

    # -- the test frames

    def __check_labels(self) -> str | None:
        """Computes two of the test frames again: labels of another method than the
        reference would be taken for errors of the potentials."""
        source = self.__label
        if source is None:
            return "not compared with a calculator"
        which = source.name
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
            return None
        elements = sorted({e for f in pair for e in _elements(f)})
        key = {
            "format": 1,
            "frames": [_known(System(table=f.table, box=f.box)) for f in pair],
            "energies": [f.info.get("energy") for f in pair],
        }
        if source.only_stored:
            stored = source.store.find(_LABELS, key)
            if stored is None:
                return "not compared: there are no stored numbers of them"
            calculator = None
        else:
            calculator = source.calculator
            settings = _identity(calculator, elements)
            stored = source.store.get(_LABELS, key, settings)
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
            stored = {
                "energies": energies,
                "forces": float(np.sqrt(max(squares))),
                "kind": "labels",
            }
            source.store.put(_LABELS, key, settings, stored)
            self.__log(f"two test frames again in {time.perf_counter() - begun:.1f} s")
        shift = 0.0
        labels = [f.info.get("energy") for f in pair]
        if len(pair) == 2 and None not in labels:
            shift = np.diff(stored["energies"])[0] - np.diff(labels)[0]
            shift = abs(float(shift)) / len(pair[0])
        if stored["forces"] > _LABEL_FORCES or shift > _LABEL_ENERGY:
            raise InvalidParameter(
                f"{which} does not give the labels of the test frames: forces differ by "
                f"{1e3 * stored['forces']:.3g} meV/Å and energies of two frames by "
                f"{1e3 * shift:.3g} meV/atom, so that the potentials would be blamed for "
                "the difference; give label= the calculator that made them"
            )
        return f"two frames compared with {which}"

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
                sum(self.__atom_energies[e] * n for e, n in of.items()) / len(f)
                if self.__atom_energies
                else 0.0
                for f in self.__test
                for of in [_elements(f)]
            ]
        )
        energy, forces, virial = found._errors()
        energy = energy + shift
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
            for quantity, unit, errors in (
                ("energy", "meV/atom", energy[chosen]),
                ("forces", "meV/Å", forces[chosen[found.frame_of_atom]]),
                ("virial", "meV/atom", virial[chosen]),
            ):
                rmse = 1e3 * _root_mean_square(errors)
                if math.isnan(rmse):  # no labels
                    continue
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
                        "passed": False
                        if math.isinf(rmse)
                        else (None if limit is None else rmse <= limit),
                        "source": "labels",
                        "note": "a prediction is not a finite number"
                        if math.isinf(rmse)
                        else "root mean square error",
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
        if self.__slurm is not None:
            return self.__by_jobs(potentials)
        return self.__finish(self.__result(self.__sources(potentials)))

    def __sources(self, potentials: Mapping[str, Any]) -> dict[str, _Source]:
        return {
            str(name): _Source(
                str(name),
                given,
                _Store(self.__folder / "potentials"),
                self.__crystals,
                self.__limits_of_relaxation,
                self.__log,
            )
            for name, given in potentials.items()
        }

    def __finish(self, result: ValidationResult) -> ValidationResult:
        with open_output(self.__folder / "table.csv") as file:
            file.write(result.table.write_csv().encode())
        return result

    def __result(self, sources: Mapping[str, Any]) -> ValidationResult | None:
        """The table, from what the sources give; None where jobs must compute
        numbers of the potentials first."""
        rows: list[dict[str, Any]] = []
        self.__shifts.clear()  # those of another run
        labels = None
        if self.__test:
            labels = (
                self.__check_labels()
                if self.__label is None
                else self.__label.compared(self.__check_labels)
            )
        potentials = list(sources)
        items = [
            (check, crystal, state)
            for crystal in self.__crystals
            for check in self.__checks.values()
            for state in (self.__states if check.states else [None])
        ]
        made: dict[tuple, _Outcome] = {}
        for name, source in sources.items():
            if self.__test:
                rows += source.test_rows(
                    lambda calculator, name=name: self.__test_rows(name, calculator)
                )
            for check, crystal, state in items:
                made[name, check.name, crystal, state] = source.outcome(
                    check, crystal, state
                )
            source.settings()
            source.release()
        if any(source.wanted for source in sources.values()):
            return None
        for check, crystal, state in items:
            here = [made[p, check.name, crystal, state] for p in potentials]
            if check.reference == "frames":
                pairs = [
                    self.__on_frames(check, crystal, state, p, one)
                    for p, one in zip(potentials, here)
                ]
            else:
                known = self.__known(check, crystal, state, here)
                pairs = [(one, known) for one in here]
            for name, pair in zip(potentials, pairs):
                rows += self.__rows(name, check, crystal, state, *pair)
        rows += self.__melting(potentials)
        from mdapy import __version__

        settings = {
            "mdapy": __version__,
            "relaxations": self.__limits_of_relaxation,
            "states": [str(state) for state in self.__states],
            "not run": [
                c.name for c in self.__checks.values() if c.states and not self.__states
            ],
            "reference": self.__told(self.__reference),
            "label": self.__told(self.__label)
            if self.__label is not self.__reference
            else None,
            "labels": labels,
            "potentials": {name: self.__told(s) for name, s in sources.items()},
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
        return ValidationResult(table, settings)

    # -- jobs

    def __run_of(self, potentials: Mapping[str, Any]) -> str:
        """A name for what this run is to compute."""
        frames = [
            _known(System(table=f.table, box=f.box, info={}))
            | {"energy": f.info.get("energy")}
            for f in self.__test
        ]
        told = [
            [str(name) for name in potentials],
            {name: _known(crystal) for name, crystal in self.__crystals.items()},
            self.__limits_of_relaxation,
            self.__states,
            [
                [c.name, c.version, _known(c.options), c.states, _known(c.reference)]
                for c in self.__checks.values()
            ],
            [_hash(frames), self.__atom_energies],
        ]
        return _hash(told)[:12]

    def __by_jobs(self, potentials: Mapping[str, Any]) -> ValidationResult:
        """Submits what is to be computed, waits, and puts it together. The files of
        the items are the state, and this process makes no calculator, as a DFT
        cannot be made where there is no GPU."""
        run = self.__run_of(potentials)
        jobs = self.__folder / "jobs"
        folder = jobs / run
        if (part := os.environ.get(_VARIABLE)) is not None:
            return self.__in_a_job(part, run, potentials)

        def read(item: list) -> dict[str, Any] | None:
            path = self.__path(folder, item)
            return _read_json(path) if path.exists() else None

        def sleep_for(name: str, script: str, items: list) -> None:
            paths = [self.__path(folder, item) for item in items]
            see_to.see_to(
                _Step(
                    folder,
                    name,
                    f"validation, {name}",
                    f"{run}-{name}",
                    script,
                    items,
                    progress=lambda: [len(items), sum(map(_started, paths))],
                    command=lambda n: _this_script(
                        _VARIABLE, f"{self.__folder.absolute()}:{run}/{name}-{n}"
                    ),
                )
            )
            time.sleep(self.__slurm.poll)

        see_to = _Jobs(self.__slurm, self.__folder.absolute(), self.__say)
        kept = self.__reference, self.__label
        with _Lock(self.__folder, "validation"):
            try:
                while True:
                    # what is stored needs no job
                    self.__reference, self.__label = (
                        s
                        if s is None or s.only_stored
                        else _FromJobs(s.name, read, "reference")
                        for s in kept
                    )
                    if kept[0] is kept[1]:
                        self.__label = self.__reference
                    sources = {
                        str(name): _FromJobs(str(name), read) for name in potentials
                    }
                    result = self.__result(sources)
                    wanted = [i for s in sources.values() for i in s.wanted]
                    if wanted:
                        sleep_for("potentials", "explore", wanted)
                        continue
                    both = {id(s): s for s in (self.__reference, self.__label) if s}
                    wanted = [i for s in both.values() for i in s.wanted]
                    if wanted:
                        sleep_for("reference", "label", wanted)
                        continue
                    self.__compare_settings()
                    break
            finally:
                self.__reference, self.__label = kept
            # for the jobs of another run of the same script
            _write_json(
                jobs / f"{run}.json",
                {"table": result.table.to_dicts(), "settings": result.settings},
            )
            shutil.rmtree(folder, ignore_errors=True)
            return self.__finish(result)

    def __say(self, text: str) -> None:
        print(text, flush=True)
        self.__log(text)

    @staticmethod
    def __path(folder: Path, item: list) -> Path:
        """The file that tells that an item is done."""
        words = [str(_State(*w)) if isinstance(w, (list, tuple)) else w for w in item]
        name = "-".join(str(w) for w in words if w is not None)
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
        return folder / "items" / f"{name}-{_hash(item)[:8]}.json"

    def __in_a_job(
        self, part: str, run: str, potentials: Mapping[str, Any]
    ) -> ValidationResult:
        """Does the part of a job and ends the process. In a job of another run of
        the script, gives what this one gave."""
        of, _, part = part.rpartition(":")
        wanted, step, n = re.fullmatch(r"(\w+)/(\w+)-(\d+)", part).groups()
        jobs = self.__folder / "jobs"
        if not os.path.samefile(of, self.__folder) or wanted != run:
            try:
                kept = _read_json(jobs / f"{run}.json")
            except FileNotFoundError:
                raise InvalidParameter(
                    f"a job of the validation {wanted} in {of} came to another, "
                    f"{run} in {self.__folder}, that has not ended: the script must do "
                    "the same each time it runs"
                ) from None
            table = pl.DataFrame(kept["table"], schema=_COLUMNS)
            return ValidationResult(table, kept["settings"])
        folder = jobs / run
        sources = self.__sources(potentials)
        used: list[_Source] = []

        def work(item: list, done: Path) -> None:
            source = sources.get(item[1]) if item[0] in ("errors", "check") else None
            if step == "reference":
                known = item[0] == "reference"
                source = self.__reference if known else self.__label
            if used and used[-1] is not source and step != "reference":
                used[-1].release()  # its memory is for the next potential
            used.append(source)
            before = set(source.origins)
            result = self.__compute(folder, source, item)
            origins = {k: v for k, v in source.origins.items() if k not in before}
            found = {"settings": source.settings(), "origins": origins}
            _write_json(done, {**found, "result": result})

        def do(items: list) -> None:
            (folder / "items").mkdir(exist_ok=True)
            _do_items(items, lambda i: self.__path(folder, i), work, give_up)

        def give_up(done: Path, why: str) -> None:
            _write_json(done, {"lost": why})

        _do_part(folder, step, int(n), do, f"validation, {step}")
        raise SystemExit(0)

    def __compute(self, folder: Path, source: _Source, item: list) -> Any:
        """What an item gives, as JSON holds it."""
        kind = item[0]
        if kind == "errors":
            return source.test_rows(lambda c: self.__test_rows(source.name, c))
        if kind == "labels of the test":
            return self.__check_labels()
        *of, state = item[1:5]
        state = None if state is None else _State(*state)
        if kind in ("check", "reference"):
            return _kept(source.outcome(self.__checks[of[1]], of[2], state))
        frames = _read_json(self.__path(folder, ["check", *item[1:5]]))
        frames = frames["result"]["frames"]
        return source.labels([*of, state], frames, only=item[5])

    @staticmethod
    def __told(source: _Source | None) -> dict[str, Any] | None:
        """The settings of a calculator and where its numbers come from, None where
        it gave none."""
        if source is None or not source.origins:
            return None
        return {**source.settings(), "numbers": dict(source.origins)}

    def __given(
        self, check: Check, crystal: str, state: _State | None
    ) -> dict[str, Quantity]:
        """The numbers of the user, each with where it comes from."""
        given = self.__values.get((crystal, check.name, state), {})
        return {
            n: q if q.source else replace(q, source=_GIVEN) for n, q in given.items()
        }

    def __known(
        self, check: Check, crystal: str, state: _State | None, made: Sequence[_Outcome]
    ) -> _Outcome:
        """The known numbers of a check on a crystal: those of the user, else what
        the check says, else those of the reference."""
        known = self.__given(check, crystal, state)
        unknown = any(m.failure is not None for m in made) and not known
        asked = list(dict.fromkeys(n for m in made for n in m.numbers))
        by_name = check.reference if isinstance(check.reference, Mapping) else None

        def way(name: str) -> Any:
            return check.reference if by_name is None else by_name.get(name)

        for name in (*asked, *(by_name or ())):
            if _is_number(way(name)):
                known.setdefault(name, Quantity(way(name), source="exact"))
        ways = [way(n) for n in asked if n not in known]
        if unknown:
            ways += [check.reference] if by_name is None else by_name.values()
        if self.__reference is None or "compute" not in ways:
            return _Outcome(known)
        found = self.__reference.outcome(check, crystal, state)
        source = self.__name_of(self.__reference)
        for name, q in found.numbers.items():
            if way(name) == "compute":
                known.setdefault(name, replace(q, source=source))
        return _Outcome(known, _why(found.failure))

    @staticmethod
    def __name_of(source: _Source) -> str:
        name = source.settings()["calculator"]
        return f"{name}, stored" if source.only_stored else name

    def __on_frames(
        self,
        check: Check,
        crystal: str,
        state: _State | None,
        potential: str,
        made: _Outcome,
    ) -> tuple[_Outcome, _Outcome]:
        """What the labels say of the frames of a potential: its numbers, and those
        they are compared with."""
        given = self.__given(check, crystal, state)
        if made.failure is not None or not made.frames:
            return made, _Outcome(given)
        source = self.__label
        if source is None:
            return made, _Outcome(given, _UNLABELLED)
        item = [potential, check.name, crystal, state]
        labels = source.labels(item, made.frames)
        if isinstance(labels, str):
            return made, _Outcome(given, _why(labels))
        frames = _Frames(made.frames, labels)
        self.__shifts[potential, check.name, crystal, state] = frames
        ours, theirs, failure = frames.numbers(self.__name_of(source))
        return replace(made, numbers=ours), _Outcome({**theirs, **given}, failure)

    def __melting(self, potentials: Iterable[str]) -> list[dict[str, Any]]:
        """The errors of the melting point, where the frames are of a crystal and of
        its liquid at one temperature and pressure."""
        rows = []
        for (potential, name, crystal, state), solid in self.__shifts.items():
            if state is None or state.phase != "crystal" or potential not in potentials:
                continue
            other = (potential, name, crystal, state._replace(phase="liquid"))
            liquid = self.__shifts.get(other)
            if liquid is None:
                continue
            made, known, failure = _melting(solid, liquid, state.temperature)
            if made is None:
                rows.append(
                    {
                        "potential": potential,
                        "level": self.__checks[name].level,
                        "check": name,
                        "crystal": crystal,
                        "state": str(state),
                        "quantity": "melting_shift",
                        "unit": "K",
                        "note": failure,
                    }
                )
                continue
            rows += self.__rows(
                potential,
                self.__checks[name],
                crystal,
                state,
                _Outcome({"melting_shift": made}),
                _Outcome({"melting_shift": known}),
            )
        return rows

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
        self,
        name: str,
        check: Check,
        crystal: str,
        state: _State | None,
        made: _Outcome,
        known: _Outcome,
    ) -> list[dict[str, Any]]:
        """The rows of a check with a potential on a crystal."""
        rows = []
        common = {
            "potential": name,
            "level": check.level,
            "check": check.name,
            "crystal": crystal,
            "state": None if state is None else str(state),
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
        if made.failure is None and known.failure is not None:
            return [{**row, "note": known.failure}]
        if made.failure is None:
            return [{**row, "note": "does not apply to this crystal"}]
        if known.failure not in (None, _MISSING):
            note = f"{made.failure}; {known.failure}"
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
            if made.numbers and reference.source != _GIVEN:
                return False, "the reference has this number, the potential does not"
            return None, "the check gives no such number"
        if reference is None:
            if known.failure is not None:
                return None, known.failure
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
