# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""VASP vasprun.xml files: the atoms, forces, energy and virial of each ionic
step. Each step, a ``<calculation>``, is found in the text and parsed on its
own, so a large file never becomes one tree."""

import warnings
import xml.etree.ElementTree as ET
from collections.abc import Iterator

import numpy as np
import polars as pl

from mdapy import units
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.elements import ELEMENT_DTYPE, SYMBOLS
from mdapy.errors import FileFormatError
from mdapy.io._files import Source
from mdapy.io._registry import Format, FramePosition, register

_START, _END = b"<calculation>", b"</calculation>"
# text given to the XML parser at a time
_CHUNK = 1 << 20
# VASP writes these symbols cut or wrong
_RENAMED = {"r": "Zr", "X": "Xe"}


def _steps(source: Source) -> Iterator[FramePosition]:
    """The start of each complete ionic step."""
    buffer, at, counted, line = source.buffer, 0, 0, 0
    while True:
        start = buffer.find(_START, at)
        if start < 0:
            return
        end = buffer.find(_END, start)
        if end < 0:
            return
        while counted < start:
            stop = min(counted + _CHUNK, start)
            line += bytes(buffer[counted:stop]).count(b"\n")
            counted = stop
        yield start, line
        at = end + len(_END)


def _values(element: ET.Element, count: int | None, name: str, line: int):
    """(count, 3) the rows of a varray."""
    rows = [(v.text or "").split() for v in element.findall("v")]
    try:
        out = np.array(rows, dtype=np.float64)
    except ValueError:
        out = np.empty(0)
    if out.ndim != 2 or out.shape[1] != 3 or (count is not None and len(out) != count):
        raise FileFormatError(
            f"the {element.get('name')} of the step are not "
            f"{count if count is not None else 'rows of'} times three numbers",
            name,
            line,
        )
    return out


def _header(source: Source) -> tuple[list[str], dict[str, str]]:
    """The elements of the atoms and the parameters, from the text before the
    first step."""
    if "vasprun header" in source.cache:
        return source.cache["vasprun header"]
    stop = source.buffer.find(_START)
    head = bytes(source.buffer[: len(source.buffer) if stop < 0 else stop])
    parser = ET.XMLPullParser(events=("start", "end"))
    parameters: dict[str, str] = {}
    elements: list[str] = []
    inside = 0  # of <parameters>
    try:
        parser.feed(head)
        for event, element in parser.read_events():
            if element.tag == "parameters":
                inside += 1 if event == "start" else -1
            if event == "start":
                continue
            if element.tag == "i" and inside:
                parameters[element.get("name", "")] = (element.text or "").strip()
            elif element.tag == "array" and element.get("name") == "atoms":
                for row in element.iter("rc"):
                    symbol = (row.findtext("c") or "").strip()
                    elements.append(_RENAMED.get(symbol, symbol))
    except ET.ParseError as e:
        raise FileFormatError(
            f"cannot read the XML: {e}", source.name, e.position[0]
        ) from None
    if not elements:
        raise FileFormatError(
            "no atoms (<array name='atoms'>) in the file", source.name
        )
    unknown = next((e for e in elements if e not in SYMBOLS), None)
    if unknown is not None:
        raise FileFormatError(f"unknown element {unknown!r}", source.name)
    source.cache["vasprun header"] = elements, parameters
    return elements, parameters


def _parameter(parameters, key: str, default: float, name: str) -> float:
    try:
        return float(parameters.get(key, default))
    except ValueError:
        raise FileFormatError(
            f"the parameter {key} is not a number: {parameters[key]!r}", name
        ) from None


def _step(source: Source, position: FramePosition) -> dict:
    """What one <calculation> holds of positions, forces and energies."""
    buffer, (start, line) = source.buffer, position
    end = buffer.find(_END, start)
    if end < 0:
        raise FileFormatError("the ionic step is not complete", source.name, line + 1)
    end += len(_END)
    parser = ET.XMLPullParser(events=("start", "end"))
    # VASP declares this encoding at the start of the file
    parser.feed(b'<?xml version="1.0" encoding="ISO-8859-1"?>')
    found: dict = {"scf": 0}
    path: list[str] = []
    try:
        for at in range(start, end, _CHUNK):
            parser.feed(bytes(buffer[at : min(at + _CHUNK, end)]))
            for event, element in parser.read_events():
                if event == "start":
                    path.append(element.tag)
                    continue
                path.pop()
                depth, tag = len(path), element.tag
                if depth == 1:
                    kind = element.get("name")
                    if tag == "scstep":
                        found["scf"] += 1
                    elif tag == "structure":
                        found["structure"] = element
                        continue
                    elif tag == "varray" and kind in ("forces", "stress"):
                        found[kind] = element
                        continue
                    elif tag == "energy":
                        found["energy"] = element.findtext("i[@name='e_fr_energy']")
                    element.clear()
                elif depth > 1 and path[1] not in ("structure", "varray", "energy"):
                    element.clear()  # such as the eigenvalues and densities of states
    except ET.ParseError as e:
        raise FileFormatError(
            f"cannot read the XML of the step: {e}", source.name, line + e.position[0]
        ) from None
    return found


def _read(source: Source, position: FramePosition) -> System:
    name, line = source.name, position[1] + 1
    elements, parameters = _header(source)
    n = len(elements)
    found = _step(source, position)
    structure = found.get("structure")
    basis = (
        None if structure is None else structure.find("crystal/varray[@name='basis']")
    )
    sites = None if structure is None else structure.find("varray[@name='positions']")
    if basis is None or sites is None:
        raise FileFormatError("the step has no structure", name, line)
    if "forces" not in found:
        raise FileFormatError("the step has no forces", name, line)
    try:
        energy = float(found["energy"])
    except (KeyError, TypeError, ValueError):
        raise FileFormatError(
            "the step has no free energy e_fr_energy", name, line
        ) from None
    matrix = _values(basis, 3, name, line)
    fractions = _values(sites, n, name, line)
    forces = _values(found["forces"], n, name, line)
    try:
        box = Box(matrix)
    except ValueError as e:
        raise FileFormatError(str(e), name, line) from None
    # kB; with PSTRESS the energy of the step is the enthalpy
    pressure = _parameter(parameters, "PSTRESS", 0.0, name) * 0.1
    energy -= pressure / units.EV_PER_A3_TO_GPA * box.volume
    info = {
        "energy": energy,
        "converged": found["scf"] < _parameter(parameters, "NELM", np.inf, name),
    }
    if "stress" in found:
        if _parameter(parameters, "ISIF", 2, name) == 1:
            if not source.cache.setdefault("vasprun told", False):
                source.cache["vasprun told"] = True
                warnings.warn(
                    f"{name}: the virials are left out: with ISIF = 1 VASP computes "
                    "only the trace of the stress, and its components are not reliable",
                    stacklevel=2,
                )
        else:
            stress = _values(found["stress"], 3, name, line)  # kB, pressure > 0
            info["virial"] = stress * 0.1 / units.EV_PER_A3_TO_GPA * box.volume
    table = pl.DataFrame(
        [
            pl.Series("element", elements, dtype=ELEMENT_DTYPE),
            pl.Series("positions", fractions @ matrix, dtype=pl.Array(pl.Float64, 3)),
            pl.Series("forces", forces, dtype=pl.Array(pl.Float64, 3)),
        ]
    )
    return System(table=table, box=box, info=info)


def _scan(source: Source) -> Iterator[FramePosition]:
    _header(source)
    # the steps of the machine-learned force field have no electronic steps
    for start, line in _steps(source):
        end = source.buffer.find(_END, start)
        if source.buffer.find(b"<scstep>", start, end) >= 0:
            yield start, line


register(
    Format(
        name="vasprun",
        description="VASP vasprun.xml (read only)",
        patterns=("*vasprun*.xml",),
        read=_read,
        scan=_scan,
    )
)
