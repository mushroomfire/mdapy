# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""POS and ePOS files of atom probes: the reconstructed ions, and in an ePOS file
what the detector recorded of each."""

from collections.abc import Iterable
from typing import BinaryIO

import numpy as np

from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import FileFormatError, InvalidParameter
from mdapy.io._files import Source
from mdapy.io._registry import Format, FramePosition, register

# The numbers of an ion in the order of the files; those of a POS file first.
_POS = ("x", "y", "z", "mass_to_charge")
_DETECTOR = (
    "time_of_flight",
    "voltage",
    "pulse_voltage",
    "detector_x",
    "detector_y",
)
_COUNTS = ("pulses", "ions_per_pulse")
_VOLTAGES = ("voltage", "pulse_voltage")
_UNITS = {"V": 1000.0, "kV": 1.0}  # of a voltage in kV
# Atom probes run at 0.5 to 15 kV: a standing voltage below this is in kV.
_LARGEST_IN_KV = 50.0
_IONS_AT_A_TIME = 1 << 20


def _layout(extended: bool, order: str = ">") -> np.dtype:
    names = [(name, f"{order}f4") for name in _POS + _DETECTOR * extended]
    return np.dtype(names + [(name, f"{order}u4") for name in _COUNTS * extended])


def _first_strange(ions: np.ndarray) -> tuple[int, str] | None:
    """The first ion with a number that no atom probe records, and its column.
    Numbers read in the wrong byte order are of this kind: tiny, huge or none."""
    first = None
    for name in _POS + _DETECTOR:
        if name not in ions.dtype.names:
            continue
        size = np.abs(ions[name].astype(np.float64))
        strange = ~((size == 0) | ((size > 1e-20) & (size < 1e9)))
        if strange.any():
            ion = int(np.argmax(strange))
            if first is None or ion < first[0]:
                first = ion, name
    return first


def _ions(source: Source, extended: bool) -> np.ndarray:
    """A copy of the records, so that the file can be closed."""
    layout, size = _layout(extended), len(source.buffer)
    kind = "an ePOS" if extended else "a POS"
    if size == 0 or size % layout.itemsize:
        raise FileFormatError(
            f"{kind} file has {layout.itemsize} bytes for each ion, which "
            f"{size} bytes are not",
            source.name,
        )
    ions = np.frombuffer(source.buffer, layout).copy()
    strange = _first_strange(ions)
    if strange is not None:
        if _first_strange(ions.view(_layout(extended, "<"))) is None:
            raise FileFormatError(
                f"the numbers are little-endian, but those of {kind} file are "
                "big-endian",
                source.name,
            )
        ion, name = strange
        raise FileFormatError(
            f"not {kind} file: {name} of ion {ion} is {float(ions[name][ion]):g}",
            source.name,
        )
    return ions


def _system(ions: np.ndarray) -> System:
    positions = np.stack([ions[name].astype(np.float64) for name in "xyz"], axis=1)
    positions *= 10  # nm to Å
    return System(positions=positions, box=Box.enclosing(positions)).with_columns(
        mass_to_charge=ions["mass_to_charge"].astype(np.float64)
    )


def _read_pos(source: Source, position: FramePosition) -> System:
    return _system(_ions(source, False))


def _per_kv(voltage_unit: str) -> float:
    if voltage_unit not in _UNITS:
        raise InvalidParameter(f"voltage_unit is 'V' or 'kV', not {voltage_unit!r}")
    return _UNITS[voltage_unit]


def _read_epos(
    source: Source, position: FramePosition, *, voltage_unit: str | None = None
) -> System:
    if voltage_unit is not None:
        _per_kv(voltage_unit)
    ions = _ions(source, True)
    if voltage_unit is None:
        voltage_unit = "kV" if ions["voltage"].max() < _LARGEST_IN_KV else "V"
    columns = {name: ions[name].astype(np.float64) for name in _DETECTOR}
    for name in _VOLTAGES:
        columns[name] /= _per_kv(voltage_unit)
    counts = {name: ions[name].astype(np.int64) for name in _COUNTS}
    return _system(ions).with_columns(**columns, **counts)


def _write_ions(
    file: BinaryIO, systems: Iterable[System], extended: bool, per_kv: float
) -> None:
    (system,) = systems
    if not len(system):
        raise InvalidParameter("a file of an atom probe holds at least one ion")
    layout = _layout(extended)
    names = layout.names[3:]
    missing = [name for name in names if name not in system.table.columns]
    if missing:
        raise InvalidParameter(
            f"the file needs {', '.join(missing)} of each ion: add with "
            "system.with_columns(...); mass_to_charge is the mass of an ion in Da "
            "over its charge"
        )
    table = system.table
    for start in range(0, len(system), _IONS_AT_A_TIME):
        part = table.slice(start, _IONS_AT_A_TIME)
        ions = np.zeros(len(part), layout)
        columns = dict(zip("xyz", part["positions"].to_numpy().T / 10))
        for name in names:
            columns[name] = part[name].to_numpy()
        for name, values in columns.items():
            if name in _COUNTS:
                right = (
                    values.dtype.kind in "iu"
                    and ((values >= 0) & (values < 2**32)).all()
                )
            else:
                right = values.dtype.kind in "iuf"
                if right and name in _VOLTAGES:
                    values = values * per_kv
                right = right and (np.abs(values) < 1e9).all()
            if not right:
                raise InvalidParameter(
                    f"{name} holds a value that the file cannot: "
                    + (
                        "integers from 0 to 4294967295 are needed"
                        if name in _COUNTS
                        else "finite numbers below 1e9 are needed"
                    )
                )
            ions[name] = values
        file.write(ions.tobytes())


def _write_pos(file: BinaryIO, systems: Iterable[System]) -> None:
    _write_ions(file, systems, False, 1.0)


def _write_epos(
    file: BinaryIO, systems: Iterable[System], *, voltage_unit: str = "V"
) -> None:
    _write_ions(file, systems, True, _per_kv(voltage_unit))


register(
    Format(
        name="pos",
        description="POS file of an atom probe: reconstructed ions",
        extensions=(".pos",),
        read=_read_pos,
        write=_write_pos,
    )
)
register(
    Format(
        name="epos",
        description="ePOS file of an atom probe: reconstructed ions and their hits",
        extensions=(".epos",),
        read=_read_epos,
        write=_write_epos,
    )
)
