# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Bands, densities of states and fields on the grid in files, NumPy's .npz:
computed on a cluster, drawn elsewhere."""

import json
import os
import tempfile
import zipfile
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np

from mdapy.core.box import Box
from mdapy.errors import InvalidParameter
from mdapy.properties._electronic import (
    ElectronicBandStructure,
    ElectronicDOS,
    ProjectedDOS,
    UnfoldedBandStructure,
    VolumetricField,
)

FORMAT = "MDAPY electronic structure"
VERSION = 1

_KINDS = {
    kind.__name__: kind
    for kind in (
        ElectronicBandStructure,
        ElectronicDOS,
        ProjectedDOS,
        UnfoldedBandStructure,
        VolumetricField,
    )
}
_Kept = (
    ElectronicBandStructure
    | ElectronicDOS
    | ProjectedDOS
    | UnfoldedBandStructure
    | VolumetricField
)


def write_electronic(path: str | os.PathLike, result: _Kept) -> None:
    """Writes bands, a density of states or a field on the grid to a file.

    Parameters
    ----------
    path : str or os.PathLike
        The file, NumPy's ``.npz``, written whole or not at all.
    result : ElectronicBandStructure, UnfoldedBandStructure, ElectronicDOS, \
ProjectedDOS or VolumetricField
        What the methods of an ``ElectronicStructure`` give.

    Raises
    ------
    InvalidParameter
        For another result, or a file that cannot be written.
    """
    if type(result) not in _KINDS.values():
        raise InvalidParameter(
            f"result must be one of {', '.join(_KINDS)}, not {type(result).__name__}"
        )
    arrays: dict[str, Any] = {
        "format": np.array(FORMAT),
        "version": np.array(VERSION, dtype=np.int64),
        "kind": np.array(type(result).__name__),
    }
    for field in fields(result):
        value = getattr(result, field.name)
        if isinstance(value, Box):
            arrays["cell"], arrays["origin"] = value.matrix, value.origin
        elif isinstance(value, tuple):  # labels of points, channels of atoms
            arrays[field.name] = np.array(json.dumps(value))
        else:
            arrays[field.name] = np.asarray(value)
    target = Path(path)
    part = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=f".{target.name}.", delete=False
        ) as part:
            np.savez_compressed(part, **arrays)
        os.replace(part.name, target)
    except OSError as error:
        if part is not None and os.path.exists(part.name):
            os.unlink(part.name)
        raise InvalidParameter(f"cannot write {os.fspath(path)}: {error}") from None


def read_electronic(path: str | os.PathLike) -> _Kept:
    """Reads a file of ``write_electronic``.

    Parameters
    ----------
    path : str or os.PathLike
        The file.

    Returns
    -------
    ElectronicBandStructure, UnfoldedBandStructure, ElectronicDOS, \
ProjectedDOS or VolumetricField
        The result written, with the same values.

    Raises
    ------
    InvalidParameter
        For a file that is not one of these, that is damaged, or that is of a
        later version.
    """
    name = os.fspath(path)
    what = f"{name} is not a file of bands, a density of states or a field"
    try:
        # opened here: np.load leaves the file of a damaged archive open
        with open(path, "rb") as file:
            loaded = np.load(file, allow_pickle=False)
            if not isinstance(loaded, np.lib.npyio.NpzFile):
                raise InvalidParameter(f"{what}: one array, not a .npz file")
            with loaded:
                contents = {key: loaded[key] for key in loaded.files}
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as error:
        raise InvalidParameter(f"{what}: {error}") from None
    if str(contents.get("format")) != FORMAT:
        raise InvalidParameter(what)
    try:
        version = int(contents["version"])
        if version <= VERSION:
            return _result(contents)
    except KeyError as error:
        raise InvalidParameter(f"{name} is damaged: it has no {error}") from None
    except (TypeError, ValueError) as error:
        raise InvalidParameter(f"{name} is damaged: {error}") from None
    raise InvalidParameter(
        f"{name} is of version {version}, from a later MDAPY; "
        f"this one reads version {VERSION}"
    )


def _result(contents: dict[str, np.ndarray]) -> _Kept:
    """The result of the arrays of a file."""
    name = str(contents["kind"])
    if name not in _KINDS:
        raise ValueError(f"no result is called {name!r}")
    kind = _KINDS[name]
    values: dict[str, Any] = {}
    for field in fields(kind):
        if field.name == "box":
            values["box"] = Box(contents["cell"], origin=contents["origin"], pbc=True)
            continue
        value = contents[field.name]
        if field.name in ("labels", "channels"):
            values[field.name] = tuple(tuple(row) for row in json.loads(str(value)))
        else:
            values[field.name] = value.item() if value.ndim == 0 else value
    return kind(**values)
