# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The model that a training starts from: the checkpoint of another training, or what
mirap export --training writes."""

import hashlib
import io
import json
import math
import os
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mdapy.errors import InvalidParameter
from mdapy.mlip import _mirap_settings as _settings

# of the files of mirap export --training
_FORMAT, _VERSION = "mirap training", 1


@dataclass(frozen=True)
class Start:
    """A model to start from: its file and the hash of that, [model] with every key,
    and the arrays of the file."""

    path: Path
    digest: str
    model: dict[str, Any]
    arrays: dict[str, np.ndarray]

    def values(
        self, shapes: Sequence[tuple[str, tuple[int, ...]]], local: int, messages: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The parameters in the order of the session, the energies of the elements,
        and the mean and the inverse range of the features.

        Parameters
        ----------
        shapes : sequence of (str, tuple of int32)
            The parameters of the session.
        local, messages : int32
            The features of the model, without and of its message layer.
        """
        arrays = self.arrays
        one = "parameters" in arrays  # all in one, as in the checkpoints here
        wanted: dict[str, tuple[int, ...]] = {"e_ref": (len(self.model["type_names"]),)}
        if one:
            wanted["parameters"] = (sum(math.prod(shape) for _, shape in shapes),)
            wanted |= dict.fromkeys(("q_mean", "q_inv_std"), (local + messages,))
        else:
            wanted |= {name: tuple(shape) for name, shape in shapes}
            wanted |= dict.fromkeys(("q_mean", "q_inv_std"), (local,))
            if messages:
                wanted |= dict.fromkeys(("mp.m_mean", "mp.m_inv_std"), (messages,))
        found = {name: array.shape for name, array in arrays.items()}
        wrong = [
            name
            for name in sorted({*wanted, *found})
            if wanted.get(name) != found.get(name)
        ]
        if wrong:
            raise InvalidParameter(
                f"start: {self.path} does not fit its own settings of the model in {wrong}"
            )
        if not all(np.isfinite(array).all() for array in arrays.values()):
            raise InvalidParameter(
                f"start: {self.path} has numbers that are not finite"
            )

        def joined(names: Sequence[str]) -> np.ndarray:
            return np.concatenate(
                [arrays[name].astype(np.float64).ravel() for name in names]
            )

        scaling = [
            joined([name, layer] if messages and not one else [name])
            for name, layer in (("q_mean", "mp.m_mean"), ("q_inv_std", "mp.m_inv_std"))
        ]
        names = ["parameters"] if one else [name for name, _ in shapes]
        return joined(names), joined(["e_ref"]), scaling[0], scaling[1]


def read_start(path: str | os.PathLike) -> Start:
    """Reads the file of a model to start from."""
    path = Path(path)
    raw = path.read_bytes()
    if raw.startswith(b"mirap "):
        raise InvalidParameter(
            f"start: {path} is a model file for simulations, from which the parameters "
            "cannot be recovered: give the training.npz beside it, or convert the .pt of "
            f"mirap with `{_settings.CONVERT}`"
        )
    header, arrays = None, {}
    if raw.startswith(b"PK"):
        try:
            with np.load(io.BytesIO(raw), allow_pickle=False) as file:
                if "header" in file.files:
                    arrays = dict(file)
                    header = json.loads(str(arrays.pop("header")))
                elif {"parameters", "state"} <= set(file.files):
                    names = ("parameters", "e_ref", "q_mean", "q_inv_std")
                    arrays = {name: file[name] for name in names}
                    if "e_ref_final" in file.files:
                        arrays["e_ref"] = file["e_ref_final"]
                    model = json.loads(str(file["state"]))["identity"]["model"]
                    header = {"format": _FORMAT, "version": _VERSION, "model": model}
        except (zipfile.BadZipFile, ValueError) as error:
            raise InvalidParameter(f"start: {path} is damaged: {error}") from None
    if header is None or header.get("format") != _FORMAT:
        raise InvalidParameter(
            f"start: no training can start from {path}: give the training.npz of a "
            f"train_mirap, or convert the .pt of mirap with `{_settings.CONVERT}`"
        )
    if header["version"] != _VERSION:
        raise InvalidParameter(
            f"start: {path} has version {header['version']} of its format, written by "
            f"mirap {header.get('mirap')}, and this MDAPY reads version {_VERSION}: "
            "update the older of the two, and convert the model again"
        )
    try:
        model = _settings.model_of(header["model"])
    except InvalidParameter as error:
        raise InvalidParameter(f"start: {path}: {error}") from None
    return Start(path, hashlib.sha256(raw).hexdigest(), model, arrays)
