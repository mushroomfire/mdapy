# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The settings of a training by train_mirap: the keys of the input of mirap train
from the keywords and from a file, each with its value, and those checked that
mirap has and MDAPY does not."""

import math
import os
import tomllib
from collections.abc import Sequence
from typing import Any

import numpy as np

from mdapy.calculators._nep import _COULOMB, _INVERSE_SCREENING, COVALENT_RADII
from mdapy.elements import SYMBOLS
from mdapy.errors import InvalidParameter
from mdapy.mlip._trainer import _BASIS, _COUPLING, _EMBEDDING, _MODES, _TIERS, _triples

# makes a file to start from of a checkpoint of mirap
CONVERT = "mirap export MODEL.pt --training MODEL.npz"
# the largest degree and the most hidden layers of the kernels
_L_MAX, _LAYERS = 6, 4
# the most radial functions of the kernels, and what no width is above
_RADIAL_MAX, _MANY = 16, 1 << 16
# ZBL of the tiers: its largest radius in Å, and the share of the covalent radii
_ZBL, _ZBL_FACTOR = 2.5, 0.7
# the entries of a tier by mirap's keys
_TIER_KEYS = {
    "widths": "widths",
    "probe_ranks": "ranks",
    "gram_degrees": "gram",
    "diag_degrees": "diagonal",
    "diag_triples": "diagonal_triples",
    "neurons": "neurons",
    "mole_experts": "experts",
}
# the readout of the message layer by the keys of [model.mp]
_MESSAGE_KEYS = {
    "widths": "widths",
    "probe_ranks": "ranks",
    "gram_degrees": "gram",
    "diag_degrees": "diagonal",
    "diag_triples": "diagonal_triples",
}
# [model.mp] of mirap with its defaults, in its order
_MP: dict[str, Any] = {
    "channels": 32,
    "l_max": 0,
    "widths": None,
    "n_basis": 8,
    "cutoff": None,
    "hidden": 64,
    "probe_ranks": None,
    "gram_degrees": None,
    "diag_degrees": None,
    "triples": None,
    "couplings": None,
    "diag_triples": [],
}
# keys of [model] that have one value here
_MODEL_FIXED: dict[str, Any] = {
    "cutoff_radial_per_type": None,
    "cutoff_angular_per_type": None,
    "n_basis": _BASIS,
    "film_modes": _MODES,
    "couplings": [list(_COUPLING)],
    "type_embedding_dim": _EMBEDDING,
    "readout_linear": True,
}
# the equivariant layers, [model.xnet] of mirap with its defaults, in its order
_XNET: dict[str, Any] = {
    "channels": 64,
    "l_max": 2,
    "m_max": None,
    "layers": 3,
    "n_basis": 8,
    "radial_hidden": 64,
    "type_dim": 32,
    "heads": 4,
    "ffn_mult": 4,
    "products": True,
    "cutoff": None,
}
# [train] of mirap with its defaults, in its order
_TRAIN: dict[str, Any] = {
    "train_xyz": None,
    "train_arrays": None,
    "valid_arrays": None,
    "test_arrays": None,
    "valid_max_frames": 0,
    "batch_atoms": 0,
    "arrays_in_memory": True,
    "valid_xyz": None,
    "valid_ratio": 0.0,
    "valid_strategy": "stratified",
    "test_xyz": None,
    "predict": False,
    "energy_key": "energy",
    "out_dir": ".",
    "epochs": 100,
    "batch_size": 8,
    "lr": 4e-3,
    "lr_min": 2e-6,
    "warmup_epochs": 1,
    "weight_decay": 1e-3,
    "lambda_e": 20.0,
    "lambda_f": 20.0,
    "lambda_v": 5.0,
    "energy_loss": "mae",
    "force_loss": "mae",
    "stage2_start": 0.0,
    "stage2_energy_factor": 10.0,
    "device": "auto",
    "dtype": "float32",
    "tf32": True,
    "compile": False,
    "compile_backend": "inductor",
    "fused": True,
    "seed": 0,
    "eval_every": 1,
    "max_hours": 0.0,
    "checkpoint_every": 1,
    "resume": False,
    "train_max_frames": 0,
    "log_every": 0,
    "ddp_batch": "global",
    "accumulate": "auto",
    "arrays_shm": "/dev/shm",
    "train_sets": None,
    "init_from": None,
    "init_scaling": "keep",
    "init_energy_ref": "refit",
    "md_envelope": True,
    "freeze": [],
}
# in the inputs that mirap writes too: of the losses of spins and of charges, which
# say nothing for a model without
_OF_OTHERS = ("lambda_m", "lambda_host")
# those that concern only how mirap runs
IGNORED = (
    *("arrays_in_memory", "out_dir", "device", "tf32", "compile", "compile_backend"),
    *("fused", "resume", "ddp_batch", "accumulate", "arrays_shm", "md_envelope"),
)
_TRAIN_FIXED = (
    *("train_arrays", "valid_arrays", "test_arrays", "valid_strategy", "energy_key"),
    *("energy_loss", "force_loss", "dtype", "train_max_frames", "train_sets"),
    *("init_from", "init_scaling", "init_energy_ref", "freeze"),
)
# the least value of a number, and whether it may be that
_WHOLE = {
    "epochs": 1,
    "batch_size": 1,
    "batch_atoms": 0,
    "eval_every": 1,
    "checkpoint_every": 1,
    "valid_max_frames": 0,
    "log_every": 0,
    "seed": 0,
}
_REAL = {
    "lr": (0.0, False),
    "lr_min": (0.0, True),
    "warmup_epochs": (0.0, True),
    "weight_decay": (0.0, True),
    "lambda_e": (0.0, True),
    "lambda_f": (0.0, True),
    "lambda_v": (0.0, True),
    "stage2_start": (0.0, True),
    "stage2_energy_factor": (0.0, False),
    "max_hours": (0.0, True),
}


class Default:
    """The default of a keyword, told from the same value given."""

    def __init__(self, value: Any):
        self.value = value

    def __repr__(self) -> str:
        return repr(self.value)


def _is_whole(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_real(value: Any) -> bool:
    real = isinstance(value, (float, np.floating)) or _is_whole(value)
    return real and math.isfinite(value)


def _check_numbers(table: dict[str, Any]) -> None:
    for key, least in _WHOLE.items():
        value = table[key]
        if not _is_whole(value) or value < least:
            raise InvalidParameter(
                f"{key} must be an integer from {least}, not {value!r}"
            )
        table[key] = int(value)
    for key, (least, itself) in _REAL.items():
        value = table[key]
        if not _is_real(value) or value < least or (value == least and not itself):
            bound = "at least" if itself else "above"
            raise InvalidParameter(f"{key} must be {bound} {least:g}, not {value!r}")
        table[key] = float(value)
    if table["stage2_start"] >= 1:
        raise InvalidParameter(
            f"stage2_start must be below 1, not {table['stage2_start']:g}"
        )


def read(settings: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """The tables model and train of a file or a dictionary."""
    if settings is None:
        return {}, {}
    if isinstance(settings, (str, os.PathLike)):
        with open(settings, "rb") as file:
            try:
                settings = tomllib.load(file)
            except tomllib.TOMLDecodeError as error:
                raise InvalidParameter(f"{file.name}: {error}") from None
    tables = isinstance(settings, dict) and all(
        isinstance(table, dict) for table in settings.values()
    )
    if not tables or not set(settings) <= {"model", "train"}:
        raise InvalidParameter(
            "settings must be the TOML file of a mirap train, or a dict of its tables "
            '"model" and "train"'
        )
    return dict(settings.get("model", {})), dict(settings.get("train", {}))


def _only_mirap(key: str, value: Any) -> InvalidParameter:
    return InvalidParameter(
        f"{key} = {value!r} is not a setting of this training: train with mirap for it"
    )


def _whole_list(key: str, value: Any, least: int, most: int) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or not all(
        _is_whole(v) and least <= v <= most for v in value
    ):
        raise InvalidParameter(
            f"{key} must be a list of integers from {least} to {most}, not {value!r}"
        )
    return tuple(int(v) for v in value)


def _check_readout(of: dict[str, Any], table: str = "") -> None:
    """Checks the widths of the moments and the invariants of a tier or of its
    message layer, whose keys are in ``table``, and makes them tuples."""

    def whole(key: str, value: Any, most: int) -> tuple[int, ...]:
        return _whole_list(table + key, value, 1, most)

    of["widths"] = widths = whole("widths", of["widths"], _MANY)
    l_max = len(widths) - 1
    if not 2 <= l_max <= _L_MAX or max(widths[1:]) > widths[1]:
        raise InvalidParameter(
            f"{table}widths must hold 3 to {_L_MAX + 1} numbers, none after the second "
            f"above it, not {list(widths)}"
        )
    of["ranks"] = ranks = whole("probe_ranks", of["ranks"], _MANY)
    if len(ranks) != l_max or any(k > w for k, w in zip(ranks, widths[1:])):
        raise InvalidParameter(
            f"{table}probe_ranks must hold a number for each of widths after the first, "
            f"none above it, not {list(ranks)}"
        )
    of["gram"] = whole("gram_degrees", of["gram"], l_max)
    of["diagonal"] = whole("diag_degrees", of["diagonal"], l_max)
    degrees = of["gram"] + of["diagonal"]
    if len(set(degrees)) < len(degrees):
        raise InvalidParameter(
            f"a degree is twice in {table}gram_degrees and {table}diag_degrees"
        )
    triples = of["diagonal_triples"]
    if not isinstance(triples, (list, tuple)):
        raise InvalidParameter(f"{table}diag_triples must be a list, not {triples!r}")
    triples = tuple(whole("diag_triples", t, l_max) for t in triples)
    for t in triples:
        if len(t) != 3 or tuple(sorted(t)) not in _triples(l_max):
            raise InvalidParameter(f"{table}diag_triples: {list(t)} does not couple")
    of["diagonal_triples"] = triples


def _tier(model: dict[str, Any]) -> dict[str, Any]:
    """What the kernels take of [model], as _TIERS holds it."""
    preset = model.get("preset")
    if preset is not None and preset not in ("S", "M", "L", "XL", "X"):
        raise InvalidParameter(
            f'preset must be "S", "M", "L", "XL" or "X", not {preset!r}: mirap trains '
            "the others"
        )
    given = {name: model[key] for key, name in _TIER_KEYS.items() if key in model}
    if preset is None and len(given) < len(_TIER_KEYS):
        missing = [key for key in _TIER_KEYS if key not in model]
        raise InvalidParameter(f"the model needs a preset, or {', '.join(missing)}")
    tier = {**(_TIERS[preset] if preset else {}), **given}
    _check_readout(tier)
    tier["neurons"] = _whole_list("neurons", tier["neurons"], 1, _MANY)
    if not 1 <= len(tier["neurons"]) <= _LAYERS:
        raise InvalidParameter(f"neurons must hold 1 to {_LAYERS} numbers")
    experts = tier["experts"]
    if experts is not False and (
        not _is_whole(experts) or experts in (1,) or experts < 0
    ):
        raise InvalidParameter(
            f"mole_experts must be false or an integer from 2, not {experts!r}"
        )
    tier["experts"] = int(experts)
    return tier


def _messages(
    model: dict[str, Any], of: dict[str, Any] | None, angular: float
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """The message layer by mirap's keys, and as the kernels take it; None without.
    ``of`` is that of the preset."""
    given = model.get("mp", None if of is None else {})
    if given is None or given is False:
        return None, None
    if not isinstance(given, dict):
        raise InvalidParameter(f"mp must be a table of its keys, not {given!r}")
    if "layers" in given:
        raise _only_mirap("mp.layers", given["layers"])
    unknown = sorted(set(given) - set(_MP))
    if unknown:
        raise InvalidParameter(f"mp has no keys {unknown}")
    preset = {}
    if of is not None:
        preset = {key: of[name] for key, name in _MESSAGE_KEYS.items()}
        preset |= {"channels": of["widths"][0], "l_max": len(of["widths"]) - 1}
        preset |= {"n_basis": of["basis"], "hidden": of["hidden"]}
    table = {**_MP, **preset, **given}
    for key, least in (("channels", 1), ("l_max", 0), ("n_basis", 1), ("hidden", 0)):
        value = table[key]
        if not _is_whole(value) or not least <= value <= _MANY:
            raise InvalidParameter(
                f"mp.{key} must be an integer from {least}, not {value!r}"
            )
        table[key] = int(value)
    channels, l_max = table["channels"], table["l_max"]
    # what mirap has and the kernels do not: messages without angles, a linear map
    # before them, more radial functions
    for key, there in (
        ("l_max", 2 <= l_max <= _L_MAX),
        ("hidden", table["hidden"] > 0),
        ("n_basis", table["n_basis"] <= _RADIAL_MAX),
    ):
        if not there:
            raise _only_mirap(f"mp.{key}", table[key])
    if table["widths"] is None:
        table["widths"] = [max(1, channels >> k) for k in range(l_max + 1)]
    widths = _whole_list("mp.widths", table["widths"], 1, _MANY)
    if len(widths) != l_max + 1 or max(widths) > channels:
        raise InvalidParameter(
            f"mp.widths must hold a number for each degree to mp.l_max, none above "
            f"mp.channels, not {list(widths)}"
        )
    if widths[0] != channels:
        raise _only_mirap("mp.widths", list(widths))
    gram = [1, 2] if table["gram_degrees"] is None else table["gram_degrees"]
    if not isinstance(gram, (list, tuple)):
        raise InvalidParameter(f"mp.gram_degrees must be a list, not {gram!r}")
    defaults = {
        "probe_ranks": [min(w, 2 if k else 4) for k, w in enumerate(widths[1:])],
        "gram_degrees": gram,
        "diag_degrees": [k for k in range(3, l_max + 1) if k not in gram],
    }
    for key, value in defaults.items():
        if table[key] is None:
            table[key] = value
    kernels = {name: table[key] for key, name in _MESSAGE_KEYS.items()}
    _check_readout(kernels, "mp.")
    triples = [list(t) for t in _triples(l_max)]
    for key, value in (("triples", triples), ("couplings", [list(_COUPLING)])):
        if table[key] not in (None, value):
            raise _only_mirap(f"mp.{key}", table[key])
        table[key] = value
    cutoff = angular if table["cutoff"] is None else table["cutoff"]
    if cutoff != angular:
        raise _only_mirap("mp.cutoff", cutoff)
    table["cutoff"] = angular
    for key, name in _MESSAGE_KEYS.items():
        table[key] = [list(v) if isinstance(v, tuple) else v for v in kernels[name]]
    kernels |= {"basis": table["n_basis"], "hidden": table["hidden"]}
    return table, kernels


def _equivariant(
    model: dict[str, Any], of: dict[str, Any] | None, angular: float
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """The equivariant layers by mirap's keys, and as the kernels take them; None
    without. ``of`` are those of the preset."""
    given = model.get("xnet", None if of is None else {})
    if given is None or given is False:
        return None, None
    if not isinstance(given, dict):
        raise InvalidParameter(f"xnet must be a table of its keys, not {given!r}")
    unknown = sorted(set(given) - set(_XNET))
    if unknown:
        raise InvalidParameter(f"xnet has no keys {unknown}")
    preset = {}
    if of is not None:
        preset = {
            "channels": of["channels"],
            "l_max": of["l_max"],
            "layers": of["layers"],
            "n_basis": of["basis"],
            "radial_hidden": of["hidden"],
            "type_dim": of["type_dim"],
            "heads": of["heads"],
            "ffn_mult": of["ffn"] // of["channels"],
            "cutoff": of["cutoff"],
        }
    table = {**_XNET, **preset, **given}
    if table["products"] is not True:
        raise _only_mirap("xnet.products", table["products"])
    for key in _XNET:
        value = table[key]
        if key in ("products", "cutoff") or (key == "m_max" and value is None):
            continue
        if not _is_whole(value) or value < (key != "m_max"):
            raise InvalidParameter(
                f"xnet.{key} must be an integer from 1, not {value!r}"
            )
        table[key] = int(value)
    cutoff = angular if table["cutoff"] is None else table["cutoff"]
    if not _is_real(cutoff) or not 0 < cutoff <= angular:
        raise InvalidParameter(
            f"xnet.cutoff must be above 0 and at most cutoff_angular, {angular:g}, not "
            f"{cutoff!r}"
        )
    table["cutoff"] = float(cutoff)
    return table, {
        "channels": table["channels"],
        "l_max": table["l_max"],
        "orders": table["l_max"] if table["m_max"] is None else table["m_max"],
        "layers": table["layers"],
        "basis": table["n_basis"],
        "hidden": table["radial_hidden"],
        "heads": table["heads"],
        "ffn": table["ffn_mult"] * table["channels"],
        "type_dim": table["type_dim"],
        "cutoff": table["cutoff"],
    }


def _zbl(model: dict[str, Any]) -> dict[str, Any]:
    """The keys of ZBL, with those of the preset where they are not given."""
    zbl, factor = model.get("zbl"), model.get("zbl_typewise_factor")
    if model.get("preset") is not None:
        zbl = model.get("zbl", _ZBL)
        # ZBL off: its factor goes too
        default = _ZBL_FACTOR if zbl not in (None, False) else None
        factor = model.get("zbl_typewise_factor", default)
    pairs = model.get("zbl_pairs")
    zbl, factor, pairs = (None if v is False else v for v in (zbl, factor, pairs))
    for key, value in (("zbl", zbl), ("zbl_typewise_factor", factor)):
        if value is not None and not (_is_real(value) and value > 0):
            raise InvalidParameter(f"{key} must be above 0 or false, not {value!r}")
    if factor is not None and zbl is None:
        raise InvalidParameter("zbl_typewise_factor needs zbl, the largest radius")
    if pairs is not None and not isinstance(pairs, dict):
        raise InvalidParameter(
            f'zbl_pairs must be like {{"H-O": [0.5, 1.0]}}, not {pairs!r}'
        )
    return {"zbl": zbl, "zbl_typewise_factor": factor, "zbl_pairs": pairs}


def _takeover(model: dict[str, Any], zbl: float | None) -> dict[str, Any]:
    """The keys of the ZBL takeover, checked but for the elements."""
    keys = ("zbl_takeover", "zbl_takeover_pairs", "zbl_takeover_cap")
    given = [None if model.get(key) is False else model.get(key) for key in keys]
    takeover, pairs, cap = given
    if takeover is None:
        for key, value in zip(keys[1:], given[1:]):
            if value is not None:
                raise InvalidParameter(f"{key} needs zbl_takeover")
        return dict(zip(keys, given))
    if zbl is None:
        raise InvalidParameter(
            "zbl_takeover needs zbl, which alone repels the atoms below its windows"
        )
    if takeover != "auto" and not _is_window(takeover):
        raise InvalidParameter(
            'zbl_takeover must be "auto", false, or an inner and a larger outer end in '
            f"units of the sum of the covalent radii, not {takeover!r}"
        )
    if pairs is not None and not isinstance(pairs, dict):
        raise InvalidParameter(
            f'zbl_takeover_pairs must be like {{"H-O": [0.6, 0.7]}}, not {pairs!r}'
        )
    if cap is not None and not (_is_real(cap) and 0 < cap <= 1.5):
        raise InvalidParameter(
            f"zbl_takeover_cap must be above 0 and at most 1.5, not {cap!r}"
        )
    return dict(zip(keys, given))


def _is_window(value: Any) -> bool:
    """Whether a value is an inner and a larger outer radius."""
    pair = isinstance(value, (list, tuple)) and len(value) == 2
    return pair and all(map(_is_real, value)) and 0 <= value[0] < value[1]


def pair_windows(
    key: str, pairs: dict[str, Any] | None, elements: Sequence[str]
) -> dict[tuple[int, int], tuple[float, float]]:
    """The inner and the outer radius of the pairs of elements a <= b that a setting
    lists, checked."""
    found = {}
    for pair, window in (pairs or {}).items():
        names = pair.split("-")
        if len(names) != 2 or not set(names) <= set(elements):
            raise InvalidParameter(
                f"{key}: {pair!r} is not two elements of the model, such as "
                f'"{elements[0]}-{elements[-1]}"'
            )
        a, b = sorted(elements.index(name) for name in names)
        if not _is_window(window):
            raise InvalidParameter(
                f"{key}: {pair!r} must have an inner and a larger outer radius, not "
                f"{window!r}"
            )
        if (a, b) in found:
            raise InvalidParameter(f"{key}: the pair {pair!r} is given twice")
        found[a, b] = tuple(window)
    return found


def zbl_table(model: dict[str, Any]) -> np.ndarray | None:
    """The constants of the ZBL term of each pair of elements, as
    ``_trainer.architecture`` takes them; None without ZBL."""
    elements = model["type_names"]
    largest, factor, pairs = (
        model[key] for key in ("zbl", "zbl_typewise_factor", "zbl_pairs")
    )
    if largest is None and not pairs:
        return None
    z = np.array([SYMBOLS.index(e) for e in elements])
    if factor is not None:
        if z.max() >= len(COVALENT_RADII):
            raise InvalidParameter(
                "zbl_typewise_factor has the radii of H to Pu: give zbl_pairs"
            )
        radius = COVALENT_RADII[z]
        outer = np.minimum(factor * (radius[:, None] + radius), largest)
        inner = np.zeros_like(outer)
    else:
        outer = np.full((len(z), len(z)), 1.0 if largest is None else float(largest))
        inner = np.zeros_like(outer) if largest is None else outer / 2
    on = np.full(outer.shape, largest is not None)
    for (a, b), window in pair_windows("zbl_pairs", pairs, elements).items():
        for pair in ((a, b), (b, a)):
            inner[pair], outer[pair], on[pair] = *window, True
    if (outer[on] > model["cutoff_angular"] + 1e-12).any():
        raise InvalidParameter(
            f"the outer radius of ZBL, {outer[on].max():g} Å, is beyond cutoff_angular"
        )
    charge = np.where(on, _COULOMB * z[:, None] * z, 0.0)
    screening = (z[:, None] ** 0.23 + z**0.23) * _INVERSE_SCREENING
    return np.stack([charge, screening, inner, outer], axis=-1)


def _model(model: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """[model] with every key at its value, but for the elements, and the tier."""
    known = {"type_names", "cutoff_radial", "cutoff_angular", "preset", "triples"}
    known |= {*_TIER_KEYS, *_MODEL_FIXED, "zbl", "zbl_typewise_factor", "zbl_pairs"}
    known |= {"mp", "xnet", "zbl_takeover", "zbl_takeover_pairs", "zbl_takeover_cap"}
    unknown = sorted(set(model) - known - {"spin", "charge"})
    if unknown:
        raise InvalidParameter(f"[model] has no keys {unknown}")
    for key in ("spin", "charge"):  # not among the keys written: older mirap has none
        if model.get(key) not in (None, False):
            raise _only_mirap(key, model[key])
    tier = _tier(model)
    triples = [list(t) for t in _triples(len(tier["widths"]) - 1)]
    fixed = {**_MODEL_FIXED, "triples": triples}
    for key, value in fixed.items():
        given = model.get(key, value)
        if given != value and not (value in (None, triples) and given in (None, False)):
            raise _only_mirap(key, given)
    for key in ("cutoff_radial", "cutoff_angular"):
        if not _is_real(model[key]) or model[key] <= 0:
            raise InvalidParameter(f"{key} must be above 0, not {model[key]!r}")
    radial, angular = float(model["cutoff_radial"]), float(model["cutoff_angular"])
    if angular > radial:
        raise InvalidParameter(
            f"cutoff_angular must be at most cutoff_radial, not {angular:g} and {radial:g}"
        )
    mp, tier["messages"] = _messages(model, tier.get("messages"), angular)
    xnet, tier["equivariant"] = _equivariant(model, tier.get("equivariant"), angular)
    if mp and xnet:
        raise InvalidParameter("a model has either mp or xnet, not both")
    values = {
        key: list(map(list, tier[name])) if name == "diagonal_triples" else tier[name]
        for key, name in _TIER_KEYS.items()
    }
    values = {k: list(v) if isinstance(v, tuple) else v for k, v in values.items()}
    zbl = _zbl(model)
    windows = _takeover(model, zbl["zbl"])
    if xnet and windows["zbl_takeover"] is not None:
        raise InvalidParameter(
            "zbl_takeover with xnet, the equivariant layers of MIRAP-X, is not "
            "supported yet: leave zbl_takeover out"
        )
    full = {
        "type_names": model.get("type_names"),
        "cutoff_radial": radial,
        "cutoff_angular": angular,
        "preset": None,
        **fixed,
        "mp": mp,
        "xnet": xnet,
        **values,
        **zbl,
        **windows,
    }
    order = (
        *("type_names", "cutoff_radial", "cutoff_angular", "preset"),
        *("cutoff_radial_per_type", "cutoff_angular_per_type", "widths", "n_basis"),
        *("film_modes", "probe_ranks", "gram_degrees", "diag_degrees", "triples"),
        *("diag_triples", "couplings", "neurons", "type_embedding_dim"),
        *("readout_linear", "zbl", "zbl_typewise_factor", "zbl_pairs", "zbl_takeover"),
        *("zbl_takeover_pairs", "zbl_takeover_cap", "mp", "xnet", "mole_experts"),
    )
    return {key: full[key] for key in order}, tier


def model_of(table: dict[str, Any]) -> dict[str, Any]:
    """[model] of a trained model with every key at its value, checked."""
    model = _plain(_model(table)[0])
    if model["zbl_takeover"] == "auto":
        raise InvalidParameter(
            'its zbl_takeover is "auto", not the windows of the model'
        )
    model["type_names"] = elements_of(model["type_names"], set())
    return model


def _as_start(
    given: dict[str, Any], start: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """[model] of the model to start from, with the elements given, and its tier;
    an error where another setting was given."""
    cutoffs = ("cutoff_radial", "cutoff_angular")
    of = {key: start[key] for key in cutoffs} if given["preset"] else start
    takeover = [key for key in start if key.startswith("zbl_takeover")]
    # no preset has a takeover: that of start stays, unless it is to be left out
    off = given.get("zbl_takeover", start["zbl_takeover"]) in (None, False)
    of = {**of, **{key: None if off else start[key] for key in takeover}}
    full, tier = _model({**of, **given, "type_names": given.get("type_names")})
    for key, value in _plain(full).items():
        if key != "type_names" and value != start[key]:
            raise InvalidParameter(
                f"the model of start has {key} = {start[key]!r}, not {value!r}: leave out "
                "the settings of the model, which come from start"
            )
    return full, tier


def resolve(
    model_keywords: dict[str, Any],
    train_keywords: dict[str, Any],
    settings: Any,
    start: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Every key of [model] and of [train] with its value, and the tier.

    Parameters
    ----------
    model_keywords, train_keywords : dict
        The keywords by mirap's keys, a ``Default`` or None for one not given.
    settings : str, os.PathLike, dict or None
        The settings of ``train_mirap``.
    start : dict, optional
        [model] of the model to start from, which those given must agree with.
    """
    tables = read(settings)
    if start is not None:  # which has the settings of the model
        model_keywords = {
            key: None if isinstance(value, Default) else value
            for key, value in model_keywords.items()
        }
    for table, keywords in zip(tables, (model_keywords, train_keywords)):
        empty = not table
        for key, value in keywords.items():
            if value is None:
                continue
            if not isinstance(value, Default):
                if key in table:
                    raise InvalidParameter(
                        f"{key} is given as a keyword and in settings: give it once"
                    )
                table[key] = value
            elif key == "preset" and not empty:
                # mirap has other defaults without a preset: _tier asks for one
                continue
            else:
                table.setdefault(key, value.value)
    model, train = tables
    model.setdefault("preset", None)
    full, tier = _model(model) if start is None else _as_start(model, start)
    train = {key: value for key, value in train.items() if key not in _OF_OTHERS}
    unknown = sorted(set(train) - set(_TRAIN))
    if unknown:
        raise InvalidParameter(f"[train] has no keys {unknown}")
    train = {**_TRAIN, **train}
    if train["predict"]:
        raise InvalidParameter(
            "predict = true: compute the predictions with mdapy.mlip.predict and the model"
        )
    if train["init_from"] is not None:
        raise InvalidParameter(
            f"init_from = {train['init_from']!r}: give the model to start from as start, "
            f"converted with `{CONVERT}`"
        )
    for key in _TRAIN_FIXED:
        if train[key] != _TRAIN[key]:
            raise _only_mirap(key, train[key])
    if train["checkpoint_every"] == 0:
        raise InvalidParameter(
            "checkpoint_every must be at least 1: this training can always go on"
        )
    _check_numbers(train)
    return _plain(full), _plain(train), tier


def _plain(value: Any) -> Any:
    """A setting with the numbers of numpy as those of Python."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value.item() if isinstance(value, np.generic) else value


def elements_of(given: Any, present: set[str]) -> list[str]:
    """The elements of the model, by default those of the frames by atomic number."""
    if given is None:
        return sorted(present, key=SYMBOLS.index)
    valid = isinstance(given, Sequence) and not isinstance(given, str)
    if not valid or not given or len(set(given)) < len(given):
        raise InvalidParameter(f"elements must be symbols, each once, not {given!r}")
    unknown = [e for e in given if e not in SYMBOLS[1:]]
    if unknown:
        raise InvalidParameter(f"elements: {unknown} are not symbols of elements")
    missing = sorted(present - set(given))
    if missing:
        raise InvalidParameter(f"the frames have {missing}, which elements does not")
    return list(given)
