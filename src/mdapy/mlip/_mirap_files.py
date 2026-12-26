# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""What a training writes as mirap does: the model for MIRAP and for LAMMPS, the
input with every key, the errors of each epoch, and the lines of its log."""

import functools
import itertools
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mdapy._core import training as _native
from mdapy.calculators._nep import _UNIVERSAL
from mdapy.io._files import open_output
from mdapy.mlip._trainer import _COUPLING, _gaunt, _orbits, _triples

# the errors in the order of the columns of loss.out, and the units there in ours
_COLUMNS = (("energy", 1000.0), ("forces", 1000.0), ("stress", 1.0))
_LOSS_HEADER = (
    "# mirap loss.out 3 · MAE: E meV/atom, F meV/Å, S GPa\n"
    "# epoch lr loss train_E train_F train_S valid_E valid_F valid_S time_s\n"
)


def _numbers(values: Any, digits: int = 11) -> bytes:
    flat = np.ascontiguousarray(values, dtype=np.float64).ravel()
    return _native.model_numbers(flat, digits - 1)


def _entries(rows: Any) -> list[bytes]:
    """Lines of indices and a last number, exact."""
    return [f"{' '.join(map(str, row[:-1]))} {row[-1]:.17g}".encode() for row in rows]


def _features(tier: dict[str, Any], norm: bool) -> list[bytes]:
    """The invariants of a tier or of its message layer, a block for each kind and
    degree; ``norm`` for the two normalizers after them."""
    widths, ranks = tier["widths"], (0, *tier["ranks"])
    blocks: list[list[bytes]] = [[f"scalar {widths[0]}".encode()]]
    for l in tier["gram"]:  # noqa: E741
        pairs = itertools.combinations_with_replacement(range(widths[l]), 2)
        rows = [(a, b, 1.0 if a == b else math.sqrt(2)) for a, b in pairs]
        blocks.append([f"gram {l} {len(rows)}".encode(), *_entries(rows)])
    for t in _triples(len(widths) - 1):
        found = _orbits(t, [ranks[l] for l in t])  # noqa: E741
        head = f"triple {t[0]} {t[1]} {t[2]} {len(_gaunt(*t))} {len(found)}"
        orbits = _entries([(*channels, scale) for channels, scale in found])
        blocks.append([head.encode(), *_entries(_gaunt(*t)), *orbits])
    l1, l2, l3 = _COUPLING
    found = _orbits((l1, l2), (ranks[l1], ranks[l2]))
    block = [f"coupling {l1} {l2} {l3} {len(found)}".encode()]
    block += [f"{a} {b}".encode() for (a, b), _ in found]
    for m in range(2 * l3 + 1):
        rows = [(m1, m2, g) for m1, m2, m3, g in _gaunt(l1, l2, l3) if m3 == m]
        block += [str(len(rows)).encode(), *_entries(rows)]
    blocks.append(block)
    for l in tier["diagonal"]:  # noqa: E741
        blocks.append([f"diag {l} {widths[l]}".encode()])
    for t in tier["diagonal_triples"]:
        channels = min(widths[l] for l in t)  # noqa: E741
        head = f"diag_triple {t[0]} {t[1]} {t[2]} {channels} {len(_gaunt(*t))}"
        blocks.append([head.encode(), *_entries(_gaunt(*t))])
    if norm:
        blocks.append([b"norm"])
    return [f"features {len(blocks)}".encode(), *itertools.chain(*blocks)]


def _readout(
    of: dict[str, Any],
    p: dict[str, np.ndarray],
    numbers: Any,
    start: str = "",
    norm: bool = True,
) -> list[bytes]:
    """The mixing of the channels, the probes and the invariants of a tier, or of its
    message layer with ``start`` before the names of its parameters."""
    lines = []
    for l, width in enumerate(of["widths"][1:], 1):  # noqa: E741
        mix = p[f"{start}readout.mix.{l}"]
        lines.append(f"mix {l} {width} ".encode() + numbers(mix))
    for l, width in enumerate(of["widths"][1:], 1):  # noqa: E741
        probe = p.get(f"{start}readout.probe.{l}")
        head = f"probe {l} {width} {of['ranks'][l - 1]}".encode()
        lines.append(head if probe is None else head + b" " + numbers(probe))
    return lines + _features(of, norm)


def _message_layer(
    of: dict[str, Any],
    p: dict[str, np.ndarray],
    cutoff: float,
    mean: np.ndarray,
    inv_std: np.ndarray,
    rows: list[int],
) -> list[bytes]:
    """The message layer of a model, with the scaling of its invariants."""
    w1, bias, w2 = p["mp.w_h1"], p["mp.type_emb_h"][rows], p["mp.w_h2"]
    types, radial = len(bias), p["mp.w_mp"]
    return [
        b"message_layers 1",
        b"message 1",
        f"cutoff {cutoff}".encode(),
        f"basis {of['basis']}".encode(),
        f"widths {len(of['widths'])} {' '.join(map(str, of['widths']))}".encode(),
        # by the two elements, one for any
        b"coef " + _numbers(np.broadcast_to(radial, (types, types, *radial.shape))),
        f"feature_net {of['hidden']} {w2.shape[1]} {len(w1)}".encode(),
        *(b"w1 " + _numbers(w1), b"b1 " + _numbers(bias), b"w2 " + _numbers(w2)),
        *_readout(of, p, _numbers, "mp.", norm=False),
        f"descriptor {len(mean)}".encode(),
        b"m_mean " + _numbers(mean),
        b"m_inv_std " + _numbers(inv_std),
    ]


def _equivariant(
    x: dict[str, Any],
    p: dict[str, np.ndarray],
    size: int,
    numbers: Any,
    rows: list[int],
) -> list[bytes]:
    """The equivariant layers of MIRAP-X on ``size`` features, the embedding of the
    elements as part of the biases."""
    names = ("channels", "l_max", "orders", "layers", "basis", "hidden", "heads", "ffn")
    c, degrees, orders, layers, basis, hidden = (x[name] for name in names[:6])
    emb, width = p["xnet.type_emb"], x["type_dim"]
    w = p["xnet.init0.weight"]

    def folded(weight: np.ndarray, bias: Any = 0.0) -> np.ndarray:
        return (emb @ weight.T + bias)[rows]

    lines = [
        f"equivariant {' '.join(str(x[name]) for name in names)}".encode(),
        f"cutoff {x['cutoff']!r}".encode(),
        b"init " + numbers(w[:, :size]),
        numbers(folded(w[:, size:], p["xnet.init0.bias"])),
    ]
    paths = np.reshape(x["paths"], (-1, 3)).tolist()
    lines.append(f"paths {len(paths)}".encode())
    for path in paths:
        entries = _entries(_gaunt(*path))
        lines += [f"{' '.join(map(str, path))} {len(entries)}".encode(), *entries]
    for n in range(layers):
        y = {
            name.removeprefix(f"xnet.layers.{n}."): value
            for name, value in p.items()
            if name.startswith(f"xnet.layers.{n}.")
        }
        w, a = y["rad1.weight"], y["att1.weight"]
        arrays = [
            *(w[:, :basis], folded(w[:, basis : basis + width], y["rad1.bias"])),
            *(folded(w[:, basis + width :]), y["rad2.weight"], y["rad2.bias"]),
            *(a[:, :hidden], a[:, hidden : hidden + c], a[:, hidden + c :]),
            *(y["att1.bias"], y["att2.weight"], y["att2.bias"], y["so2_0.weight"]),
            *(y[f"so2_m.{m}.weight"] for m in range(orders)),
            *(y[f"mix.{k}.weight"] for k in range(degrees + 1)),
            *(y[name] for name in ("mix.0.bias", "xs_pre", "xs_prod", "xs_norm")),
            *([y["xs_prodw"]] if paths else []),
            *(y[f"{of}.{part}"] for of in ("ffn1", "ffn2", "gate")
              for part in ("weight", "bias")),
            *(y[f"vec.{k}.weight"] for k in range(degrees)),
        ]  # fmt: skip
        lines += [f"layer {n + 1}".encode(), *map(numbers, arrays)]
    return [*lines, b"out " + numbers(p["xnet.xs_out"])]


def write_model(
    path: Path,
    elements: Sequence[str],
    tier: dict[str, Any],
    architecture: dict[str, Any],
    p: dict[str, np.ndarray],
    e_ref: np.ndarray,
    q_mean: np.ndarray,
    q_inv_std: np.ndarray,
    kept: Sequence[str] | None = None,
) -> None:
    """Writes a model as mirap export does, whole or not at all.

    Parameters
    ----------
    path : Path
        The file, mirap.txt.
    elements : sequence of str
        The elements of the model.
    tier, architecture : dict
        What it is, as in ``_trainer``.
    p : dict
        The parameters by their names.
    e_ref, q_mean, q_inv_std : np.ndarray
        The energies of the elements, and the scaling of the features.
    kept : sequence of str, optional
        The elements that the file has, by default all.
    """
    # the tables are of all elements before the rows are taken: the numbers of an
    # element are the same with and without the others
    kept = elements if kept is None else kept
    rows = [elements.index(element) for element in kept]
    types, widths = len(kept), tier["widths"]
    x = architecture["equivariant"]
    # mirap's digits: all of them for the equivariant layers
    numbers = functools.partial(_numbers, digits=11 if x is None else 17)
    lines = [
        b"mirap 4" if x is None else b"mirap 6",
        f"types {types} {' '.join(kept)}".encode(),
        f"cutoff {architecture['rc_radial']} {architecture['rc_angular']}".encode(),
        f"basis {architecture['basis']}".encode(),
        f"widths {len(widths)} {' '.join(map(str, widths))}".encode(),
    ]
    for tag in ("rad", "ang"):
        # by the element of the neighbor (types, basis, width), one for any center
        c = (1.0 + p[f"gamma_{tag}"])[:, None, :] * p[f"w_{tag}"]
        c = c + np.einsum("tcr,kr->tkc", p[f"u_{tag}"], p[f"v_{tag}"])
        c[:, 0] += p[f"beta_{tag}"]
        c = np.broadcast_to(c[rows], (types, *c[rows].shape))
        lines.append(f"coef_{tag} ".encode() + numbers(c))
    lines += _readout(tier, p, numbers)
    size, messages = architecture["features"], architecture["messages"]
    # the features of the layers come after those of the tier
    local = size - (messages["features"] if messages else x["channels"] if x else 0)
    lines += [
        f"descriptor {local}".encode(),
        b"q_mean " + numbers(q_mean[:local]),
        b"q_inv_std " + numbers(q_inv_std[:local]),
    ]
    if messages:
        cutoff, of = architecture["rc_angular"], tier["messages"]
        lines += _message_layer(of, p, cutoff, q_mean[local:], q_inv_std[local:], rows)
    if x is not None:
        lines += _equivariant(x, p, local, numbers, rows)
    neurons, experts = tier["neurons"], tier["experts"]
    layers = f"{len(neurons)} {' '.join(map(str, range(len(neurons))))}"
    if experts:
        lines.append(f"experts {experts} {layers}".encode())
    lines.append(f"fitting {len(neurons)} {' '.join(map(str, neurons))}".encode())
    for n in range(len(neurons)):
        weights, biases = p[f"w_hidden.{n}"], p[f"b_hidden.{n}"]
        for w, b in zip(weights, biases) if experts else [(weights, biases)]:
            if n == 0:  # the embedding of an element is part of its bias
                w, b = w[:size], p["type_emb"] @ w[size:] + b
                b = b[rows]
            lines += [numbers(w), numbers(b)]
    lines += [
        numbers(p["w_out"][rows]),
        numbers(e_ref[rows]),
        b"linear " + numbers(p["lin_w"][rows]),
    ]
    if experts:
        gate = [p[f"mole_{name}"] for name in ("emb", "w1", "b1", "w2", "b2")]
        gate[0] = gate[0][rows]
        head = f"gate {gate[0].shape[1]} {gate[1].shape[1]} ".encode()
        lines.append(head + b" ".join(map(numbers, gate)))
    if architecture["zbl"]:
        zbl = np.reshape(architecture["zbl"], (len(elements), len(elements), 4))
        zbl = zbl[np.ix_(rows, rows)].reshape(-1, 4)
        screening = np.tile(_UNIVERSAL, (types * types, 1))
        lines.append(b"zbl " + numbers(np.hstack([zbl, screening])))
    if architecture["takeover"]:
        windows = np.reshape(architecture["takeover"], (len(elements),) * 2 + (2,))
        lines.append(b"takeover " + numbers(windows[np.ix_(rows, rows)]))
    lines.append(b"end\n")
    with open_output(path) as file:
        file.write(b"\n".join(lines))


def _value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(map(_value, value)) + "]"
    return repr(value)


def write_input(
    path: Path, tables: dict[str, dict[str, Any]], start: str | None = None
) -> None:
    """Writes the input of a training for mirap train, a comment for each key that
    is not set."""
    text = "# A training by mdapy.mlip.train_mirap, every key at the value used.\n"
    if start is not None:
        text += f"# It started from {start}, which no key here tells.\n"
    waiting = list(tables.items())
    while waiting:
        name, table = waiting.pop(0)
        text += f"\n[{name}]\n"
        inner = []
        for key, value in table.items():
            if isinstance(value, dict):  # a table of its own, after the other keys
                inner.append((f"{name}.{key}", value))
            elif value is None:
                text += f"# {key} = (unset)\n"
            else:
                text += f"{key} = {_value(value)}\n"
        waiting = inner + waiting
    with open_output(path) as file:
        file.write(text.encode())


def write_loss(path: Path, history: Sequence[dict[str, float]]) -> None:
    """Writes the mean absolute errors after each epoch, as mirap in loss.out."""
    text = _LOSS_HEADER
    for row in history:
        errors = (
            f"{unit * row[f'{part}_{name}_mae']:.5g}"
            for part in ("train", "valid")
            for name, unit in _COLUMNS
        )
        text += (
            f"{row['epoch']:.0f} {row['lr']:.4e} {row['loss']:.6e} "
            f"{' '.join(errors)} {row['seconds']:.2f}\n"
        )
    with open_output(path) as file:
        file.write(text.encode())


class Log:
    """The lines of a training, on the screen as they come and in a file, after
    those of the calls before."""

    def __init__(self, path: Path, screen: bool):
        self.path, self.screen = path, screen
        if path.exists() and path.stat().st_size > 0:
            self.__write("")

    def __write(self, line: str) -> None:
        with open(self.path, "a", encoding="utf-8", newline="\n") as file:
            file.write(line + "\n")

    def __call__(self, line: str) -> None:
        self.__write(line)
        if self.screen:
            try:
                print(line, flush=True)
            except UnicodeEncodeError:  # a console without Å
                print(line.encode("ascii", "replace").decode(), flush=True)


def clock(seconds: float) -> str:
    s = round(seconds)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


TABLE_HEAD = (
    "MAE: E meV/atom, F meV/Å, S GPa",
    f"{'epoch':>5} {'lr':>8} {'loss':>9}  "
    + "".join(
        f"{s + '_E':>8} {s + '_F':>8} {s + '_S':>8}  " for s in ("train", "valid")
    )
    + f"{'time':>8}",
)


def table_row(row: Mapping[str, float]) -> str:
    """An epoch in the table of the log."""
    cells = ""
    for part in ("train", "valid"):
        for (name, unit), digits in zip(_COLUMNS, (2, 1, 4)):
            value = unit * row[f"{part}_{name}_mae"]
            cells += f"{'–':>8} " if math.isnan(value) else f"{value:8.{digits}f} "
        cells += " "
    return (
        f"{row['epoch']:5.0f} {row['lr']:8.1e} {row['loss']:9.4g}  {cells}"
        f"{clock(row['seconds']):>8}"
    )


def errors_line(errors: Mapping[str, float]) -> str:
    """The mean absolute errors of a set in a line of the log."""
    e, f, s = (unit * errors[f"{name}_mae"] for name, unit in _COLUMNS)
    return f"MAE E {e:.2f} meV/atom · F {f:.1f} meV/Å · S {s:.4f} GPa"


def to_mirap(errors: dict[str, float]) -> dict[str, float | None]:
    """The errors of a set by mirap's names and in its units, None for none."""
    found = {}
    for kind in ("mae", "rmse"):
        for name, unit in _COLUMNS:
            value = unit * errors[f"{name}_{kind}"]
            found[f"{name[0].upper()}_{kind}"] = value if math.isfinite(value) else None
    return found


def from_mirap(errors: dict[str, float | None]) -> dict[str, float]:
    """The errors of a set as ``to_mirap`` took them."""
    found = {}
    for name, unit in _COLUMNS:
        for kind in ("rmse", "mae"):
            value = errors[f"{name[0].upper()}_{kind}"]
            found[f"{name}_{kind}"] = math.nan if value is None else value / unit
    return found
