# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""What the kernels of the training of MIRAP models take
(src/cpp/calculators/mirap_gradient.h): the architectures of the tiers S, M, L, XL and X
and their readout as lists of products, the schedule, and the module _train of the
GPU part."""

import importlib
import itertools
import math
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import numpy as np

from mdapy.calculators import _gpu
from mdapy.errors import InvalidParameter

# the tiers of mirap: channels W_l of l = 0, 1, .., ranks K_l of the probes of
# l = 1, 2, .., the degrees of a Gram matrix and of its diagonal alone, the
# triples of channels each with itself, and the hidden layers; of the message layer
# the same, its channels W_0, its radial functions and the hidden layer before it
_TIERS: dict[str, dict[str, Any]] = {
    "S": {
        "widths": (16, 8, 6, 4),
        "ranks": (2, 2, 1),
        "gram": (1, 2),
        "diagonal": (3,),
        "diagonal_triples": ((2, 2, 2), (1, 1, 2), (1, 2, 3), (2, 3, 3)),
        "neurons": (128, 128),
        "experts": 8,
    },
    "M": {
        "widths": (24, 12, 10, 8, 6),
        "ranks": (4, 4, 2, 2),
        "gram": (1, 2),
        "diagonal": (3, 4),
        "diagonal_triples": ((2, 2, 2), (1, 1, 2), (1, 2, 3), (2, 3, 3), (1, 3, 4)),
        "neurons": (256, 256),
        "experts": 8,
    },
    "L": {
        "widths": (32, 16, 12, 8, 6),
        "ranks": (8, 4, 4, 2),
        "gram": (1, 2),
        "diagonal": (3, 4),
        "diagonal_triples": ((2, 2, 2), (1, 1, 2), (1, 2, 3), (2, 3, 3), (1, 3, 4)),
        "neurons": (384, 384, 384),
        "experts": 8,
    },
}
_TIERS["XL"] = {
    **_TIERS["L"],
    "widths": (64, 16, 12, 8, 6),
    "messages": {
        "widths": (64, 32, 16, 16),
        "ranks": (8, 4, 2),
        "gram": (1, 2),
        "diagonal": (3,),
        "diagonal_triples": (),
        "basis": 8,
        "hidden": 64,
    },
}
_TIERS["X"] = {
    **_TIERS["XL"],
    "ranks": (4, 2, 2, 1),
    "messages": None,
    "equivariant": {
        "channels": 64,
        "l_max": 4,
        "orders": 4,
        "layers": 4,
        "basis": 8,
        "hidden": 64,
        "heads": 4,
        "ffn": 256,
        "type_dim": 32,
        "cutoff": 5.0,
    },
}
# the coupling (l1, l2) -> L whose norms are the invariants of fourth order
_COUPLING = (2, 1, 1)
_BASIS, _MODES, _EMBEDDING = 9, 4, 32
_GATE_EMBEDDING, _GATE_HIDDEN = 16, 32


def _harmonics(u: np.ndarray, l_max: int) -> np.ndarray:
    """The real harmonics of unit vectors (n, 3), Schmidt semi-normalized,
    Y_lm in column l**2 + l + m."""
    x, y, z = u.T
    out = np.empty((len(u), (l_max + 1) ** 2))
    phase = np.ones(len(u), dtype=complex)
    for m in range(l_max + 1):
        before = np.zeros(len(u))
        last = np.full(len(u), float(math.prod(range(1, 2 * m, 2))))
        for l in range(m, l_max + 1):  # noqa: E741
            if l > m:
                q = ((2 * l - 1) * z * last - (l + m - 1) * before) / (l - m)
                before, last = last, q
            norm = math.sqrt(
                (1 if m == 0 else 2) * math.factorial(l - m) / math.factorial(l + m)
            )
            out[:, l * l + l + m] = norm * last * phase.real
            if m > 0:
                out[:, l * l + l - m] = norm * last * phase.imag
        phase = phase * (x + 1j * y)
    return out


@lru_cache(maxsize=None)
def _gaunt(l1: int, l2: int, l3: int) -> list[tuple[int, int, int, float]]:
    """The entries (m1, m2, m3, value) that are not zero of the integral of three
    real harmonics over the sphere, scaled to a sum of squares of 1, the first
    one positive; by a quadrature exact for their degree."""
    order = l1 + l2 + l3
    z, weight = np.polynomial.legendre.leggauss(order // 2 + 1)
    phi = 2 * np.pi * np.arange(order + 1) / (order + 1)
    s = np.sqrt(1 - z * z)
    points = np.stack(
        [np.outer(s, np.cos(phi)), np.outer(s, np.sin(phi)), np.outer(z, 1 + 0 * phi)],
        axis=-1,
    ).reshape(-1, 3)
    y = _harmonics(points, max(l1, l2, l3))
    blocks = [y[:, l * l : (l + 1) ** 2] for l in (l1, l2, l3)]  # noqa: E741
    g = np.einsum("n,ni,nj,nk->ijk", np.repeat(weight, order + 1), *blocks)
    g /= np.linalg.norm(g)
    entries = np.argwhere(np.abs(g) > 1e-12)
    sign = np.sign(g[tuple(entries[0])])
    return [(*map(int, e), float(sign * g[tuple(e)])) for e in entries]


def _orbits(degrees: Sequence[int], ranks: Sequence[int]) -> list[tuple[Any, float]]:
    """The channels of a product of probes, one of each set that are equal by
    the exchange of equal degrees, with the root of the size of the set."""
    found = []
    for channels in itertools.product(*(range(k) for k in ranks)):
        size = 1
        for degree in set(degrees):
            of = [c for c, l in zip(channels, degrees) if l == degree]  # noqa: E741
            if of != sorted(of):
                break
            size *= math.factorial(len(of))
            for c in set(of):
                size //= math.factorial(of.count(c))
        else:
            found.append((channels, math.sqrt(size)))
    return found


def _triples(l_max: int) -> list[tuple[int, int, int]]:
    """The degrees that couple to an invariant of third order."""
    return [
        t
        for t in itertools.combinations_with_replacement(range(1, l_max + 1), 3)
        if t[2] <= t[0] + t[1] and sum(t) % 2 == 0
    ]


def _readout(tier: dict[str, Any]) -> dict[str, Any]:
    """The invariants of a tier as lists of products of the moments, in the
    order of mirap's descriptors."""
    widths, ranks = tier["widths"], (0, *tier["ranks"])
    l_max = len(widths) - 1
    mixed, probes, size = [0] * (l_max + 1), [0] * (l_max + 1), 0
    for l in range(1, l_max + 1):  # noqa: E741
        mixed[l] = size
        size += (2 * l + 1) * widths[l]
    for l in range(1, l_max + 1):  # noqa: E741
        probes[l] = mixed[l]
        if ranks[l] != widths[l]:
            probes[l] = size
            size += (2 * l + 1) * ranks[l]

    def moment(l: int, m: int, c: int) -> int:  # noqa: E741
        return mixed[l] + m * widths[l] + c

    def probe(l: int, m: int, k: int) -> int:  # noqa: E741
        return probes[l] + m * ranks[l] + k

    quad: list[int] = []
    cubic: list[int] = []
    inter: list[int] = []
    square: list[int] = []
    quad_c: list[float] = []
    cubic_c: list[float] = []
    inter_c: list[float] = []
    feature = widths[0]
    for l in tier["gram"]:  # noqa: E741
        for a, b in itertools.combinations_with_replacement(range(widths[l]), 2):
            for m in range(2 * l + 1):
                quad += [feature, moment(l, m, a), moment(l, m, b)]
                quad_c.append(1.0 if a == b else math.sqrt(2))
            feature += 1
    for t in _triples(l_max):
        for channels, scale in _orbits(t, [ranks[l] for l in t]):  # noqa: E741
            for *m, g in _gaunt(*t):
                cubic += [feature, *map(probe, t, m, channels)]
                cubic_c.append(scale * g)
            feature += 1
    l1, l2, l3 = _COUPLING
    components = 0
    for channels, _ in _orbits((l1, l2), (ranks[l1], ranks[l2])):
        for m1, m2, m3, g in _gaunt(l1, l2, l3):
            inter += [
                components + m3,
                probe(l1, m1, channels[0]),
                probe(l2, m2, channels[1]),
            ]
            inter_c.append(g)
        for m in range(2 * l3 + 1):
            square += [feature, components + m]
        components += 2 * l3 + 1
        feature += 1
    for l in tier["diagonal"]:  # noqa: E741
        for c in range(widths[l]):
            for m in range(2 * l + 1):
                quad += [feature, moment(l, m, c), moment(l, m, c)]
                quad_c.append(1.0)
            feature += 1
    for t in tier["diagonal_triples"]:
        for c in range(min(widths[l] for l in t)):  # noqa: E741
            for *m, g in _gaunt(*t):
                cubic += [feature, *map(moment, t, m, (c, c, c))]
                cubic_c.append(g)
            feature += 1
    return {
        "widths": list(widths),
        "ranks": list(ranks),
        "features": feature,
        "inter_size": components,
        "quad": quad,
        "cubic": cubic,
        "inter": inter,
        "square": square,
        "quad_c": quad_c,
        "cubic_c": cubic_c,
        "inter_c": inter_c,
    }


def _products(l_max: int) -> dict[str, Any]:
    """The products of the features of the equivariant layers: the degrees
    l1 <= l2, l3 of each path of natural parity, and its nonzero coefficients,
    each at (path, m1, m2, m3)."""
    paths = [
        (l1, l2, l3)
        for l1 in range(l_max + 1)
        for l2 in range(l1, l_max + 1)
        for l3 in range(l_max + 1)
        if l2 - l1 <= l3 <= l1 + l2 and (l1 + l2 + l3) % 2 == 0
    ]
    at: list[int] = []
    values: list[float] = []
    for p, path in enumerate(paths):
        for *m, g in _gaunt(*path):
            at += [p, *m]
            values.append(g)
    return {"paths": list(sum(paths, ())), "gaunt_at": at, "gaunt": values}


def architecture(
    tier: str | dict[str, Any],
    types: int,
    cutoff_radial: float,
    cutoff_angular: float,
    zbl: np.ndarray | None = None,
    takeover: np.ndarray | None = None,
) -> dict[str, Any]:
    """A tier of mirap for the kernels of the training.

    Parameters
    ----------
    tier : str or dict
        ``"S"``, ``"M"``, ``"L"``, ``"XL"`` or ``"X"``, or what these are in ``_TIERS``.
    types : int32
        The number of elements.
    cutoff_radial, cutoff_angular : float64
        The cutoffs in Å.
    zbl : np.ndarray, optional
        Of each pair of elements (types, types, 4) the constants of its ZBL term:
        k_e Z_a Z_b in eV Å, the inverse of the screening length in 1/Å, and the
        inner and outer radius in Å. Default none.
    takeover : np.ndarray, optional
        Of each pair of elements (types, types, 2) the inner and the outer end in Å
        of the window in which ZBL takes over. Default none.

    Returns
    -------
    dict
        The architecture as mirap_session takes it; ``features`` is the size of
        the input of the net but for the embedding: the local invariants, the two
        normalizers, the invariants of the messages or the scalars of the
        equivariant layers.
    """
    of = tier if isinstance(tier, dict) else _TIERS[tier]
    local, messages = _readout(of), of.get("messages")
    features = local["features"] + 2
    if messages is not None:
        messages = {
            "basis": messages["basis"],
            "hidden": messages["hidden"],
            **_readout(messages),
        }
        features += messages["features"]
    equivariant = of.get("equivariant")
    if equivariant is not None:
        equivariant = {**equivariant, **_products(equivariant["l_max"])}
        features += equivariant["channels"]
    return {
        "types": types,
        "basis": _BASIS,
        "modes": _MODES,
        "embedding": _EMBEDDING,
        "neurons": list(of["neurons"]),
        "experts": of["experts"],
        "gate_embedding": _GATE_EMBEDDING,
        "gate_hidden": _GATE_HIDDEN,
        "rc_radial": float(cutoff_radial),
        "rc_angular": float(cutoff_angular),
        "zbl": [] if zbl is None else np.asarray(zbl, dtype=float).ravel().tolist(),
        "takeover": [] if takeover is None else np.ravel(takeover).tolist(),
        "features": features,
        "local": local,
        "messages": messages,
        "equivariant": equivariant,
    }


def learning_rate(
    step: int,
    steps_per_epoch: int,
    epochs: int,
    lr: float,
    lr_min: float,
    warmup_epochs: float,
) -> float:
    """The rate of a step, counted from 0: a tenth of `lr` rising to `lr` over
    `warmup_epochs`, then a half cosine down to `lr_min` at the end."""
    warm = warmup_epochs * steps_per_epoch
    if step < warm:
        return lr * (0.1 + 0.9 * step / max(warm, 1))
    x = (step - warm) / max(epochs * steps_per_epoch - warm, 1)
    return lr_min + 0.5 * (lr - lr_min) * (1.0 + math.cos(math.pi * x))


def module() -> Any:
    """The module _train of the GPU part, loaded.

    Raises
    ------
    InvalidParameter
        If there is no GPU part, or if it was built without the training.
    """
    part = _gpu.module()
    if part is None:
        raise InvalidParameter(
            "the training runs in the GPU part of MDAPY, which is not installed: "
            'pip install "mdapy[cuda12]" for an NVIDIA GPU, or "mdapy[rocm6]" for an '
            "AMD GPU"
        )
    package = part.__name__.rpartition(".")[0]
    try:
        return importlib.import_module(f"{package}._train")
    except ModuleNotFoundError as error:
        if error.name != f"{package}._train":
            raise
        raise InvalidParameter(
            "the GPU part of MDAPY was built without the training: build it again with "
            "-Ccmake.define.MDAPY_DFT=ON"
        ) from None
