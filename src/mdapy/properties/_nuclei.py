# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""What a PAW field gives at the nuclei, shared by the hyperfine tensors
(_hyperfine.py) and the electric field gradients (_field_gradients.py): the
integral of a density with (3 r_a r_b - delta_ab r^2) / r^5 around each nucleus,
of the plane waves and inside the spheres, and the principal axes of tensors."""

import math
from collections.abc import Mapping
from typing import Any

import numpy as np


def plane_waves(density, cell, positions) -> tuple[np.ndarray, np.ndarray]:
    """The value (N,) and the integral (N, 3, 3) with (3 r_a r_b - delta_ab r^2)
    / r^5 at positions (fractional) of a periodic density on a grid, the
    integral over all the images without the term of G = 0: -4 pi (G_a G_b /
    G^2 - delta_ab / 3) m(G)."""
    shape = density.shape
    counts = [np.fft.fftfreq(n, 1 / n) for n in shape]
    phases = [
        np.exp(2j * math.pi * np.outer(c, positions[:, i]))
        for i, c in enumerate(counts)
    ]
    reciprocal = 2 * math.pi * np.linalg.inv(cell).T
    g = [
        sum(
            c.reshape([-1 if i == j else 1 for j in range(3)]) * reciprocal[i, a]
            for i, c in enumerate(counts)
        )
        for a in range(3)
    ]
    square = g[0] ** 2 + g[1] ** 2 + g[2] ** 2
    square[0, 0, 0] = 1.0
    transform = np.fft.fftn(density) / density.size

    def at_nuclei(field: np.ndarray) -> np.ndarray:
        rows = field.reshape(-1, shape[2]) @ phases[2]  # (n0 n1, N)
        rows = np.einsum("abn,bn->an", rows.reshape(shape[0], shape[1], -1), phases[1])
        return np.einsum("an,an->n", rows, phases[0]).real

    tensor = np.empty((len(positions), 3, 3))
    scaled = -4 * math.pi * transform / square
    for a in range(3):
        for b in range(a, 3):
            part = g[a] * g[b] - (square / 3 if a == b else 0.0)
            if a == b:
                part[0, 0, 0] = 0.0
            tensor[:, a, b] = tensor[:, b, a] = at_nuclei(scaled * part)
    return at_nuclei(transform), tensor


def occupations(fixed: Mapping[str, Any]) -> list[np.ndarray]:
    """(2, pairs) of each atom, the occupations of the pairs of its PAW
    projector functions; with DFT+U those after the rows of its orbital."""
    becsum = np.asarray(fixed["becsum"], dtype=float)
    pseudos, hubbard = fixed["pseudos"], fixed.get("hubbard") or {}
    out, at = [], 0
    for s in (int(k) for k in fixed["kinds"]):
        pp = pseudos[s]
        width = sum(2 * p.angular + 1 for p in pp.projectors)
        if s in hubbard:
            label = str(hubbard[s][0]).lower()
            first = next(o for o in pp.orbitals if o.label.lower() == label)
            orbital = 2 * first.angular + 1
            at += orbital * (width + orbital) - orbital * (orbital - 1) // 2
        count = width * (width + 1) // 2
        out.append(becsum[:, at : at + count])
        at += count
    return out


def dipolar_spheres(data: dict) -> np.ndarray:
    """(P, 3, 3) what each pair of projector functions of a species adds to the
    dipolar integral inside its sphere, the all-electron less the pseudo
    density; data of paw.onecenter."""
    from mdapy.calculators._dft import angular, radial

    r, coef, pair = data["r"], data["coef"], data["pair"]
    ae, ps = data["ae"], data["ps"]
    if data["lmax_rho"] < 2:
        return np.zeros((len(pair), 3, 3))
    w = radial.simpson_weights(data["rab"]) / r**3
    integral = (ae - ps[:, 2]) @ w
    # 3 r_a r_b / r^2 - delta_ab = sum_M Y_2M int 3 r_a r_b / r^2 Y_2M, and
    # r_a / r = sqrt(4 pi / 3) Y_1a
    p = [angular.index(1, 1), angular.index(1, -1), angular.index(1, 0)]
    gaunt = 4 * math.pi * angular.gaunt(1)[np.ix_(p, p, range(4, 9))]
    return np.einsum("p,pm,abm->pab", integral[pair], coef[:, 4:9], gaunt)


def principal(tensors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The principal values (N, 3) and axes (N, 3, 3) in rows of symmetric
    tensors, ordered by their distance from a third of the trace."""
    values, vectors = np.linalg.eigh(tensors)
    mean = values.mean(axis=1, keepdims=True)
    order = np.argsort(np.abs(values - mean), axis=1, kind="stable")
    axes = np.take_along_axis(np.swapaxes(vectors, 1, 2), order[..., None], axis=1)
    axes[np.linalg.det(axes) < 0, 0] *= -1
    return np.take_along_axis(values, order, axis=1), axes
