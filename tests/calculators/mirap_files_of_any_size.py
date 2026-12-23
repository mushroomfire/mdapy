# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Writes model files of MIRAP of any size, of random numbers."""

import numpy as np


def write_mirap(path, widths, ranks, hidden, norm=True, seed=0):
    """A model file of random numbers with these channels of the degrees, ranks of
    their probes and layers of neurons; norm, whether the norms of the moments
    are features."""
    rng = np.random.default_rng(seed)

    def row(name, values, scale):
        values = scale * np.ravel(values)
        return " ".join([name, *(repr(float(v)) for v in values)])

    top, basis, types = len(widths), 6, 3
    lines = ["mirap 4", "types 3 Cr Co Ni", "cutoff 5.0 4.0", f"basis {basis}"]
    lines.append(" ".join(map(str, ["widths", top, *widths])))
    size = types**2 * basis
    lines.append(row("coef_rad", rng.normal(size=size * widths[0]), 0.5))
    lines.append(row("coef_ang", rng.normal(size=size * widths[1]), 0.5))
    for degree, w in enumerate(widths[1:], 1):
        lines.append(row(f"mix {degree} {w}", rng.normal(size=w * w), 0.2))
    for degree, (w, k) in enumerate(zip(widths[1:], ranks, strict=True), 1):
        lines.append(row(f"probe {degree} {w} {k}", rng.normal(size=w * k), 0.5))
    lines += [f"features {top + norm}", f"scalar {widths[0]}"]
    dim = widths[0] + 2 * norm
    for degree, w in enumerate(widths[1:], 1):
        lines.append(f"gram {degree} {w * (w + 1) // 2}")
        for a in range(w):
            lines += [
                f"{a} {b} {1 if a == b else 1.4142135381698608}" for b in range(a, w)
            ]
        dim += w * (w + 1) // 2
    if norm:
        lines.append("norm")
    lines.append(f"descriptor {dim}")
    lines.append(row("q_mean", rng.normal(size=dim), 1.0))
    lines.append(row("q_inv_std", rng.uniform(0.3, 1.0, dim), 1.0))
    lines.append(" ".join(map(str, ["fitting", len(hidden), *hidden])))
    before = dim
    for n, width in enumerate(hidden):
        lines.append(row("", rng.normal(size=before * width), before**-0.5))
        lines.append(row("", rng.normal(size=(1 if n else types) * width), 0.3))
        before = width
    lines.append(row("", rng.normal(size=types * before), 0.3))
    lines.append(row("", [-9.0, -7.0, -5.0], 1.0))
    lines += [row("linear", rng.normal(size=types * dim), 0.01), "end"]
    path.write_text("\n".join(lines) + "\n")
    return path
