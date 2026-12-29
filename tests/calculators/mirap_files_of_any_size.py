# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Writes model files of MIRAP of any size, of random numbers."""

import math

import numpy as np


def write_mirap(
    path, widths, ranks, hidden, norm=True, seed=0, equivariant=None, messages=()
):
    """A model file of random numbers with these channels of the degrees, ranks of
    their probes and layers of neurons; norm, whether the norms of the moments
    are features; equivariant, the keywords of equivariant_lines of a MIRAP-X
    model; messages, the keywords of message_lines of each message layer."""
    rng = np.random.default_rng(seed)

    def row(name, values, scale):
        values = scale * np.ravel(values)
        return " ".join([name, *(repr(float(v)) for v in values)])

    top, basis, types = len(widths), 6, 3
    version = 4 if equivariant is None else 6
    lines = [f"mirap {version}", "types 3 Cr Co Ni", "cutoff 5.0 4.0", f"basis {basis}"]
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
    if equivariant is not None:
        more, channels = equivariant_lines(rng, dim, types, **equivariant)
        lines += more
        dim += channels
    if messages:
        lines.append(f"message_layers {len(messages)}")
    for number, message in enumerate(messages, 1):
        more, features = message_lines(rng, number, dim, types, **message)
        lines += more
        dim += features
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


def message_lines(rng, number, inputs, types, widths, basis=9, hidden=24, cutoff=3.8):
    """The section of a message layer with these channels of the degrees, and the
    number of its features: its scalars and the products of the channels of each
    degree."""

    def row(name, count, scale):
        values = rng.normal(size=count) * scale
        return " ".join([name, *(repr(float(v)) for v in values)])

    channels = max(widths)
    lines = [f"message {number}", f"cutoff {cutoff}", f"basis {basis}"]
    lines.append(" ".join(map(str, ["widths", len(widths), *widths])))
    lines.append(row("coef", types**2 * basis * channels, 0.5))
    lines.append(f"feature_net {hidden} {channels} {inputs}")
    lines += [row("w1", inputs * hidden, inputs**-0.5), row("b1", types * hidden, 0.3)]
    lines.append(row("w2", hidden * channels, hidden**-0.5))
    for degree, w in enumerate(widths[1:], 1):
        lines.append(row(f"mix {degree} {w}", w * w, 0.2))
    for degree, w in enumerate(widths[1:], 1):
        lines.append(row(f"probe {degree} {w} 1", w, 0.5))
    lines += [f"features {len(widths)}", f"scalar {widths[0]}"]
    dim = widths[0]
    for degree, w in enumerate(widths[1:], 1):
        lines.append(f"gram {degree} {w * (w + 1) // 2}")
        lines += [
            f"{a} {b} {1 if a == b else 1.4142135381698608}"
            for a in range(w)
            for b in range(a, w)
        ]
        dim += w * (w + 1) // 2
    lines += [f"descriptor {dim}", row("m_mean", dim, 1.0)]
    scales = rng.uniform(0.3, 1.0, dim)
    lines.append(" ".join(["m_inv_std", *(repr(float(v)) for v in scales)]))
    return lines, dim


def harmonics(points, degree):
    """(points, 2 degree + 1): the real harmonics, orders -degree to degree."""
    x, y, z = points.T
    phi, out = np.arctan2(y, x), np.empty((len(points), 2 * degree + 1))
    p = np.polynomial.Legendre.basis(degree)
    for m in range(degree + 1):
        f = p.deriv(m)(z) * (1.0 - z * z) ** (m / 2) if m else p(z)
        f = f * np.sqrt(math.factorial(degree - m) / math.factorial(degree + m))
        if m:
            f = f * np.sqrt(2.0)
            out[:, degree - m] = f * np.sin(m * phi)
        out[:, degree + m] = f * np.cos(m * phi)
    return out


def gaunt(a, b, c):
    """The integrals of three real harmonics over the sphere, of unit norm."""
    order = a + b + c
    z, w = np.polynomial.legendre.leggauss(order // 2 + 1)
    phi = 2.0 * np.pi * np.arange(order + 1) / (order + 1)
    z, phi, w = (v.ravel() for v in np.broadcast_arrays(z[:, None], phi, w[:, None]))
    r = np.sqrt(1.0 - z * z)
    points = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)
    g = np.einsum("n,ni,nj,nk->ijk", w, *(harmonics(points, d) for d in (a, b, c)))
    g[np.abs(g) < 1e-13] = 0.0
    return g / np.linalg.norm(g)


def equivariant_lines(
    rng, inputs, types, channels=64, degree=4, orders=4, layers=2, cutoff=3.8, heads=4
):
    """The section of the equivariant layers of a MIRAP-X model."""
    basis, hidden, ffn = 6, 32, 2 * channels
    degrees = range(degree + 1)

    def row(name, count, scale):
        return " ".join(
            [name, *(repr(float(v)) for v in rng.normal(size=count) * scale)]
        )

    def scales(*sizes):
        return [" ".join(repr(float(v)) for v in rng.uniform(0.5, 1.5, np.prod(sizes)))]

    def matrix(rows, columns):
        return row("", rows * columns, columns**-0.5)

    sizes = [channels, degree, orders, layers, basis, hidden, heads, ffn]
    lines = [" ".join(map(str, ["equivariant", *sizes])), f"cutoff {cutoff}"]
    lines += ["init", matrix(channels, inputs), row("", types * channels, 0.3)]
    paths = [
        (a, b, c)
        for a in degrees
        for b in range(a, degree + 1)
        for c in degrees
        if abs(a - b) <= c <= a + b and (a + b + c) % 2 == 0
    ]
    lines.append(f"paths {len(paths)}")
    for path in paths:
        g = gaunt(*path)
        at = np.argwhere(g)
        lines.append(" ".join(map(str, [*path, len(at)])))
        lines += [f"{i} {j} {k} {float(g[i, j, k])!r}" for i, j, k in at]
    for layer in range(layers):
        lines.append(f"layer {layer + 1}")
        lines += [matrix(hidden, basis), *(row("", types * hidden, 0.3) for _ in "ij")]
        gains = (degree + 1) * 2 * channels
        lines += [matrix(gains, hidden), row("", gains, 0.3)]
        lines += [matrix(hidden, n) for n in (hidden, channels, channels)]
        lines += [row("", hidden, 0.3), matrix(heads, hidden), row("", heads, 0.3)]
        for m in range(orders + 1):
            n = (degree + 1 - m) * channels
            lines.append(matrix(n, 2 * n))
        lines += [matrix(channels, channels) for _ in degrees]
        lines.append(row("", channels, 0.3))
        lines += scales(degree + 1, channels) + scales(degree + 1, channels)
        lines += scales(degree + 1, channels)
        lines.append(row("", len(paths) * channels, 0.3))
        lines += [matrix(ffn, channels), row("", ffn, 0.3)]
        lines += [matrix(channels, ffn), row("", channels, 0.3)]
        lines += [matrix(degree * channels, ffn), row("", degree * channels, 0.3)]
        lines += [matrix(channels, channels) for _ in range(degree)]
    lines += ["out", *scales(degree + 1, channels)]
    return lines, channels
