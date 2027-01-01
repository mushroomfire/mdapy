# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The response of the random-phase approximation and the exact exchange in
NumPy, sums over every wave vector, band and plane wave as they are written, for
the tests of src/dft/response/rpa.cu; and the electron gas: the infinite one from
the function of Lindhard, and the empty lattice on a mesh. Hartree atomic units."""

import itertools
import math

import numpy as np

from mdapy.calculators._dft import rpa


class Crystal:
    """The bands of a mesh from a function (k, miller) -> H, of the plane waves
    spheres[i] of its wave vectors, with the occupations f(energies)."""

    def __init__(self, cell, counts, spheres, hamiltonian, occupations):
        self.counts = np.asarray(counts)
        self.points = np.indices(counts).reshape(3, -1).T
        self.b = 2 * math.pi * np.linalg.inv(cell).T
        self.volume = abs(np.linalg.det(cell))
        self.hamiltonian, self.spheres = hamiltonian, spheres
        self.e, self.c = zip(
            *(np.linalg.eigh(hamiltonian(k / self.counts, m))
              for k, m in zip(self.points, spheres))
        )  # fmt: skip
        self.f = [occupations(e) for e in self.e]

    def products(self, i, q, g):
        """The index j of k_i + q and <n k_i|exp(-i(q + G).r)|n' k_j> of the
        components g, (G, n, n')."""
        total = self.points[i] + self.points[q]
        shift, inside = np.divmod(total, self.counts)
        j = int(np.ravel_multi_index(tuple(inside), tuple(self.counts)))
        at = {tuple(m): x for x, m in enumerate(self.spheres[j] - shift)}
        out = np.zeros((len(g), len(self.e[i]), len(self.e[j])), dtype=complex)
        for x, component in enumerate(g):
            pairs = [
                (a, at[tuple(m)])
                for a, m in enumerate(self.spheres[i] + component)
                if tuple(m) in at
            ]
            if pairs:
                a, b = np.array(pairs).T
                out[x] = self.c[i][a].conj().T @ self.c[j][b]
        return j, out

    def velocities(self, i, step=1e-4):
        """<n|dH/dk|n'> of k_i, (3, n, n'), by central differences."""
        k, m = self.points[i] / self.counts, self.spheres[i]
        out = []
        for axis in np.eye(3):
            shift = np.linalg.solve(self.b.T, step * axis)
            slope = self.hamiltonian(k + shift, m) - self.hamiltonian(k - shift, m)
            out.append(self.c[i].conj().T @ slope @ self.c[i] / (2 * step))
        return np.array(out)

    def response(self, q, g, frequencies, full):
        """X(iw) of the components g, (F, size, size), at q = 0 after the three
        limits."""
        scale = full / (len(self.points) * self.volume)
        size = np.linalg.norm((self.points[q] / self.counts + g) @ self.b, axis=1)
        total = 0.0
        for i in range(len(self.points)):
            j, rho = self.products(i, q, g)
            rows = math.sqrt(4 * math.pi) * rho / size[:, None, None]
            d = self.e[j][None] - self.e[i][:, None]
            if not self.points[q].any():
                near = np.abs(d) < 1e-7
                limits = np.where(near, 0.0, self.velocities(i) / np.where(near, 1, d))
                rows = np.concatenate([math.sqrt(4 * math.pi) * limits, rows])
            # every ordered pair, both signs of the frequency
            weight = (self.f[i][:, None] - self.f[j][None]) * d
            rows = rows.reshape(len(rows), -1)
            total = total + np.array([
                (rows * (scale * weight / (d**2 + w**2)).ravel()) @ rows.conj().T
                for w in frequencies
            ])  # fmt: skip
        return total

    def squares(self, q, g):
        """sum_k nn' min(f, f') |rho(G)|^2 of the components g, (G,)."""
        total = 0.0
        for i in range(len(self.points)):
            j, rho = self.products(i, q, g)
            smaller = np.minimum(self.f[i][:, None], self.f[j][None])
            total = total + (np.abs(rho) ** 2 * smaller).sum(axis=(1, 2))
        return total


def lindhard(q, w, kf):
    """The function of Lindhard at iw, of both spins (negative)."""
    half, u = q / (2 * kf), w / (q * kf)
    a = np.log(((half + 1) ** 2 + u**2) / ((half - 1) ** 2 + u**2))
    closed = (
        0.5 + (1 - half**2 + u**2) / (8 * half) * a
        - 0.5 * u * (np.arctan((1 + half) / u) + np.arctan((1 - half) / u))
    )  # fmt: skip
    # far from the pairs the closed form loses its digits: over the planes of
    # the sphere
    z, weights = np.polynomial.legendre.leggauss(40)
    d = half + z[None]
    far = 0.25 / half * ((1 - z**2) * weights * d / (d**2 + u[:, None] ** 2)).sum(1)
    return -kf / math.pi**2 * np.where((half > 2.5) | (u > 10), far, closed)


def _less(x):
    """ln(1 + x) - x, with its digits for a small x."""
    return np.where(x < 1e-4, -(x**2) / 2 + x**3 / 3, np.log1p(x) - x)


def fermi_wave_vector(rs):
    return (9 * math.pi / 4) ** (1 / 3) / rs


def infinite_gas(rs):
    """The correlation energy per electron of the infinite gas."""
    kf = fermi_wave_vector(rs)
    t, weights = rpa.frequencies(200, 1.0)
    total = 0.0
    for q, dq in zip(*rpa.frequencies(200, kf)):
        scale = q * kf + q**2 / 2
        x = -4 * math.pi / q**2 * lindhard(q, t * scale, kf)
        total += dq * q**2 / (2 * math.pi**2) * scale * (weights @ _less(x))
    return total / (2 * math.pi) / (kf**3 / (3 * math.pi**2))


def fcc_gas(rs, electrons=3):
    """The primitive cell of an fcc lattice with the electrons of a gas."""
    volume = electrons * 3 * math.pi**2 / fermi_wave_vector(rs) ** 3
    return (4 * volume) ** (1 / 3) / 2 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0.0]])


def empty_lattice(rs, kt, mesh, cutoff, w, weights, electrons=3):
    """The gas on a mesh: the correlation energy but for q + G = 0 and the
    exchange without the Madelung constant, per cell, of components up to the
    cutoff with the window of the response; and the Fermi level."""
    cell = fcc_gas(rs, electrons)
    volume, points = abs(np.linalg.det(cell)), mesh**3
    b = 2 * math.pi * np.linalg.inv(cell).T / mesh

    def sphere(radius):
        reach = int(radius * np.linalg.norm(cell * mesh, axis=1).max() / 6.28) + 1
        m = np.array(list(itertools.product(range(-reach, reach + 1), repeat=3)))
        return m[np.square(m @ b).sum(axis=1) <= radius**2 * (1 + 1e-12)]

    kf = fermi_wave_vector(rs)
    p = sphere(1.02 * math.sqrt(kf**2 + 60 * kt))
    e = 0.5 * np.square(p @ b).sum(axis=1)
    low, high = -1.0, kf**2 + 1
    for _ in range(200):
        level = 0.5 * (low + high)
        f = 1 / (1 + np.exp(np.clip((e - level) / kt, -700, 700)))
        low, high = (level, high) if 2 * f.sum() < points * electrons else (low, level)
    held = f > 1e-12
    p, e, f = p[held], e[held], f[held]
    correlation = exchange = 0.0
    for v in sphere(math.sqrt(2 * cutoff)) @ b:
        square = v @ v
        if square < 1e-12:
            continue
        d = p @ b @ v + 0.5 * square
        x = 16 * math.pi / (square * points * volume)
        x = x * (f * d / (d**2 + w[:, None] ** 2)).sum(axis=1)
        x *= rpa.window(square / (2 * cutoff))
        correlation += weights @ _less(x) / (2 * math.pi * points)
    place = {tuple(m): i for i, m in enumerate(p)}
    for m, left in zip(p, f):
        both = np.minimum(left, f)
        square = np.square((p - m) @ b).sum(axis=1)
        exchange -= (both * rpa.coulomb(square)).sum() / (points**2 * volume)
    assert len(place) == len(p)
    return correlation, exchange, level
