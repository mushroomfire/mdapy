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

from mdapy.calculators._dft import projections, rpa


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

    def velocities(self, i, step=3e-5):
        """<n|dH/dk|n'> of k_i, (3, n, n'), by central differences of the fourth
        order: those of the second, with a step of 1e-4, leave 7e-6 in X."""
        k, m = self.points[i] / self.counts, self.spheres[i]
        out = []
        for axis in np.eye(3):
            shift = np.linalg.solve(self.b.T, step * axis)
            slope = sum(
                c * (self.hamiltonian(k + x * shift, m) - self.hamiltonian(k - x * shift, m))
                for x, c in ((1, 8 / 12), (2, -1 / 12))
            )  # fmt: skip
            out.append(self.c[i].conj().T @ slope @ self.c[i] / step)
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

    def polarizability(self, q, g, z, full):
        """chi0(z) of the components g of q, (Z, G, G): every ordered pair, and
        no use of time reversal."""
        scale = full / (len(self.points) * self.volume)
        total = 0.0
        for i in range(len(self.points)):
            j, rho = self.products(i, q, g)
            d = (self.e[j][None] - self.e[i][:, None]).ravel()
            weight = scale * (self.f[i][:, None] - self.f[j][None]).ravel()
            rows = rho.reshape(len(g), -1)
            total = total + np.array([
                (rows * (weight / (x - d))) @ rows.conj().T for x in z
            ])  # fmt: skip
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


class Calls:
    """The class Rpa of the GPU part on the processor, for Hamiltonians without
    a nonlocal part but that of set_augmentation: what the host does around it is
    then tested anywhere."""

    def __init__(self, cell, grid, cutoff, *nonlocal_, kernels="mdapy"):
        self.cell, self.cutoff, self.grid = cell, cutoff, grid
        self.b = 2 * math.pi * np.linalg.inv(cell).T
        self.tables, self.angular = nonlocal_[:2]
        self.positions, self.kinds, potential = nonlocal_[4:7]
        self.v = [np.fft.fftn(v) / v.size for v in potential]
        self.slots, self.overlaps, self.pairs = {}, None, None

    def set_augmentation(self, overlaps, strengths, left, right):
        widths = [sum(2 * x + 1 for x in self.angular[s]) for s in self.kinds]

        def whole(blocks):
            out = np.zeros((sum(widths),) * 2)
            at = first = 0
            for w in widths:
                out[at : at + w, at : at + w] = blocks[first : first + w * w].reshape(w, w)  # fmt: skip
                at, first = at + w, first + w * w
            return out

        self.overlaps = whole(overlaps if len(overlaps) else 0 * strengths[0])
        self.strengths = [whole(d) for d in strengths]
        self.left, self.right = left, right

    def projectors(self, k, m):
        """<beta|k + G> (projectors, plane waves)."""
        waves = (m + k) @ self.b
        return np.concatenate([
            projections._functions(
                self.tables[s], self.angular[s], waves,
                np.exp(-2j * math.pi * ((m + k) @ self.positions[i])),
            )
            for i, s in enumerate(self.kinds)
        ]).conj()  # fmt: skip

    def solve(self, slot, spin, k, keep=-1):
        m = sphere(self.cell, k, self.cutoff)[0]
        between = np.mod(m[:, None] - m[None], self.grid)
        h = self.v[spin][tuple(np.moveaxis(between, -1, 0))]
        kinetic = 0.5 * np.square((m + k) @ self.b).sum(axis=1)
        h = h + np.diag(kinetic)
        if self.overlaps is None:
            e, c = np.linalg.eigh(h)
        else:
            beta = self.projectors(np.array(k), m)
            h = h + beta.conj().T @ self.strengths[spin] @ beta
            root = np.linalg.cholesky(
                np.eye(len(m)) + beta.conj().T @ self.overlaps @ beta
            )
            back = np.linalg.inv(root)
            e, c = np.linalg.eigh(back @ h @ back.conj().T)
            c = back.conj().T @ c
        kept = len(e) if keep < 0 else keep
        self.slots[slot] = {"e": e[:kept], "c": c[:, :kept], "m": m, "k": np.array(k)}
        return e

    def occupy(self, slot, f):
        full = np.zeros(len(self.slots[slot]["e"]))
        full[: len(f)] = f[: len(full)]
        self.slots[slot]["f"] = full

    def set_mesh(self, irreducible):
        self.irreducible, self.points = irreducible, []

    def add_point(self, k, owner, source, phase, conjugate):
        self.points.append((k, owner, source, phase, conjugate))

    def _bands(self, spin, point, shift, shape):
        k, owner, source, phase, conjugate = self.points[point]
        slot = self.slots[spin * self.irreducible + owner]
        c = slot["c"][source] * phase[:, None]
        m = sphere(self.cell, k, self.cutoff)[0]
        c = c.conj() if conjugate else c
        box = np.zeros((c.shape[1], *shape), dtype=complex)
        box[(slice(None), *np.mod(m - shift, shape).T)] = c.T
        if self.overlaps is not None:
            slot = {**slot, "b": self.projectors(np.array(k), m) @ c}
        slopes = np.einsum("gn,gx,gl->xnl", c.conj(), (m + k) @ self.b, c)
        return slot, np.fft.ifftn(box, axes=(1, 2, 3)) * np.prod(shape), slopes

    def _pairs(self, spin, i, j, shift, shape):
        a, left, slopes = self._bands(spin, i, np.zeros(3, dtype=int), shape)
        b, right, _ = self._bands(spin, j, shift, shape)
        products = left.conj()[:, None] * right[None]
        rho = np.fft.fftn(products, axes=(2, 3, 4)) / np.prod(shape)
        return a, b, rho, slopes

    @property
    def exchange_grid(self):
        most = max(np.abs(s["m"]).max() for s in self.slots.values())
        return (4 * int(most) + 3,) * 3

    def exchange(self, spin, first, second, shifts):
        total = np.zeros(self.exchange_grid)
        for i, j, shift in zip(first, second, shifts):
            a, b, rho, _ = self._pairs(spin, i, j, shift, total.shape)
            smaller = np.minimum(a["f"][:, None], b["f"][None])
            total += np.einsum("ab,abxyz->xyz", smaller, np.abs(rho) ** 2)
        return total

    def begin(self, components, roots, frequencies, zero, others=()):
        self.g, self.zero = components, zero
        self.count = len(frequencies)
        self.w = np.append(1j * np.asarray(frequencies), others)
        self.roots = math.sqrt(4 * math.pi) * roots
        size = len(roots) + 3 * zero
        self.x = np.zeros((len(self.w), size, size), dtype=complex)
        self.transitions = np.zeros((3, 3))

    def add(self, spin, first, second, shifts, scale):
        for i, j, shift in zip(first, second, shifts):
            shape = self.exchange_grid
            a, b, rho, slopes = self._pairs(spin, i, j, shift, shape)
            rows = rho[(..., *np.mod(self.g, shape).T)] * self.roots
            d = b["e"][None] - a["e"][:, None]
            weight = (a["f"][:, None] - b["f"][None]) * d / 2
            if self.zero:
                near = np.abs(d) < 1e-7
                head = np.where(near, 0, slopes / np.where(near, 1, d))
                head = np.moveaxis(math.sqrt(4 * math.pi) * head, 0, -1)
                rows = np.concatenate([head, rows], axis=-1)
                part = np.einsum("ab,abx,aby->xy", weight, head, head.conj())
                self.transitions += scale * part.real
            for x, w in zip(self.x, self.w):
                factor = scale * weight / (d**2 - w**2)
                # by columns, as that of the GPU
                x += np.einsum("ab,abg,abh->hg", factor, rows, rows.conj())

    def matrices(self):
        return self.x.copy()

    def set_matrices(self, x):
        self.x = x

    def determinants(self, counts, windows, chosen):
        out = [[], [], [], []]
        extra = 3 * self.zero
        for n, window in zip(counts, windows):
            t = np.concatenate([np.ones(extra), window[:n]])
            for f in chosen:
                x = self.x[f].T[: extra + n, : extra + n] * np.outer(t, t)
                one = np.eye(extra + n) + x
                body = one[extra:, extra:]
                out[0].append(np.linalg.slogdet(body)[1])
                out[1].append(np.trace(x[extra:, extra:]).real)
                wings = one[:extra, extra:] @ np.linalg.solve(body, one[extra:, :extra])
                out[2].append((one[:extra, :extra] - wings).real)
                out[3].append(x[:extra, :extra].real)
        shape = (len(counts), len(chosen))
        return tuple(
            np.reshape(x, shape if i < 2 else (*shape, extra, extra))
            for i, x in enumerate(out)
        )

    def screen(self, counts, windows, combinations, directions):
        """The inverse of the whole matrix along each direction of q."""
        extra, n = 3 * self.zero, len(self.g)
        self.left = np.zeros((len(self.w), len(combinations), n, n), dtype=complex)
        tensors = []
        for c, (size, window) in enumerate(zip(counts, windows)):
            t = np.concatenate([np.ones(extra), window[:size]])
            for f, x in enumerate(self.x):
                x = np.eye(extra + size) + x.T[: extra + size, : extra + size] * np.outer(t, t)  # fmt: skip
                body = x[extra:, extra:]
                found = np.zeros_like(body)
                if self.zero:
                    for *q, share in directions:
                        along = np.block([
                            [q @ x[:3, :3] @ q, q @ x[:3, 3:]],
                            [(x[3:, :3] @ q)[:, None], body],
                        ])  # fmt: skip
                        found += share * np.linalg.inv(along)[1:, 1:]
                    inner = np.linalg.solve(body, x[3:, :3])
                    tensors.append((x[:3, :3] - x[:3, 3:] @ inner).T)
                else:
                    found = np.linalg.inv(body)
                found = (found - np.eye(size)) * np.outer(window[:size], window[:size])
                for k, share in enumerate(combinations[:, c]):
                    self.left[f, k, :size, :size] += share * found
        return np.reshape(tensors, (len(counts), -1, 3, 3))

    def elements(self, states, shift, components, phases, conjugate, low, high):
        spin, i, j, first, count = states
        shape = self.exchange_grid
        _, b, rho, _ = self._pairs(spin, i, j, shift, shape)
        rows = rho[first : first + count][(..., *np.mod(components, shape).T)]
        rows = (rows.conj() if conjugate else rows) * phases * self.roots
        m = np.einsum("nmg,fkgh,nmh->fkmn", rows.conj(), self.left, rows, optimize=True)
        m = m.real
        return m[: self.count].ravel(), m[self.count :, :, low:high].ravel()

    def exchange_of(self, states, shift, v):
        spin, i, j, first, count = states
        _, b, rho, _ = self._pairs(spin, i, j, shift, self.exchange_grid)
        squares = np.abs(rho[first : first + count, b["f"] > 0]) ** 2
        return np.einsum("nmxyz,xyz->n", squares, v.reshape(self.exchange_grid))

    def expectations(self, states, v):
        spin, i, _, first, count = states
        boxes = self._bands(spin, i, np.zeros(3, dtype=int), self.grid)[1]
        return (np.abs(boxes[first : first + count]) ** 2 * v.reshape(self.grid)).mean((1, 2, 3))  # fmt: skip

    def set_slopes(self, slot, slopes):
        self.slots[slot]["s"] = np.array(slopes)

    def begin_transverse(self, components, functions, pairs):
        self.g, self.a, self.p = components, functions, pairs
        self.x = np.zeros((functions.shape[1],) * 2, dtype=complex)

    def add_transverse(self, first, second, shifts, scales):
        """Every pair of a band of spin 0 and one of spin 1, no order of theirs."""
        shape = self.exchange_grid
        for i, j, shift, scale in zip(first, second, shifts, scales):
            a, left, _ = self._bands(0, i, np.zeros(3, dtype=int), shape)
            b, right, _ = self._bands(1, j, shift, shape)
            rho = np.fft.fftn(left.conj()[:, None] * right[None], axes=(2, 3, 4))
            rho = rho[(..., *np.mod(self.g, shape).T)] / np.prod(shape)
            rows = rho @ self.a
            if len(self.p):
                both = np.einsum("an,bm->abnm", a["b"].conj(), b["b"])
                both = both + both.transpose(1, 0, 2, 3)
                both = both[self.left, self.right]
                both[self.left == self.right] *= 0.5
                rows = rows + np.einsum("enm,ei->nmi", both, self.p)
            d = a["e"][:, None] - b["e"]
            near = np.abs(d) < 1e-5
            weight = np.where(
                near, 0.5 * (a["s"][:, None] + b["s"]),
                (a["f"][:, None] - b["f"]) / np.where(near, 1, d),
            )  # fmt: skip
            # by columns
            self.x += scale * np.einsum("nm,nmi,nmj->ji", weight, rows, rows.conj())

    def transverse(self):
        return self.x

    def begin_spectrum(self, components, nodes, pairs=None):
        assert (pairs is None) == (self.overlaps is None)
        self.g, self.nodes, self.pairs = components, nodes, pairs
        size = len(components) if pairs is None else pairs.shape[1]
        self.x = np.zeros((len(nodes), size, size), dtype=complex)

    def add_spectrum(self, spin, first, second, shifts, scales):
        for i, j, shift, scale in zip(first, second, shifts, scales):
            shape = self.exchange_grid
            a, b, rho, _ = self._pairs(spin, i, j, shift, shape)
            rows = rho[(..., *np.mod(self.g, shape).T)]
            if self.pairs is not None:
                both = np.einsum("an,bm->abnm", a["b"].conj(), b["b"])
                both = both + both.transpose(1, 0, 2, 3)
                both = both[self.left, self.right]
                both[self.left == self.right] /= 2
                added = np.einsum("enm,ef->nmf", both, self.pairs)
                added[:, :, : len(self.g)] += rows
                rows = added
            d = b["e"][None] - a["e"][:, None]
            weight = scale * a["f"][:, None] * (1 - b["f"][None]) * np.where(d < 0, -1, 1)  # fmt: skip
            # the shares of the nodes: linear in the energy
            d, weight, rows = (
                np.abs(d).ravel(),
                weight.ravel(),
                rows.reshape(d.size, -1),
            )
            at = np.minimum(
                np.searchsorted(self.nodes, d, "right"), len(self.nodes) - 1
            )
            share = (d - self.nodes[at - 1]) / (self.nodes[at] - self.nodes[at - 1])
            for node in np.unique(at):
                here = at == node
                for x, part in ((node - 1, 1 - share[here]), (node, share[here])):
                    w = (weight[here] * part)[:, None]
                    self.x[x] += rows[here].conj().T @ (w * rows[here])

    def combine(self, coefficients):
        return np.tensordot(coefficients, self.x, 1)

    def curvature(self, slot, spin, k):
        return self.slots[slot]["f"].sum() * np.eye(3)


def sphere(cell, k, cutoff, grid=None):
    """The plane waves of k and their kinetic energies."""
    b = 2 * math.pi * np.linalg.inv(cell).T
    reach = int(math.sqrt(2 * cutoff) * np.linalg.norm(cell, axis=1).max() / 6.28) + 2
    m = np.indices((2 * reach + 1,) * 3, dtype=np.int32).reshape(3, -1).T - reach
    kinetic = 0.5 * np.square((m + k) @ b).sum(axis=1)
    inside = kinetic <= cutoff * (1 + 1e-10)
    return m[inside], kinetic[inside], None, None


def occupy(energies, weights, electrons, full, smearing, sigma):
    """Occupations of Fermi and Dirac, or the lowest bands when they are fixed."""
    if smearing == "fixed":
        f = np.zeros(energies.shape)
        f[:, : round(electrons / full / weights.sum())] = 1.0
        return f, 0.0
    low, high = energies.min() - 1, energies.max() + 1
    for _ in range(100):
        level = 0.5 * (low + high)
        f = 1 / (1 + np.exp(np.clip((energies - level) / sigma, -700, 700)))
        less = full * weights @ f.sum(axis=1) < electrons
        low, high = (level, high) if less else (low, level)
    return f, level
