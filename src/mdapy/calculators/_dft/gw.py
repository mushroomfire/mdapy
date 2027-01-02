# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Quasiparticle energies of the one-shot GW approximation on the bands of a
self-consistent field: what the host does around the class Rpa of the GPU part
(src/dft/response/rpa.h), in hartree atomic units. Of a state n at k

  E = e + S_x + S_c(E) - <v_xc>,
  S_x = -sum_q sum_m |w_m|^2 over the m that hold electrons,
  S_c(E) = -(1/pi) int_0^inf dw sum_qm M_m(iw) x / (x^2 + w^2)
           + sum_qm s_m M_m(|x|),  x = E - e_m,

M_m(z) = conj(w_m) (1/eps(z) - 1) w_m / (N Omega) with w_m the density of the
pair (n k, m k+q) times the root of the Coulomb interaction, s_m = 1 of an empty m
below E, -1 of one with electrons above it, 0 of the others. That is the integral
along the real axis turned to the imaginary one, and the poles of G it passes: no
model of the frequencies and no continuation. At the edges of the gap there are no
such poles; a state deep in the bands takes the response at real frequencies, up to
its distance from the edge.

All bands of the plane waves take part. The cutoff of the response is taken to
infinity as that of the energy is (rpa.lattice_tail), from sums over the cutoffs of
1/eps - 1, which the GPU makes once.

A state at a wave vector k that the mesh does not hold takes the same q and W, with
the bands at k + q solved for: nothing is interpolated.

At q = 0 the component G = 0 of n = m is the sum over the lattice: what 4 pi / q^2
integrated gives beyond its sum over the other wave vectors, in the metric of the
dielectric tensor at each frequency."""

import math
from typing import Any

import numpy as np

from . import energy_loss, loader, rpa
from . import symmetry as symmetries

# the imaginary frequencies and the scale of their mesh, and the one in place of 0
_COUNT = 16
_SCALE = 0.5
_STILL = 1e-6
_EV = 1 / 27.211386245988
# the real frequencies: their distance, which grows with them, and the
# imaginary part beyond the gap, a share of that
_STEP = 0.25 * _EV
_GROWTH = 0.06
_WIDTH = 0.4
# the table of S_c around the energy of a band: its step, its reach, and the share
# of the distance of the band from the edge that the reach has more
_TABLE = 0.2 * _EV
_REACH = 4.0 * _EV
_DEEPER = 0.2
# core electrons of a pseudopotential that end below a d or f shell whose other
# electrons of the same shell are among them, the largest atomic number without
# that shell, and its name and those
_SPLIT = {
    18: (20, "3d", "3s and 3p"),
    36: (38, "4d", "4s and 4p"),
    46: (57, "4f", "4s, 4p and 4d"),
    54: (56, "5d", "5s and 5p"),
    68: (70, "5d", "5s and 5p"),
}
# how far a wave vector may be from one of the mesh, in its steps
_ON_MESH = 1e-5
# the part of the free memory that bands beyond the mesh may take
_ROOM = 0.8
# bands this close are one level
_LEVEL = 1e-6
# below this share of a quasiparticle the energy is doubtful
LEAST_RENORMALIZATION = 0.6


def split_shell(number: int, valence: float) -> tuple[str, str] | None:
    """The d or f shell that a pseudopotential of an element, its atomic number,
    with so many valence electrons holds, and the others of the same shell that it
    leaves in its core, by name; None where it holds all or none of them."""
    largest, shell, others = _SPLIT.get(round(number - valence), (number, "", ""))
    return (shell, others) if number > largest else None


def real_frequencies(top: float, gap: float) -> np.ndarray:
    """Complex frequencies on the real axis up to the gap, below which the response
    has no pole, and just above it from there to top or more."""
    w = [_STEP]
    while w[-1] < top:
        w.append(w[-1] + max(_STEP, _GROWTH * w[-1]))
    w = np.array(w)
    step = np.diff(w, prepend=0.0)
    return w + 1j * np.where(w < gap - step, _STILL, _WIDTH * step)


def directions(count: int = 24) -> np.ndarray:
    """(D, 4) unit vectors over half a sphere and their weights."""
    z, weights = np.polynomial.legendre.leggauss(count)
    phi = math.pi * (np.arange(count) + 0.5) / count
    ring = np.sqrt(1 - z**2)
    return np.stack([
        np.outer(ring, np.cos(phi)), np.outer(ring, np.sin(phi)),
        np.broadcast_to(z[:, None], (count, count)),
        np.broadcast_to(weights[:, None] / (2 * count), (count, count)),
    ], axis=-1).reshape(-1, 4)  # fmt: skip


def fits(tails: np.ndarray) -> np.ndarray:
    """(2, C) what each cutoff counts in the limit of rpa.extrapolated, and in
    that of its upper half."""
    half = len(tails) // 2
    out = np.zeros((2, len(tails)))
    for row, count in zip(out, (len(tails), half)):
        part = np.stack([tails[:count], np.ones(count)], axis=1)
        row[:count] = np.linalg.pinv(part)[1]
    return out


def head(
    tensors: np.ndarray, cell: np.ndarray, mesh: np.ndarray, around: np.ndarray
) -> tuple[np.ndarray, float]:
    """Of the dielectric tensors (..., 3, 3) the lattice sum of 4 pi / (q.eps.q)
    less that of 4 pi / q^2, and the latter. A tensor with an imaginary part takes
    the latter times the average of 1 / (q.eps.q) over the directions around."""
    bare = -rpa.madelung(cell, mesh)
    flat = tensors.reshape(-1, 3, 3)
    out = np.empty(len(flat), dtype=complex)
    q, weights = around[:, :3], around[:, 3]
    for i, tensor in enumerate(flat):
        tensor = 0.5 * (tensor + tensor.T)
        if np.abs(tensor.imag).max() < 1e-12:
            values, vectors = np.linalg.eigh(tensor.real)
            # q.eps.q is the square of a wave vector of a deformed cell
            root = (vectors / np.sqrt(values)) @ vectors.T
            out[i] = -rpa.madelung(cell @ root, mesh) / math.sqrt(values.prod())
        else:
            along = np.einsum("da,ab,db->d", q, tensor, q)
            out[i] = bare * (weights @ (1 / along))
    return out.reshape(tensors.shape[:-2]) - bare, bare


def correlation(
    energies: np.ndarray, bands: np.ndarray, held: np.ndarray, imaginary: np.ndarray,
    w: np.ndarray, weights: np.ndarray, others: np.ndarray, real: np.ndarray, low: int,
) -> np.ndarray:  # fmt: skip
    """(K, E) the self-energy S_c at energies (E,) of one state: bands (M,) and
    held (M,) the energies and occupations of the m, imaginary (F, K, M) the M at
    the frequencies w, the first of which is zero, with the weights of the
    integral, and others (R, K, m) at the real ones for the bands from low on."""
    x = energies - bands[:, None]
    # an energy on that of a band counts as on the side without a pole
    sign = np.where(x == 0, np.where(held, 1.0, -1.0)[:, None], np.sign(x))
    # M(0) / (1 + w^2) taken away and its integral given back: what is left has
    # no jump at x = 0
    still = imaginary[0]
    out = -0.5 * (still @ (sign / (1 + np.abs(x))))
    for m, y, weight in zip(imaginary[1:], w[1:], weights[1:]):
        out -= weight / math.pi * ((m - still / (1 + y * y)) @ (x / (x * x + y * y)))
    count = others.shape[2]
    if count == 0:
        return out
    near, full = x[low : low + count], held[low : low + count, None]
    poles = np.where(full, near < 0, near > 0)
    band, energy = np.nonzero(poles)
    if len(band) == 0:
        return out
    depth = np.abs(near[band, energy])
    nodes = np.concatenate([[0.0], real])
    at = np.clip(np.searchsorted(nodes, depth), 1, len(nodes) - 1)
    # the response is even in the frequency: straight in its square
    share = (depth**2 - nodes[at - 1] ** 2) / (nodes[at] ** 2 - nodes[at - 1] ** 2)
    values = np.concatenate([still[None, :, low : low + count], others])
    m = values[at - 1, :, band] * (1 - share)[:, None] + values[at, :, band] * share[:, None]  # fmt: skip
    m = np.where(held[low + band], -1.0, 1.0)[:, None] * m
    for k in range(len(out)):
        out[k] += np.bincount(energy, m[:, k], len(energies))
    return out


def _cubic(table: np.ndarray, step: float, x: float) -> tuple[float, float]:
    """The value and the slope at x, in distances from the first of a table of
    equal steps, of the cubic through the four values around it."""
    t = x / step
    i = int(np.clip(math.floor(t) - 1, 0, len(table) - 4))
    line = np.polynomial.polynomial.polyfit(np.arange(4.0), table[i : i + 4], 3)
    at = t - i
    value = np.polynomial.polynomial.polyval(at, line)
    slope = np.polynomial.polynomial.polyval(at, np.polynomial.polynomial.polyder(line))
    return float(value), float(slope) / step


def solutions(shift: float, offsets: np.ndarray, table: np.ndarray) -> np.ndarray:
    """(N, 2) the energies E beyond that of a band with E = shift + S_c(E), S_c the
    table at offsets, and Z = 1 / (1 - dS_c/dE) at each, the largest Z first."""
    step, start = offsets[1] - offsets[0], offsets[0]
    left = shift + table - offsets
    found = []
    for i in np.flatnonzero((left[:-1] > 0) != (left[1:] > 0)):
        low, high = offsets[i], offsets[i + 1]
        falls = left[i] > 0
        for _ in range(50):
            middle = 0.5 * (low + high)
            above = shift + _cubic(table, step, middle - start)[0] - middle > 0
            low, high = (middle, high) if above == falls else (low, middle)
        e = 0.5 * (low + high)
        found.append((e, 1 / (1 - _cubic(table, step, e - start)[1])))
    return np.array(sorted(found, key=lambda x: -x[1])).reshape(-1, 2)


def _levels(energies: np.ndarray, first: int, last: int) -> np.ndarray:
    """The first band of each level, those of the bands first to last, and the
    end of the last."""
    starts = np.flatnonzero(np.diff(energies, prepend=-np.inf) > _LEVEL)
    starts = np.append(starts, len(energies))
    return starts[
        np.searchsorted(starts, first, "right") - 1 : np.searchsorted(starts, last, "right") + 1
    ]  # fmt: skip


def _valence_potential(ground: dict[str, Any], functional: str) -> np.ndarray:
    """(S, n1, n2, n3) the exchange-correlation potential of the density of the
    valence electrons alone."""
    gpu = loader.module()
    cell = np.ascontiguousarray(ground["cell"], dtype=float)
    cutoff, grid = ground["density_cutoff"], list(ground["grid"])
    density = np.ascontiguousarray(ground["density"], dtype=float).reshape(-1, *grid)
    both, _ = gpu.potentials(cell, cutoff, functional, density)
    miller, kinetic, _, _ = gpu.sphere(cell, [0.0, 0.0, 0.0], cutoff, grid)
    at = tuple(np.mod(miller, grid).T)
    parts = np.fft.fftn(density.sum(axis=0))[at]
    box = np.zeros(grid, dtype=complex)
    box[at] = parts * rpa.coulomb(2 * kinetic)
    return np.ascontiguousarray(both - np.fft.ifftn(box).real)


class _State:
    """The states of one k-point and spin: the levels, a table of S_c of each, and
    what the exchange gives."""

    def __init__(self, spin, place, energies, held, first, last, edges, row=None):
        """place: the index of k on the GPU; row: of k among those beyond the mesh."""
        self.spin, self.place, self.held, self.row = spin, place, held, row
        self.levels = _levels(energies, first, last)
        self.first, self.end = int(self.levels[0]), int(self.levels[-1])
        self.energies = energies[self.levels[:-1]]
        below, above = edges
        depth = np.maximum(0, np.maximum(below - self.energies, self.energies - above))
        reach = _REACH + _DEEPER * depth
        self.offsets = [
            _TABLE * np.arange(-math.ceil(r / _TABLE), math.ceil(r / _TABLE) + 1)
            for r in reach
        ]
        self.tables = [np.zeros((2, len(x))) for x in self.offsets]
        self.exchange = np.zeros(len(self.energies))
        # the lowest and highest energies at which S_c is asked for
        self.low = min(e + x[0] for e, x in zip(self.energies, self.offsets))
        self.high = max(e + x[-1] for e, x in zip(self.energies, self.offsets))
        # the largest distance of these from a pole
        self.deepest = max(below - self.low, self.high - above)

    def mean(self, x):
        """(..., levels) the mean over the states of each level of x (..., states)."""
        starts = self.levels - self.first
        sums = np.add.reduceat(x, starts[:-1], axis=-1)
        return sums / np.diff(starts)


class _Beyond:
    """Wave vectors k (K, 3) that the mesh of the response does not hold, and the
    bands at k + q of the q of the mesh: those of few are solved for, and the
    others are images of these."""

    def __init__(self, k: np.ndarray, wave: rpa.Mesh, operations: Any, spins: int):
        k = k - np.floor(k)
        self.k, self.spins, self.wave = k, spins, wave
        # of each k the q that the operations keeping it do not relate, and how
        # many each stands for
        self.stars = [
            energy_loss.group_of(x, wave, operations.rotations)[1:] for x in k
        ]
        rows = np.repeat(np.arange(len(k)), [len(q) for q, _ in self.stars])
        q = np.concatenate([q for q, _ in self.stars])
        total = k[rows] + wave.k[q]
        inside = total - np.floor(total + 1e-9)
        _, first, place = np.unique(
            np.rint(inside * 1e6).astype(np.int64),
            axis=0, return_index=True, return_inverse=True,
        )  # fmt: skip
        self.points = inside[first]
        shifts = np.rint(total - self.points[place.ravel()]).astype(np.int32)
        self.__at = {
            pair: (int(p), shift)
            for pair, p, shift in zip(zip(rows.tolist(), q.tolist()), place.ravel(), shifts)
        }  # fmt: skip
        owner, self.__operation, self.__sign = symmetries.star_operations(
            self.points, operations.k_rotations(), True
        )
        self.first, self.owner = np.unique(owner, return_inverse=True)

    def slots(self, kept: bool) -> int:
        """The slots that each spin needs: with kept all bands stay there, else
        those of one wave vector."""
        self.kept = kept
        return (len(self.first) if kept else 1) + len(self.k)

    def solve(self, response: rpa.Response, held: np.ndarray, bands: tuple[int, int]):
        """The energies of all, and of k the bands up to the last of bands.
        ``edges`` are the highest energy held and the lowest that is not."""
        self.__response, self.__held = response, held
        calls, base = response.calls, len(self.wave.first)
        comm = response.comm
        self.rank, self.size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())  # fmt: skip
        self.__in_slot = [-1] * self.spins
        own = base + np.arange(len(self.first)) * self.kept
        self.__index = [
            response.add(x, int(own[u]), self.points[self.first[u]], op, sign)
            for x, u, op, sign in zip(self.points, self.owner, self.__operation, self.__sign)
        ]  # fmt: skip
        slots = base + (len(self.first) if self.kept else 1) + np.arange(len(self.k))
        self.index = [response.add(x, int(s)) for x, s in zip(self.k, slots)]  # fmt: skip
        self.energies, self.of_k = [], []
        for s in range(self.spins):
            mine = [
                self.__solve(s, u, -1 if self.kept else 0) if u % self.size == self.rank else None
                for u in range(len(self.first))
            ]  # fmt: skip
            counts = np.array([0 if e is None else len(e) for e in mine], dtype=float)
            ends = np.cumsum(response.sum(counts)).astype(int)
            whole = np.zeros(ends[-1])
            for e, end in zip(mine, ends):
                if e is not None:
                    whole[end - len(e) : end] = e
            self.energies.append(np.split(response.sum(whole), ends[:-1]))
            rows = []
            for x, slot in zip(self.k, slots):
                slot = int(s * response.slots + slot)
                keep = bands[1] + 1
                e = calls.solve(slot, s, x.tolist(), keep)
                if bands[1] >= len(e):
                    raise ValueError(
                        f"bands lie between 0 and {len(e) - 1}, not {bands}"
                    )
                end = int(_levels(e, *bands)[-1])
                if end > keep:  # the level of the last is taken whole
                    e = calls.solve(slot, s, x.tolist(), end)
                calls.occupy(slot, np.ones(min(int(held[s]), max(end, keep))))
                rows.append(e)
            self.of_k.append(rows)
        every = [(e, n) for of_spin, n in zip(self.energies, held) for e in of_spin]
        self.edges = (
            max([float(e[n - 1]) for e, n in every if n], default=-math.inf),
            min(float(e[n]) for e, n in every),
        )

    def __solve(self, spin: int, u: int, keep: int) -> np.ndarray:
        """The energies at one of the wave vectors that are solved for, its bands
        in their slot."""
        response = self.__response
        slot = spin * response.slots + len(self.wave.first) + u * self.kept
        e = response.calls.solve(slot, spin, self.points[self.first[u]].tolist(), keep)
        if keep != 0:
            response.calls.occupy(slot, (np.arange(len(e)) < self.__held[spin]) * 1.0)
            self.__in_slot[spin] = u
        return e

    def owner_of(self, row: int, q: int) -> int:
        """The one among first whose bands those at k + q are."""
        return int(self.owner[self.__at[row, q][0]])

    def joined(self, spin: int, row: int, q: int) -> tuple[tuple[int, list], np.ndarray]:  # fmt: skip
        """The index of k + q, whose bands are then on the GPU, with the
        reciprocal vector by which k + q is beyond it, and its energies."""
        place, shift = self.__at[row, q]
        u = int(self.owner[place])
        if not self.kept and self.__in_slot[spin] != u:
            self.__solve(spin, u, -1)
        return (self.__index[place], shift.tolist()), self.energies[spin][u]


def quasiparticles(
    ground: dict[str, Any], functional: str, cutoff: float, mesh: np.ndarray,
    kpoints: np.ndarray | None, bands: tuple[int, int] | None,
    response_cutoff: float | None = None, comm: Any = None, kernels: str = "mdapy",
) -> dict[str, Any]:  # fmt: skip
    """The quasiparticle energies of the field ground (DFT._fixed_density), in
    hartree, of kpoints (K, 3), those of the mesh that nothing relates by default, and
    of the bands from the first to the last of bands. A ValueError says what does
    not go."""
    gpu = loader.module()
    cell = np.ascontiguousarray(ground["cell"], dtype=float)
    volume = abs(float(np.linalg.det(cell)))
    crystal = rpa.Crystal.of(ground, functional, cutoff, comm, kernels)
    spins, full, operations = crystal.spins, crystal.full, crystal.operations
    largest = cutoff / 2 if response_cutoff is None else response_cutoff
    cutoffs = largest * rpa.SHARES
    mesh = np.asarray(mesh, dtype=np.int64)
    wave = rpa.Mesh.of(mesh, operations)
    points, solved = len(wave.points), spins * len(wave.first)
    kpoints = (
        wave.k[wave.first] if kpoints is None else np.asarray(kpoints, dtype=float)
    )
    steps = kpoints * mesh
    inside = np.rint(steps).astype(np.int64)
    off = np.abs(steps - inside).max(axis=1) > _ON_MESH
    wanted = np.ravel_multi_index(tuple((inside % mesh).T), tuple(mesh))
    beyond = _Beyond(kpoints[off], wave, operations, spins) if off.any() else None
    more = 0
    if beyond is not None:
        size = 1 if comm is None else comm.Get_size()
        whole = spins * math.ceil(len(beyond.first) / size)
        need, free, _ = rpa._memory(
            gpu, volume, cutoff, largest, solved + whole, 3 * 40
        )
        kept = need < _ROOM * free
        more, solved = beyond.slots(kept), solved + (whole if kept else spins)
    # the bands of Γ alone are real functions
    real_bands = points == 1 and beyond is None
    response = crystal.bands(mesh, spare=more, real=real_bands)

    # the bands, all of them
    rpa._check_memory(gpu, volume, cutoff, largest, solved, 3 * 40, real=real_bands)
    e = response.solve()
    try:
        f = rpa._occupied(e, wave.weights, crystal.electrons, full, "fixed", 0.0)[0]
    except ValueError:
        raise ValueError(
            "the bands have no gap at the Fermi level: metals are not taken"
        ) from None
    response.occupy(f)
    held = np.rint(f[:, 0].sum(axis=1)).astype(int)
    top = max(float(e[s, :, held[s] - 1].max()) for s in range(spins) if held[s])
    bottom = min(float(e[s, :, held[s]].min()) for s in range(spins))
    if bands is None:
        bands = (max(0, int(held.min()) - 4), int(held.max()) + 3)
    first, last = bands
    if not 0 <= first <= last < e.shape[2]:
        raise ValueError(f"bands lie between 0 and {e.shape[2] - 1}, not {bands}")
    if beyond is not None:
        beyond.solve(response, held, bands)
        if min(bottom, beyond.edges[1]) <= max(top, beyond.edges[0]):
            raise ValueError(
                "the bands have a gap on the mesh, but not at the wave vectors that join "
                "it with kpoints: metals are not taken"
            )
    row = np.cumsum(off) - 1
    states = [
        _State(s, beyond.index[row[n]], beyond.of_k[s][row[n]], held[s], first, last, beyond.edges, int(row[n]))
        if off[n]
        else _State(s, k, e[s, wave.owner[k]], held[s], first, last, (top, bottom))
        for s in range(spins) for n, k in enumerate(wanted)
    ]  # fmt: skip

    w, weights = rpa.frequencies(_COUNT, _SCALE)
    w, weights = np.append(_STILL, w), np.append(0.0, weights)
    real = real_frequencies(max(x.deepest for x in states), bottom - top)
    # the bands are there already; of real functions W is real at every frequency,
    # the response at a complex one is not
    matrices = 3 * len(w) + (4 if real_bands else 3) * len(real)
    rpa._check_memory(gpu, volume, cutoff, largest, 0, matrices, real=real_bands)
    around = directions()
    combinations = fits(rpa.lattice_tail(cell, mesh, cutoffs))
    scale = 2 * full / (points * volume)
    rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
    own = np.arange(rank, points, size, dtype=np.int32)
    # of each k the wave vectors that the operations keeping it do not relate
    stars = {
        int(k): energy_loss.group_of(wave.k[k], wave, operations.rotations)[1:]
        for k in wanted[~off]
    }
    shape = response.calls.exchange_grid
    axes = [np.rint(np.fft.fftfreq(n, 1 / n)) for n in shape]
    box = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    bare, dielectric, turn = -rpa.madelung(cell, mesh), None, 0

    for i, q in enumerate(wave.first):
        zero = not wave.points[q].any()
        miller, kinetic, _, _ = gpu.sphere(
            cell, wave.k[q].tolist(), largest, response.grid
        )
        order = np.argsort(kinetic, kind="stable")
        order = order[kinetic[order] > 1e-12]
        miller, kinetic = miller[order], kinetic[order]
        response.calls.begin(
            np.ascontiguousarray(miller), 1 / np.sqrt(2 * kinetic), w, zero,
            real.tolist(),
        )  # fmt: skip
        second, shift = wave.moved(q)
        for s in range(spins):
            response.calls.add(s, own, second[own], shift[own], scale)
        if size > 1:
            response.calls.set_matrices(response.sum(response.calls.matrices()))
        counts = np.array([(kinetic < c).sum() for c in cutoffs], dtype=np.int32)
        left = np.sqrt(rpa.window(kinetic / cutoffs[:, None]))
        tensors = response.calls.screen(counts, left, combinations, around)
        alone = None
        if zero:
            tensors = tensors.transpose(0, 1, 3, 2)  # by columns
            tensors = np.concatenate(
                [tensors[:, : len(w)].real, tensors[:, len(w) :]], axis=1
            )
            dielectric = tensors[0, 0].real
            alone = np.einsum(
                "kc,cf->fk", combinations, head(tensors, cell, mesh, around)[0].real
            )
        for point in np.flatnonzero(wave.owner == i):
            mine = []
            for x in states:
                q_of, counts_of = (
                    stars[int(x.place)] if x.row is None else beyond.stars[x.row]
                )
                star = counts_of[q_of == point]
                if len(star) == 0:
                    continue
                if x.row is None:
                    share, turn = turn, turn + 1
                else:  # who holds the bands
                    share = beyond.owner_of(x.row, int(point))
                if share % size == rank:
                    mine.append((x, float(star[0])))
            if not mine:
                continue
            # the components of this image of q in the order of the others
            g, phase, conjugate = image(
                wave.k[point], wave.k[q], miller,
                operations.rotations[wave.operation[point]],
                operations.translations[wave.operation[point]], wave.sign[point],
            )  # fmt: skip
            v = rpa.coulomb(np.square((box + wave.k[point]) @ response.reciprocal).sum(-1))  # fmt: skip
            second, shift = wave.moved(point)
            for x, star in mine:
                if x.row is None:
                    there = response.energies[x.spin][wave.owner[second[x.place]]]
                    joined = int(second[x.place]), shift[x.place].tolist()
                else:
                    joined, there = beyond.joined(x.spin, x.row, int(point))
                _add(
                    response.calls, x, star, there, joined, (g, phase, conjugate), v.ravel(), w, weights, real.real,
                    1 / (points * volume), alone if zero else None,
                )  # fmt: skip

    valence = _valence_potential(ground, functional)
    shape = (spins, len(wanted), last - first + 1)
    names = ("energies", "errors", "kohn_sham", "exchange", "correlation", "semilocal")
    out = {name: np.empty(shape) for name in (*names, "renormalization")}
    found = [
        _solved(
            x, response.sum(np.concatenate([t.ravel() for t in x.tables])),
            response.sum(x.exchange), bare,
            x.mean(response.calls.expectations(
                [x.spin, int(x.place), 0, x.first, x.end - x.first], valence[x.spin].ravel()
            )),
        )
        for x in states
    ]  # fmt: skip
    out["doubtful"] = np.empty(shape, dtype=bool)
    told, tables = [], [[] for _ in range(spins)]
    for n, (x, of_levels) in enumerate(zip(states, found)):
        at = np.searchsorted(x.levels, np.arange(first, last + 1), "right") - 1
        place = divmod(n, len(wanted))
        for name in out:
            out[name][place] = of_levels[name][at]
        tables[place[0]].append([of_levels["tables"][a] for a in at])
        told += [(*place, first + b) for b, a in enumerate(at) if of_levels["told"][a]]
    return {
        **out, "kpoints": kpoints, "bands": np.array([first, last], dtype=np.int32),
        "mesh": mesh.astype(np.int32), "cutoffs": cutoffs, "dielectric": dielectric,
        "held": held.astype(np.int32), "told": told, "tables": tables,
    }  # fmt: skip


def image(
    q: np.ndarray, first: np.ndarray, miller: np.ndarray, rotation: np.ndarray,
    translation: np.ndarray, sign: float,
) -> tuple[np.ndarray, np.ndarray, bool]:  # fmt: skip
    """Of q = sign R^T first + G0, the operation x -> R x + t, the components that
    those of first (miller, (n, 3)) become, int32, the phases, complex128, and
    whether a density is conjugated before: with these a response of first is that
    of q."""
    turned = sign * ((first + miller) @ rotation)
    g = np.rint(turned - q).astype(np.int32)
    phase = np.exp(-2j * math.pi * (miller @ translation))
    return np.ascontiguousarray(g), phase, bool(sign < 0)


def _add(
    calls: Any, x: _State, star: float, bands: np.ndarray, second: tuple, moved: tuple,
    v: np.ndarray, w: np.ndarray, weights: np.ndarray, real: np.ndarray, scale: float,
    alone: np.ndarray | None,
) -> None:  # fmt: skip
    """What a wave vector, of a star of so many, gives to the states."""
    index, shift = second
    of = [x.spin, int(x.place), index, x.first, x.end - x.first]
    x.exchange -= star * scale * x.mean(calls.exchange_of(of, shift, v))
    held = np.arange(len(bands)) < x.held
    # the bands that an energy of the tables may have a pole of
    reached = np.flatnonzero(np.where(held, bands > x.low, bands < x.high))
    low, high = (int(reached[0]), int(reached[-1]) + 1) if len(reached) else (0, 0)
    count = of[4]
    imaginary, others = calls.elements(of, shift, *moved, low, high)
    imaginary = imaginary.reshape(len(w), 2, -1, count)
    others = others.reshape(len(real), 2, high - low, count)
    for n, (a, b) in enumerate(zip(x.levels[:-1] - x.first, x.levels[1:] - x.first)):
        still = scale * imaginary[..., a:b].mean(axis=-1)
        moving = scale * others[..., a:b].mean(axis=-1)
        if alone is not None:  # of the state with itself
            still[:, :, x.first + a] += alone[: len(w)]
            if low <= x.first + a < high:
                moving[:, :, x.first + a - low] += alone[len(w) :]
        x.tables[n] += star * correlation(
            x.energies[n] + x.offsets[n], bands, held, still, w, weights, moving, real, low
        )  # fmt: skip


def _solved(
    x: _State, tables: np.ndarray, exchange: np.ndarray, bare: float,
    semilocal: np.ndarray,
) -> dict[str, np.ndarray]:  # fmt: skip
    """What a result holds of each level."""
    exchange = exchange - np.where(x.levels[:-1] < x.held, bare, 0.0)
    rows, kept, at = [], [], 0
    for n, offsets in enumerate(x.offsets):
        limit, half = tables[at : at + 2 * len(offsets)].reshape(2, -1)
        at += 2 * len(offsets)
        kept.append((x.energies[n] + offsets, limit))
        shift = exchange[n] - semilocal[n]
        found = solutions(shift, offsets, limit)
        step, middle = offsets[1] - offsets[0], len(offsets) // 2
        if len(found) and found[0, 1] > 0:
            move, z = found[0]
        else:  # none within the table: on the line at the energy of the band
            slope = _cubic(limit, step, middle * step)[1]
            z = 1 / (1 - slope)
            move = z * (shift + limit[middle])
        inside = float(np.clip(move, offsets[0], offsets[-1])) - offsets[0]
        sigma, other = (_cubic(t, step, inside)[0] for t in (limit, half))
        doubt = not (len(found) == 1 and LEAST_RENORMALIZATION <= z <= 1)
        # worth a warning beside the gap: deeper bands are spread anyway
        edge = x.levels[n] <= x.held <= x.levels[n + 1]
        tell = doubt and (edge or len(found) == 0)
        rows.append(
            (x.energies[n] + move, abs(z * (other - sigma)), sigma, z, doubt, tell)
        )
    energies, errors, sigma, z, doubt, tell = map(np.array, zip(*rows))
    return {
        "energies": energies, "errors": errors, "kohn_sham": x.energies,
        "exchange": exchange, "correlation": sigma, "semilocal": semilocal,
        "renormalization": z, "doubtful": doubt, "told": tell,
        "tables": kept,
    }  # fmt: skip
