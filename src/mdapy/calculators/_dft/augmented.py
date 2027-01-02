# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""What ultrasoft pseudopotentials and PAW datasets add to the response of the
bands at a wave vector q (energy_loss.py), in hartree atomic units. With b and b'
the projections of a band of k and of one of k + q on the projectors of an atom,
the products of the pairs e = (a <= b) of them

  P_e = conj(b_a) b'_b + conj(b_b) b'_a,  once where a = b,

the changes of its occupations becsum, give

  <n|exp(-i(q+G).r)|n'> += Omega sum_e Q_e(q+G) exp(-i(q+G).tau) P_e,

and of PAW the one-center energy answers them by its second derivative K between
the P_e of an atom. What of the P_e K meets is a few combinations of them, the
channels: the response has a row for each beside those of the components G. The
field of the beam moves the real density, whose products of partial waves the
charges Q_e have the moments of and not the shape: a last row holds what that
makes at q + G of the beam."""

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import angular, augmentation, loader, paw, radial
from . import symmetry as symmetries

# the step of the occupations in the differences of the one-center strengths,
# that of the phonons
_STEP = 1e-3
# the smallest value of the one-center kernel, hartree, that has a channel
_LEAST = 1e-5
# components of the density worked on together
_BLOCK = 4096


@dataclass(frozen=True)
class Species:
    """The augmentation of a species: its projector functions (p, l, m), the
    pairs a <= b of them (E, 2), the radial charges by their key (p, q, L), and
    of each pair its charges: the pair, the charge, L, M and the coefficient of
    Gaunt of each term."""

    pseudo: Any
    functions: list
    pairs: np.ndarray
    keys: list
    terms: tuple

    @classmethod
    def of(cls, pp: Any) -> "Species":
        functions = augmentation.functions(pp)
        pairs = augmentation.pairs(pp)
        # every L that the pair allows, those of PAW's partial waves among them
        keys = sorted({
            (min(p, q), max(p, q), ell)
            for p, x in enumerate(pp.projectors)
            for q, y in enumerate(pp.projectors)
            for ell in range(abs(x.angular - y.angular), x.angular + y.angular + 1, 2)
        })  # fmt: skip
        where = {k: i for i, k in enumerate(keys)}
        gaunt = angular.gaunt(pp.lmax)
        terms = []
        for e, (a, b) in enumerate(pairs):
            (p, la, ma), (q, lb, mb) = functions[a], functions[b]
            row = gaunt[angular.index(la, ma), angular.index(lb, mb)]
            for ell in range(abs(la - lb), la + lb + 1, 2):
                for m in range(-ell, ell + 1):
                    c = row[angular.index(ell, m)]
                    if abs(c) > 1e-12:
                        key = where[(min(p, q), max(p, q), ell)]
                        terms.append((e, key, ell, angular.index(ell, m), c))
        columns = tuple(np.array(x) for x in zip(*terms))
        return cls(pp, functions, np.array(pairs).reshape(-1, 2), keys, columns)

    def combined(self, tables: np.ndarray, harmonics: np.ndarray) -> np.ndarray:
        """(E, n) sum_L (-i)^L tables[p, q, L] sum_M c Y_LM of the pairs, from
        the charges (keys, n) and the harmonics ((2 lmax + 1)^2, n)."""
        pair, key, ell, lm, c = self.terms
        out = np.zeros((len(self.pairs), tables.shape[1]), dtype=complex)
        values = (c * (-1j) ** ell)[:, None] * tables[key] * harmonics[lm]
        np.add.at(out, pair, values)
        return out

    def charges(self, size: np.ndarray, shape: bool = False) -> np.ndarray:
        """(keys, n) 4 pi int r^2 Q^L_pq(r) j_L(size r) dr of the augmentation
        charges; with shape what the products of the partial waves of PAW have
        more, all-electron less pseudo less Q."""
        pp, count = self.pseudo, self.pseudo.kkbeta
        rows = np.zeros((len(self.keys), len(pp.r)))
        for i, key in enumerate(self.keys):
            given = pp.augmentation.get(key)
            if given is not None:
                rows[i] = given
            if shape:
                p, q, _ = key
                data = pp.paw
                rows[i] = (
                    data.ae_waves[p] * data.ae_waves[q]
                    - data.ps_waves[p] * data.ps_waves[q]
                    - rows[i]
                )
                if data.ae_small_waves is not None:
                    rows[i] += data.ae_small_waves[p] * data.ae_small_waves[q]
        return 4 * math.pi * radial.transforms(
            rows[:, :count], [ell for _, _, ell in self.keys], pp.r[:count],
            radial.simpson_weights(pp.rab[:count]), size,
        )  # fmt: skip


def _blocks(matrix: np.ndarray, functions: list) -> np.ndarray:
    """(w, w) a matrix (P, P) of the projectors on their functions of m."""
    return np.array([
        [matrix[p, q] if (la, ma) == (lb, mb) else 0.0 for q, lb, mb in functions]
        for p, la, ma in functions
    ]).reshape(len(functions), len(functions))  # fmt: skip


def _unpacked(values: np.ndarray, pairs: np.ndarray, width: int) -> np.ndarray:
    """(w, w) the symmetric matrix of the values of the pairs a <= b."""
    out = np.zeros((width, width))
    out[pairs[:, 0], pairs[:, 1]] = out[pairs[:, 1], pairs[:, 0]] = values
    return out


def _channels(kernel: np.ndarray, pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Of the one-center kernel (S, E, S, E) of an atom the channels (C, E), which
    of its products P each is, and the kernel between them (S, C, S, C)."""
    spins = len(kernel)
    # the products of a pair of two functions count twice in the norm of the
    # matrix of the occupations, which a rotation keeps
    norm = np.where(pairs[:, 0] == pairs[:, 1], 1.0, math.sqrt(2.0))
    kernel = norm[:, None, None] * kernel * norm
    values, vectors = np.linalg.eigh(
        sum(
            kernel[s, :, t] @ kernel[s, :, t].T
            for s in range(spins)
            for t in range(spins)
        )
    )
    values, vectors = np.sqrt(np.maximum(values[::-1], 0.0)), vectors[:, ::-1]
    kept = int((values > _LEAST).sum())
    # no level of the symmetry of the atom is cut into parts
    while 0 < kept < len(values) and values[kept] > 0.99 * values[kept - 1]:
        kept += 1
    v = vectors[:, :kept]
    return v.T / norm, np.einsum("ec,setf,fd->sctd", v, kernel, v, optimize=True)


@dataclass(frozen=True)
class Augmented:
    """The augmentation of a field: of the atoms with one (owners) their species,
    the first column of their projectors and of their pairs; left and right, the
    projectors of every pair; overlaps and strengths (S, ...), the blocks of every
    atom; and the channels of each atom, its kernel between them (S, C, S, C) and
    the place of its first row, none without PAW."""

    cell: np.ndarray
    positions: np.ndarray
    species: list
    owners: list
    kinds: np.ndarray
    offsets: np.ndarray
    left: np.ndarray
    right: np.ndarray
    overlaps: np.ndarray
    strengths: np.ndarray
    channels: dict = field(default_factory=dict)

    @classmethod
    def of(
        cls, ground: dict[str, Any], functional: str, potential: np.ndarray,
        kernel: str, kernels: str,
    ) -> "Augmented":  # fmt: skip
        """Of the field ground, in the potential (S, n1, n2, n3) of its bands on
        the grid of its density. kernel: "adiabatic", or "rpa" for the
        electrostatics alone in the channels."""
        cell = np.ascontiguousarray(ground["cell"], dtype=float)
        kinds = np.asarray(ground["kinds"])
        species = [Species.of(pp) for pp in ground["pseudos"]]
        positions = np.asarray(ground["positions"], dtype=float)
        owners = [i for i, s in enumerate(kinds) if species[s].pseudo.ultrasoft]
        widths = [len(species[s].functions) for s in kinds]
        columns = np.cumsum([0, *widths])
        pairs = [species[kinds[i]].pairs + columns[i] for i in owners]
        offsets = np.cumsum([0] + [len(p) for p in pairs])
        left, right = np.concatenate(pairs).astype(np.int32).T
        size = dict(zip(owners, zip(offsets[:-1], offsets[1:])))
        spins = len(potential)
        # the field's pairs are those of every atom
        every = np.cumsum([0] + [w * (w + 1) // 2 for w in widths])
        centers = _centers(ground, functional, species, kinds, widths, spins, kernels)
        becsum = ground.get("becsum")
        inside = np.zeros((spins, every[-1]))
        if centers is not None:
            becsum = np.ascontiguousarray(becsum, dtype=float).reshape(spins, -1)
            inside = np.asarray(centers.compute(becsum)[1])
        integrals = _integrals(ground, species, owners, potential)
        overlaps, strengths = [], [[] for _ in range(spins)]
        for i, s in enumerate(kinds):
            own = species[s]
            bare = _blocks(np.asarray(own.pseudo.dij, dtype=float), own.functions)
            charge = np.zeros(len(own.pairs))
            if i in size:
                first, last = size[i]
                zero = own.charges(np.zeros(1))
                harmonics = np.zeros(((2 * own.pseudo.lmax + 1) ** 2, 1))
                harmonics[0] = 1 / math.sqrt(4 * math.pi)
                charge = own.combined(zero, harmonics)[:, 0].real
            overlaps.append(_unpacked(charge, own.pairs, widths[i]).ravel())
            for spin in range(spins):
                added = inside[spin, every[i] : every[i + 1]].copy()
                if i in size:
                    added += integrals[spin, first:last]
                strengths[spin].append(
                    (bare + _unpacked(added, own.pairs, widths[i])).ravel()
                )
        channels = {}
        if centers is not None:
            channels = _one_center(
                centers, becsum, species, kinds, every, kernel, functional
            )
        return cls(
            cell, positions, species, owners, kinds, offsets, left, right,
            np.concatenate(overlaps), np.array([np.concatenate(x) for x in strengths]),
            channels,
        )  # fmt: skip

    @property
    def extra(self) -> int:
        """The rows of the response beside those of its components."""
        if not self.channels:
            return 0
        return 1 + sum(len(c) for c, _ in self.channels.values())

    def rows(self, q: np.ndarray, miller: np.ndarray, head: int) -> np.ndarray:
        """(E, n + extra) what each product P gives to the components miller of q,
        to the channels, and to the row of the beam, which is that of head."""
        waves = (miller + q) @ (2 * math.pi * np.linalg.inv(self.cell).T)
        size = np.linalg.norm(waves, axis=1)
        out = np.zeros((len(self.left), len(miller) + self.extra), dtype=complex)
        n, at = len(miller), len(miller)
        for s, own in enumerate(self.species):
            atoms = [i for i in self.owners if self.kinds[i] == s]
            if not atoms:
                continue
            harmonics = angular.real_harmonics(2 * own.pseudo.lmax, waves)
            charges = own.combined(own.charges(size), harmonics)
            beam = None
            if own.pseudo.paw is not None:
                one = slice(head, head + 1)
                beam = own.combined(own.charges(size[one], True), harmonics[:, one])
            for i in atoms:
                place = self.owners.index(i)
                own_rows = slice(self.offsets[place], self.offsets[place + 1])
                phase = np.exp(-2j * math.pi * ((miller + q) @ self.positions[i]))
                out[own_rows, :n] = charges * phase
                if beam is not None:
                    out[own_rows, -1] = beam[:, 0] * phase[head]
        for i, (channels, _) in self.channels.items():
            place = self.owners.index(i)
            own_rows = slice(self.offsets[place], self.offsets[place + 1])
            out[own_rows, at : at + len(channels)] = channels.T
            at += len(channels)
        return out

    def kernel(self, grid: np.ndarray, spins: int) -> np.ndarray:
        """The kernel of the components (S n, S n) with that of the channels,
        (S (n + extra), S (n + extra)); the row of the beam has none."""
        n = len(grid) // spins
        rows = n + self.extra
        out = np.zeros((spins, rows, spins, rows), dtype=complex)
        out[:, :n, :, :n] = grid.reshape(spins, n, spins, n)
        volume = abs(float(np.linalg.det(self.cell)))
        at = n
        for _, k in self.channels.values():
            part = slice(at, at + k.shape[1])
            # the response is that of a unit of volume, K that of a cell
            out[:, part, :, part] = volume * k
            at += k.shape[1]
        return out.reshape(spins * rows, spins * rows)

    def turns(
        self, q: np.ndarray, zero: np.ndarray, kept: list,
        operations: symmetries.Symmetry,
    ) -> list[np.ndarray]:  # fmt: skip
        """Of each operation and sign that keep the wave vector q + zero of the
        beam the matrix (extra, extra) by which the rows beside the components
        come from those it takes them to, times exp(-2 pi i q.t) as the
        components."""
        most = max(own.pseudo.lmax for own in self.species)
        harmonics = symmetries.harmonics(operations.cartesian, most)
        atoms = list(self.channels)
        first = np.cumsum([0] + [len(c) for c, _ in self.channels.values()])
        out = []
        for index, sign in kept:
            turn = np.zeros((self.extra, self.extra), dtype=complex)
            r, t = operations.rotations[index], operations.translations[index]
            for x, i in enumerate(atoms):
                j = int(operations.atoms[index][i])
                y = atoms.index(j)
                own = self.species[self.kinds[i]]
                moved = np.zeros((len(own.functions),) * 2)
                for a, (p, la, ma) in enumerate(own.functions):
                    for b, (o, lb, mb) in enumerate(own.functions):
                        if p == o:
                            moved[a, b] = harmonics[index][la][mb + lb, ma + la]
                between = r @ self.positions[i] + t - self.positions[j]
                phase = np.exp(2j * math.pi * (q @ (np.rint(between) - t)))
                turn[first[x] : first[x + 1], first[y] : first[y + 1]] = (
                    phase * _carried(self.channels[i][0], self.channels[j][0], moved, own.pairs)
                )  # fmt: skip
            turn[-1, -1] = np.exp(2j * math.pi * (zero @ t))
            out.append(turn if sign > 0 else turn.conj())
        return out


def _carried(
    channels: np.ndarray, others: np.ndarray, moved: np.ndarray, pairs: np.ndarray
) -> np.ndarray:
    """(C, C') the channels of an atom from those (others) of the atom that an
    operation takes it to, whose projections it gives to those of the first by
    moved (w, w)."""
    a, b = pairs.T
    same = a == b
    # P_ab = sum_cd M_ac M_bd of the matrix of both orders of the pairs (c, d)
    whole = moved[a][:, a] * moved[b][:, b]
    crossed = moved[a][:, b] * moved[b][:, a]
    products = np.where(same[None], whole, whole + crossed)
    products = (
        np.where(same[:, None], 0.5, 1.0) * np.where(same[None], 2.0, 1.0) * products
    )
    # the channels are orthonormal in the norm of _channels
    norm = np.where(same, 1.0, 2.0)
    return channels @ products @ (others * norm).T


def _centers(ground, functional, species, kinds, widths, spins, kernels):
    """The one-center terms of the field on the GPU, None without PAW."""
    if not any(own.pseudo.paw is not None for own in species):
        return None
    gga = functional.startswith("pbe")
    data = [
        None if own.pseudo.paw is None else paw.onecenter(own.pseudo, gga)
        for own in species
    ]
    return loader.module().OneCenter(
        data, [int(s) for s in kinds], [int(w) for w in widths], spins, functional,
        kernels=kernels,
    )  # fmt: skip


def _integrals(ground, species, owners, potential) -> np.ndarray:
    """(S, E) the integrals of the potential of each spin with the augmentation
    charges of every pair: their sums over the components of the density."""
    cell = np.ascontiguousarray(ground["cell"], dtype=float)
    volume = abs(float(np.linalg.det(cell)))
    grid, cutoff = list(ground["grid"]), ground["density_cutoff"]
    kinds, positions = ground["kinds"], np.asarray(ground["positions"])
    miller = np.asarray(loader.module().sphere(cell, [0.0] * 3, cutoff, grid)[0])
    waves = miller @ (2 * math.pi * np.linalg.inv(cell).T)
    size = np.linalg.norm(waves, axis=1)
    v = np.fft.fftn(potential, axes=(1, 2, 3)) / np.prod(grid)
    v = v[(slice(None), *np.mod(miller, grid).T)].conj()
    parts = [np.zeros((len(species[kinds[i]].pairs), len(v))) for i in owners]
    tables = {}
    for s in {int(kinds[i]) for i in owners}:
        own = species[s]
        keys, table = radial.augmentation_tables(
            own.pseudo, float(size.max()) + 1, volume
        )
        whole = np.zeros((len(own.keys), table.shape[1]))
        whole[[own.keys.index(k) for k in keys]] = volume * table
        tables[s] = whole
    for start in range(0, len(miller), _BLOCK):
        block = slice(start, start + _BLOCK)
        for s, table in tables.items():
            own = species[s]
            harmonics = angular.real_harmonics(2 * own.pseudo.lmax, waves[block])
            charges = own.combined(radial.interpolate(table, size[block]), harmonics)
            for place, i in enumerate(owners):
                if kinds[i] == s:
                    phase = np.exp(-2j * math.pi * (miller[block] @ positions[i]))
                    parts[place] += (charges @ (phase * v[:, block]).T).real
    return np.concatenate(parts).T


def _one_center(centers, becsum, species, kinds, every, kernel, functional) -> dict:
    """The channels of each atom with PAW and the kernel between them: the
    second derivative of the one-center energy by the occupations, of the
    electrostatics in closed form, else by central differences of two steps of
    the strengths, every atom at once."""
    atoms = [i for i, s in enumerate(kinds) if species[s].pseudo.paw is not None]
    spins = len(becsum)
    counts = np.diff(every)
    if kernel == "rpa":
        gga = functional.startswith("pbe")
        bare = {
            s: paw.fock_kernel(paw.onecenter(species[s].pseudo, gga))
            for s in {int(kinds[i]) for i in atoms}
        }
        full = {
            i: np.broadcast_to(
                bare[int(kinds[i])][None, :, None], (spins, counts[i], spins, counts[i])
            )
            for i in atoms
        }
    else:
        full = {i: np.zeros((spins, counts[i], spins, counts[i])) for i in atoms}
        for spin in range(spins):
            for e in range(max(counts[i] for i in atoms)):
                for by, weight in ((1, 8), (-1, -8), (2, -1), (-2, 1)):
                    moved = becsum.copy()
                    for i in atoms:
                        if e < counts[i]:
                            moved[spin, every[i] + e] += by * _STEP
                    d = centers.compute(moved)[1]
                    for i in atoms:
                        if e < counts[i]:
                            part = d[:, every[i] : every[i + 1]]
                            full[i][:, :, spin, e] += weight * part / (12 * _STEP)
        # what the gradient correction leaves of the symmetry of a second derivative
        full = {i: 0.5 * (k + k.transpose(2, 3, 0, 1)) for i, k in full.items()}
    return {i: _channels(k, species[kinds[i]].pairs) for i, k in full.items()}
