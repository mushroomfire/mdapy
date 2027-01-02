# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The energy of small turns of the moments of the atoms of a collinear field, from
the response of its bands that joins the two spins (Rpa::add_transverse of the GPU
part): what the host does around it, in hartree atomic units.

The magnetization m has the field B = (V_up - V_down) / 2. Across its axis it
changes by sum_i c_i u_i, and the field by sum_i c_i b_i, b_i = K u_i with K the
transverse kernel of the functional: B / m of LDA, of GGA that of the
multi-collinear potentials of noncollinear fields. The atoms that turn share space,
with smooth weights g_a that sum up to one, and the changes are
  u_i = m g_a sqrt(4 pi) Y_lm,  a turn of m by an angle that depends on the place, and
  u_i = g_a sqrt(4 pi) Y_lm,    for what is no turn: m has nodes and its change none.
At the wave vector q that of an atom at R + tau has the phase exp(-i q.(R + tau)). The
energy is c^H H c,
  H_ij = X(b_i, b_j) - int u_i b_j^* / 2,
X(a, b) = 1/N sum_k,n,m (f_n - f_m) / (e_n - e_m) <n|a|m> <n|b|m>^* over the bands n of
spin up at k and m of spin down at k + q. Of DFT+U the 2l + 1 orbitals of an atom have
changes of their own, the symmetric matrices N_i: u = N_i, b = -U/2 N_i.

Bare, each atom turns as one, its moment m g_a and its field B g_a, which for a GGA is
not K m g_a. Held, the moments M_a = int w_a m of
the spheres turn by t_a and everything else follows: with the fields of the spheres
beside the functions,
  E = -1/4 t^H M A M t,  A the part of the spheres of [[H, X(b, w)], [X(w, b), X(w, w)]]^-1.

Both are E = -sum_ab J_ab(q) s_a s_b t_a^* t_b but for the part of the pairs of an atom
with itself: J of E = -sum_{i != j} J_ij e_i.e_j over the unit vectors e of the moments,
whose signs are s."""

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from mdapy.core.threads import get_num_threads

from . import angular, constraint, energy_loss, loader, radial, rpa, scf
from . import symmetry as symmetries

# the l of the harmonics: at a general wave vector the odd ones too
DEGREES = (0, 1, 2, 3, 4)
# bands for each that holds electrons, and the fewest
BANDS, FEWEST = 10, 100
# the components of the operators go to this much of the largest kinetic energy
# of a product of two bands
REACH = 0.5
# the width of the Gaussians of the shares, a part of the shortest distance
# between two atoms that turn, and the longest, bohr
_WIDTH, _WIDEST = 0.35, 2.5
# exp(-_TAIL) of the largest Gaussian at a point is left out, and no atom has a
# share beyond this distance, bohr
_TAIL, _FARTHEST = 14.0, 8.0
# the steps of the differences of the kernel, parts of n and of n^(4/3)
_STEP = 1e-4
# the least modes of the equations, parts of the largest, are left out
_LEAST = 1e-11


def _around(cell: np.ndarray, grid: tuple, x: np.ndarray, reach: float):
    """The points of the grid within reach of the position x (fractions) and of
    its images, each image once: for each the flat indices of the points (K,)
    and the vectors (K, 3) from it, a part of the grid at a time where the
    sphere is larger than the cell."""
    grid = np.asarray(grid)
    heights = 1.0 / np.linalg.norm(np.linalg.inv(cell), axis=0)
    span = np.ceil(reach / heights * grid).astype(int) + 1
    center = np.floor(x * grid).astype(int)
    axes = [np.arange(c - r, c + r + 1) for c, r in zip(center, span)]
    index = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    d = (index / grid - x) @ cell
    near = np.einsum("ij,ij->i", d, d) < reach * reach
    index, d = index[near], d[near]
    return np.ravel_multi_index(tuple(np.mod(index, grid).T), tuple(grid)), d


@dataclass(frozen=True)
class Turns:
    """The functions g_a sqrt(4 pi) Y_lm of the atoms that turn (owners, their
    indices in the cell), on the points of the grid that each has a share of: of each
    owner the points, the vectors from it and the weights; the spheres of the atoms
    whose moments are held (sites), likewise; and the l of the harmonics."""

    cell: np.ndarray
    grid: tuple
    owners: np.ndarray
    sites: np.ndarray
    degrees: tuple
    shares: list
    spheres: list

    @classmethod
    def of(
        cls, cell: np.ndarray, grid: tuple, positions: np.ndarray, owners: np.ndarray,
        sites: np.ndarray, radii: np.ndarray, degrees: tuple,
    ) -> "Turns":  # fmt: skip
        """radii (N,) the outer radii of the spheres of all atoms, bohr."""
        images = constraint._images(
            cell, _FARTHEST + np.linalg.norm(cell, axis=1).max()
        )
        apart = np.inf
        for a in owners:
            d = (positions[owners] - positions[a] + images[:, None]) @ cell
            r = np.linalg.norm(d, axis=-1)
            apart = min(apart, r[r > 1e-6].min())
        width = min(_WIDTH * apart, _WIDEST)
        found = [_around(cell, grid, positions[a], _FARTHEST) for a in owners]
        squares = [np.einsum("ij,ij->i", d, d) / width**2 for _, d in found]
        least = np.full(int(np.prod(grid)), np.inf)
        for (at, _), s in zip(found, squares):
            np.minimum.at(least, at, s)
        total = np.zeros(len(least))
        parts = []
        for (at, d), s in zip(found, squares):
            kept = s - least[at] < _TAIL
            at, d, g = at[kept], d[kept], np.exp(least[at[kept]] - s[kept])
            total += np.bincount(at, g, len(total))
            parts.append((at, d, g))
        shares = [(at, d, g / total[at]) for at, d, g in parts]
        spheres = []
        for a in sites:
            at, d = _around(cell, grid, positions[a], radii[a])
            r = np.linalg.norm(d, axis=1)
            spheres.append(
                (at, d, constraint.weight(r, radii[a] / constraint.OUTER, "smooth")[0])
            )
        return cls(
            cell, tuple(grid), np.asarray(owners), np.asarray(sites), tuple(degrees),
            shares, spheres,
        )  # fmt: skip

    @property
    def harmonics(self) -> list[int]:
        """The places of the harmonics among all up to the largest l."""
        return [angular.index(x, m) for x in self.degrees for m in range(-x, x + 1)]

    def __on_grid(self, at: np.ndarray, d: np.ndarray, rows: np.ndarray, q: np.ndarray):
        """The sum over the images of rows (n, K) times the phases of q."""
        wave = np.exp(1j * (d @ (2 * math.pi * np.linalg.inv(self.cell).T).T @ q))
        size = int(np.prod(self.grid))
        out = np.empty((len(rows), size), dtype=complex)
        for i, row in enumerate(rows):
            out[i].real = np.bincount(at, row * wave.real, size)
            out[i].imag = np.bincount(at, row * wave.imag, size)
        return out.reshape(-1, *self.grid)

    def functions(self, place: int, q: np.ndarray) -> np.ndarray:
        """(harmonics, n1, n2, n3) the functions of an owner at the wave vector q
        (fractions), without the factor exp(-i q.r)."""
        at, d, share = self.shares[place]
        y = angular.real_harmonics(max(self.degrees), d)[self.harmonics]
        return self.__on_grid(at, d, math.sqrt(4 * math.pi) * y * share, q)

    def weights(self, place: int, q: np.ndarray) -> np.ndarray:
        """(n1, n2, n3) the sphere of a site, likewise."""
        at, d, w = self.spheres[place]
        return self.__on_grid(at, d, w[None], q)[0]

    def held(self, magnetization: np.ndarray) -> np.ndarray:
        """(sites,) the moments of the spheres, Bohr magnetons."""
        m = magnetization.reshape(-1)
        volume = abs(float(np.linalg.det(self.cell))) / m.size
        return np.array([w @ m[at] for at, _, w in self.spheres]) * volume

    def shared(self, magnetization: np.ndarray) -> np.ndarray:
        """(owners,) the moments of the shares, Bohr magnetons."""
        m = magnetization.reshape(-1)
        volume = abs(float(np.linalg.det(self.cell))) / m.size
        return np.array([w @ m[at] for at, _, w in self.shares]) * volume


class Kernel:
    """The transverse kernel of a functional at the density of a field: the field
    of a small magnetization across the axis of the moments."""

    def __init__(self, ground: dict[str, Any], functional: str, field: np.ndarray):
        """field (n1, n2, n3) is B."""
        density, core, _ = rpa.densities(ground)
        n, self.m = density[0] + density[1], density[0] - density[1]
        self.field = field
        # B / m, which LDA has at every point and m = 0 in the limit
        some = np.abs(self.m) > 1e-9 * np.abs(n)
        self.__ratio = np.where(some, field / np.where(some, self.m, 1.0), 0.0)
        self.__terms = None
        cell = np.asarray(ground["cell"], dtype=float)
        self.grid = self.m.shape
        self.__waves = np.stack(
            np.meshgrid(*(np.rint(np.fft.fftfreq(c, 1 / c)) for c in self.grid),
                        indexing="ij"), -1,
        )  # fmt: skip
        self.__reciprocal = 2 * math.pi * np.linalg.inv(cell).T
        self.__cutoff = ground["density_cutoff"]
        self.volume = abs(float(np.linalg.det(cell)))
        if functional not in ("lda_pw", "lda_pw_mod"):
            self.__differentiate(functional, n, core)

    def __gradients(self, f: np.ndarray, q: np.ndarray):
        """The Cartesian wave vectors of the components, 0 beyond the cutoff of the
        density, of functions times exp(-i q.r)."""
        k = (self.__waves - q) @ self.__reciprocal
        k[0.5 * np.square(k).sum(axis=-1) > self.__cutoff] = 0
        return np.fft.ifftn(
            1j * np.moveaxis(k, -1, 0) * np.fft.fftn(f)[None], axes=(1, 2, 3)
        )

    def sphere(self, q: np.ndarray, cutoff: float) -> np.ndarray:
        """(n, 3) int32 the components G of the grid with (q + G)^2 / 2 below a
        cutoff, whose negatives the grid has too."""
        k = (self.__waves + q) @ self.__reciprocal
        kept = 0.5 * np.square(k).sum(axis=-1) < cutoff
        kept &= (2 * np.abs(self.__waves) < np.asarray(self.grid)).all(axis=-1)
        return np.ascontiguousarray(self.__waves[kept].astype(np.int32))

    def __differentiate(self, functional: str, n: np.ndarray, core) -> None:
        points, zero = n.size, np.zeros(3)
        whole = n if core is None else n + core
        gn = self.__gradients(whole, zero).real.reshape(3, points)
        gm = np.zeros((9, points))
        gm[6:] = self.__gradients(self.m, zero).real.reshape(3, points)
        rho = np.zeros((4, points))
        rho[0], rho[3] = n.reshape(-1), self.m.reshape(-1)
        size = np.maximum(np.abs(whole.reshape(-1)), 1e-12)
        flat = None if core is None else np.ascontiguousarray(core).reshape(-1)
        gpu = loader.module()
        terms = np.zeros((4, 4, points))
        for j in range(4):  # m_x, then its gradients
            step = _STEP * (size if j == 0 else size ** (4 / 3))
            row = rho[1] if j == 0 else gm[j - 1]
            for sign in (1.0, -1.0):
                row[:] = sign * step
                _, _, dm, _, fluxes = gpu.noncollinear_gga(
                    functional, rho, flat, gn, gm
                )
                terms[0, j] += sign * dm[0] / (2 * step)
                terms[1:, j] += sign * fluxes[:3] / (2 * step)
            row[:] = 0.0
        self.__terms = terms.reshape(4, 4, *self.grid)

    def fields(self, u: np.ndarray, q: np.ndarray):
        """Of the changes u (n, n1, n2, n3) of the magnetization at the wave
        vector q the components and those of their fields, without the factor
        exp(-i q.r)."""
        ug = np.fft.fftn(u, axes=(1, 2, 3)) / u[0].size
        if self.__terms is None:
            return ug, np.fft.fftn(self.__ratio * u, axes=(1, 2, 3)) / u[0].size
        k = (self.__waves - q) @ self.__reciprocal
        k[0.5 * np.square(k).sum(axis=-1) > self.__cutoff] = 0
        k = np.moveaxis(k, -1, 0)
        out = np.empty_like(ug)

        def one(i: int) -> None:
            # u and its gradients, what they make of B and of the fluxes, and
            # the field less the divergence of these
            whole = np.empty((4, *self.grid), dtype=complex)
            whole[0] = u[i]
            whole[1:] = np.fft.ifftn(1j * k * ug[i], axes=(1, 2, 3)) * u[i].size
            parts = np.einsum("ijxyz,jxyz->ixyz", self.__terms, whole)
            parts = np.fft.fftn(parts, axes=(1, 2, 3)) / u[i].size
            out[i] = parts[0] - 1j * np.einsum("ixyz,ixyz->xyz", k, parts[1:])

        with ThreadPoolExecutor(get_num_threads()) as pool:
            list(pool.map(one, range(len(u))))
        return ug, out


@dataclass(frozen=True)
class Orbitals:
    """The orbitals of DFT+U of the atoms that turn: of each (owner) the first
    column of its projections, l, U and the difference (2l + 1, 2l + 1) of the
    occupations of the spins; and the pairs of columns x <= y of them all."""

    owners: list
    columns: list
    degrees: list
    strengths: list
    differences: list

    @staticmethod
    def matrices(degree: int) -> np.ndarray:
        """(E, 2l + 1, 2l + 1) the symmetric matrices of the pairs x <= y, whose
        products have the traces 0 and 1."""
        width = 2 * degree + 1
        x, y = np.triu_indices(width)
        out = np.zeros((len(x), width, width))
        out[np.arange(len(x)), x, y] = out[np.arange(len(x)), y, x] = np.where(
            x == y, 1.0, math.sqrt(0.5)
        )
        return out

    def pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """The columns left and right of every pair."""
        left, right = [], []
        for column, degree in zip(self.columns, self.degrees):
            x, y = np.triu_indices(2 * degree + 1)
            left.append(column + x)
            right.append(column + y)
        return np.concatenate(left).astype(np.int32), np.concatenate(right).astype(
            np.int32
        )

    @property
    def counts(self) -> list[int]:
        """The functions of each atom."""
        return [(2 * x + 1) * (x + 1) for x in self.degrees]


def _with_orbitals(crystal: rpa.Crystal, ground: dict[str, Any], owners: np.ndarray):
    """The crystal whose projectors have the orbitals of DFT+U before the others,
    the strengths of every atom for each spin, and the Orbitals of the owners."""
    pseudos, kinds = ground["pseudos"], np.asarray(ground["kinds"])
    hubbard, arguments = ground["hubbard"], list(crystal.arguments)
    volume = abs(float(np.linalg.det(arguments[0])))
    qmax = math.sqrt(2 * crystal.cutoff) + 1.0
    of_species = [(-1, 0.0)] * len(pseudos)
    degrees = [list(x) for x in arguments[4]]
    for s, (label, u) in hubbard.items():
        pp = pseudos[s]
        place = [o.label.lower() for o in pp.orbitals].index(label.lower())
        table = radial.orbital_table(pp, qmax, volume)[place : place + 1]
        ell = pp.orbitals[place].angular
        arguments[3][s] = np.ascontiguousarray(np.vstack([table, arguments[3][s]]))
        degrees[s], of_species[s] = [ell, *degrees[s]], (0, u)
        bare = arguments[5][s]
        arguments[5][s] = np.zeros((len(bare) + 1,) * 2)
        arguments[5][s][1:, 1:] = bare
    arguments[4] = degrees
    becsum = np.asarray(ground["becsum"], dtype=float).reshape(2, -1)
    found = iter(scf._hubbard_occupations(becsum, kinds, degrees, of_species, 2))
    strengths: list = [[], []]
    rows = Orbitals([], [], [], [], [])
    column = 0
    for a, s in enumerate(kinds):
        functions = [
            (p, x, m) for p, x in enumerate(degrees[s]) for m in range(-x, x + 1)
        ]
        bare = np.array([
            [arguments[5][s][p, o] if (x, m) == (y, n) else 0.0 for o, y, n in functions]
            for p, x, m in functions
        ]).reshape(len(functions), len(functions))  # fmt: skip
        here = [bare.copy(), bare.copy()]
        if of_species[s][0] == 0:
            occupations, u, ell = next(found), of_species[s][1], degrees[s][0]
            width = 2 * ell + 1
            for spin in range(2):
                here[spin][:width, :width] += u * (
                    0.5 * np.eye(width) - occupations[spin]
                )
            if a in owners:
                rows.owners.append(list(owners).index(a))
                rows.columns.append(column)
                rows.degrees.append(ell)
                rows.strengths.append(u)
                rows.differences.append(occupations[0] - occupations[1])
        for spin in range(2):
            strengths[spin].append(here[spin].ravel())
        column += len(functions)
    turned = rpa.Crystal(**{**crystal.__dict__, "arguments": tuple(arguments)})
    return turned, np.array([np.concatenate(x) for x in strengths]), rows


def _slopes(energies, occupations, level, smearing, sigma) -> np.ndarray:
    """df/de of the bands at a Fermi level."""
    if smearing == "gaussian":
        x = (energies - level) / sigma
        return -np.exp(-x * x) / (math.sqrt(math.pi) * sigma)
    if smearing == "fermi-dirac":
        return -occupations * (1 - occupations) / sigma
    return np.zeros_like(energies)


@dataclass(frozen=True)
class Pairs:
    """What the turns of the moments of a field cost: of each wave vector of the
    mesh (waves, (Q, 3), as the operations of the crystal make them) the matrices
    J_ab(q) of the sites (Q, S, S), the moments held and bare, hartree; the moments
    of their spheres and of all space shared among the sites; the largest error of the
    sum rule of an atom, hartree; the irreducible wave vectors and the bands."""

    waves: np.ndarray
    held: np.ndarray
    bare: np.ndarray
    moments: np.ndarray
    shares: np.ndarray
    sum_rule: float
    irreducible: int
    bands: int
    functions: int


class _Operators:
    """The operators of the response at a wave vector and what the operations of
    the crystal make of them: the functions of each owner, those of the orbitals,
    the spheres of the sites and the whole field of each owner."""

    def __init__(self, turns: Turns, orbitals: Orbitals | None, kernel: Kernel,
                 positions: np.ndarray, operations: symmetries.Symmetry):  # fmt: skip
        self.turns, self.orbitals, self.kernel = turns, orbitals, kernel
        self.positions, self.operations = positions, operations
        self.more = [] if orbitals is None else orbitals.counts
        self.each, self.owners = 2 * len(turns.harmonics), len(turns.owners)
        self.functions = self.each * self.owners + sum(self.more)
        self.held = self.functions + len(turns.sites)
        self.count = self.held + self.owners
        self.harmonics = symmetries.harmonics(operations.cartesian, max(
            [*turns.degrees, *([] if orbitals is None else orbitals.degrees)]
        ))  # fmt: skip

    def whole(self) -> np.ndarray:
        """(owners, functions) the turn of each owner as one in the functions."""
        out = np.zeros((self.owners, self.functions))
        zero = self.turns.degrees.index(0)
        for a in range(self.owners):
            out[a, a * self.each + zero] = 1.0
        at = self.each * self.owners
        if self.orbitals is not None:
            for a, x, d, n in zip(self.orbitals.owners, self.orbitals.degrees,
                                  self.orbitals.differences, self.more):  # fmt: skip
                out[a, at : at + n] = np.einsum("eij,ij->e", Orbitals.matrices(x), d)
                at += n
        return out

    def at(self, q: np.ndarray, miller: np.ndarray):
        """The components (n, operators) and the pairs of projections (E,
        operators) of the operators at q, S of the functions, and the S of the
        owners turned as one but for the part of the orbitals."""
        rows = np.zeros((len(miller), self.count), dtype=complex, order="C")
        grid = np.asarray(self.turns.grid)
        place = tuple(np.mod(-miller, grid).T)
        overlap = np.zeros((self.functions, self.functions), dtype=complex)
        zero = self.turns.degrees.index(0)
        changes, fields, rigid = [], [], []
        for a in range(self.owners):
            g = self.turns.functions(a, q)
            u, b = self.kernel.fields(np.concatenate([self.kernel.m * g, g]), q)
            rows[:, a * self.each : (a + 1) * self.each] = b[(slice(None), *place)].T
            changes.append(u.reshape(len(u), -1))
            fields.append(b.reshape(len(b), -1))
            whole = np.fft.fftn(self.kernel.field * g[zero]) / np.prod(grid)
            rows[:, self.held + a] = whole[place]
            rigid.append(whole.reshape(-1))
        smooth = self.each * self.owners
        bare = np.array([[u[zero] @ b.conj() for b in rigid] for u in changes])
        for a, u in enumerate(changes):
            for c, b in enumerate(fields):
                overlap[
                    a * self.each : (a + 1) * self.each,
                    c * self.each : (c + 1) * self.each,
                ] = self.kernel.volume * (u @ b.conj().T)
        for s in range(len(self.turns.sites)):
            w = np.fft.fftn(self.turns.weights(s, q)) / np.prod(grid)
            rows[:, self.functions + s] = w[place]
        pairs = np.zeros((0, self.count), dtype=complex)
        if self.orbitals is not None:
            pairs = np.zeros((sum(self.more), self.count), dtype=complex)
            at = 0
            for a, x, u, n in zip(self.orbitals.owners, self.orbitals.degrees,
                                  self.orbitals.strengths, self.more):  # fmt: skip
                # the product of a pair holds both of its orders
                i, j = np.triu_indices(2 * x + 1)
                size = Orbitals.matrices(x)[np.arange(n), i, j]
                phase = np.exp(
                    -2j * math.pi * (q @ self.positions[self.turns.owners[a]])
                )
                here = np.arange(at, at + n)
                pairs[here, smooth + here] = -0.5 * u * size * phase
                overlap[smooth + here, smooth + here] = -0.5 * u
                at += n
        bare *= self.kernel.volume
        return rows, pairs, *(0.5 * (s + s.conj().T) for s in (overlap, bare))

    def turned(self, index: int, q: np.ndarray, sign: float):
        """Of an operation and sign that keep q modulo the reciprocal lattice
        (energy_loss.group_of) the matrix (operators, operators) of the real
        numbers by which an operator becomes others, and their phases."""
        operations, turns = self.operations, self.turns
        moved = np.linalg.inv(operations.rotations[index].T) @ q
        beyond = np.rint(moved - sign * q)
        owners, sites = list(turns.owners), list(turns.sites)
        out = np.zeros((self.count, self.count))
        phases = np.ones(self.count, dtype=complex)
        harmonics = self.harmonics[index]
        step = len(turns.harmonics)
        block = np.zeros((step, step))
        at = 0
        for x in turns.degrees:
            block[at : at + 2 * x + 1, at : at + 2 * x + 1] = harmonics[x]
            at += 2 * x + 1
        block = np.kron(np.eye(2), block)
        image = [owners.index(int(operations.atoms[index][a])) for a in owners]
        angles = np.exp(-2j * math.pi * (self.positions[turns.owners] @ beyond))
        for a, b in enumerate(image):
            ours = slice(a * self.each, (a + 1) * self.each)
            theirs = slice(b * self.each, (b + 1) * self.each)
            out[theirs, ours] = block
            phases[theirs] = angles[b]
        if self.orbitals is not None:
            first = self.each * self.owners + np.cumsum([0, *self.more])
            places = {a: i for i, a in enumerate(self.orbitals.owners)}
            for i, (a, x) in enumerate(
                zip(self.orbitals.owners, self.orbitals.degrees)
            ):
                j = places[image[a]]
                basis, turn = Orbitals.matrices(x), harmonics[x]
                out[first[j] : first[j + 1], first[i] : first[i + 1]] = np.einsum(
                    "aij,ik,bkl,jl->ab", basis, turn, basis, turn
                )
                phases[first[j] : first[j + 1]] = angles[image[a]]
        for s, a in enumerate(sites):
            b = sites.index(int(operations.atoms[index][a]))
            out[self.functions + b, self.functions + s] = 1.0
            phases[self.functions + b] = angles[owners.index(sites[b])]
        for a, b in enumerate(image):
            out[self.held + b, self.held + a] = 1.0
            phases[self.held + b] = angles[b]
        return out, phases

    def symmetrized(self, x: np.ndarray, q: np.ndarray, kept: list) -> np.ndarray:
        """The mean over the operations kept of what they make of a matrix of the
        operators."""
        total = np.zeros_like(x)
        for index, sign in kept:
            turn, phase = self.turned(index, q, sign)
            part = (x if sign > 0 else x.conj()) * np.outer(phase, phase.conj())
            total += turn.T @ part @ turn
        return total / len(kept)


def _solved(h: np.ndarray, x: np.ndarray, functions: int) -> np.ndarray:
    """(S, S) the part of the spheres of the inverse of the response x whose
    part of the functions is h."""
    whole = x.copy()
    whole[:functions, :functions] = h
    size = 1 / np.sqrt(np.maximum(np.abs(np.diag(x).real), 1e-300))
    whole = size[:, None] * whole * size
    values, vectors = np.linalg.eigh(0.5 * (whole + whole.conj().T))
    kept = np.abs(values) > _LEAST * np.abs(values).max()
    part = vectors[functions:, kept]
    inverse = (part / values[kept]) @ part.conj().T
    return size[functions:, None] * inverse * size[functions:]


def pairs(
    ground: dict[str, Any], functional: str, cutoff: float, kpoints: np.ndarray,
    mesh: np.ndarray, sites: np.ndarray, followers: np.ndarray, radii: np.ndarray,
    bands: int | None, smearing: str, sigma: float, comm: Any = None,
    kernels: str = "mdapy", log: Any = None,
    degrees: tuple = DEGREES, reach: float = REACH,
) -> Pairs:  # fmt: skip
    """The J(q) of the sites (indices of atoms) on a mesh of wave vectors that
    divides the mesh kpoints of the bands; the followers turn with functions of
    their own, and their moments are not held. radii (N,) the outer radii of the
    spheres, bohr; bands those kept of each spin, None the default; log(wave,
    irreducible, seconds) is called at each irreducible wave vector. A ValueError
    says what does not go."""
    gpu = loader.module()
    crystal = rpa.Crystal.of(ground, functional, cutoff, comm, kernels)
    cell, operations = crystal.arguments[0], crystal.operations
    positions = np.asarray(ground["positions"], dtype=float)
    owners = np.sort(np.concatenate([sites, followers])).astype(int)
    potential = crystal.arguments[9]
    kernel = Kernel(ground, functional, 0.5 * (potential[0] - potential[1]))
    turns = Turns.of(cell, crystal.grid, positions, owners, sites, radii, degrees)
    orbitals = None
    if ground["hubbard"]:
        crystal, strengths, orbitals = _with_orbitals(crystal, ground, owners)
    response = crystal.bands(kpoints)
    if orbitals is not None:
        left, right = (
            orbitals.pairs() if orbitals.owners else np.zeros((2, 1), np.int32)
        )
        response.calls.set_augmentation(np.zeros(0), strengths, left, right)
        orbitals = orbitals if orbitals.owners else None
    waves = [
        len(gpu.sphere(cell, k.tolist(), cutoff, list(crystal.grid))[0])
        for k in response.mesh.k[response.mesh.first]
    ]
    held = math.ceil(crystal.electrons / crystal.full / 2)
    if bands is None:
        bands = max(BANDS * held, FEWEST)
    keep = min(bands, min(waves))
    need = 16.0 * max(waves) * (
        2 * keep * len(waves) + 4 * max(waves)
    ) + 2e9  # fmt: skip
    memory = gpu.memory()
    free = memory["free"] + memory["reserved"] - memory["in_use"]
    if need > free:
        raise ValueError(
            f"{keep} bands of {2 * len(waves)} wave vectors take about {need / 1e9:.1f} "
            f"GB, and the GPU has {free / 1e9:.1f} GB: a smaller cell, encut or mesh, "
            "fewer bands, or a GPU with more memory"
        )
    energies = response.solve(keep)[:, :, :keep]
    f, _, level = rpa._occupied(
        energies,
        response.mesh.weights,
        crystal.electrons,
        crystal.full,
        smearing,
        sigma,
    )
    if (f[..., -1] > 1e-8).any():
        raise ValueError(f"the highest of the {keep} bands holds electrons: more bands")
    response.occupy(f)
    slopes = _slopes(energies, f, level, smearing, sigma)
    for spin in range(2):
        for i, row in enumerate(slopes[spin]):
            response.calls.set_slopes(
                spin * response.slots + i, np.ascontiguousarray(row)
            )
    operators = _Operators(turns, orbitals, kernel, positions, operations)
    wanted = rpa.Mesh.of(mesh, operations)
    ratio = np.asarray(kpoints, dtype=np.int64) // wanted.counts
    points = len(response.mesh.points)
    rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
    moments = turns.held(kernel.m)
    signs = np.sign(moments)
    at = [list(owners).index(a) for a in sites]
    rest = [list(owners).index(a) for a in followers]
    whole_turn = operators.whole()
    # the field of an owner as one, and its orbitals
    rigid = np.zeros((len(owners), operators.count))
    rigid[:, operators.each * len(owners) : operators.functions] = whole_turn[
        :, operators.each * len(owners) :
    ]
    rigid[:, operators.held :] = np.eye(len(owners))
    found_held, found_bare, error = [], [], 0.0
    # the bands hold products of up to twice their largest wave vector
    largest = min(reach * 4 * cutoff, ground["density_cutoff"])
    for number, q in enumerate(wanted.first):
        whole = wanted.points[q] * ratio
        index = int(np.ravel_multi_index(tuple(whole), tuple(response.mesh.counts)))
        wave = response.mesh.k[index]
        second, shift = response.mesh.moved(index)
        kept, first, star = energy_loss.group_of(
            wave, response.mesh, operations.rotations
        )
        mine = np.arange(rank, len(first), size)
        first, star = first[mine].astype(np.int32), star[mine].astype(float)
        miller = kernel.sphere(wave, largest)
        rows, of_pairs, overlap, alone = operators.at(wave, miller)
        response.calls.begin_transverse(
            miller, np.ascontiguousarray(rows), np.ascontiguousarray(of_pairs)
        )
        response.calls.add_transverse(first, second[first], shift[first], star / points)
        x = response.sum(np.ascontiguousarray(response.calls.transverse().T))
        x = operators.symmetrized(x, wave, kept)
        n = operators.functions
        h = x[:n, :n] - 0.5 * overlap
        inverse = _solved(h, x[: operators.held, : operators.held], n)
        sign = np.outer(signs, signs)
        found_held.append(0.25 * sign * np.outer(moments, moments) * inverse)
        if not whole.any():
            turn = whole_turn @ h @ whole_turn.T
            error = float(np.abs(2 * turn.sum(axis=1)).max())
        of_orbitals = rigid[:, :n] @ overlap @ rigid[:, :n].T
        turn = rigid @ x @ rigid.T - 0.5 * (alone + of_orbitals)
        if rest:
            across = turn[np.ix_(at, rest)]
            turn = turn[np.ix_(at, at)] - across @ np.linalg.solve(
                turn[np.ix_(rest, rest)], across.conj().T
            )
        else:
            turn = turn[np.ix_(at, at)]
        found_bare.append(-sign * turn)
        if log is not None:
            log(number + 1, len(wanted.first), wave)
    full = [
        _on_mesh(np.array(j), wanted, operations, positions, list(sites))
        for j in (found_held, found_bare)
    ]
    # the angular momentum that turns with a site: that of the atoms that follow
    # goes to the sites near them
    alone = turns if not rest else Turns.of(
        cell, crystal.grid, positions, np.asarray(sites), sites, radii, degrees
    )  # fmt: skip
    return Pairs(
        full[0][0], full[0][1], full[1][1], moments, alone.shared(kernel.m), error,
        len(wanted.first), keep, operators.functions,
    )  # fmt: skip


def _on_mesh(
    j: np.ndarray, mesh: rpa.Mesh, operations: symmetries.Symmetry,
    positions: np.ndarray, sites: list,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """The wave vectors of a mesh as the operations make them of the
    irreducible ones, (Q, 3), and the matrices (Q, S, S) of the sites there, from
    those of the irreducible ones."""
    waves = np.empty((len(mesh.points), 3))
    full = np.empty((len(mesh.points), *j.shape[1:]), dtype=complex)
    for i in range(len(waves)):
        index, sign = mesh.operation[i], mesh.sign[i]
        image = [sites.index(int(operations.atoms[index][a])) for a in sites]
        part = j[mesh.owner[i]][np.ix_(image, image)]
        full[i] = part if sign > 0 else part.conj()
        waves[i] = sign * (
            operations.rotations[index].T @ mesh.k[mesh.first[mesh.owner[i]]]
        )
    return waves, full


def bonds(
    j: np.ndarray, waves: np.ndarray, counts: np.ndarray, cell: np.ndarray,
    positions: np.ndarray,
) -> dict[str, np.ndarray]:  # fmt: skip
    """The pairs of sites at positions (S, 3), fractions, whose J(R) a mesh of
    counts wave vectors gives, from matrices j (K, Q, S, S): ``first`` and
    ``second`` (B,), ``cells`` (B, 3) the cell of the second, ``vectors`` (B, 3)
    from the first to the second, in the unit of cell, ``values`` (K, B) and
    ``inside`` (B,) bool, whether no other image is as near. A pair of the
    supercell of the mesh is given to its shortest images in equal parts; an
    atom with itself has none."""
    cells = np.indices(tuple(counts)).reshape(3, -1).T
    shifts = np.indices((5, 5, 5)).reshape(3, -1).T - 2
    images = (cells[:, None] + shifts * np.asarray(counts)).reshape(-1, 3)
    found: dict[str, list] = {
        k: [] for k in ("first", "second", "cells", "values", "inside")
    }
    for a, here in enumerate(positions):
        for b, there in enumerate(positions):
            lengths = np.linalg.norm((images + there - here) @ cell, axis=1)
            lengths = lengths.reshape(len(cells), -1)
            least = lengths.min(axis=1)
            near = lengths < least[:, None] * (1 + 1e-7) + 1e-7
            near[least < 1e-6] = False
            which, image = np.nonzero(near)
            number = near.sum(axis=1)[which]
            kept = images.reshape(len(cells), -1, 3)[which, image]
            phase = np.exp(-2j * math.pi * (waves @ (kept + there - here).T))
            found["first"].append(np.full(len(kept), a))
            found["second"].append(np.full(len(kept), b))
            found["cells"].append(kept)
            found["values"].append((j[:, :, a, b] @ phase).real / len(waves) / number)
            found["inside"].append(number == 1)
    out = {
        k: np.concatenate(v, axis=-1 if k == "values" else 0) for k, v in found.items()
    }
    out["vectors"] = (
        out["cells"] + positions[out["second"]] - positions[out["first"]]
    ) @ cell
    return out


def stars(
    found: dict[str, np.ndarray], positions: np.ndarray, sites: np.ndarray,
    operations: symmetries.Symmetry,
) -> np.ndarray:  # fmt: skip
    """(B,) of each bond the first that an operation of the crystal, or the other
    end, relates it to."""
    sites = list(sites)
    first, second, cells = found["first"], found["second"], found["cells"]
    where = {
        (int(a), int(b), *(int(x) for x in n)): i
        for i, (a, b, n) in enumerate(zip(first, second, cells))
    }
    owner = np.arange(len(first))
    x = cells + positions[second] - positions[first]
    for r, atoms in zip(operations.rotations, operations.atoms):
        image = np.array([sites.index(int(atoms[a])) for a in sites])
        a, b = image[first], image[second]
        n = np.rint(x @ r.T - positions[b] + positions[a]).astype(int)
        for i, key in enumerate(zip(a.tolist(), b.tolist(), n.tolist())):
            for other in (
                (key[0], key[1], *key[2]), (key[1], key[0], *(-v for v in key[2])),
            ):  # fmt: skip
                j = where.get(other)
                if j is not None:
                    low = min(owner[i], owner[j])
                    owner[i] = owner[j] = low
    while (owner[owner] != owner).any():
        owner = owner[owner]
    return owner
