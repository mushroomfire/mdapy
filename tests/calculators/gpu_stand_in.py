"""A stand-in for mdapy._cuda that computes on the processor with NumPy and
the kernels of mdapy._core: what calls the GPU module can be tested where
there is no GPU. tests/cuda compares the GPU itself with the processor. Its
noise is that of the device and of the processor, of the counter-based
generator by the index of each atom (core/philox.h); under MPI the steps and
the sums go through the first owned atoms, those of the process."""

import threading
import types

import numpy as np

from mdapy import _core, units
from mdapy.calculators import SpinHamiltonian
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.neighbor import NeighborList


class NotFinite(RuntimeError):
    pass


# what each atom carries from process to process, as the device packs it
_CARRIED = np.dtype([("x", "f8", 3), ("species", "i4"), ("image", "i4", 3),
                     ("mass", "f8"), ("id", "i8"), ("v", "f8", 3), ("f", "f8", 3)])  # fmt: skip


class Atoms:
    """The atoms, as mdapy._cuda.Atoms holds them, in NumPy arrays."""

    def __init__(self, n):
        if n < 0:
            raise ValueError("a number of atoms not negative")
        self.size = n
        self.species = self.x = self.v = self.masses = self.result = None
        self.each = False  # whether the virials are those of each atom
        self.m = n  # the atoms of the process, the first
        self.index = np.arange(n, dtype=np.int64)
        self.image = np.zeros((n, 3), dtype=np.int32)  # the boxes wrap moved them by

    def set_owned(self, owned):
        self.m = owned

    @property
    def owned(self):
        return self.m

    def set_ids(self, ids):
        self.index = np.array(ids, dtype=np.int64)

    def clear_ids(self):
        self.index = np.arange(self.size, dtype=np.int64)

    def set_species(self, species):
        self.species = np.array(species)

    def set_masses(self, masses):
        self.masses = np.array(masses)

    def set_positions(self, positions):
        self.x = np.array(positions)
        self.image = np.zeros((self.size, 3), dtype=np.int32)

    def set_velocities(self, velocities):
        self.v = np.array(velocities)

    def set_spins(self, directions, sizes, rates):
        self.spin = np.array(directions)
        self.spin_size, self.spin_rates = np.array(sizes), np.array(rates)

    def set_spin_terms(self, **terms):
        self.spin_terms = {k: v if v is None else np.array(v) for k, v in terms.items()}

    def spins(self):
        return self.spin.copy()

    def spin_sizes(self):
        return self.spin_size.copy()

    def spin_fields(self):
        return self.fields.copy()

    def positions(self):
        return self.x.copy()

    def images(self):  # the stand-in wraps only under MPI, at a build
        return self.image.copy()

    # -- a build of the bricks under MPI, rows the caller's order ------------

    def ids(self):
        return self.index.copy()

    def settle(self):
        pass

    def __renumbered(self, n, forces):
        self.size = self.m = n
        self.movable = self.prescribed = self.added = self.groups = None
        self.sites = self.constants = None
        self.result = (np.zeros(n), forces, np.zeros((n, 3, 3)))
        self.each = False

    def _keep(self, rows):
        forces = self.forces()[rows]
        self.x, self.v = self.x[rows], self.v[rows]
        self.species, self.masses = self.species[rows], self.masses[rows]
        self.index, self.image = self.index[rows], self.image[rows]
        self.__renumbered(len(rows), forces)

    @staticmethod
    def row_bytes():
        return _CARRIED.itemsize

    def _pack(self, rows):
        out = np.empty(len(rows), dtype=_CARRIED)
        out["x"], out["species"], out["image"] = (
            self.x[rows],
            self.species[rows],
            self.image[rows],
        )
        out["mass"], out["id"], out["v"] = (
            self.masses[rows],
            self.index[rows],
            self.v[rows],
        )
        out["f"] = self.forces()[rows]
        return out.view(np.uint8)

    def __appended(self, x, species, image, masses, ids, v, f):
        self.x = np.concatenate([self.x, x])
        self.species = np.concatenate([self.species, species])
        self.image = np.concatenate([self.image, image])
        self.masses = np.concatenate([self.masses, masses])
        self.index = np.concatenate([self.index, ids])
        self.v = np.concatenate([self.v, v])
        self.__renumbered(len(self.x), np.concatenate([self.forces(), f]))

    def _append(self, data):
        rows = np.asarray(data, dtype=np.uint8).view(_CARRIED)
        self.__appended(rows["x"], rows["species"], rows["image"], rows["mass"],
                        rows["id"], rows["v"], rows["f"])  # fmt: skip

    def _append_ghosts(self, positions, species, ids):
        n = len(positions)
        zeros = np.zeros((n, 3))
        self.__appended(np.array(positions), np.array(species), np.zeros((n, 3), np.int32),
                        np.zeros(n), np.array(ids), zeros, zeros)  # fmt: skip

    def wrap(self, h, lo, pbc):
        m = self.m
        s = (self.x[:m] - lo) @ np.linalg.inv(h)
        whole = np.where(np.array(pbc) & np.isfinite(s), np.floor(s), 0.0)
        self.x[:m] -= whole @ h
        self.image[:m] += whole.astype(np.int32)

    def _fractions(self, d, h, lo, begin, end):
        return ((self.x[begin:end] - lo) @ np.linalg.inv(h))[:, d]

    def truncate(self, count):
        self._keep(np.arange(count))

    def _steps(self, d, h, lo, cuts, at, periodic):
        s = self._fractions(d, h, lo, 0, self.size)
        counts = len(cuts) - 1
        brick = np.searchsorted(cuts, np.nan_to_num(s, nan=0.0), side="right") - 1
        step = np.clip(brick, 0, counts - 1).astype(np.int64) - at
        if periodic:
            half = counts // 2
            step = (step + half) % counts - half
        step = np.clip(step, -100, 100).astype(np.int8)
        step[~np.isfinite(s)] = 127
        return step

    def velocities(self):
        return self.v.copy()

    def forces(self):
        if self.result is None:  # zero on a new device, as there
            return np.zeros((self.size, 3))
        return self.result[1]

    def set_forces(self, forces):
        if self.result is None:
            self.result = (np.zeros(self.size), None, np.zeros((self.size, 3, 3)))
        energies, _, virials = self.result
        self.result = (energies, np.array(forces, dtype=float), virials)

    def energies(self):
        return self.result[0]

    def virials(self):
        self.__of_each("no virials of the atoms were computed")
        return self.result[2]

    def __of_each(self, message):
        """As the device, for every potential: after the total alone was asked
        for, nobody may read the virials of the atoms."""
        if not self.each:
            raise RuntimeError(message)

    def total_energy(self):
        return float(self.result[0][: self.m].sum())

    def total_virial(self):
        return self.result[2][: self.m].sum(axis=0)

    # -- atoms that come and go ----------------------------------------------

    layout = 0

    def chosen(self, which, normal, offset, reach=0.0):
        past = self.x @ normal - offset
        rows = np.flatnonzero(
            (past > 0) & (self.v @ normal > 0) if which == 0 else np.abs(past) < reach
        )
        return np.column_stack([self.x[rows], self.v[rows], rows.astype(float)])

    def __each(self, change):
        """change(values, fill of new atoms) of what each atom keeps."""
        for name, fill in (("x", None), ("species", None), ("masses", None), ("v", None),
                           ("index", None), ("image", 0), ("movable", True),
                           ("prescribed", 0.0), ("added", 0.0), ("groups", None)):  # fmt: skip
            if getattr(self, name) is not None:
                setattr(self, name, change(name, getattr(self, name), fill))
        self.size = self.m = len(self.x)
        self.result = None
        self.layout += 1

    def erase(self, gone):
        assert gone.dtype == np.int32 and (np.diff(gone) > 0).all()
        self.__each(lambda name, values, fill: np.delete(values, gone, axis=0))

    def insert(self, positions, velocities, masses, species, first, groups):
        count = len(positions)
        new = {"x": positions, "v": velocities, "masses": masses, "species": species,
               "index": np.arange(first, first + count),
               "groups": np.full(count, groups, dtype=np.int32)}  # fmt: skip

        def longer(name, values, fill):
            more = new.get(name)
            if more is None:
                more = np.full((count, *values.shape[1:]), fill, dtype=values.dtype)
            return np.concatenate([values, more])

        self.__each(longer)

    def kick(self, c):
        m = self.m
        self.v[:m] += c * self.result[1][:m] / self.masses[:m, None]

    def drift(self, dt):
        m = self.m
        self.x[:m] += dt * self.v[:m]

    def kick_drift(self, c, dt):
        self.kick(c)
        self.drift(dt)

    def indent(self, kind, axis, sign, k, radius, at, h, pbc):
        from mdapy.simulation._integrator import _indented

        where = at[0] if kind == 2 else np.asarray(at)
        push, energy, on = _indented(
            self.x[: self.m], np.asarray(h), pbc, (kind, axis, sign, k, radius), where
        )
        energies, forces, virials = self.result
        forces = np.array(forces)
        forces[: self.m] += push
        self.result = (energies, forces, virials)
        return np.array([energy, *on])

    def speed_squares(self):
        v = self.v[: self.m]
        return float((v * v).sum())

    def step_limit(self, distance, ftm2v):
        from mdapy.simulation._integrator import _FTM2V, _step_limit

        assert ftm2v == _FTM2V
        m = self.m
        return _step_limit(self.v[:m], self.result[1][:m], self.masses[:m], distance)

    def msst_kick(self, half, base, axial, axis, trial, ftm2v):
        n = self.m
        m = self.masses[:n, None]
        c = self.result[1][:n] * ftm2v / m
        d = np.repeat(base / m, 3, axis=1)
        d[:, axis] -= axial
        v = self.v[:n]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            e = np.exp(d * half)
            exact = e * (c + d * v - c / e) / d
        small = v + (c + d * v) * half + 0.5 * (d * d * v + c * d) * half * half
        new = np.where(np.abs(half * d) > 1.0e-06, exact, small)
        if not trial:
            self.v[:n] = new
        return float((new * new).sum())

    def reflect(self, normal, offset, speed):
        m = self.m
        x, v = self.x[:m], self.v[:m]
        depth = x @ normal - offset
        past = depth < 0.0
        x[past] -= 2.0 * depth[past, None] * normal
        v[past] += 2.0 * (speed - v[past] @ normal)[:, None] * normal

    def scale(self, fx, fy, fz):
        self.v[: self.m] *= np.array([fx, fy, fz])

    def shear(self, half, yz, xz, xy):
        v = self.v[: self.m]
        v[:, 0] -= half * (v[:, 1] * xy + v[:, 2] * xz)
        v[:, 1] -= half * v[:, 2] * yz

    def remap(self, old_lo, old_inverse, lo, h):
        m = self.m
        self.x[:m] = lo + np.einsum(
            "ij,jk->ik", np.einsum("ij,jk->ik", self.x[:m] - old_lo, old_inverse), h
        )

    def __noise(self, c2, kt, seed, counter):
        m = self.m
        g = _core.core.normals(self.index[:m], seed, 0, counter)
        return c2 * np.sqrt(kt / self.masses[:m])[:, None] * g

    def langevin(self, c1, c2, kt, seed, counter, keep=False):
        m = self.m
        noise = self.__noise(c2, kt, seed, counter)
        if keep:  # less the velocity of the center of mass that it gives
            noise -= self.masses[:m] @ noise / self.masses[:m].sum()
        self.v[:m] = c1 * self.v[:m] + noise

    def draw_noise(self, c2, kt, seed, counter):
        self.noise = self.__noise(c2, kt, seed, counter)
        masses = self.masses[: self.m]
        return np.append(masses @ self.noise, masses.sum())

    def keep_noise(self, c1, center):
        m = self.m
        self.v[:m] = c1 * self.v[:m] + self.noise - center

    stash = sites = constants = None

    def stash_forces(self):
        self.stash = self.result[1].copy()

    def mix_forces(self, weight, other):
        energies, forces, virials = self.result
        mixed = (
            (1 - weight) * self.stash + weight * forces
            if other
            else (1 - weight) * forces
        )
        self.result = (energies, mixed, virials)

    def set_springs(self, sites, constants):
        self.sites, self.constants = np.array(sites), np.array(constants)

    def clear_springs(self):
        self.sites = self.constants = None

    def springs(self, h):
        d = self.x - self.sites  # the stand-in never wraps
        energies = 0.5 * self.constants * (d * d).sum(axis=1)
        self.result = (energies, -self.constants[:, None] * d, self.result[2])
        return float(energies[: self.m].sum())

    def push(self, field):
        self.__of_each("the field needs the virials of each atom")
        self.pushes = np.einsum("a,iab->ib", field, self.result[2][: self.m])
        return self.pushes.sum(axis=0)

    def pushed(self, mean):
        energies, forces, virials = self.result
        forces = np.array(forces)
        forces[: self.m] += self.pushes - mean
        self.result = (energies, forces, virials)

    def drive(self, field):
        self.pushed(self.push(field) / self.m)

    def heat_flux(self):
        self.__of_each("the heat flux needs the virials of each atom")
        m = self.m
        return np.einsum("iab,ib->a", self.result[2][:m], self.v[:m])

    def __energies_with(self, v, mvv2e):
        m = self.m
        return self.result[0][:m] + 0.5 * self.masses[:m] * (v * v).sum(axis=1) * mvv2e

    def carried(self, kick, mvv2e):
        m = self.m
        ahead = self.v[:m] + kick * self.result[1][:m] / self.masses[:m, None]
        self.energies_carried = self.__energies_with(ahead, mvv2e)
        return float(self.energies_carried.sum())

    def convected(self, field, mean):
        energies, forces, virials = self.result
        forces = np.array(forces)
        forces[: self.m] += np.outer(self.energies_carried - mean, field)
        self.result = (energies, forces, virials)

    def convect(self, field, kick, mvv2e):
        self.convected(field, self.carried(kick, mvv2e) / self.m)

    def energy_flux(self, mvv2e):
        v = self.v[: self.m]
        return self.__energies_with(v, mvv2e) @ v

    def kinetic(self):
        m = self.m
        return np.einsum("i,ij,ik->jk", self.masses[:m], self.v[:m], self.v[:m])

    movable = rotation = prescribed = added = groups = None

    def set_movable(self, movable, rotation):
        self.movable, self.rotation = np.array(movable), np.array(rotation)

    def clear_movable(self):
        self.movable = None

    def __restricted(self, vectors):
        """Those of the first atoms, of the process."""
        if self.movable is None:
            return vectors
        r = self.rotation
        return ((vectors @ r.T) * self.movable[: len(vectors)]) @ r

    def restrict_forces(self):
        e, f, w = self.result
        f = np.array(f)
        f[: self.m] = self.__restricted(f[: self.m])
        self.result = (e, f, w)

    def restrict_velocities(self):
        m = self.m
        self.v[:m] = self.__restricted(self.v[:m])
        if self.prescribed is not None:
            self.v[:m] = self.v[:m] + self.prescribed[:m]

    def set_prescribed(self, velocities):
        self.prescribed = np.array(velocities)

    def clear_prescribed(self):
        self.prescribed = None

    def set_added(self, forces):
        self.added = np.array(forces)

    def clear_added(self):
        self.added = None

    def add_forces(self):
        if self.added is not None:
            e, f, w = self.result
            self.result = (e, f + self.added, w)

    def set_groups(self, bits):
        self.groups = np.array(bits)

    def clear_groups(self):
        self.groups = None

    def group_forces(self, count):
        f, groups = self.result[1][: self.m], self.groups[: self.m]
        return np.array([f[(groups >> g) & 1 == 1].sum(axis=0) for g in range(count)])

    def kinetic_free(self):
        m = self.m
        v = self.__restricted(self.v[:m])
        return float(np.einsum("i,ij,ij->", self.masses[:m], v, v))

    def bath(self, bit, c1, c2, kt, seed, counter):
        n = self.m
        v = self.v[:n]
        mask = (self.groups[:n] >> bit) & 1 == 1
        g = np.zeros_like(v)
        g[mask] = _core.core.normals(self.index[:n][mask], seed, 1, counter)
        g = self.__restricted(g)
        m = self.masses[:n][mask]
        before = np.einsum("i,ij,ij->", m, v[mask], v[mask])
        v[mask] = c1 * v[mask] + c2 * np.sqrt(kt / m)[:, None] * g[mask]
        return 0.5 * float(np.einsum("i,ij,ij->", m, v[mask], v[mask]) - before)

    def cell_counts(self, bit, lo, step, cells):
        x = self.x[: self.m]
        if bit >= 0:
            x = x[(self.groups[: self.m] >> bit) & 1 == 1]
        cell = _cells(x, lo, step, cells)
        return np.bincount(cell, minlength=int(np.prod(cells))).astype(float)

    def __biased(self, bit, rotation):
        """The axes of the system along which each atom takes part in force-bias
        Monte Carlo, and the rotation, which that of movable must be."""
        axes = np.ones((self.m, 3), dtype=bool)
        if bit >= 0:
            axes &= ((self.groups[: self.m] >> bit) & 1 == 1)[:, None]
        if self.movable is not None:
            assert (self.rotation == rotation).all()
            axes &= self.movable[: self.m]
        return axes

    def force_bias(self, bit, rotation, most, lightest, kt, seed, draw):
        m = self.m
        x = np.array(self.x[:m], dtype=float, order="C")
        _core.core.force_bias(
            x, np.ascontiguousarray(self.result[1][:m]), self.masses[:m],
            self.__biased(bit, rotation), self.index[:m], rotation, most, lightest, kt,
            seed, draw,
        )  # fmt: skip
        self.x[:m] = x

    def force_bias_squares(self, bit, rotation, most, lightest):
        m = self.m
        f = (self.result[1][:m] @ rotation.T) * self.__biased(bit, rotation)
        reach = most * (lightest / self.masses[:m]) ** 0.25
        return float(((f * reach[:, None]) ** 2).sum())

    def electron_bath(self, bit, c1, c2, kt, lo, step, cells, seed, counter):
        n = self.m
        v = self.v[:n]
        mask = np.ones(n, dtype=bool) if bit < 0 else (self.groups[:n] >> bit) & 1 == 1
        g = np.zeros_like(v)
        g[mask] = _core.core.normals(self.index[:n][mask], seed, 4, counter)
        g = self.__restricted(g)
        m = self.masses[:n][mask]
        cell = _cells(self.x[:n][mask], lo, step, cells)
        before = np.einsum("ij,ij->i", v[mask], v[mask])
        v[mask] = (
            c1[cell][:, None] * v[mask]
            + (c2[cell] * np.sqrt(kt[cell] / m))[:, None] * g[mask]
        )
        gained = 0.5 * m * (np.einsum("ij,ij->i", v[mask], v[mask]) - before)
        return np.bincount(cell, weights=_fixed(gained), minlength=int(np.prod(cells)))


def _cells(x, lo, step, cells):
    """The flat index of the cell of each position, as the device's."""
    s = np.floor((x - lo) / step).astype(np.int64) % np.array(cells)
    return (s[:, 0] * cells[1] + s[:, 1]) * cells[2] + s[:, 2]


def _fixed(values):
    """Values rounded to the fixed point of the device's sums, 2^-32."""
    return np.round(np.asarray(values) * 2.0**32) / 2.0**32


class Neighbors:
    def __init__(self, cutoff, skin):
        self.cutoff, self.skin = cutoff, skin
        self.built = None  # the positions and the box of the last build
        # the builds the device would have made: when the atoms moved half
        # the skin since the last, or the box changed
        self.builds = 0
        self.__counted = None

    def update(self, atoms, h, lo, pbc):
        last = self.__counted
        if (
            last is None
            or len(last[0]) != atoms.size
            or last[2] != atoms.layout
            or not np.array_equal(last[1], h)
            or 2.0 * np.sqrt(((atoms.x - last[0]) ** 2).sum(axis=1).max()) > self.skin
        ):
            self.builds += 1
            self.__counted = (atoms.x.copy(), np.array(h), atoms.layout)
        self.build(atoms, h, lo, pbc)
        return True

    def stale(self, atoms, h, lo, pbc, ghosts=0.0):
        m = atoms.m
        if not np.isfinite(atoms.x[:m]).all():
            raise NotFinite("the positions are not finite")
        self.__check(h, pbc)
        if self.built is None or len(self.built[0]) != atoms.size:
            return True
        x, before, old_lo = self.built
        strain = np.linalg.inv(before) @ h
        moved = atoms.x[:m] - lo - np.einsum("ij,jk->ik", x[:m] - old_lo, strain)
        farthest = np.sqrt((moved**2).sum(axis=1).max(initial=0.0))
        reach = max(self.cutoff + self.skin, ghosts)
        return bool(
            2.0 * farthest + reach * np.linalg.norm(strain - np.eye(3)) > self.skin
        )

    def __check(self, h, pbc):
        thick = np.abs(np.linalg.det(h)) / np.linalg.norm(
            np.cross(h[[1, 2, 0]], h[[2, 0, 1]]), axis=1
        )
        if (np.array(pbc) & (thick <= self.cutoff + self.skin)).any():
            raise ValueError(
                "the box is too thin: thicker than the cutoff and the skin"
            )

    def build(self, atoms, h, lo, pbc):
        if not np.isfinite(atoms.x).all():
            raise NotFinite("the positions are not finite")
        self.__check(h, pbc)
        # the positions, the box and its origin of the last build
        self.built = atoms.x.copy(), np.array(h), np.array(lo)


class Supercell:
    """The copies of the atoms of a thin box, one box after the other, in the
    order of the caller."""

    def __init__(self, n, copies, cutoff, skin):
        self.size, self.copies = n, copies
        self.count = int(np.prod(copies))
        self.atoms = Atoms(n * self.count)
        self.neighbors = Neighbors(cutoff, skin)

    def update(self, atoms, h, lo, pbc):
        assert atoms.size == self.size
        shifts = np.indices(self.copies).reshape(3, -1).T @ h
        self.atoms.x = (shifts[:, None] + atoms.x).reshape(-1, 3)
        self.set_species(atoms)
        self.set_moments(atoms)
        return self.neighbors.update(
            self.atoms, np.array(self.copies)[:, None] * h, lo, pbc
        )

    def set_species(self, atoms):
        self.atoms.species = np.tile(atoms.species, self.count)

    def set_moments(self, atoms):
        if hasattr(atoms, "spin"):
            self.atoms.set_spins(np.tile(atoms.spin, (self.count, 1)),
                                 np.tile(atoms.spin_size, self.count),
                                 np.tile(atoms.spin_rates, self.count))  # fmt: skip
        if getattr(atoms, "spin_terms", None) is not None:
            # the bonds between the atoms of each copy, as all copies turn alike
            given, c, n = atoms.spin_terms, self.count, self.size
            terms = {"anisotropy": np.tile(given["anisotropy"], c),
                     "axes": np.tile(given["axes"], (c, 1)),
                     "table": given["table"]} | dict.fromkeys(
                         ("offsets", "neighbors", "couplings", "kinds"))  # fmt: skip
            if given["offsets"] is not None:
                pairs = given["offsets"][-1]
                terms["offsets"] = np.concatenate(
                    [[0], *(given["offsets"][1:] + k * pairs for k in range(c))]
                )
                terms["neighbors"] = np.concatenate(
                    [given["neighbors"] + k * n for k in range(c)]
                ).astype(given["neighbors"].dtype)
                terms["couplings"] = np.tile(given["couplings"], c)
                if given["kinds"] is not None:
                    terms["kinds"] = np.tile(given["kinds"], c)
            self.atoms.set_spin_terms(**terms)

    def __mean(self, values):
        if values is None:
            return None
        return values.reshape(self.count, self.size, *values.shape[1:]).mean(axis=0)

    def fold(self, atoms):
        atoms.result = tuple(self.__mean(v) for v in self.atoms.result)
        atoms.each = self.atoms.each

    def fold_fields(self, atoms):
        atoms.fields = self.__mean(self.atoms.fields)


# a ghost, as the stand-in sends it
_GHOST = np.dtype([("x", "f8", 3), ("species", "f8"), ("id", "i8")])


class Exchange:
    """What the processes pass to each other, as the device's Exchange: the
    stand-in keeps its atoms in the caller's order, and its views are its
    arrays, of the host, with the device as without."""

    def __init__(self):
        self.device = False
        self.__slots = []  # each message: its rows, first ghost, ghosts, memory
        self.__step = None
        self.__arrived = [None, None]

    def set_device(self, device):
        self.device = bool(device)

    def clear(self):
        self.__slots = []

    @property
    def messages(self):
        return len(self.__slots)

    @staticmethod
    def ghost_bytes():
        return _GHOST.itemsize

    # -- a build -----------------------------------------------------------

    def leaving(self, atoms, d, h, lo, cuts, at, periodic):
        step = atoms._steps(d, h, lo, cuts, at, periodic)
        worst = 127 if (step == 127).any() else int(np.abs(step).max(initial=0))
        # a brick towards their own on each pass
        self.__step = np.where(step == 127, step, np.sign(step)).astype(np.int8)
        return int((step < 0).sum()), int(((step > 0) & (step != 127)).sum()), worst

    def pack_leaving(self, atoms, side):
        return atoms._pack(np.flatnonzero(self.__step == 2 * side - 1))

    def receive_arriving(self, side, count):
        self.__arrived[side] = np.empty(count * _CARRIED.itemsize, np.uint8)
        return self.__arrived[side]

    def migrate(self, atoms):
        atoms._keep(np.flatnonzero(self.__step == 0))
        for side in (0, 1):
            atoms._append(self.__arrived[side])
        self.__arrived = [None, None]

    def border(self, atoms, d, h, lo, low, high, begin, end, none, shift):
        t = atoms._fractions(d, h, lo, begin, end)
        rows = begin + np.flatnonzero((t >= low) & (t < high))
        if none:
            rows = rows[:0]
        out = np.empty(len(rows), dtype=_GHOST)
        out["x"], out["species"], out["id"] = (
            atoms.x[rows] + shift,
            atoms.species[rows],
            atoms.index[rows],
        )
        self.__slots.append({"rows": rows, "start": 0, "count": 0,
                             "out": out.view(np.uint8), "in": None})  # fmt: skip
        return len(rows)

    def border_out(self, k):
        return self.__slots[k]["out"]

    def border_in(self, k, count):
        slot = self.__slots[k]
        slot["count"], slot["in"] = count, np.empty(count * _GHOST.itemsize, np.uint8)
        return slot["in"]

    def append_border(self, atoms, k):
        slot = self.__slots[k]
        got = slot["in"].view(_GHOST)
        slot["start"] = atoms.size
        atoms._append_ghosts(got["x"], got["species"].astype(np.int32), got["id"])

    def place(self, atoms):
        pass  # the rows stay the caller's

    # -- each step ---------------------------------------------------------

    def sent(self, k):
        return len(self.__slots[k]["rows"])

    def received(self, k):
        return self.__slots[k]["count"]

    def __ghosts(self, k):
        slot = self.__slots[k]
        return slice(slot["start"], slot["start"] + slot["count"])

    def pack_positions(self, atoms, k, shift):
        return atoms.x[self.__slots[k]["rows"]] + shift

    def receive_positions(self, k):
        self.__slots[k]["in"] = np.empty((self.received(k), 3))
        return self.__slots[k]["in"]

    def unpack_positions(self, atoms, k):
        atoms.x[self.__ghosts(k)] = self.__slots[k]["in"]

    def pack_forces(self, atoms, k):
        return atoms.result[1][self.__ghosts(k)].copy()

    def receive_forces(self, k):
        self.__slots[k]["in"] = np.empty((self.sent(k), 3))
        return self.__slots[k]["in"]

    def add_forces(self, atoms, k):
        atoms.result[1][self.__slots[k]["rows"]] += self.__slots[k]["in"]

    def pack_virials(self, atoms, k):
        return atoms.result[2][self.__ghosts(k)].copy()

    def receive_virials(self, k):
        self.__slots[k]["in"] = np.empty((self.sent(k), 3, 3))
        return self.__slots[k]["in"]

    def add_virials(self, atoms, k):
        atoms.result[2][self.__slots[k]["rows"]] += self.__slots[k]["in"]

    def __ends(self, move, k):
        """The rows a move sends of message k, and those it brings."""
        rows, ghosts = self.__slots[k]["rows"], self.__ghosts(k)
        return (ghosts, rows) if move.reverse else (rows, ghosts)

    def pack_move(self, move, k):
        out = move.values[self.__ends(move, k)[0]]
        return np.array(out, np.float32 if move.single else np.float64)

    def receive_move(self, move, k):
        count = self.sent(k) if move.reverse else self.received(k)
        dtype = np.float32 if move.single else np.float64
        self.__slots[k]["in"] = np.empty((count, move.width), dtype)
        return self.__slots[k]["in"]

    def unpack_move(self, move, k):
        rows, values = self.__ends(move, k)[1], self.__slots[k]["in"]
        if move.reverse:
            move.values[rows] += values
        else:
            move.values[rows] = values


class Move:
    """What the processes exchange between two stages: (atoms, width) values
    sent to the ghosts, or in reverse those of the ghosts added to their
    atoms."""

    def __init__(self, values, width, reverse=False, single=False):
        self.values, self.width = values, width
        self.reverse, self.single = reverse, single


class Stopping:
    """Electronic stopping: atom by atom, as the kernel of the device."""

    def __init__(self, energies, values):
        self.energies, self.values = np.array(energies), np.array(values)

    def apply(self, atoms, neighbors, h, lo, pbc, least, needed, cutoff, bit, mvv2e,
              electrons=None, supercell=None):  # fmt: skip
        # of a supercell, the first copy
        x = atoms.x if supercell is None else supercell.atoms.x
        system = System(x, Box(h, origin=lo, pbc=pbc))
        losses = None if electrons is None else np.zeros(int(np.prod(electrons[2])))
        nl = NeighborList.build(system, cutoff)
        energies, forces, virials = atoms.result
        forces = np.array(forces)
        power = beyond = 0.0
        table = self.energies
        for i in range(atoms.m):
            if bit >= 0 and not (atoms.groups[i] >> bit) & 1:
                continue
            v = atoms.v[i]
            e = 0.5 * mvv2e * atoms.masses[i] * float(v @ v)
            if e < least or e < table[0] or nl.counts[i] < needed:
                continue
            beyond += e > table[-1]
            up = min(max(int(np.searchsorted(table, e)), 1), len(table) - 1)
            low, high = self.values[atoms.species[i], [up - 1, up]]
            drag = low + (high - low) * (e - table[up - 1]) / (
                table[up] - table[up - 1]
            )
            speed = float(np.sqrt(v @ v))
            forces[i] -= drag * v / speed
            power += drag * speed
            if losses is not None:
                losses[_cells(atoms.x[i : i + 1], *electrons)[0]] += _fixed(
                    drag * speed
                )
        atoms.result = (energies, forces, virials)
        if losses is not None:
            return np.array([power, beyond]), losses
        return np.array([power, beyond])


class Potential:
    """A potential of the stand-in: the kernels of the processor. thin: it
    computes the atoms of a process alone from ghosts within its cutoff;
    staged, EAM in two stages, the slopes of the embedding functions sent to
    the ghosts between them, by the kernels of EAM on many processes;
    reverse, the many-body potentials whose terms are those of the atoms of
    the process, the forces on the ghosts sent back."""

    def __init__(self, made, compute, thin=False, staged=False, reverse=False,
                 gathered=False):  # fmt: skip
        self.native, self.compute_native = made, compute
        self.asked = []
        self.thin, self.reverse, self.gathered = thin or reverse, reverse, gathered
        self.stages = 2 if staged else 1
        # what a stage leaves for the next, of each process: the threads that
        # stand in for processes share the potential, the device's are their own
        self.__here = threading.local()

    @property
    def values(self):
        return self.__here.values

    @values.setter
    def values(self, values):
        self.__here.values = values

    @property
    def embedding(self):
        return self.__here.embedding

    @embedding.setter
    def embedding(self, embedding):
        self.__here.embedding = embedding

    def moves(self, stage, atomic):
        if self.stages == 1 or stage != 0:
            return []
        # none before the first stage: what the moves are is asked then
        return [Move(getattr(self.__here, "values", None), 1)]

    def compute_stage(self, stage, atoms, neighbors, h, lo, pbc, energy, virial, heat):
        if self.stages == 1:
            centers = atoms.m if self.reverse else None
            if heat:
                self.compute_heat(atoms, neighbors, h, lo, pbc, centers)
            else:
                self.compute(atoms, neighbors, h, lo, pbc, energy, virial, False,
                             centers=centers)  # fmt: skip
            return
        system = System(atoms.x, Box(h, origin=lo, pbc=pbc))
        nl = NeighborList.build(system, neighbors.cutoff)
        arrays = (atoms.species, np.ascontiguousarray(atoms.x), np.ascontiguousarray(h),
                  nl.offsets, nl.j, nl.shifts)  # fmt: skip
        native = _core.calculators
        if stage == 0:
            self.embedding, slopes = native.eam_densities(self.native, *arrays, atoms.m)
            self.values = np.zeros((atoms.size, 1))
            self.values[: atoms.m, 0] = slopes
        else:
            parts = native.eam_forces(
                self.native,
                *arrays,
                self.values[:, 0].copy(),
                self.embedding,
                virial or heat,
                heat,
            )

            def rows(values, shape):  # of the atoms of the process, then the ghosts
                out = np.zeros((atoms.size, *shape))
                if values is not None:
                    out[: len(values)] = values
                return out

            atoms.each = heat
            atoms.result = (rows(parts[0], ()), rows(parts[1], (3,)),
                            rows(parts[2], (3, 3)))  # fmt: skip

    def compute(self, atoms, neighbors, h, lo, pbc, energy, virial, atomic, heat=False,
                centers=None):  # fmt: skip
        """centers: the first atoms alone the centres of the terms, as under
        MPI."""
        self.asked.append((energy, virial, atomic))
        atoms.each = atomic  # with heat too
        system = System(atoms.x, Box(h, origin=lo, pbc=pbc))
        nl = NeighborList.build(system, neighbors.cutoff)
        # the kernels of three-body terms take heat, the others need none
        extra = (heat,) if heat else ()
        options = {} if centers is None else {"centers": centers}
        atoms.result = self.compute_native(
            self.native, atoms.species, np.ascontiguousarray(atoms.x), h,
            nl.offsets, nl.j, nl.shifts, None, None, *extra, **options,
        )  # fmt: skip
        if centers and not heat and not self.gathered:
            # the device keeps the terms of a centre with it: the shares the
            # processor gave the ghosts are the process's, its totals the same
            energies, forces, virials = atoms.result
            energies[0] += energies[centers:].sum()
            virials[0] += virials[centers:].sum(axis=0)
            energies[centers:], virials[centers:] = 0.0, 0.0

    def compute_heat(self, atoms, neighbors, h, lo, pbc, centers=None):
        """The energies and virials of the heat flux: those of the kernels
        with heat for EAM and the three-body terms, as the device's
        compute_heat."""
        heat = self.compute_native in (
            _core.calculators.compute_stillinger_weber,
            _core.calculators.compute_tersoff,
            _core.calculators.compute_eam,
        )
        self.compute(atoms, neighbors, h, lo, pbc, True, True, True, heat, centers)

    def release_kept(self):
        pass

    def check(self):
        """The processor records no errors to report later."""


class MagneticMirap(Potential):
    """A magnetic MIRAP model, of the moments the atoms hold."""

    magnetic = True

    def __init__(self, made):
        super().__init__(made, self.__native)

    def __run(self, atoms, h, offsets, j, shifts):
        moments = np.ascontiguousarray(atoms.spin * atoms.spin_size[:, None])
        return _core.calculators.compute_mirap(
            self.native, atoms.species, np.ascontiguousarray(atoms.x), h, offsets, j,
            shifts, True, None, None, None, moments,
        )  # fmt: skip

    def __native(self, made, species, x, h, offsets, j, shifts, progress, cancel):
        return self.__run(self.__atoms, h, offsets, j, shifts)[:3]

    def compute(self, atoms, *arguments, **options):
        self.__atoms = atoms
        super().compute(atoms, *arguments, **options)

    def fields(self, atoms, neighbors, h, lo, pbc):
        system = System(atoms.x, Box(h, origin=lo, pbc=pbc))
        nl = NeighborList.build(system, neighbors.cutoff)
        fields = self.__run(atoms, h, nl.offsets, nl.j, nl.shifts)[3]
        atoms.fields = np.where(atoms.spin_rates[:, None] > 0, fields, 0.0)


class OwnPairs(Potential):
    """A potential that finds its pairs itself, D3: within its reach,
    whatever the list of the device, which only sorts the atoms."""

    cutoff = 0.0

    def __init__(self, made, compute, reach):
        super().__init__(made, compute)
        self.reach = reach

    def compute(self, atoms, neighbors, h, lo, pbc, energy, virial, atomic, heat=False):
        self.asked.append((energy, virial, atomic))
        atoms.each = atomic  # with heat too
        system = System(atoms.x, Box(h, origin=lo, pbc=pbc))
        nl = NeighborList.build(system, self.reach)
        atoms.result = self.compute_native(
            self.native, atoms.species, np.ascontiguousarray(atoms.x), h,
            nl.offsets, nl.j, nl.shifts,
        )  # fmt: skip

    def compute_heat(self, atoms, neighbors, h, lo, pbc):
        self.compute(atoms, neighbors, h, lo, pbc, True, True, True)


class Scattering(Potential):
    """Measured scattering of the tables given to the device, by the kernels of
    the processor, for the species there are."""

    cutoff = 0.0

    def __init__(self, elements, kernel, weights, curves, cutoff, each, precision):
        self.asked, self.reach, self.each = [], cutoff, each
        self.elements, self.kernel, self.weights = elements, kernel, weights
        self.curves = [_core.calculators.ScatteringCurve(*c) for c in curves]

    def sums(self):
        return self.by_pairs

    def compute(self, atoms, neighbors, h, lo, pbc, energy, virial, atomic, heat=False):
        native, n = _core.calculators, atoms.size
        self.asked.append((energy, virial, atomic))
        present, kinds = np.unique(atoms.species, return_inverse=True)
        each = np.ascontiguousarray(self.weights[:, present])
        if np.isnan(each).any():
            raise InvalidParameter("no weight of an element")
        weights = native.scattering_pair_weights(
            each, np.bincount(kinds).astype(np.int64)
        )
        pairs = native.scattering_pairs(
            np.ascontiguousarray(atoms.x), kinds.astype(np.int32), len(present), h, lo,
            self.reach, self.kernel.shape[1] - 3,
        )  # fmt: skip
        counts, unit = pairs.histogram()
        self.by_pairs = native.project(self.kernel, weights, counts * unit)
        volume = abs(np.linalg.det(h))
        u, uniform, by_q = native.scattering_energy(
            self.curves, self.by_pairs, n / volume, self.each * n
        )
        forces, w = pairs.forces(native.project_back(self.kernel, weights, by_q), n)
        atoms.each = False
        w = (w + uniform * np.eye(3)) / n
        atoms.result = np.full(n, u / n), forces, np.broadcast_to(w, (n, 3, 3))


class SpinModel:
    """The magnetic moments of the stand-in: the SpinHamiltonian of the
    processor on the moments the atoms hold, and the sweeps of the processor
    in the order given."""

    thin, reverse, gathered, stages, species = False, False, False, 1, 1

    def __init__(self, a, b, d, distances, couplings, cutoff, offset, anisotropy, axis,
                 field, landau, by_distance, of_atoms):  # fmt: skip
        exchange = (distances, couplings) if len(distances) else (a, b, d)
        if not by_distance:
            exchange = (0.0, 0.0, 1.0)
        self.of_atoms, self.offset = of_atoms, offset
        self.model = SpinHamiltonian(
            exchange, cutoff, offset=bool(offset), anisotropy=anisotropy, axis=axis,
            field=np.asarray(field) / units.BOHR_MAGNETON, landau=landau,
        )  # fmt: skip
        self.cutoff = cutoff
        self.order = self.built = None

    def moves(self, stage, atomic):
        return []

    def __system(self, atoms, h, lo, pbc):
        system = System(atoms.x, Box(h, origin=lo, pbc=pbc))
        return system.with_columns(magmoms=atoms.spin * atoms.spin_size[:, None])

    def __terms(self, atoms, system):
        """Those of the exchange by distance, and those the atoms have."""
        t = self.model._spin_terms(system, None)
        if not self.of_atoms:
            return t
        own, n = atoms.spin_terms, atoms.size
        t = t._replace(anisotropy=own["anisotropy"], axis=own["axes"])
        if own["offsets"] is None:
            return t
        rows = [(t.offsets, t.j, t.couplings, np.zeros(len(t.j), dtype=np.int32))]
        rows.append((own["offsets"], own["neighbors"], own["couplings"], own["kinds"]))
        i = np.concatenate([np.repeat(np.arange(n), np.diff(r[0])) for r in rows])
        by = np.argsort(i, kind="stable")
        merged = {
            "offsets": rows[0][0] + rows[1][0],
            "j": np.concatenate([r[1] for r in rows])[by].astype(t.j.dtype),
            "couplings": np.concatenate([r[2] for r in rows])[by],
        }
        if own["kinds"] is not None:
            merged["kinds"] = np.concatenate([r[3] for r in rows])[by]
            merged["table"] = own["table"].reshape(-1, 3, 3)
            assert not merged["table"][0].any()
        return t._replace(**merged)

    def compute(self, atoms, neighbors, h, lo, pbc, energy, virial, atomic, heat=False):
        system = self.__system(atoms, h, lo, pbc)
        out = self.model.compute(system, ("energy", "forces", "virial"))
        # the totals with the first atom: the processor does not share them out
        energies, virials = np.zeros(atoms.size), np.zeros((atoms.size, 3, 3))
        energies[0], virials[0] = out.energy, out.virial
        if self.of_atoms:
            energies[0] = self.__terms(atoms, system).energy(self.offset)
        atoms.each = atomic
        atoms.result = (energies, out.forces, virials)

    def compute_heat(self, atoms, neighbors, h, lo, pbc):
        self.compute(atoms, neighbors, h, lo, pbc, True, True, True)

    def release_kept(self):
        pass

    def check(self):
        pass

    def set_order(self, atoms, neighbors, order, starts, colors):
        if sorted(order) != list(range(atoms.size)) or starts[-1] != atoms.size:
            raise ValueError("the order of a sweep does not hold every atom once")
        self.order, self.built = np.array(order), neighbors.builds

    def sweep(self, atoms, neighbors, h, lo, pbc, step, backward, cayley, iterations,
              damping, kt, seed, draw):  # fmt: skip
        if self.built != neighbors.builds:
            raise RuntimeError(
                "the order of the sweep is not that of the neighbor list"
            )
        t = self.__terms(atoms, self.__system(atoms, h, lo, pbc))
        noise = None
        if damping > 0.0 and kt > 0.0:
            width = np.sqrt(
                2.0 * damping * (1.0 + damping * damping) * kt * atoms.spin_rates / step
            )
            noise = width[:, None] * _core.core.normals(atoms.index, seed, 5, draw)
        _core.calculators.spin_sweep(
            atoms.spin, self.order[::-1].copy() if backward else self.order, t.offsets,
            t.j, t.couplings, t.kinds,
            None if t.table is None else t.table.reshape(-1, 9), atoms.spin_rates,
            t.fields, np.atleast_1d(np.asarray(t.anisotropy, dtype=float)),
            np.atleast_2d(t.axis), step, cayley, iterations, damping, noise,
        )  # fmt: skip

    magnetic = True

    def fields(self, atoms, neighbors, h, lo, pbc):
        system = self.__system(atoms, h, lo, pbc)
        atoms.fields = self.model.compute(system, ("mforces",)).mforces
        if self.of_atoms:  # across each moment, those of its own terms
            t, plain = self.__terms(atoms, system), self.model._spin_terms(system, None)
            pulls = t.pulls() - plain.pulls()
            e, m = atoms.spin, atoms.spin_size[:, None]
            across = pulls - np.einsum("ij,ij->i", pulls, e)[:, None] * e
            more = np.divide(across, m, out=np.zeros_like(e), where=m > 0)
            atoms.fields = atoms.fields + more


# the moments moved all together, as the kernels of the device move them


def set_moments(atoms, moments):
    has = atoms.spin_rates > 0
    sizes = np.linalg.norm(moments, axis=1)
    atoms.spin[has] = moments[has] / sizes[has, None]
    atoms.spin_size[has] = sizes[has]


def bathe_moments(atoms, move, width, seed, kick, held):
    size = atoms.spin_size[:, None]
    by = move * atoms.fields * (size if held else 1.0)
    if width > 0.0:
        by = by + (
            width
            * _core.core.normals(atoms.index, seed, 6, kick)
            * (np.sqrt(size) if held else 1.0)
        )
    if not held:
        set_moments(atoms, atoms.spin * size + by)
        return
    e = atoms.spin
    has = atoms.spin_size > 0
    across = by - e * np.einsum("ij,ij->i", by, e)[:, None]
    angle = np.zeros(len(e))
    angle[has] = np.linalg.norm(across[has], axis=1) / atoms.spin_size[has]
    turned = (
        e * np.cos(angle)[:, None]
        + across
        * (np.sinc(angle / np.pi) / np.where(has, atoms.spin_size, 1.0))[:, None]
    )
    atoms.spin[has] = turned[has]


def turn_moments(atoms, start, half, rate, damping, width2, seed, draw):
    from mdapy.simulation import _spins

    assert rate == _spins.G / _spins.HBAR
    now = atoms.spin * atoms.spin_size[:, None]
    if start:
        atoms.spin_from, atoms.found, atoms.rests = now, [], []
    base = atoms.spin_from
    noise = None
    if width2 > 0.0:
        sizes = np.linalg.norm(base, axis=1)
        width = np.zeros(len(sizes))
        has = (atoms.spin_rates > 0) & (sizes > 0)
        width[has] = np.sqrt(width2 / sizes[has])
        noise = width[:, None] * _core.core.normals(atoms.index, seed, 5, draw)
    new = _spins._turned(base, now, atoms.fields, half, damping, noise)
    middle = _spins._middle(base, new)
    if start:
        set_moments(atoms, middle)
        return [0.0] * 7
    atoms.found = [middle, *atoms.found[:2]]
    atoms.rests = rests = [middle - now, *atoms.rests[:2]]
    return [np.linalg.norm(rests[0], axis=1).max()] + [
        float((rests[a] * rests[b]).sum()) if b < len(rests) else 0.0
        for a in range(3)
        for b in range(a, 3)
    ]


def mix_moments(atoms, *weights):
    set_moments(atoms, sum(w * m for w, m in zip(weights, atoms.found)))


def end_turn(atoms):
    e = (
        atoms.found[0]
        / np.maximum(np.linalg.norm(atoms.found[0], axis=1), 1e-300)[:, None]
    )
    base = atoms.spin_from
    set_moments(atoms, 2.0 * np.einsum("ij,ij->i", base, e)[:, None] * e - base)


class Overlay:
    """Potentials of the stand-in added together, as the device's."""

    thin, reverse, gathered, stages = False, False, False, 1

    def __init__(self, parts):
        self.parts = list(parts)

    def moves(self, stage, atomic):
        return []

    def __run(self, atoms, compute):
        total = None
        for part in self.parts:
            compute(part)
            if total is None:
                total = atoms.result
            else:
                total = tuple(
                    None if a is None or b is None else a + b
                    for a, b in zip(total, atoms.result)
                )
        atoms.result = total

    def compute(self, atoms, neighbors, h, lo, pbc, energy, virial, atomic, heat=False):
        self.__run(atoms, lambda p: p.compute(atoms, neighbors, h, lo, pbc, energy,
                                              virial, atomic))  # fmt: skip

    def compute_heat(self, atoms, neighbors, h, lo, pbc):
        self.__run(atoms, lambda p: p.compute_heat(atoms, neighbors, h, lo, pbc))

    def release_kept(self):
        pass

    def check(self):
        for part in self.parts:
            part.check()

    def fields(self, atoms, neighbors, h, lo, pbc):
        total = 0.0
        for part in self.parts:
            if getattr(part, "magnetic", False):
                part.fields(atoms, neighbors, h, lo, pbc)
                total = total + atoms.fields
        atoms.fields = total


class SwapChain:
    """The swaps without pairs of a potential with nothing (monte_carlo/nothing.h),
    for atoms that come alone or come and go: by the native code."""

    def __init__(self, *arguments, nothing=None):
        native = _core.calculators
        if nothing is None:  # the tables of an EAM or a NEP, and the rest
            *model, pairs, seed, distance, nothing = arguments
            if len(model) == 7:
                model = native.make_eam(*model[:-1], rho_max=model[-1])
            else:
                model = native.make_nep(*model)
        else:
            model, pairs, seed, distance, precision = arguments
        assert nothing and pairs == [] and distance == 0.0
        self.model, self.seed = native.with_nothing(model), seed

    def place(self, *given):
        *self.given, mask = given
        assert mask is None

    def changes(self, atoms, to):
        nothing = int(self.given[0].max())
        return _core.calculators.single_changes(
            self.model, *self.given, atoms, to, nothing
        )


class ExchangeChain:
    """Atoms that come and go, by the native code."""

    def __init__(self, chain, seed):
        assert chain.seed == seed
        self.model, self.seed = chain.model, seed

    def place(self, *given):
        self.chain = _core.calculators.ExchangeChain(self.model, *given, self.seed)
        self.energy, self.round = self.chain.energy, self.chain.round

    @property
    def species(self):
        return self.chain.species


def stand_in(found=True):
    """A module with the names of mdapy._cuda."""
    native = _core.calculators

    def make_eam(embedding, density, pair, drho, dr, cutoff, rho_max, precision):
        made = native.make_eam(
            embedding, density, pair, drho, dr, cutoff, rho_max=rho_max
        )
        return Potential(made, native.compute_eam, thin=True, staged=True)

    def make_adp(
        embedding, density, pair, dipole, quadrupole, drho, dr, cutoff, precision
    ):
        made = native.make_adp(
            embedding, density, pair, dipole, quadrupole, drho, dr, cutoff
        )
        return Potential(made, native.compute_adp)

    def make_stillinger_weber(elements, rows, precision):
        made = native.make_stillinger_weber(elements, rows)
        return Potential(made, native.compute_stillinger_weber, reverse=True)

    def make_tersoff(elements, rows, precision):
        made = native.make_tersoff(elements, rows)
        return Potential(made, native.compute_tersoff, reverse=True)

    def make_meam(element, ebound, cmin, cmax, tables, options, numbers, precision):
        made = native.make_meam(element, ebound, cmin, cmax, tables, options, numbers)
        return Potential(made, native.compute_meam)

    def make_nep(*arguments):
        if max(arguments[0][1:5]) + 1 > 20:  # functions of each kind
            raise ValueError("on the GPU, NEP takes at most 20 functions of each kind")
        made = native.make_nep(*arguments[:-1])
        return Potential(made, native.compute_nep, reverse=True, gathered=True)

    def make_mirap(file, keep, amount, precision):
        model = file
        if keep:
            model = native.select_mirap_types(model, keep)
        if amount:
            model = native.merge_mirap_experts(model, amount)[0]
        if model.magnetic:
            return MagneticMirap(model)

        def compute(made, species, x, h, offsets, j, shifts, progress, cancel,
                    centers=None):  # fmt: skip
            return native.compute_mirap(made, species, x, h, offsets, j, shifts, True,
                                        progress, cancel, centers=centers)  # fmt: skip

        alone = not model.messages
        return Potential(model, compute, reverse=alone, gathered=alone)

    def make_d3(*arguments):
        made = native.make_d3(*arguments[:-1])
        return OwnPairs(made, native.compute_d3, made.reach)

    def make_pair(style, species, cutsq, offset, coefficients, precision):
        made = native.make_pair(style, cutsq, offset, coefficients)
        return Potential(made, native.compute_pair, thin=True)

    def device_name():
        if not found:
            raise RuntimeError("no CUDA device: none was found")
        return "stand-in"

    def device_properties():
        return {
            "name": device_name(),
            "uuid": "GPU-0",
            "memory": 12 * 2**30,
            "compute_capability": (8, 6),
            "multiprocessors": 26,
        }

    def swap_mirap(file, keep, amount):
        assert amount == []
        return native.select_mirap_types(file, keep) if keep else file

    def device_memory():
        return {"free": 10 * 2**30, "total": 12 * 2**30, "held": 0, "refused": 0}

    return types.SimpleNamespace(
        device_memory=device_memory, share_memory=lambda free, held, processes: None,
        Atoms=Atoms, Neighbors=Neighbors, Supercell=Supercell, Stopping=Stopping,
        Exchange=Exchange, SwapChain=SwapChain, SwapMirap=swap_mirap,
        ExchangeChain=ExchangeChain,
        make_eam=make_eam,
        make_overlay=Overlay,
        make_pair=make_pair,
        make_d3=make_d3, make_scattering=Scattering,
        make_adp=make_adp, make_stillinger_weber=make_stillinger_weber,
        make_tersoff=make_tersoff, make_meam=make_meam, make_nep=make_nep,
        MirapFile=native.read_mirap, make_mirap=make_mirap, make_spin=SpinModel,
        bathe_moments=bathe_moments, turn_moments=turn_moments,
        mix_moments=mix_moments, end_turn=end_turn,
        device_name=device_name, device_properties=device_properties,
        NotFinite=NotFinite, device_count=lambda: 1, use_device=lambda device: None,
    )  # fmt: skip
