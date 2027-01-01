# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""What the bonds of a crystal change in its electrostatic potential, for the
electrons of a microscope.

The change of the density from free atoms is shared among the atoms of the cell, at
each point by the densities of the free atoms there, and each share moves with its
atom. Its transform about the atom is a scattering factor, complex and not round,
which the multislice adds to that of the atom."""

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from mdapy.analysis._fourier import _kernel_transform
from mdapy.analysis.microscopy._specimen import _STRAIGHT, _turn, _View
from mdapy.core.system import System
from mdapy.elements import electron_form_factors
from mdapy.errors import InvalidParameter, MissingProperty

if TYPE_CHECKING:
    from mdapy.properties.electronic import VolumetricField

_BOHR = 0.529177210903
# Å: 1 / 2 π² a0, of the scattering factor for electrons of Mott and Bethe
_MOTT_BETHE = 1.0 / (2.0 * math.pi**2 * _BOHR)
# the largest wave of the change of the density in an image, 1/Å
_REACH = 3.0
# the waves that stay in the density while it is shared
_KEPT = 3.6
# how far the share of an atom reaches, Å
_SHARE = 4.5
# the grid on which a share is gathered: its step in Å, and the width in points and
# the shape of the kernel that takes the points there, for a relative error of 1e-6
_STEP = 0.1
_WIDTH = 6
_BETA = 0.97 * math.pi * (1.0 - _REACH * _STEP) * _WIDTH
# the strain between the sample and the cell of the DFT, at most
_STRAIN = 0.03
# atoms by which the place of the crystal in the sample is found, at least
_PROBES = 500
_FEW = 100
_BEST = 5
# Å, and the part of the density, that sites may differ to be the same one
_ALIKE = 0.01
# how far an atom may be from its site, in distances of nearest neighbors: within it
# the nearest image is that of the nearest whole numbers in any reduced cell
_FAR = 0.4
# pairs of atoms and sites at a time
_PAIRS = 2**21


class BondingPotential:
    """What the bonds of a crystal change in its electrostatic potential: the
    electrons of the crystal less those of free atoms, from a density functional
    calculation. ``ElectronicStructure.bonding_potential`` makes one.

    Parameters
    ----------
    system : System
        The cell of the calculation, with an ``element`` column.
    density : VolumetricField
        The electrons of the crystal less those of the free atoms, in e/Å³ on a
        grid of the cell. Their integral is zero.
    orientation : sequence of three directions, optional
        The directions of the crystal along x, y and z of the sample, as for
        ``build_crystal``. Default the crystal lies in the sample as in its cell.

    Attributes
    ----------
    system : System
        The cell.
    density : VolumetricField
        The change of the density.
    orientation : tuple or None
        The directions along x, y and z.

    Raises
    ------
    InvalidParameter
        For a density of another box or unit or whose integral is not zero, or
        directions that are not three, right-handed.
    MissingProperty
        Without an ``element`` column.
    """

    def __init__(
        self,
        system: System,
        density: "VolumetricField",
        *,
        orientation: Sequence[Sequence[int]] | None = None,
    ):
        from mdapy.properties.electronic import VolumetricField

        if not isinstance(system, System) or not isinstance(density, VolumetricField):
            raise InvalidParameter(
                "a bonding potential needs a System and a VolumetricField"
            )
        if "element" not in system.table.columns:
            raise MissingProperty("a bonding potential needs an element column")
        box = density.box
        if not (
            np.allclose(system.box.matrix, box.matrix, rtol=0, atol=1e-5)
            and np.allclose(system.box.origin, box.origin, rtol=0, atol=1e-5)
        ):
            raise InvalidParameter("the box of the system is not that of the density")
        values = np.asarray(density.values, dtype=np.float64)
        if density.unit != "e/Å^3" or not np.isfinite(values).all():
            raise InvalidParameter(
                f"the density must be finite, in e/Å^3, not in {density.unit!r}"
            )
        if abs(density.integral()) > 0.01 * max(len(system), 1):
            raise InvalidParameter(
                "the density must be that of the crystal less that of free atoms, "
                f"without a charge; its integral is {density.integral():.4g} electrons"
            )
        matrix = np.asarray(system.box.matrix, dtype=np.float64)
        # the cell as it lies in the sample, and the sites in fractions of it
        self._cell = matrix @ _turn(matrix, orientation).T
        self._sites = system.box.to_fractional(np.asarray(system["positions"]))
        self._symbols = np.asarray(system["element"], dtype=str)
        self.system, self.density = system, density
        self.orientation = (
            None if orientation is None else tuple(tuple(d) for d in orientation)
        )
        self.__values = values
        self.__planes: tuple[bytes, np.ndarray] | None = None

    def structure_factors(
        self, indices: Sequence[Sequence[int]]
    ) -> tuple[np.ndarray, np.ndarray]:
        """The structure factors of reflections for electrons, of atoms at rest.

        Parameters
        ----------
        indices : sequence of (3,) int32
            The indices (h, k, l) of each reflection in the reciprocal vectors of
            the cell.

        Returns
        -------
        tuple of numpy.ndarray
            (R,) complex128 twice: those of the free atoms, and those with the
            bonds, in Å for a cell.

        Raises
        ------
        InvalidParameter
            For indices that are not integers, (0, 0, 0), or waves beyond those of
            the grid of the density.
        """
        hkl = np.asarray(indices, dtype=np.float64)
        if hkl.ndim != 2 or hkl.shape[1] != 3 or not np.array_equal(hkl, np.rint(hkl)):
            raise InvalidParameter("indices must be (R, 3) integers")
        if not hkl.any(axis=1).all():
            raise InvalidParameter(
                "the reflection (0, 0, 0) is the mean potential, which a density "
                "without a surface does not give"
            )
        grid = np.array(self.__values.shape)
        if (2 * np.abs(hkl) >= grid).any():
            raise InvalidParameter("an index is beyond the waves of the density")
        k = np.linalg.norm(hkl @ np.linalg.inv(self._cell).T, axis=1)
        names, kinds = np.unique(self._symbols, return_inverse=True)
        factors = electron_form_factors(names, 2 * np.pi * k, parametrization="lobato")
        phases = np.exp(-2j * np.pi * (self._sites @ hkl.T))
        atoms = (factors[kinds] * phases).sum(axis=0)
        series = np.fft.fftn(self.__values, norm="forward")[
            tuple(hkl.astype(np.int64).T)
        ]
        electrons = series * abs(np.linalg.det(self._cell))
        return atoms, atoms - _MOTT_BETHE * electrons / k**2

    def _primitive(self) -> tuple[np.ndarray, np.ndarray]:
        """The primitive cell (3, 3) in Å as it lies in the sample, and the sites of
        the cell that are its own: a sample may repeat it where it does not repeat a
        cell that holds it several times."""
        sites, cell = self._sites, self._cell
        names, counts = np.unique(self._symbols, return_counts=True)
        rare = sites[self._symbols == names[counts.argmin()]]
        series = np.fft.fftn(self.__values, norm="forward")
        size = float(np.linalg.norm(series))
        waves = [np.rint(np.fft.fftfreq(n) * n) for n in series.shape]
        shifts = [np.zeros(3)]
        image = np.arange(len(sites))[:, None]
        for shift in rare[1:] - rare[0]:
            change = (sites + shift)[:, None] - sites
            change = (change - np.rint(change)) @ cell
            same = self._symbols[:, None] == self._symbols
            far = np.where(same, np.linalg.norm(change, axis=2), np.inf)
            if far.min(axis=1).max() > _ALIKE:
                continue
            turn = [np.exp(-2j * np.pi * m * x) for m, x in zip(waves, shift)]
            moved = np.einsum("ijk,i,j,k->ijk", series, *turn, optimize=True)
            if np.linalg.norm(moved - series) > _ALIKE * size:
                continue
            shifts.append(shift - np.floor(shift + 1e-6))
            image = np.column_stack([image, far.argmin(axis=1)])
        if len(shifts) == 1:
            return cell, np.arange(len(sites))
        # the three shortest translations that span a cell of its volume
        steps = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij"), -1)
        every = (np.array(shifts)[:, None] + steps.reshape(-1, 3)).reshape(-1, 3) @ cell
        lengths = np.linalg.norm(every, axis=1)
        every = every[np.argsort(np.round(lengths, 6), kind="stable")][1:61]
        volume = abs(np.linalg.det(cell)) / len(shifts)
        across = np.cross(every[:, None], every[None])
        found = np.abs(np.einsum("ija,ka->kij", across, every))
        k, i, j = np.nonzero(np.abs(found - volume) < 1e-3 * volume)
        best = np.lexsort((i, j, k, np.maximum(np.maximum(i, j), k)))[0]
        return every[[i[best], j[best], k[best]]], np.unique(image.min(axis=1))

    def _shares(self, axes: np.ndarray) -> np.ndarray:
        """(sites, n, n) the electrons of the share of each site across a beam, y
        first, spread on a square grid of step _STEP around it."""
        key = np.asarray(axes, dtype=np.float64).tobytes()
        if self.__planes is not None and self.__planes[0] == key:
            return self.__planes[1]
        from mdapy.properties._free_atoms import free_atom

        values, grid = self.__coarse()
        cell, size = self._cell, math.prod(grid)
        names = sorted(set(self._symbols))
        falls = {}
        for name in names:
            atom = free_atom(name)
            r = atom.r * _BOHR
            near = r < _SHARE
            # smoothly to zero at the end
            fall = (1.0 - (r[near] / _SHARE) ** 2) ** 3 * atom.density[near]
            falls[name] = (np.log(r[near]), np.log(fall))
        # the steps of the grid around a point within reach of a share
        reach = np.ceil(_SHARE * np.linalg.norm(np.linalg.inv(cell), axis=0) * grid)
        ranges = [np.arange(-int(n), int(n) + 2) for n in reach]
        steps = np.stack(np.meshgrid(*ranges, indexing="ij"), axis=-1).reshape(-1, 3)

        def around(site: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            at = self._sites[site] * grid
            first = np.floor(at)
            apart = (steps - (at - first)) / grid @ cell
            r = np.linalg.norm(apart, axis=1)
            inside = r < 0.999 * _SHARE
            index = (steps[inside] + first.astype(np.int64)) % grid
            x = np.log(np.maximum(r[inside], 1e-4))
            weight = np.exp(np.interp(x, *falls[self._symbols[site]]))
            return np.ravel_multi_index(tuple(index.T), grid), weight, apart[inside]

        total = np.zeros(size)
        for site in range(len(self._sites)):
            index, weight, _ = around(site)
            total += np.bincount(index, weight, minlength=size)
        electrons = values.ravel() * (abs(np.linalg.det(cell)) / size)
        ratio = np.divide(electrons, total, out=np.zeros(size), where=total > 0)
        n = 2 * (math.ceil(_SHARE / _STEP) + _WIDTH // 2 + 1) + 1
        planes = np.empty((len(self._sites), n, n))
        for site in range(len(self._sites)):
            index, weight, apart = around(site)
            planes[site] = self.__gather(apart @ axes.T, ratio[index] * weight, n)
        self.__planes = (key, planes)
        return planes

    def __coarse(self) -> tuple[np.ndarray, np.ndarray]:
        """The density on a grid that holds the waves of an image, and its shape."""
        values = self.__values
        lengths = np.linalg.norm(self._cell, axis=1)
        fine = np.array(values.shape)
        grid = np.minimum(np.ceil(2 * _KEPT * lengths).astype(np.int64) + 2, fine)
        series = np.fft.fftn(values, norm="forward")
        inverse = np.linalg.inv(self._cell).T
        waves = [np.rint(np.fft.fftfreq(n) * n).astype(np.int64) for n in fine]
        for axis, (m, n) in enumerate(zip(waves, grid)):
            series = np.take(series, np.flatnonzero(2 * np.abs(m) < n), axis=axis)
            waves[axis] = m[2 * np.abs(m) < n]
        g = np.stack(np.meshgrid(*waves, indexing="ij"), axis=-1) @ inverse
        series[np.einsum("...a,...a->...", g, g) > _KEPT**2] = 0.0
        box = np.zeros(tuple(grid), dtype=np.complex128)
        box[np.ix_(*(m % n for m, n in zip(waves, grid)))] = series
        return np.fft.ifftn(box, norm="forward").real, grid

    @staticmethod
    def __gather(xy: np.ndarray, electrons: np.ndarray, n: int) -> np.ndarray:
        """(n, n) points (P, 2) in Å spread on a square grid around the origin."""
        at = xy / _STEP + n // 2
        first = np.ceil(at - 0.5 * _WIDTH).astype(np.int64)
        z = (first[:, :, None] + np.arange(_WIDTH) - at[:, :, None]) / (0.5 * _WIDTH)
        kernel = np.exp(_BETA * (np.sqrt(np.maximum(1.0 - z * z, 0.0)) - 1.0))
        plane = np.zeros(n * n)
        for j in range(_WIDTH):
            part = electrons * kernel[:, 1, j]
            row = (first[:, 1] + j) * n + first[:, 0]
            for i in range(_WIDTH):
                plane += np.bincount(row + i, part * kernel[:, 0, i], minlength=n * n)
        return plane.reshape(n, n)

    def _factors(self, kx: np.ndarray, ky: np.ndarray, axes: np.ndarray) -> np.ndarray:
        """(sites, ky, kx) complex128 what each site adds to the scattering factor of
        its atom in Å, at waves across the beam in 1/Å; zero beyond _REACH."""
        planes = self._shares(axes)
        at = (np.arange(planes.shape[1]) - planes.shape[1] // 2) * _STEP

        def along(k: np.ndarray) -> np.ndarray:
            k = np.where(np.abs(k) <= _REACH, k, 0.0)
            spread = _kernel_transform(k * _STEP, 1, _WIDTH, _BETA)
            return np.exp(-2j * np.pi * np.outer(k, at)) / spread[:, None]

        k2 = np.add.outer(np.square(ky), np.square(kx))
        scale = np.zeros(k2.shape)
        inside = (k2 > 0) & (k2 <= _REACH**2)
        scale[inside] = -_MOTT_BETHE / k2[inside]
        return np.einsum("ky,syx,hx->skh", along(ky), planes, along(kx), optimize=True) * scale  # fmt: skip


class _Crystal:
    """The cell of a bonding potential in a sample: the site of each atom."""

    def __init__(self, bonding: BondingPotential, view: _View, frame: System):
        self.__bonding, self.__view = bonding, view
        self.__cell, self.__members = bonding._primitive()
        self.__symbols = bonding._symbols[self.__members]
        self.__sites = bonding._sites[self.__members] @ bonding._cell
        self.__sites = self.__sites @ np.linalg.inv(self.__cell)
        matrix = np.asarray(frame.box.matrix, dtype=np.float64)
        across = np.abs(matrix @ view.zone) < _STRAIGHT * np.linalg.norm(matrix, axis=1)
        rows = matrix[across]
        if view.periodic:
            rows = np.concatenate([rows, matrix[~across]])
        self.__rows = rows
        names, numbers = np.unique(self.__symbols, return_counts=True)
        counts = dict(zip(names.tolist(), numbers.tolist()))
        unknown = sorted(set(frame["element"].tolist()) - set(counts))
        if unknown:
            raise InvalidParameter(f"the bonding potential has no {', '.join(unknown)}")
        # the element of the fewest sites finds the place of the crystal
        self.__rare = names[numbers.argmin()]
        self.__repeats = self.__candidates(len(frame))

    def __candidates(self, atoms: int) -> list[np.ndarray]:
        """The whole numbers of cells that the vectors of the box may be."""
        cell, rows = self.__cell, self.__rows
        sites = len(self.__sites)
        found: dict[bytes, np.ndarray] = {}
        for strain in sorted(np.linspace(-_STRAIN, _STRAIN, 241), key=abs):
            repeats = np.rint(rows @ np.linalg.inv(cell) * (1.0 + strain))
            error = np.linalg.norm(repeats @ cell - rows, axis=1)
            if (error > _STRAIN * np.linalg.norm(rows, axis=1)).any():
                continue
            if len(rows) == 3 and round(abs(np.linalg.det(repeats))) * sites != atoms:
                continue
            found.setdefault(repeats.tobytes(), repeats)
        if not found:
            whole = self.__bonding._cell
            cells = np.round(rows @ np.linalg.inv(whole), 2) + 0.0
            times = atoms / len(self.__bonding._sites)
            per = f", {times:.6g} times its atoms" if len(rows) == 3 else ""
            raise InvalidParameter(
                "the sample must be whole cells of the bonding potential: its box is "
                f"{cells.tolist()} cells{per}. Build it from the same crystal with "
                "replicate, or build_crystal(..., orientation=) with the orientation= "
                "of the bonding potential"
            )
        return list(found.values())

    def __map(self, repeats: np.ndarray) -> np.ndarray:
        """(3, 3) the strain that takes the sample onto the crystal at rest."""
        rows, onto = self.__rows, repeats @ self.__cell
        if len(rows) == 2:
            normal = np.cross(*onto)
            size = np.linalg.norm(normal)
            scale = math.sqrt(size / np.linalg.norm(np.cross(*rows)))
            normal *= np.sign(normal @ self.__view.zone) * scale / size
            rows = np.vstack([rows, self.__view.zone])
            onto = np.vstack([onto, normal])
        return np.linalg.solve(rows, onto)

    def __nearest(
        self, places: np.ndarray, symbols: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Of each place the nearest site of its element, the cell (N, 3) it is in,
        and the way (N, 3) from the site in Å."""
        cell = self.__cell
        at = places @ np.linalg.inv(cell)
        site = np.empty(len(at), dtype=np.int64)
        image, apart = np.empty((len(at), 3)), np.empty((len(at), 3))
        for name in np.unique(symbols):
            those = np.flatnonzero(self.__symbols == name)
            atoms = np.flatnonzero(symbols == name)
            for part in np.array_split(atoms, 1 + len(atoms) * len(those) // _PAIRS):
                change = at[part, None] - self.__sites[those]
                whole = np.rint(change)
                way = (change - whole) @ cell
                best = np.einsum("nsa,nsa->ns", way, way).argmin(axis=1)
                every = np.arange(len(part))
                site[part] = those[best]
                image[part], apart[part] = whole[every, best], way[every, best]
        return site, image, apart

    def __error(
        self, y: np.ndarray, symbols: np.ndarray, shift: np.ndarray, steps: int
    ) -> tuple[float, np.ndarray]:
        """The mean square distance of places from their sites after a shift made
        better in some steps, and that shift."""
        for _ in range(steps):
            shift = shift - self.__nearest(y + shift, symbols)[2].mean(axis=0)
        apart = self.__nearest(y + shift, symbols)[2]
        return float(np.square(apart).sum(axis=1).mean()), shift

    def __place(
        self, strain: np.ndarray, x: np.ndarray, symbols: np.ndarray
    ) -> tuple[float, np.ndarray]:
        """The shift of some atoms onto the sites with the least mean square
        distance, and that before it."""
        y = x @ strain
        anchor = y[np.flatnonzero(symbols == self.__rare)[0]]
        sites = self.__sites[self.__symbols == self.__rare]
        # every place of one atom by some of the others, the best of them by all
        few = slice(None, None, max(1, len(y) // _FEW))
        tried = [
            self.__error(y[few], symbols[few], site - anchor, 1)
            for site in sites @ self.__cell
        ]
        tried.sort(key=lambda found: round(found[0], 9))
        return min(
            (self.__error(y, symbols, shift, 4) for _, shift in tried[:_BEST]),
            key=lambda found: round(found[0], 9),
        )

    def sites(self, frame: System) -> np.ndarray:
        """(N,) int64 the site of each atom of a frame."""
        if not len(frame):
            return np.empty(0, dtype=np.int64)
        x = np.asarray(frame["positions"], dtype=np.float64)
        symbols = np.asarray(frame["element"], dtype=str)
        zone = self.__view.zone
        depth = x @ zone
        middle = 0.5 * (depth.min() + depth.max())
        from_middle = np.abs(depth - middle)
        order = np.argsort(from_middle, kind="stable")
        probes = order[: max(_PROBES, 4 * len(self.__sites))]
        rare = np.flatnonzero(symbols[probes] == self.__rare)
        if not len(rare):
            raise InvalidParameter(f"the sample has no {self.__rare} of the crystal")
        fits = []
        for repeats in self.__repeats:
            strain = self.__map(repeats)
            fits.append((*self.__place(strain, x[probes], symbols[probes]), strain))
        _, shift, strain = min(fits, key=lambda fit: fit[0])
        if not self.__view.periodic:
            strain, shift = self.__along(strain, shift, x, symbols, depth, middle)
        site, image, apart = self.__nearest(x @ strain + shift, symbols)
        far = np.linalg.norm(apart, axis=1)
        limit = _FAR * self.__spacing()
        if far.max() > limit:
            raise InvalidParameter(
                f"{int((far > limit).sum())} atoms of the sample lie more than "
                f"{limit:.2f} Å from a site of their element in the crystal of the "
                "bonding potential: the sample must be this crystal, in the "
                "orientation= that the bonding potential was given"
            )
        self.__complete(site, image, zone @ strain)
        return self.__members[site]

    def __along(
        self,
        strain: np.ndarray,
        shift: np.ndarray,
        x: np.ndarray,
        symbols: np.ndarray,
        depth: np.ndarray,
        middle: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The strain and the shift of a sample with surfaces, which its box does not
        give along the beam: from the atoms in the middle outwards."""
        zone = self.__view.zone
        normal = zone @ strain
        normal = normal / np.linalg.norm(normal)
        half = float(np.abs(depth - middle).max())
        window = 10.0
        while half > 1.0:
            part = np.abs(depth - middle) <= window
            t = depth[part] - middle
            apart = self.__nearest(x[part] @ strain + shift, symbols[part])[2]
            slope = 0.0
            if t.std() > 1.0:
                slope = float(np.polyfit(t, apart @ normal, 1)[0])
            strain = strain - slope * np.outer(zone, normal)
            shift = shift - apart.mean(axis=0) + slope * middle * normal
            shift = shift + slope * t.mean() * normal
            if window >= half:
                break
            window *= 1.5
        return strain, shift

    def __spacing(self) -> float:
        """The smallest distance of two atoms of the crystal in Å."""
        sites, cell = self.__sites, self.__cell
        steps = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij"), -1)
        steps = steps.reshape(-1, 3)
        least = math.inf
        for site in sites:
            change = sites - site
            change -= np.rint(change)
            d = np.linalg.norm((change[:, None] + steps) @ cell, axis=2)
            least = min(least, float(d[d > 1e-3].min()))
        return least

    def __complete(
        self, site: np.ndarray, image: np.ndarray, along: np.ndarray
    ) -> None:
        """Refuses a sample in which atoms of the crystal are missing."""
        counts = np.bincount(site, minlength=len(self.__sites))
        if not self.__view.periodic:
            # the atoms of a site in each layer across the beam
            heights = image @ self.__cell @ along / np.linalg.norm(along)
            layer = np.floor((heights + 3.17e-4) / 1e-2)
            _, counts = np.unique(
                np.stack([site, layer], axis=1), axis=0, return_counts=True
            )
        if counts.min() != counts.max():
            raise InvalidParameter(
                "atoms of the crystal are missing in the sample, or too many: each "
                f"site of the bonding potential needs {int(counts.max())} atoms"
                f"{'' if self.__view.periodic else ' in each layer'}, one has "
                f"{int(counts.min())}"
            )
