# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Exchange interactions of a ferromagnet from the energies of flat spin
spirals: their Fourier sum on a mesh of wave vectors through Γ, the stiffness
of its spin waves from spirals of small q, and its Curie temperature in the
mean field and the random phase approximations.

One convention throughout: H = -sum_{i != j} J_ij e_i . e_j over the unit
vectors e of the moments, every pair counted twice and the moments inside J,
J > 0 ferromagnetic. A flat spiral of wave vector q costs, per magnetic atom,
dE(q) = J(0) - J(q) with J(q) = sum_{j != 0} J_0j cos(q . R_0j); a spin wave
has the energy 4 dE(q) / m, m the moment per magnetic atom in Bohr
magnetons; k_B T_C is 2/3 of the mean of dE over the Brillouin zone in the
mean field approximation and 2/3 of its harmonic mean in the random phase
approximation (classical spins)."""

import itertools
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import ArrayLike

from mdapy import units
from mdapy.calculators._base import Calculator
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.properties import _dynamical

# the RPA sum: dE interpolated onto meshes off Γ of these sizes, extrapolated
# to the infinite mesh by a quadratic in 1/n (the Watson integrals of nearest
# neighbours to 3e-6)
_RPA_MESHES = (32, 64, 128)
# the spirals of the stiffness: |q| up to this fraction of the shortest
# reciprocal lattice vector, in as many equal steps
_STIFFNESS_REACH = 0.15
_STIFFNESS_POINTS = 6
# a warning when the moment of the magnetic atom changes by more than this
# fraction over the spirals of the mesh
_MOMENT_CHANGE = 0.1

_SPIRAL_COLUMNS = (
    ("spiral", "{:d}", 8),
    ("q1", "{:.6f}", 11),
    ("q2", "{:.6f}", 11),
    ("q3", "{:.6f}", 11),
    ("run", "{}", 13),
    ("energy", "{:.6f}", 14),
    ("moment", "{:.4f}", 10),
    ("iterations", "{:d}", 12),
)


@dataclass(frozen=True)
class SpiralEnergies(Result):
    """The energies of flat spin spirals against the ferromagnet.

    Attributes
    ----------
    waves : numpy.ndarray
        (Q, 3) float64 the wave vectors q, fractions of the reciprocal lattice
        vectors of the cell.
    cartesian : numpy.ndarray
        (Q, 3) float64 the same in 1/Å.
    energies : numpy.ndarray
        (Q,) float64 the energy of each spiral less that of the ferromagnet
        on the same plane waves and k-points, meV per magnetic atom.
    references : numpy.ndarray
        (Q,) float64 the energy of that ferromagnet less that of the
        ferromagnet, meV per magnetic atom; 0 where q / 2 is a k-point.
    moments : numpy.ndarray
        (Q, N) float64 the size of the moment of the sphere of each atom in
        each spiral, Bohr magnetons.
    ferromagnet : numpy.ndarray
        (N,) float64 those of the ferromagnet.
    magnetization : float64
        The size of the magnetization of the ferromagnet per magnetic atom,
        Bohr magnetons.
    magnetic : numpy.ndarray
        (N,) bool the atoms given a moment, the magnetic ones.
    iterations : numpy.ndarray
        (Q,) int32 the steps of the self-consistent field of each spiral.
    """

    waves: np.ndarray
    cartesian: np.ndarray
    energies: np.ndarray
    references: np.ndarray
    moments: np.ndarray
    ferromagnet: np.ndarray
    magnetization: float
    magnetic: np.ndarray
    iterations: np.ndarray


@dataclass(frozen=True)
class Exchange(Result):
    """The exchange interactions of a ferromagnet of one magnetic atom per
    primitive cell, from flat spin spirals on a mesh of wave vectors.

    The model is H = -sum_{i != j} J_ij e_i . e_j over the unit vectors e of
    the moments, every pair counted twice, the moments inside J; J > 0 is
    ferromagnetic and the energy of one pair is 2 J.

    Attributes
    ----------
    spirals : polars.DataFrame
        One row per spiral: ``q1``, ``q2``, ``q3`` (float64, fractions of the
        reciprocal lattice vectors), ``qx``, ``qy``, ``qz`` (float64, 1/Å),
        ``energy`` (float64, meV per magnetic atom, against the
        ferromagnet), ``moment`` (float64, Bohr magnetons, the size of the
        moment of the sphere of the magnetic atom), ``weight`` (float64, the
        part of the mesh its star holds; 0 off the mesh) and ``iterations``
        (int32).
    shells : polars.DataFrame
        One row per star of lattice vectors that the operations of the
        crystal relate, nearest first: ``n1``, ``n2``, ``n3`` (int32, one
        vector of the star in lattice coordinates), ``x``, ``y``, ``z``
        (float64, the same in Å), ``distance`` (float64, Å), ``count``
        (int32, the vectors of the star), ``J`` (float64, meV),
        ``pair_energy`` (float64, 2 J in meV) and ``inside`` (bool, whether
        the star lies inside the Wigner–Seitz cell of the supercell of the
        mesh; one on its boundary shares its J among its images).
    stiffness : numpy.ndarray or None
        (3, 3) float64 the spin-wave stiffness D in meV Å², the energy of a
        spin wave of small q being q . D q; None without ``stiffness``.
    stiffness_error : float64 or None
        The largest change of D along a direction between fits of different
        ranges and orders, meV Å².
    curie_mean_field : float64
        The Curie temperature in the mean field approximation, K.
    curie_rpa : float64 or None
        That in the random phase approximation, K; None where a spiral lies
        below the ferromagnet.
    moment : float64
        The magnetization of the ferromagnet per magnetic atom, Bohr
        magnetons.
    moment_change : float64
        The largest change of the moment of the magnetic atom over the
        spirals of the mesh, a fraction of that of the ferromagnet.
    mesh : numpy.ndarray
        (3,) int32 the wave vectors of the mesh along each reciprocal lattice
        vector.
    cell : numpy.ndarray
        (3, 3) float64 the rows of the cell in Å.
    vectors : numpy.ndarray
        (V, 3) int32 every lattice vector of the stars, lattice coordinates.
    couplings : numpy.ndarray
        (V,) float64 the J of each, meV.
    """

    spirals: pl.DataFrame
    shells: pl.DataFrame
    stiffness: np.ndarray | None
    stiffness_error: float | None
    curie_mean_field: float
    curie_rpa: float | None
    moment: float
    moment_change: float
    mesh: np.ndarray
    cell: np.ndarray
    vectors: np.ndarray
    couplings: np.ndarray

    def energy(self, waves: ArrayLike) -> np.ndarray:
        """The energy of flat spirals from the exchange interactions, exact on
        the mesh and its Fourier interpolation between.

        Parameters
        ----------
        waves : array_like
            (3,) or (Q, 3) float64 wave vectors, fractions of the reciprocal
            lattice vectors.

        Returns
        -------
        numpy.ndarray
            (Q,) float64 meV per magnetic atom, against the ferromagnet.
        """
        q = np.atleast_2d(np.asarray(waves, dtype=float))
        if q.shape[1] != 3:
            raise InvalidParameter("waves are (3,) or (Q, 3) fractions")
        return _interpolate(q, self.vectors.astype(float), self.couplings)

    def magnons(self, waves: ArrayLike) -> np.ndarray:
        """The energies of spin waves, 4 dE(q) / m.

        Parameters
        ----------
        waves : array_like
            (3,) or (Q, 3) float64 wave vectors, fractions of the reciprocal
            lattice vectors.

        Returns
        -------
        numpy.ndarray
            (Q,) float64 meV.
        """
        return 4.0 * self.energy(waves) / self.moment


def _magnetic_rows(system: System, calculator: Calculator) -> None:
    if not callable(getattr(calculator, "_spirals", None)):
        raise InvalidParameter("spin spirals need the DFT calculator")
    if not all(system.box.pbc):
        raise InvalidParameter("spin spirals need a box periodic along a, b and c")


def spiral_energies(
    system: System,
    calculator: Calculator,
    waves: ArrayLike,
    *,
    log: Any = None,
) -> SpiralEnergies:
    """The energies of flat spin spirals of a crystal against its ferromagnet.

    Each moment of ``magmoms`` keeps its size and lies in the plane normal to
    z, turned by 2π q · x at the fractional position x of its atom and by
    2π q · R in the cell at R. Every spiral and the ferromagnet run on one
    density cutoff, without symmetry and from cold. The two spins of a spiral
    lie on the k-points moved by +q / 2 and -q / 2, with the plane waves of
    those: where q / 2 is not a k-point, the spiral is measured against the
    ferromagnet on them, the same spiral with every moment along z (one more
    run).

    Parameters
    ----------
    system : System
        The cell, periodic, with an ``element`` column.
    calculator : DFT
        The calculator of the ferromagnet, with ``magmoms`` and without
        ``spin_spiral``; norm-conserving pseudopotentials.
    waves : array_like
        (3,) or (Q, 3) float64 the wave vectors q, fractions of the reciprocal
        lattice vectors of the cell.
    log : str, os.PathLike or stream, optional
        One flushed line per spiral. Default none.

    Returns
    -------
    SpiralEnergies
        The energies, the moments and the steps of each spiral.

    Raises
    ------
    InvalidParameter
        If the calculator is not the DFT, takes no spirals (spin-orbit
        coupling, DFT+U, ``"r2scan"``, ``"hse"``, ultrasoft or PAW
        pseudopotentials, mixed precision, constrained moments), has no
        ``magmoms``, or waves are not (Q, 3).
    """
    q = np.atleast_2d(np.asarray(waves, dtype=float))
    if q.ndim != 2 or q.shape[1] != 3 or not np.isfinite(q).all():
        raise InvalidParameter("waves are (3,) or (Q, 3) finite fractions")
    _magnetic_rows(system, calculator)
    from mdapy.simulation._log import _apart, _Log, _machine

    _apart(log, calculator)
    writer = _Log(log)
    reciprocal = 2 * np.pi * np.linalg.inv(system.box.matrix).T
    # the runs: the ferromagnet, then of each spiral whose q / 2 is not a
    # k-point the ferromagnet on its k-points and plane waves (the same spiral,
    # the moments along z), and the spiral
    steps = np.asarray(calculator._kpoint_mesh(system), dtype=float)
    half = 0.5 * q * steps
    apart = np.abs(half - np.round(half)).max(axis=1) > 1e-9
    # of each run its spiral, its kind and the run it is measured against
    waves, axial, runs = [np.zeros(3)], [False], [(0, "ferromagnet", 0)]
    for i in range(len(q)):
        against = 0
        if apart[i]:
            waves.append(q[i])
            axial.append(True)
            runs.append((i + 1, "reference", 0))
            against = len(runs) - 1
        waves.append(q[i])
        axial.append(False)
        runs.append((i + 1, "spiral", against))
    try:
        if writer.on:
            writer.title("flat spin spirals")
            writer.comment(
                f"{len(system)} atoms, {len(q)} spirals and the ferromagnet (spiral 0), "
                f"{int(apart.sum())} ferromagnets on the k-points of a spiral",
                f"calculator: {type(calculator).__name__}, its settings in its own record",
                f"machine: {_machine()}",
                "energy in meV per magnetic atom: of a spiral against the ferromagnet "
                "on its k-points (its reference, the moments along z, or the "
                "ferromagnet where q / 2 is a k-point), of a reference against the "
                "ferromagnet; moment the largest of the spheres in Bohr magnetons",
                "",
            )
            writer.columns(_SPIRAL_COLUMNS)
        rows: list[dict] = []

        def on_each(i: int, row: dict) -> None:
            rows.append(row)
            if not writer.on:
                return
            spiral, kind, against = runs[i]
            per_atom = 1e3 / (row["sizes"] > 0).sum()
            energy = (row["energy"] - rows[against]["energy"]) * per_atom
            size = np.linalg.norm(row["moments"], axis=1).max()
            wave = np.zeros(3) if spiral == 0 else q[spiral - 1]
            writer.row(spiral, *wave, kind, energy, size, row["iterations"])

        calculator._spirals(system, np.array(waves), on_each, axial=np.array(axial))
    finally:
        writer.close()
    first = rows[0]
    magnetic = first["sizes"] > 0
    count = int(magnetic.sum())
    spirals = [
        (rows[i], rows[a]) for i, (_, kind, a) in enumerate(runs) if kind == "spiral"
    ]
    return SpiralEnergies(
        waves=q,
        cartesian=q @ reciprocal,
        energies=np.array(
            [(r["energy"] - f["energy"]) * 1e3 / count for r, f in spirals]
        ),
        references=np.array(
            [(f["energy"] - first["energy"]) * 1e3 / count for _, f in spirals]
        ),
        moments=np.array([np.linalg.norm(r["moments"], axis=1) for r, _ in spirals]),
        ferromagnet=np.linalg.norm(first["moments"], axis=1),
        magnetization=float(np.linalg.norm(first["magnetization"]) / count),
        magnetic=magnetic,
        iterations=np.array([r["iterations"] for r, _ in spirals], dtype=np.int32),
    )


def exchange(
    system: System,
    calculator: Calculator,
    *,
    mesh: int | ArrayLike,
    stiffness: bool = True,
    log: Any = None,
) -> Exchange:
    """The exchange interactions of a ferromagnet from flat spin spirals on a
    mesh of wave vectors through Γ, its spin-wave stiffness and its Curie
    temperature.

    Parameters
    ----------
    system : System
        The primitive cell, periodic, with an ``element`` column and one
        magnetic atom.
    calculator : DFT
        The calculator of the ferromagnet, with ``magmoms`` (numbers or
        vectors) and without ``spin_spiral``; norm-conserving
        pseudopotentials. Its mesh of k-points an even multiple of ``mesh``
        along each reciprocal lattice vector.
    mesh : int32 or (3,) int32
        The wave vectors of the mesh of spirals along each reciprocal lattice
        vector.
    stiffness : bool, optional
        Also spirals of small q along the directions the operations of the
        crystal do not relate, for the spin-wave stiffness. Default True.
    log : str, os.PathLike or stream, optional
        One flushed line per spiral. Default none.

    Returns
    -------
    Exchange
        The spirals, the exchange interactions of each star of neighbors,
        the stiffness and the Curie temperatures.

    Warns
    -----
    UserWarning
        If the moment of the magnetic atom changes by more than 10 % over the
        spirals of the mesh, or a spiral lies below the ferromagnet.

    Raises
    ------
    InvalidParameter
        If the cell holds no magnetic atom or more than one, the mesh is not
        positive, the k-points are not an even multiple of it, or the
        calculator takes no spirals (see ``spiral_energies``).
    """
    _magnetic_rows(system, calculator)
    counts = np.broadcast_to(np.asarray(mesh), (3,))
    if (
        not (np.issubdtype(counts.dtype, np.integer) and (counts >= 1).all())
        or (counts == 1).all()
    ):
        raise InvalidParameter(
            f"mesh is one or three positive integers, not all 1, not {mesh!r}"
        )
    counts = counts.astype(np.int64)
    sizes = calculator._moment_sizes(system)
    if np.count_nonzero(sizes) != 1:
        raise InvalidParameter(
            f"exchange takes one magnetic atom per primitive cell, not "
            f"{np.count_nonzero(sizes)}: give magmoms to one atom"
        )
    kpoints = np.asarray(calculator._kpoint_mesh(system), dtype=np.int64)
    if ((kpoints % (2 * counts)) != 0).any():
        raise InvalidParameter(
            f"the k-points {tuple(int(k) for k in kpoints)} are an even multiple of the mesh "
            f"{tuple(int(c) for c in counts)} along each vector, so that the spirals sample "
            "the states of the ferromagnet"
        )
    cell = np.asarray(system.box.matrix, dtype=float)
    reciprocal = 2 * np.pi * np.linalg.inv(cell).T
    rotations, cartesian = _point_group(system, sizes)
    points = _dynamical.mesh_points(counts)
    owner = _owners(counts, rotations)
    # Γ, the first of the mesh, is the ferromagnet itself
    first = np.unique(owner)[1:]
    waves = _shortest(points[first], reciprocal)
    extra = np.zeros((0, 3))
    directions: list[np.ndarray] = []
    steps = np.zeros(0)
    if stiffness:
        directions, steps = _stiffness_waves(reciprocal, cartesian)
        extra = np.concatenate(
            [np.outer(steps, u) @ np.linalg.inv(reciprocal) for u in directions]
        )
    result = spiral_energies(system, calculator, np.vstack([waves, extra]), log=log)
    atom = int(np.flatnonzero(result.magnetic)[0])
    full = np.zeros(len(points))
    full[first] = result.energies[: len(first)]
    full = full[owner]
    change = float(
        np.abs(result.moments[: len(first), atom] - result.ferromagnet[atom]).max()
        / result.ferromagnet[atom]
    )
    if change > _MOMENT_CHANGE:
        warnings.warn(
            f"the moment of the magnetic atom changes by {100 * change:.0f} % over the "
            "spirals: the exchange interactions are those of spirals whose moments "
            "change size",
            UserWarning,
            stacklevel=2,
        )
    small = result.energies[len(first) :].reshape(len(directions), -1)
    parts = _exchange_of(
        cell, counts, rotations, cartesian, full, result.magnetization,
        directions, steps, small,
    )  # fmt: skip
    weight = np.zeros(len(result.energies))
    weight[: len(first)] = np.bincount(owner, minlength=len(points))[first] / len(
        points
    )
    spirals = pl.DataFrame(
        {
            "q1": result.waves[:, 0], "q2": result.waves[:, 1], "q3": result.waves[:, 2],
            "qx": result.cartesian[:, 0], "qy": result.cartesian[:, 1], "qz": result.cartesian[:, 2],
            "energy": result.energies, "moment": result.moments[:, atom],
            "weight": weight, "iterations": result.iterations,
        },
        schema_overrides={"iterations": pl.Int32},
    )  # fmt: skip
    return Exchange(
        spirals=spirals,
        moment=result.magnetization,
        moment_change=change,
        mesh=counts.astype(np.int32),
        cell=cell.copy(),
        **parts,
    )


def _exchange_of(
    cell: np.ndarray,
    counts: np.ndarray,
    rotations: np.ndarray,
    cartesian: np.ndarray,
    energies: np.ndarray,
    moment: float,
    directions: list[np.ndarray],
    steps: np.ndarray,
    small: np.ndarray,
) -> dict[str, Any]:
    """The exchange interactions, the Curie temperatures and the stiffness
    from the energies (meV) of the spirals of the whole mesh (mesh_points),
    the moment per magnetic atom and the energies (D, S) of the spirals of
    small q along each direction of the stiffness."""
    shells, vectors, couplings = _shells(cell, counts, energies, rotations)
    curie_rpa = None
    if (energies[1:] <= 0).any():
        warnings.warn(
            "a spiral lies below the ferromagnet, which is not the ground state of "
            "the spirals: no Curie temperature in the random phase approximation",
            UserWarning,
            stacklevel=3,
        )
    else:
        curie_rpa = _curie_rpa(vectors.astype(float), couplings)
    tensor = error = None
    if len(directions):
        tensor, error = _stiffness(directions, steps, 4.0 * small / moment, cartesian)
    return {
        "shells": shells,
        "vectors": vectors.astype(np.int32),
        "couplings": couplings,
        "curie_mean_field": 2.0 / 3.0 * float(energies.mean()) * 1e-3 / units.BOLTZMANN,
        "curie_rpa": curie_rpa,
        "stiffness": tensor,
        "stiffness_error": error,
    }


def _point_group(system: System, sizes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rotations of the operations of the crystal on fractional
    coordinates, (K, 3, 3) int32, and on Cartesian vectors, (K, 3, 3)
    float64; atoms of one element with different moments told apart."""
    from mdapy.calculators._dft import symmetry

    bohr = 0.529177210903
    elements = system.table["element"].cast(str).to_list()
    species = list(dict.fromkeys(elements))
    found = symmetry.operations(
        system.box.matrix / bohr,
        system.box.to_fractional(system["positions"]) % 1.0,
        [species.index(e) for e in elements],
        np.asarray(sizes, dtype=float),
    )
    rotations, index = np.unique(found.rotations, axis=0, return_index=True)
    return rotations.astype(np.int32), found.cartesian[index]


def _owners(counts: np.ndarray, rotations: np.ndarray) -> np.ndarray:
    """Of each wave vector of the mesh (mesh_points) the index of the first of
    its star under the rotations and time reversal, (Q,) int64."""
    points = _dynamical.mesh_points(counts)
    owner = np.full(len(points), -1, dtype=np.int64)
    for i, q in enumerate(points):
        if owner[i] >= 0:
            continue
        owner[i] = i
        for r in rotations:
            for sign in (1.0, -1.0):
                j = _dynamical._place(sign * (r.T @ q), counts)
                if j is not None and owner[j] < 0:
                    owner[j] = i
    return owner


def _shortest(waves: np.ndarray, reciprocal: np.ndarray) -> np.ndarray:
    """Each wave vector (fractions) moved by a reciprocal lattice vector to
    the shortest of its images."""
    waves = waves - np.round(waves)
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype=float)
    out = np.empty_like(waves)
    for i, q in enumerate(waves):
        images = q + shifts
        out[i] = images[np.argmin(np.linalg.norm(images @ reciprocal, axis=1))]
    return out


def _stiffness_waves(
    reciprocal: np.ndarray, cartesian: np.ndarray
) -> tuple[list[np.ndarray], np.ndarray]:
    """The directions of the fits of the stiffness, of x, y, z, x + y, y + z
    and x + z those the rotations do not relate to an earlier one, and the
    sizes of q along each, 1/Å."""
    candidates = np.array(
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=float
    )
    candidates /= np.linalg.norm(candidates, axis=1)[:, None]
    kept: list[np.ndarray] = []
    for u in candidates:
        images = u @ np.transpose(cartesian, (0, 2, 1))
        if not any(np.abs(np.abs(images @ v) - 1.0).min() < 1e-6 for v in kept):
            kept.append(u)
    reach = _STIFFNESS_REACH * np.linalg.norm(reciprocal, axis=1).min()
    steps = reach * np.arange(1, _STIFFNESS_POINTS + 1) / _STIFFNESS_POINTS
    return kept, steps


def _directional(steps: np.ndarray, magnons: np.ndarray) -> tuple[float, float]:
    """D along one direction from the spin-wave energies at the sizes steps:
    the fit of D q^2 + b q^4 + c q^6 to all of them, and the largest change
    from the fits of D q^2 + b q^4 to the first four, five and six."""
    fits = []
    for points, order in ((len(steps), 3), (4, 2), (5, 2), (len(steps), 2)):
        s, w = steps[:points], magnons[:points]
        design = np.column_stack([s ** (2 * (p + 1)) for p in range(order)])
        fits.append(np.linalg.lstsq(design, w, rcond=None)[0][0])
    return float(fits[0]), float(np.max(np.abs(np.array(fits[1:]) - fits[0])))


def _stiffness(
    directions: list[np.ndarray],
    steps: np.ndarray,
    magnons: np.ndarray,
    cartesian: np.ndarray,
) -> tuple[np.ndarray, float]:
    """The stiffness tensor (3, 3) meV Å² from D along the fitted directions
    and their images under the rotations, made symmetric under them, and
    the largest change between fits."""
    along, errors = zip(*(_directional(steps, w) for w in magnons))
    candidates = np.array(
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=float
    )
    candidates /= np.linalg.norm(candidates, axis=1)[:, None]
    values = np.empty(6)
    for i, u in enumerate(candidates):
        for d, v in zip(along, directions):
            images = v @ np.transpose(cartesian, (0, 2, 1))
            if np.abs(np.abs(images @ u) - 1.0).min() < 1e-6:
                values[i] = d
                break
    xx, yy, zz, xy, yz, xz = values
    tensor = np.diag([xx, yy, zz])
    tensor[0, 1] = tensor[1, 0] = xy - (xx + yy) / 2
    tensor[1, 2] = tensor[2, 1] = yz - (yy + zz) / 2
    tensor[0, 2] = tensor[2, 0] = xz - (xx + zz) / 2
    tensor = np.mean([c @ tensor @ c.T for c in cartesian], axis=0)
    return tensor, float(max(errors))


def _shells(
    cell: np.ndarray, counts: np.ndarray, energies: np.ndarray, rotations: np.ndarray
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """The exchange interactions of the stars of lattice vectors from the
    energies (meV) of the spirals of the whole mesh (mesh_points): the
    Fourier sum J(R) = -<dE(q) cos(q . R)> of each R of the supercell of the
    mesh, given to its shortest images, shared equally among images of one
    length, and the images grouped by the rotations that keep the
    supercell. Also every vector (V, 3) and the J of its star (V,)."""
    grid = energies.reshape(tuple(counts))
    # sum_q dE(q) exp(-2 pi i q . n), real as dE(-q) = dE(q)
    folded = -np.fft.fftn(grid).real / grid.size
    cells = np.indices(tuple(counts)).reshape(3, -1).T
    shifts = np.array(list(itertools.product(range(-2, 3), repeat=3)))
    kept = [
        r
        for r in rotations
        if np.allclose(np.round(r * counts[None, :] / counts[:, None]),
                       r * counts[None, :] / counts[:, None])
    ]  # fmt: skip
    rows: dict[tuple, list] = {}
    for n in cells:
        if not n.any():
            continue
        images = n + shifts * counts
        lengths = np.linalg.norm(images @ cell, axis=1)
        shortest = lengths.min()
        nearest = images[lengths < shortest * (1 + 1e-8) + 1e-10]
        value = folded[tuple(n)] / len(nearest)
        for v in nearest:
            rows[tuple(int(x) for x in v)] = [value, len(nearest) == 1]
    seen: set[tuple] = set()
    stars = []
    vectors: list[tuple] = []
    couplings: list[float] = []
    for v in sorted(rows, key=lambda v: (np.linalg.norm(np.array(v) @ cell), v)):
        if v in seen:
            continue
        orbit = {
            tuple(int(x) for x in sign * (r @ np.array(v)))
            for r in kept
            for sign in (1, -1)
        }
        orbit &= set(rows)
        seen |= orbit
        members = sorted(orbit, key=lambda w: tuple(np.round(np.array(w) @ cell, 8)))
        representative = np.array(members[-1])
        position = representative @ cell
        coupling = float(np.mean([rows[w][0] for w in orbit]))
        vectors += members
        couplings += [coupling] * len(members)
        stars.append(
            (
                *representative, *position, float(np.linalg.norm(position)), len(orbit),
                coupling, all(rows[w][1] for w in orbit),
            )
        )  # fmt: skip
    names = ("n1", "n2", "n3", "x", "y", "z", "distance", "count", "J", "inside")
    frame = pl.DataFrame(stars, schema=list(names), orient="row")
    frame = frame.with_columns(
        pl.col("n1", "n2", "n3", "count").cast(pl.Int32),
        pair_energy=2.0 * pl.col("J"),
    ).select(*names[:-1], "pair_energy", "inside")
    return frame, np.array(vectors, dtype=np.int64), np.array(couplings)


def _interpolate(
    q: np.ndarray, vectors: np.ndarray, couplings: np.ndarray
) -> np.ndarray:
    """dE(q) = sum_R J(R) (1 - cos(2 pi q . R)) at wave vectors q (Q, 3),
    fractions, from the lattice vectors (V, 3) and their J (V,), meV."""
    phases = 2 * np.pi * (q @ vectors.T)
    return (couplings * (1.0 - np.cos(phases))).sum(axis=1)


def _curie_rpa(vectors: np.ndarray, couplings: np.ndarray) -> float | None:
    """The Curie temperature of the random phase approximation, K: 2/3 of
    the harmonic mean of dE over the Brillouin zone, dE interpolated onto
    meshes off Γ ((i + 1/2) / n) and extrapolated by a quadratic in 1/n; None
    where dE is not positive on them."""
    means = []
    for n in _RPA_MESHES:
        # sum_R J(R) exp(-2 pi i (i + 1/2) . R / n) by one FFT of the mesh
        folded = np.zeros((n, n, n), dtype=complex)
        shift = np.exp(-1j * np.pi * vectors.sum(axis=1) / n)
        index = tuple((vectors.astype(np.int64) % n).T)
        np.add.at(folded, index, couplings * shift)
        energies = couplings.sum() - np.fft.fftn(folded).real
        if (energies <= 0).any():
            return None
        means.append(1.0 / np.mean(1.0 / energies))
    inverse = 1.0 / np.array(_RPA_MESHES, dtype=float)
    harmonic = float(np.polyfit(inverse, means, 2)[-1])
    return 2.0 / 3.0 * harmonic * 1e-3 / units.BOLTZMANN


__all__ = ["Exchange", "SpiralEnergies", "exchange", "spiral_energies"]
