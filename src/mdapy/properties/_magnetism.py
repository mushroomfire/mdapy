# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Exchange interactions of a ferromagnet from the energies of flat spin
spirals: their Fourier sum on a mesh of wave vectors through Γ, the stiffness
of its spin waves from spirals of small q, and its Curie temperature in the
mean field and the random phase approximations; and its Dzyaloshinskii-Moriya
interaction from the first order of the spin-orbit coupling on flat spirals.

One convention throughout: H = -sum_{i != j} J_ij e_i . e_j over the unit
vectors e of the moments, every pair counted twice and the moments inside J,
J > 0 ferromagnetic. A flat spiral of wave vector q costs, per magnetic atom,
dE(q) = J(0) - J(q) with J(q) = sum_{j != 0} J_0j cos(q . R_0j); a spin wave
has the energy 4 dE(q) / m, m the moment per magnetic atom in Bohr
magnetons; k_B T_C is 2/3 of the mean of dE over the Brillouin zone in the
mean field approximation and 2/3 of its harmonic mean in the random phase
approximation (classical spins).

The energy of a spiral whose moments turn about the unit vector n, by q . r
counterclockwise, has in first order of the spin-orbit coupling the part
n . A(q), A(-q) = -A(q), and for small q A_a = sum_j D_aj q_j: per volume the
energy density sum_aj (D_aj / V) (e x de/dr_j)_a of a slowly varying unit
magnetization e. An operation g of the crystal takes A(q) to A(g q) =
det(g) g A(q)."""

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
# the spirals of the spiralization along a reciprocal lattice vector of N
# k-points: q = 2 m / N for m up to this, and the least N
_SPIRALS = 3
_LEAST_KPOINTS = 12
# a warning when the moment of the magnetic atom changes by more than this
# fraction over the spirals of the mesh
_MOMENT_CHANGE = 0.1

_SPIRAL_COLUMNS = (
    ("spiral", "{:d}", 8),
    ("q1", "{:.6f}", 11),
    ("q2", "{:.6f}", 11),
    ("q3", "{:.6f}", 11),
    ("energy", "{:.6f}", 14),
    ("moment", "{:.4f}", 10),
    ("iterations", "{:d}", 12),
)
_DMI_COLUMNS = tuple((f"dmi_{x}", "{:.6f}", 12) for x in "xyz")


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
        (Q,) float64 the energy of each spiral less that of the ferromagnet,
        meV per magnetic atom.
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
    dmi : numpy.ndarray or None
        (Q, 3) float64 with ``spin_orbit``, the energy of each spiral in first
        order of the spin-orbit coupling if its moments turn about x, y or z
        of the crystal, meV per magnetic atom; about a unit vector n it is
        n . dmi. None otherwise.
    dmi_atoms : numpy.ndarray or None
        (Q, N, 3) float64 the part of the spin-orbit coupling of each atom in
        ``dmi``, meV per magnetic atom.
    """

    waves: np.ndarray
    cartesian: np.ndarray
    energies: np.ndarray
    moments: np.ndarray
    ferromagnet: np.ndarray
    magnetization: float
    magnetic: np.ndarray
    iterations: np.ndarray
    dmi: np.ndarray | None = None
    dmi_atoms: np.ndarray | None = None


@dataclass(frozen=True)
class Spiralization(Result):
    """The Dzyaloshinskii-Moriya interaction of a ferromagnet for slowly
    varying moments, from flat spin spirals of small q.

    A spiral of wave vector q whose moments turn about the unit vector n, by
    q . r counterclockwise seen against n, has the energy n . D q per cell in
    first order of q and of the spin-orbit coupling, D the tensor here.

    Attributes
    ----------
    tensor : numpy.ndarray
        (3, 3) float64 D in meV Å per cell, rows the axis n about which the
        moments turn, columns the direction of q, Cartesian.
    density : numpy.ndarray
        (3, 3) float64 D over the volume of the cell, mJ/m².
    error : float64
        The largest change of D along a direction between fits of different
        ranges and orders in q, or what the tensor misses of the energies of
        the spirals if that is more, meV Å per cell. Not the errors of the
        k-points, the smearing, the cutoff or the functional.
    stiffness : numpy.ndarray or None
        (3, 3) float64 the exchange stiffness S in meV Å² per cell, the energy
        of a flat spiral without spin-orbit coupling being q . S q; None
        where the directions of the spirals do not determine it.
    spirals : polars.DataFrame
        One row per spiral: ``q1``, ``q2``, ``q3`` (float64, fractions of the
        reciprocal lattice vectors), ``qx``, ``qy``, ``qz`` (float64, 1/Å),
        ``energy`` (float64, meV per cell, without spin-orbit coupling against
        the ferromagnet), ``dmi_x``, ``dmi_y``, ``dmi_z`` (float64, meV per
        cell, the energy in first order of the spin-orbit coupling of the
        moments turning about x, y and z), ``field_x``, ``field_y``,
        ``field_z`` (float64, the same on the k-points of the field alone),
        ``moment`` (float64, Bohr magnetons, the largest moment of the
        spheres of the atoms) and ``iterations`` (int32).
    mesh : numpy.ndarray
        (3,) int32 the k-points of the spin-orbit coupling along each
        reciprocal lattice vector.
    field_mesh : numpy.ndarray
        (3,) int32 those of the self-consistent fields.
    """

    tensor: np.ndarray
    density: np.ndarray
    error: float
    stiffness: np.ndarray | None
    spirals: pl.DataFrame
    mesh: np.ndarray
    field_mesh: np.ndarray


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
        ranges and orders, or what the tensor misses of D along a direction if
        that is more, meV Å².
    curie_mean_field : float64
        The Curie temperature in the mean field approximation, K.
    curie_rpa : float64 or None
        That in the random phase approximation, K; None where a spiral of
        the mesh, or the energy interpolated between them, lies at or below
        the ferromagnet.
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
    spin_orbit: bool = False,
    log: Any = None,
) -> SpiralEnergies:
    """The energies of flat spin spirals of a crystal against its ferromagnet.

    Each moment of ``magmoms`` keeps its size and lies in the plane normal to
    z, turned by 2π q · x at the fractional position x of its atom and by
    2π q · R in the cell at R. Every spiral and the ferromagnet run on one
    density cutoff, without symmetry and from cold. Where q / 2 is a k-point,
    each spin of a spiral has the plane waves within the cutoff at its own
    wave vectors, k - q / 2 and k + q / 2, over the mesh those of the
    ferromagnet. Elsewhere both spins have the plane waves of k, so that the
    energy is smooth in q down to the ferromagnet.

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
    spin_orbit : bool, optional
        Also the first order of the spin-orbit coupling in the energy of each
        spiral, ``dmi``, from fully relativistic pseudopotentials; q / 2 of
        every spiral is then a k-point. Default False.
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
        ``magmoms``, or waves are not (Q, 3); with ``spin_orbit`` if no
        pseudopotential is fully relativistic or q / 2 of a spiral is not a
        k-point.
    """
    q = np.atleast_2d(np.asarray(waves, dtype=float))
    if q.ndim != 2 or q.shape[1] != 3 or not np.isfinite(q).all():
        raise InvalidParameter("waves are (3,) or (Q, 3) finite fractions")
    return _run_spirals(system, calculator, q, spin_orbit, None, log)[0]


def _run_spirals(
    system: System,
    calculator: Calculator,
    q: np.ndarray,
    spin_orbit: bool,
    counts: tuple[int, int, int] | None,
    log: Any,
) -> tuple[SpiralEnergies, np.ndarray | None]:
    """spiral_energies, with the first order of the spin-orbit coupling on
    the mesh counts, and that on the mesh of the field, (Q, 3) in meV per
    magnetic atom."""
    _magnetic_rows(system, calculator)
    from mdapy.simulation._log import _apart, _Log, _machine

    _apart(log, calculator)
    writer = _Log(log)
    reciprocal = 2 * np.pi * np.linalg.inv(system.box.matrix).T
    # where q / 2 is no k-point the plane waves of k - q / 2 and k + q / 2 are
    # not those of the ferromagnet, and the energy jumps as they cross the
    # cutoff: both spins then on the plane waves of k
    steps = np.asarray(calculator._kpoint_mesh(system), dtype=float)
    half = 0.5 * q * steps
    apart = np.abs(half - np.round(half)).max(axis=1) > 1e-9
    if spin_orbit and apart.any():
        # with q off the mesh the k-points k - q / 2 of the spin up and k + q / 2
        # of the spin down are not one set, and even without moments their sums
        # differ; with q / 2 on it they are the mesh of the ferromagnet too
        raise InvalidParameter(
            f"with spin_orbit, q / 2 of every spiral is a k-point: q {q[apart][0].tolist()} "
            f"is not, of the k-points {tuple(int(n) for n in steps)}"
        )
    try:
        if writer.on:
            writer.title("flat spin spirals")
            writer.comment(
                f"{len(system)} atoms, {len(q)} spirals and the ferromagnet (spiral 0), "
                f"{int(apart.sum())} of them with both spins on the plane waves of k",
                f"calculator: {type(calculator).__name__}, its settings in its own record",
                f"machine: {_machine()}",
                "energy in meV per magnetic atom against the ferromagnet; moment the "
                "largest of the spheres in Bohr magnetons",
                *(
                    [
                        "dmi_x, dmi_y, dmi_z the first order of the spin-orbit coupling, the "
                        "moments turning about x, y, z, in meV per magnetic atom"
                    ]
                    if spin_orbit
                    else []
                ),
                "",
            )
            writer.columns(_SPIRAL_COLUMNS + (_DMI_COLUMNS if spin_orbit else ()))
        rows: list[dict] = []

        def on_each(i: int, row: dict) -> None:
            rows.append(row)
            if not writer.on:
                return
            per_atom = 1e3 / (row["sizes"] > 0).sum()
            energy = (row["energy"] - rows[0]["energy"]) * per_atom
            size = np.linalg.norm(row["moments"], axis=1).max()
            wave = np.zeros(3) if i == 0 else q[i - 1]
            first = (
                (row["first_order"].sum(axis=0) * per_atom).tolist()
                if spin_orbit
                else []
            )
            writer.row(i, *wave, energy, size, row["iterations"], *first)

        calculator._spirals(
            system,
            np.vstack([np.zeros((1, 3)), q]),
            on_each,
            centred=np.concatenate([[False], apart]),
            **(dict(spin_orbit=True, counts=counts) if spin_orbit else {}),
        )
    finally:
        writer.close()
    first = rows[0]
    magnetic = first["sizes"] > 0
    count = int(magnetic.sum())
    spirals = rows[1:]
    dmi = {}
    of_field = None
    if spin_orbit:
        atoms = np.array([r["first_order"] for r in spirals]) * 1e3 / count
        dmi = {"dmi": atoms.sum(axis=1), "dmi_atoms": atoms}
        of_field = np.array([r["of_field"].sum(axis=0) for r in spirals]) * 1e3 / count
    result = SpiralEnergies(
        waves=q,
        cartesian=q @ reciprocal,
        energies=np.array(
            [(r["energy"] - first["energy"]) * 1e3 / count for r in spirals]
        ),
        moments=np.array([np.linalg.norm(r["moments"], axis=1) for r in spirals]),
        ferromagnet=np.linalg.norm(first["moments"], axis=1),
        magnetization=float(np.linalg.norm(first["magnetization"]) / count),
        magnetic=magnetic,
        iterations=np.array([r["iterations"] for r in spirals], dtype=np.int32),
        **dmi,
    )
    return result, of_field


def spiralization(
    system: System,
    calculator: Calculator,
    *,
    mesh: int | ArrayLike | None = None,
    log: Any = None,
) -> Spiralization:
    """The Dzyaloshinskii-Moriya interaction of a ferromagnet without
    inversion symmetry, the spin-orbit coupling in first order on flat spin
    spirals of small q.

    The spirals lie along as few reciprocal lattice vectors as the symmetry of
    the crystal needs for the whole tensor, those with the most k-points: along
    one with N, q is 2/N, 4/N and 6/N of it, so that q / 2 is a k-point.

    Parameters
    ----------
    system : System
        The cell, periodic, with an ``element`` column.
    calculator : DFT
        The calculator of the ferromagnet, with ``magmoms``, without
        ``spin_spiral`` and ``spin_orbit``; norm-conserving pseudopotentials,
        of the atoms with spin-orbit coupling fully relativistic ones. Its
        k-points are at least 12 along the reciprocal lattice vectors of the
        spirals.
    mesh : int32 or (3,) int32, optional
        The k-points of the spin-orbit coupling along each reciprocal lattice
        vector, in one pass at the density of each spiral; a multiple of
        those of the calculator along the vectors of the spirals. Default
        those of the calculator.
    log : str, os.PathLike or stream, optional
        One flushed line per spiral. Default none.

    Returns
    -------
    Spiralization
        The tensor per cell and per volume, its error of the fit, the
        exchange stiffness and the spirals.

    Raises
    ------
    InvalidParameter
        If the symmetry of the crystal leaves no such interaction, as with
        inversion; if the k-points are too few or ``mesh`` is not a multiple
        of them; or if the calculator takes no spirals or has no fully
        relativistic pseudopotential (see ``spiral_energies``).
    """
    _magnetic_rows(system, calculator)
    field_mesh = tuple(int(n) for n in calculator._kpoint_mesh(system))
    counts = field_mesh
    if mesh is not None:
        given = np.asarray(mesh)
        if (
            given.shape not in ((), (3,))
            or not np.issubdtype(given.dtype, np.integer)
            or (given < 1).any()
        ):
            raise InvalidParameter(
                f"mesh is one or three positive integers, not {mesh!r}"
            )
        counts = tuple(int(n) for n in np.broadcast_to(given, (3,)))
    cell = np.asarray(system.box.matrix, dtype=float)
    reciprocal = 2 * np.pi * np.linalg.inv(cell).T
    _, cartesian = _point_group(system, calculator._moment_sizes(system))
    units_of = reciprocal / np.linalg.norm(reciprocal, axis=1)[:, None]
    axes = _spiral_axes(units_of, cartesian, field_mesh)
    if min(field_mesh[i] for i in axes) < _LEAST_KPOINTS:
        raise InvalidParameter(
            f"the spirals along the reciprocal lattice vectors {[i + 1 for i in axes]} need at "
            f"least {_LEAST_KPOINTS} k-points along each, not those of {field_mesh}"
        )
    if any(counts[i] % field_mesh[i] for i in axes):
        raise InvalidParameter(
            f"mesh {counts} is a multiple of the k-points {field_mesh} along the reciprocal "
            f"lattice vectors {[i + 1 for i in axes]} of the spirals, so that q / 2 is on both"
        )
    waves = np.zeros((len(axes) * _SPIRALS, 3))
    for a, i in enumerate(axes):
        for m in range(_SPIRALS):
            waves[a * _SPIRALS + m, i] = 2 * (m + 1) / field_mesh[i]
    result, of_field = _run_spirals(system, calculator, waves, True, counts, log)
    per_cell = int(result.magnetic.sum())
    energies, first = result.energies * per_cell, result.dmi * per_cell
    parts = _spiralization_of(
        units_of[axes],
        np.linalg.norm(result.cartesian, axis=1).reshape(len(axes), _SPIRALS),
        first.reshape(len(axes), _SPIRALS, 3),
        energies.reshape(len(axes), _SPIRALS),
        cartesian,
    )
    columns = {f"q{i + 1}": result.waves[:, i] for i in range(3)}
    columns |= {f"q{x}": result.cartesian[:, i] for i, x in enumerate("xyz")}
    columns["energy"] = energies
    columns |= {f"dmi_{x}": first[:, i] for i, x in enumerate("xyz")}
    columns |= {f"field_{x}": of_field[:, i] * per_cell for i, x in enumerate("xyz")}
    columns["moment"] = result.moments.max(axis=1)
    columns["iterations"] = result.iterations
    return Spiralization(
        density=parts["tensor"]
        / abs(np.linalg.det(cell))
        * units.EV_PER_A2_TO_J_PER_M2,
        spirals=pl.DataFrame(columns, schema_overrides={"iterations": pl.Int32}),
        mesh=np.array(counts, dtype=np.int32),
        field_mesh=np.array(field_mesh, dtype=np.int32),
        **parts,
    )


def _allowed(cartesian: np.ndarray, axial: bool) -> np.ndarray:
    """(K, 3, 3) an orthonormal basis of the tensors that the operations of
    the crystal keep: T = det(g) g T g^T of an axial vector (rows) and a polar
    one (columns), or symmetric tensors T = g T g^T."""
    average = np.zeros((9, 9))
    for g in cartesian:
        average += np.kron(g, g) * (np.linalg.det(g) if axial else 1.0)
    average /= len(cartesian)
    if not axial:
        swap = np.eye(9).reshape(3, 3, 9).transpose(1, 0, 2).reshape(9, 9)
        average = average @ (np.eye(9) + swap) / 2
    values, vectors = np.linalg.eigh((average + average.T) / 2)
    return vectors[:, values > 0.5].T.reshape(-1, 3, 3)


def _spiral_axes(
    directions: np.ndarray, cartesian: np.ndarray, counts: tuple[int, int, int]
) -> list[int]:
    """The fewest of the three directions (unit vectors) along which spirals
    determine every tensor D that the operations of the crystal keep, of as
    few those with the most k-points."""
    basis = _allowed(cartesian, True)
    if len(basis) == 0:
        raise InvalidParameter(
            "the symmetry of the crystal leaves no Dzyaloshinskii-Moriya interaction of "
            "slowly varying moments (inversion, or mirrors and rotations together)"
        )
    choices = [c for n in (1, 2, 3) for c in itertools.combinations(range(3), n)]
    # the sort keeps the order of what is alike
    choices.sort(key=lambda c: (len(c), -float(np.prod([counts[i] for i in c]))))
    for chosen in choices:
        seen = np.einsum("kaj,dj->kda", basis, directions[list(chosen)])
        if np.linalg.matrix_rank(seen.reshape(len(basis), -1), tol=1e-6) == len(basis):
            break
    return list(chosen)


def _fits(steps: np.ndarray, values: np.ndarray, power: int) -> tuple[Any, Any]:
    """The first coefficient of values (S, ...) = c_1 q^p + c_2 q^(p + 2) +
    c_3 q^(p + 4), p the power, through the three sizes q of steps, and its
    largest change to the fits of two terms to the first two and to all."""
    flat = values.reshape(len(steps), -1)
    found = []
    for points, order in ((3, 3), (2, 2), (3, 2)):
        design = np.column_stack(
            [steps[:points] ** (power + 2 * p) for p in range(order)]
        )
        found.append(np.linalg.lstsq(design, flat[:points], rcond=None)[0][0])
    change = np.abs(np.array(found[1:]) - found[0]).max(axis=0)
    return found[0].reshape(values.shape[1:]), change.reshape(values.shape[1:])


def _spiralization_of(
    directions: np.ndarray,
    steps: np.ndarray,
    first: np.ndarray,
    energies: np.ndarray,
    cartesian: np.ndarray,
) -> dict[str, Any]:
    """The tensor D (meV Å), its error and the stiffness from the spirals of
    sizes steps (A, 3) along the directions (A, 3): their first order of the
    spin-orbit coupling (A, 3, 3), the last the axis of the moments, and
    their energies without it (A, 3), meV per cell."""
    basis = _allowed(cartesian, True)
    along, errors = zip(*(_fits(s, x, 1) for s, x in zip(steps, first)))
    seen = np.einsum("kaj,dj->kda", basis, directions).reshape(len(basis), -1)
    found = np.linalg.lstsq(seen.T, np.ravel(along), rcond=None)[0]
    tensor = np.einsum("k,kaj->aj", found, basis)
    missed = np.abs(directions @ tensor.T - np.array(along)).max()
    stiffness = None
    basis = _allowed(cartesian, False)
    seen = np.einsum("kij,di,dj->kd", basis, directions, directions)
    if np.linalg.matrix_rank(seen, tol=1e-6) == len(basis):
        curvature = [float(_fits(s, e, 2)[0]) for s, e in zip(steps, energies)]
        found = np.linalg.lstsq(seen.T, np.array(curvature), rcond=None)[0]
        stiffness = np.einsum("k,kij->ij", found, basis)
    return {
        "tensor": tensor,
        "error": float(max(np.max(errors), missed)),
        "stiffness": stiffness,
    }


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
    small = result.energies[len(first) :].reshape(len(directions), len(steps))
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
        if curie_rpa is None:
            warnings.warn(
                "between the spirals of the mesh the energy interpolated by the "
                "exchange interactions falls below the ferromagnet: no Curie "
                "temperature in the random phase approximation; try a finer mesh",
                UserWarning,
                stacklevel=3,
            )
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
    from mdapy.calculators._dft.calculator import BOHR

    elements = system.table["element"].cast(str).to_list()
    species = list(dict.fromkeys(elements))
    found = symmetry.operations(
        system.box.matrix / BOHR,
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
    """The stiffness tensor (3, 3) meV Å², the symmetric tensor nearest in
    least squares to D along the fitted directions and all their images under
    the rotations, and its error: the largest change of D along a direction
    between fits, or what the tensor misses of D along a direction if that
    is more."""
    along, errors = zip(*(_directional(steps, w) for w in magnons))
    pairs = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))
    rows, values = [], []
    for d, v in zip(along, directions):
        for u in v @ np.transpose(cartesian, (0, 2, 1)):
            rows.append([u[i] * u[j] * (1.0 if i == j else 2.0) for i, j in pairs])
            values.append(d)
    found = np.linalg.lstsq(np.array(rows), np.array(values), rcond=None)[0]
    tensor = np.zeros((3, 3))
    for (i, j), value in zip(pairs, found):
        tensor[i, j] = tensor[j, i] = value
    missed = max(abs(d - v @ tensor @ v) for d, v in zip(along, directions))
    return tensor, float(max(*errors, missed))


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


__all__ = [
    "Exchange",
    "SpiralEnergies",
    "Spiralization",
    "exchange",
    "spiral_energies",
    "spiralization",
]
