# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The exchange interactions of every pair of the magnetic atoms of a cell, a
ferromagnet, an antiferromagnet or any other collinear order, from the response
of its one self-consistent field to small turns of the moments (the equations are
in calculators/_dft/transverse.py).

The convention is that of _magnetism.py: H = -sum_{i != j} J_ij e_i . e_j over the
unit vectors e along the moments, every pair counted twice and the moments inside
J, J > 0 ferromagnetic."""

import time
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import ArrayLike

from mdapy.calculators._base import Calculator
from mdapy.core.box import Box
from mdapy.core.result import Result
from mdapy.core.system import System
from mdapy.errors import InvalidParameter

# a moment below this, Bohr magnetons, is one that the others may induce
_SMALL = 0.3
# a mode of the turns lower than this part of the highest is a lower order
_LOWER = -2e-3
_COLUMNS = (
    ("wave", "{:d}", 6),
    ("q1", "{:.6f}", 11),
    ("q2", "{:.6f}", 11),
    ("q3", "{:.6f}", 11),
    ("seconds", "{:.1f}", 10),
)


@dataclass(frozen=True)
class PairExchange(Result):
    """The exchange interactions between all magnetic atoms of a collinear
    magnet. N is its magnetic atoms per cell and Q the wave vectors of the mesh.

    The model is H = -sum_{i != j} J_ij e_i . e_j over the unit vectors e along
    the moments, every pair counted twice, the moments inside J; J > 0 favors
    parallel moments and the energy of one pair is 2 J.

    Attributes
    ----------
    system : System
        The magnetic atoms alone, with their ``element``, ``magmoms`` (N, 3)
        float64, the moments along z in Bohr magnetons, all of the
        magnetization shared among them, and ``type`` (int32, 1 to N), one for
        each atom of the cell.
    bonds : polars.DataFrame
        One row per pair, from each atom of the cell, nearest first:
        ``first`` and ``second`` (int32, rows of ``system``), ``n1``, ``n2``,
        ``n3`` (int32, the cell of the second), ``x``, ``y``, ``z`` (float64,
        the vector to the second in Å), ``distance`` (float64, Å), ``J``
        (float64, meV), the moments of the atoms held in direction and all
        else free to follow, and ``J_bare`` (float64, meV), the field of each
        atom turned as one and nothing else following.
    shells : polars.DataFrame
        One row per star of bonds that the operations of the crystal relate,
        nearest first: ``first``, ``second``, ``n1`` to ``distance`` of one of
        them, ``count`` (int32, the bonds of the star from the first atom),
        ``J`` and ``J_bare`` (float64, meV), ``pair_energy`` (float64, 2 J in
        meV) and ``inside`` (bool, whether the star lies inside the
        Wigner–Seitz cell of the supercell of the mesh; a bond on its boundary
        shares its J among its images).
    moments : numpy.ndarray
        (N,) float64 the moments held, those of the spheres of the atoms in
        Bohr magnetons.
    waves : numpy.ndarray
        (Q, 3) float64 the wave vectors q of the mesh, fractions of the
        reciprocal lattice vectors.
    matrices : numpy.ndarray
        (Q, N, N) complex128 in meV, the sum over the cells R of ``J``
        exp(2πi q · (R + x_second - x_first)), x the fractional positions.
    sum_rule : float64
        By how much the turn of all moments together misses the energy zero,
        the largest of an atom in meV: what the bands left out would add to
        the interaction of each atom with itself, which no J holds.
    bands : int32
        The bands of each spin.
    mesh : numpy.ndarray
        (3,) int32 the wave vectors along each reciprocal lattice vector.
    """

    system: System
    bonds: pl.DataFrame
    shells: pl.DataFrame
    moments: np.ndarray
    waves: np.ndarray
    matrices: np.ndarray
    sum_rule: float
    bands: int
    mesh: np.ndarray


def pair_exchange(
    system: System,
    calculator: Calculator,
    *,
    mesh: int | ArrayLike,
    follow: str | tuple[str, ...] = (),
    bands: int | None = None,
    log: Any = None,
) -> PairExchange:
    """The exchange interactions of every pair of magnetic atoms of a collinear
    magnet, from one self-consistent field of its magnetic cell.

    Parameters
    ----------
    system : System
        The magnetic cell, periodic, with an ``element`` column.
    calculator : DFT
        The calculator of the magnetic order, collinear, with ``magmoms``;
        the atoms with a moment there are the magnetic ones. Norm-conserving
        pseudopotentials with LDA, PBE or PBEsol, with or without
        ``hubbard``. Its ``moment_radius`` is the radius of the spheres whose
        moments are held, by default that of ``constrain_moments``.
    mesh : int32 or (3,) int32
        The wave vectors along each reciprocal lattice vector, a divisor of
        the k-points.
    follow : str or tuple of str, optional
        The elements with ``magmoms`` whose moments are induced by the
        others: they turn as the others make them, and have no J. Default
        none.
    bands : int32, optional
        The bands of each spin in the response. Default four for each that
        holds electrons, at least 40.
    log : str, os.PathLike or stream, optional
        One flushed line per wave vector. Default none.

    Returns
    -------
    PairExchange
        The interactions, which ``SpinHamiltonian`` takes as its
        ``exchange``.

    Warns
    -----
    UserWarning
        If the moments of the order lose energy in a small turn, so that
        another order lies lower, or a magnetic atom has a moment below 0.3
        Bohr magnetons.

    Raises
    ------
    InvalidParameter
        If the calculator is not the DFT or has settings that the response
        does not take (noncollinear moments, spin-orbit coupling, spirals,
        held moments or a held magnetization, excitations, a charge,
        ``"hse"``, ``"r2scan"``, ultrasoft or PAW pseudopotentials,
        ``"methfessel-paxton"`` or ``"marzari-vanderbilt"`` smearing), no atom
        is magnetic, the mesh does not divide the k-points, or the bands are
        too few or do not fit the GPU.
    """
    if not callable(getattr(calculator, "_pair_exchange", None)):
        raise InvalidParameter("pair_exchange needs the DFT calculator")
    if not all(system.box.pbc):
        raise InvalidParameter("pair_exchange needs a box periodic along a, b and c")
    counts = np.broadcast_to(np.asarray(mesh), (3,))
    if not (np.issubdtype(counts.dtype, np.integer) and (counts >= 1).all()):
        raise InvalidParameter(f"mesh is one or three positive integers, not {mesh!r}")
    counts = counts.astype(np.int64)
    kpoints = np.asarray(calculator._kpoint_mesh(system), dtype=np.int64)
    if (kpoints % counts).any():
        raise InvalidParameter(
            f"the k-points {tuple(int(k) for k in kpoints)} are a multiple of the mesh "
            f"{tuple(int(c) for c in counts)} along each vector"
        )
    if bands is not None and not (
        isinstance(bands, (int, np.integer))
        and not isinstance(bands, bool)
        and bands > 0
    ):
        raise InvalidParameter(f"bands is a positive integer, not {bands!r}")
    magnetic = calculator._moment_sizes(system) > 0
    if not magnetic.any():
        raise InvalidParameter("pair_exchange needs magmoms: no atom has a moment")
    elements = np.array(system.table["element"].cast(str).to_list())
    follow = (follow,) if isinstance(follow, str) else tuple(follow)
    for name in follow:
        if not (magnetic & (elements == name)).any():
            raise InvalidParameter(
                f"follow names elements with magmoms in the system, not {name!r}"
            )
    induced = magnetic & np.isin(elements, follow)
    sites, followers = np.flatnonzero(magnetic & ~induced), np.flatnonzero(induced)
    if len(sites) == 0:
        raise InvalidParameter("follow leaves no atom whose moment is held")
    from mdapy.simulation._log import _apart, _Log, _machine

    _apart(log, calculator)
    writer = _Log(log)
    try:
        if writer.on:
            writer.title("exchange of pairs")
            writer.comment(
                f"{len(system)} atoms, {len(sites)} moments held, {len(followers)} that "
                f"follow; {counts[0]} x {counts[1]} x {counts[2]} wave vectors",
                f"calculator: {type(calculator).__name__}, its settings in its own record",
                f"machine: {_machine()}",
                "",
            )
            writer.columns(_COLUMNS)
        began = time.perf_counter()

        def on_wave(number: int, _: int, wave: np.ndarray) -> None:
            if writer.on:
                writer.row(number, *wave, time.perf_counter() - began)

        found = calculator._pair_exchange(
            system, kpoints, counts, sites, followers, bands, on_wave
        )
    finally:
        writer.close()
    return _result(system, elements, sites, counts, found)


def _result(
    system: System, elements: np.ndarray, sites: np.ndarray, counts: np.ndarray,
    found: dict[str, Any],
) -> PairExchange:  # fmt: skip
    """The result of DFT._pair_exchange, with its warnings."""
    small = np.abs(found["moments"]) < _SMALL
    if small.any():
        which = ", ".join(f"{i} ({elements[i]})" for i in sites[small])
        warnings.warn(
            f"the moments of atoms {which} are below {_SMALL} Bohr magnetons: if the "
            "other atoms induce them, name their element in follow",
            UserWarning,
            stacklevel=3,
        )
    held = found["held"]
    signs = np.sign(found["moments"])
    zero = int(np.flatnonzero(np.abs(found["waves"]).max(axis=1) < 1e-9)[0])
    own = signs * (held[zero].real @ signs)
    modes = np.linalg.eigvalsh(np.diag(own) - held)
    lowest = np.unravel_index(np.argmin(modes), modes.shape)
    if modes[lowest] < _LOWER * np.abs(modes).max():
        wave = ", ".join(f"{x:.3g}" for x in found["waves"][lowest[0]])
        warnings.warn(
            f"a small turn of the moments with the wave vector ({wave}) lowers the "
            "energy: the magnetic order of magmoms is not the ground state of these "
            "interactions",
            UserWarning,
            stacklevel=3,
        )
    bonds = found["bonds"]
    first, second = bonds["first"], bonds["second"]
    lengths = np.linalg.norm(bonds["vectors"], axis=1)
    order = np.lexsort((*bonds["cells"].T[::-1], second, np.round(lengths, 6), first))
    columns = {
        "first": first, "second": second,
        "n1": bonds["cells"][:, 0], "n2": bonds["cells"][:, 1], "n3": bonds["cells"][:, 2],
        "x": bonds["vectors"][:, 0], "y": bonds["vectors"][:, 1], "z": bonds["vectors"][:, 2],
        "distance": lengths, "J": bonds["values"][0], "J_bare": bonds["values"][1],
    }  # fmt: skip
    frame = pl.DataFrame({k: v[order] for k, v in columns.items()}).with_columns(
        pl.col("first", "second", "n1", "n2", "n3").cast(pl.Int32)
    )
    stars = (
        pl.DataFrame({**columns, "star": found["stars"], "inside": bonds["inside"]})
        .with_columns(pl.col("first", "second", "n1", "n2", "n3").cast(pl.Int32))
        .sort(
            "first",
            "distance",
            "second",
            "x",
            "y",
            "z",
            descending=[False] * 3 + [True] * 3,
        )
    )
    shells = (
        stars.group_by("star", maintain_order=True)
        .agg(
            pl.col(
                "first", "second", "n1", "n2", "n3", "x", "y", "z", "distance"
            ).first(),
            count=(pl.col("first") == pl.col("first").first()).sum().cast(pl.Int32),
            J=pl.col("J").mean(),
            J_bare=pl.col("J_bare").mean(),
            pair_energy=2.0 * pl.col("J").mean(),
            inside=pl.col("inside").all(),
        )
        .drop("star")
        .with_columns(near=pl.col("distance").round(5))
        .sort("near", "first", "second", "J", maintain_order=True)
        .drop("near")
    )
    magmoms = np.zeros((len(sites), 3))
    magmoms[:, 2] = found["shares"]
    box = system.box
    atoms = System(
        np.asarray(system["positions"])[sites],
        box=Box(box.matrix, origin=box.origin, pbc=box.pbc),
        elements=elements[sites].tolist(),
    ).with_columns(magmoms=magmoms, type=np.arange(1, len(sites) + 1, dtype=np.int32))
    return PairExchange(
        system=atoms,
        bonds=frame,
        shells=shells,
        moments=found["moments"],
        waves=found["waves"],
        # an atom with itself has none
        matrices=held - np.diag(np.einsum("qaa->a", held) / len(held)),
        sum_rule=found["sum_rule"],
        bands=found["bands"],
        mesh=counts.astype(np.int32),
    )


__all__ = ["PairExchange", "pair_exchange"]
