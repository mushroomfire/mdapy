# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The self-consistent field of a cell on the GPU, in hartree atomic units: the
setup on the host (the grid, the k-points, V_loc, the core charge and the first
density from the pseudopotentials, the Ewald energy), then one call of
the module _dft of the GPU part for the whole loop."""

import math

import numpy as np

from mdapy.core._together import together

from . import augmentation, core_kinetic, excited, loader, paw, radial
from . import constraint as constraints
from . import dipole as dipoles
from . import ewald as ewalds
from . import symmetry as symmetries
from .spin_orbit import spin_angles
from .spin_orbit import strengths as spin_orbit_strengths

_FUNCTIONALS = {
    "PBE": "pbe_pw",
    "SLA PW PBX PBC": "pbe_pw",
    "SLA PW PBE PBE": "pbe_pw",
    "PBESOL": "pbesol_pw",
    "SLA PW PSX PSC": "pbesol_pw",
    "PW": "lda_pw",
    "LDA": "lda_pw",
    "SLA PW NOGX NOGC": "lda_pw",
}
# the free energies of exchange and correlation, which depend on the
# temperature of the electrons
THERMAL = ("lda_gdsmfb", "kdt16")
# the occupation below which the highest bands do not enter a propagation:
# together less than 1e-8 of an electron
_LEFT_OUT = 1e-10


def functional_of(pseudos) -> str:
    """The functional of the pseudopotentials, which must agree; the names of
    their headers taken without the spaces between their parts."""
    found = set()
    for pp in pseudos:
        name = " ".join(pp.functional.upper().split())
        if name not in _FUNCTIONALS:
            raise ValueError(f"no functional {name!r} here; PBE, PBEsol or PW LDA")
        found.add(_FUNCTIONALS[name])
    if len(found) != 1:
        raise ValueError(
            f"the pseudopotentials were made with different functionals: {sorted(found)}"
        )
    return found.pop()


def on_grid(components: np.ndarray, miller: np.ndarray, grid) -> np.ndarray:
    """The real function on the grid of Fourier components on a sphere."""
    box = np.zeros(tuple(grid), dtype=complex)
    m = np.mod(miller, grid)
    box[m[:, 0], m[:, 1], m[:, 2]] = components
    return np.fft.ifftn(box).real * box.size


def resampled(values: np.ndarray, grid) -> np.ndarray:
    """A real function (..., n1, n2, n3) of a grid on another one, by the
    Fourier components that both hold; its mean stays."""
    old = values.shape[-3:]
    if old == tuple(grid):
        return values
    source, target = [], []
    for n, m in zip(old, grid):
        k = np.fft.fftfreq(n, 1.0 / n).round().astype(int)
        keep = np.flatnonzero(2 * np.abs(k) < min(n, m))
        source.append(keep)
        target.append(k[keep] % m)
    out = np.zeros((*values.shape[:-3], *grid), dtype=complex)
    axes = (-3, -2, -1)
    out[(..., *np.ix_(*target))] = np.fft.fftn(values, axes=axes)[
        (..., *np.ix_(*source))
    ]
    return np.fft.ifftn(out, axes=axes).real * (math.prod(grid) / math.prod(old))


def form_factors(cell, pseudos, miller, slopes=False, neutral=True):
    """The form factors of each species on the sphere of the density, (species,
    n), per unit volume of the cell: of V_loc, of rho_core (None without core
    charges) and of the free atom, interpolated from their tables; with slopes
    also their derivatives by |G| at a fixed volume, in the same order, for the
    stress. The free atom made neutral (radial.neutral_atom), or with neutral
    False that of the file, PP_RHOATOM."""
    volume = abs(np.linalg.det(cell))
    q = np.linalg.norm(miller @ (2 * math.pi * np.linalg.inv(cell).T), axis=1)

    def each(transform, core=False):
        return np.array([
            np.zeros(len(q)) if core and pp.core is None else transform(pp)
            for pp in pseudos
        ])  # fmt: skip

    has_core = any(pp.core is not None for pp in pseudos)
    local = each(lambda pp: radial.local_potential(pp, q, volume))

    def free(pp):
        return radial.neutral_atom(pp) if neutral else pp.atom

    atom = each(lambda pp: radial.radial_density(free(pp), pp, q, volume, False))
    core = None
    if has_core:
        core = each(
            lambda pp: radial.radial_density(pp.core, pp, q, volume, True), True
        )
    if not slopes:
        return local, core, atom
    local_slope = each(lambda pp: radial.local_potential_slope(pp, q, volume))
    core_slope = None
    if has_core:
        core_slope = each(
            lambda pp: radial.radial_density_slope(pp.core, pp, q, volume, True), True
        )
    atom_slope = each(
        lambda pp: radial.radial_density_slope(free(pp), pp, q, volume, False)
    )
    return local, core, atom, local_slope, core_slope, atom_slope


def core_tau_factors(cell, pseudos, miller, slopes=False) -> tuple:
    """The form factors (species, n) of the kinetic energy density of the
    cores, as form_factors gives those of rho_core, and with slopes their
    derivatives by |G|, None without; (None, None) if no species has any."""
    if all(pp.core_tau is None for pp in pseudos):
        return None, None
    volume = abs(np.linalg.det(cell))
    q = np.linalg.norm(miller @ (2 * math.pi * np.linalg.inv(cell).T), axis=1)

    def each(transform):
        return np.array([
            np.zeros(len(q)) if pp.core_tau is None
            else transform(pp.core_tau, pp, q, volume, True)
            for pp in pseudos
        ])  # fmt: skip

    return each(radial.radial_density), each(
        radial.radial_density_slope
    ) if slopes else None


def phonon_operations(
    cutoff, grid, positions, kinds, q, rotations, translations, reversals, cell
):
    """What the response to displacements of wave vector q (fractions of the
    reciprocal vectors) takes of operations x -> R x + t of the crystal that
    keep q, or take it to -q and are joined with time reversal (reversals
    true), each to within a reciprocal lattice vector, PhononSymmetry of
    dft/response/phonon.h. The components kept are those with |q + G|^2 / 2
    within cutoff (hartree), which the products of the bands of k and of k +
    q fill, where the box of the grid holds them; positions (N, 3) are
    fractions of the rows of cell. Seven
    arrays: the places (n,) of the components kept (those alone at their
    place in the box), their Miller indices (n, 3), of each operation the
    place (n,) of the component each takes its value from (-1 outside the
    kept ones), its 13 numbers (the rotation on Cartesian vectors, t, the
    reversal), the atom (N,) it takes to each atom, exp(iq.L) as (re, im)
    of each atom, L the cells its source moves by, and the rotations of the
    real harmonics (those of payload of symmetry.py)."""
    q = np.asarray(q, dtype=float)
    rotations = np.asarray(rotations)
    grid = np.asarray(grid, dtype=np.int64)
    reciprocal = 2 * math.pi * np.linalg.inv(np.asarray(cell, dtype=float)).T
    # every Miller index within the largest wave vector of each direction;
    # a shell at the cutoff itself is whole
    reach = math.sqrt(2.0 * cutoff) * np.linalg.norm(np.asarray(cell), axis=1)
    most = np.floor(reach / (2 * math.pi) + np.abs(q)).astype(np.int64) + 1
    indices = np.stack(
        np.meshgrid(*(np.arange(-m, m + 1) for m in most), indexing="ij"), axis=-1
    ).reshape(-1, 3)
    norms = np.linalg.norm((indices + q) @ reciprocal, axis=1)
    indices = indices[0.5 * norms**2 <= cutoff * (1.0 + 1e-10)]
    wrapped = np.mod(indices, grid)
    places = (wrapped[:, 0] * grid[1] + wrapped[:, 1]) * grid[2] + wrapped[:, 2]
    # the components that share their place in the box with no other
    _, first, counts = np.unique(places, return_index=True, return_counts=True)
    alone = np.sort(first[counts == 1])
    indices, places = indices[alone], places[alone]
    low = indices.min(axis=0)
    span = indices.max(axis=0) - low + 1
    table = np.full(tuple(span), -1, dtype=np.int64)
    table[tuple((indices - low).T)] = places
    positions = np.asarray(positions, dtype=float)
    kinds = np.asarray(kinds)
    lattice = np.asarray(cell, dtype=float).T  # vectors as columns
    inverse = np.linalg.inv(lattice)
    n = len(positions)
    maps, turns, sources, phases = [], [], [], []
    for r, t, back in zip(rotations, np.asarray(translations, dtype=float), reversals):
        sign = -1.0 if back else 1.0
        # R q = sign q + G0 in Cartesian vectors: the fractions turn by R^-T
        whole = np.linalg.solve(r.T.astype(float), q) - sign * q
        g0 = np.rint(whole).astype(np.int64)
        if np.abs(whole - g0).max() > 1e-6:
            raise ValueError("an operation of phonon does not keep its wave vector")
        # the Miller indices R^T (m - G0), or -R^T (m + G0) with time reversal
        source = (indices - g0) @ r if not back else -((indices + g0) @ r)
        at = source - low
        inside = ((at >= 0) & (at < span)).all(axis=1)
        found = np.full(len(indices), -1, dtype=np.int64)
        found[inside] = table[tuple(at[inside].T)]
        maps.append(found)
        cartesian = lattice @ r @ inverse
        turns.append(np.concatenate([cartesian.ravel(), t, [1.0 if back else 0.0]]))
        images = positions @ r.T + t
        apart = images[:, None, :] - positions[None, :, :]
        off = np.linalg.norm((apart - np.round(apart)) @ lattice.T, axis=2)
        off[kinds[:, None] != kinds[None, :]] = np.inf
        to = np.argmin(off, axis=1)
        if len(set(to.tolist())) != n or not (off[np.arange(n), to] < 1e-3).all():
            raise ValueError("an operation of phonon takes an atom to none")
        moved = np.round(apart[np.arange(n), to])
        turn = np.exp(2j * math.pi * (moved @ q))
        back_to = np.empty(n, dtype=np.int32)
        back_to[to] = np.arange(n, dtype=np.int32)
        phase = np.empty(n, dtype=complex)
        phase[to] = turn
        sources.append(back_to)
        phases.append(np.stack([phase.real, phase.imag], axis=1).ravel())
    blocks = symmetries.harmonics(np.array(turns)[:, :9].reshape(-1, 3, 3))
    return (
        np.ascontiguousarray(places, dtype=np.int64),
        np.ascontiguousarray(indices, dtype=np.int32),
        np.ascontiguousarray(maps, dtype=np.int64),
        np.ascontiguousarray(turns, dtype=float),
        np.ascontiguousarray(sources, dtype=np.int32),
        np.ascontiguousarray(phases, dtype=float),
        np.ascontiguousarray(
            [np.concatenate([b.ravel() for b in op]) for op in blocks]
        ),
    )


def _pairs(values) -> np.ndarray:
    """Complex values as pairs (re, im) along the last axis, one row of the
    grid after another."""
    return np.ascontiguousarray(values, dtype=complex).view(float)


def first_density(atom_f, positions, kinds, pseudos, miller, magmoms=None):
    """rho_atom(G) and the magnetization of the atoms (None without magmoms) on
    the sphere of the density, from the form factors of the free atoms (species,
    n): each times the structure factor of its atoms on the GPU; the
    magnetization is the density of each atom times its moment over its
    valence."""
    _dft = loader.module()
    tau = np.ascontiguousarray(positions, dtype=float)
    kinds = np.ascontiguousarray(kinds, dtype=np.int32)
    m = np.ascontiguousarray(miller, dtype=np.int32)
    factors = np.ascontiguousarray(atom_f, dtype=float)
    atom = _dft.structure_sum(m, tau, kinds, np.ones(len(kinds)), factors)
    moment = None
    if magmoms is not None:
        valence = np.array([pseudos[k].valence for k in kinds])
        weights = np.ascontiguousarray(np.asarray(magmoms, dtype=float) / valence)
        moment = _dft.structure_sum(m, tau, kinds, weights, factors)
    return atom, moment


def radial_parts(cell, positions, kinds, pseudos, miller, magmoms=None):
    """V_loc(G), rho_core(G) (None without core charges), rho_atom(G) and the
    magnetization of the atoms (None without magmoms) on the sphere of the
    density: the form factors of each species times the structure factor of
    its atoms; the magnetization is the density of each atom times its moment
    over its valence. In NumPy, the reference of first_density."""
    local_f, core_f, atom_f = form_factors(cell, pseudos, miller)
    phases = np.exp(-2j * math.pi * (miller @ np.asarray(positions, dtype=float).T))
    kinds = np.asarray(kinds)
    local = (phases * local_f[kinds].T).sum(axis=1)
    atom = (phases * atom_f[kinds].T).sum(axis=1)
    core = None if core_f is None else (phases * core_f[kinds].T).sum(axis=1)
    moment = None
    if magmoms is not None:
        valence = np.array([pseudos[k].valence for k in kinds])
        moment = (
            phases * (atom_f[kinds] * (np.asarray(magmoms) / valence)[:, None]).T
        ).sum(axis=1)
    return local, core, atom, moment


def _orbital_pair(pseudo, found):
    """Whether the orbitals found are those of j = l - 1/2 and l + 1/2 of one
    l of a fully relativistic pseudopotential."""
    if len(found) != 2:
        return False
    a, b = (pseudo.orbitals[i] for i in found)
    if a.angular != b.angular or a.total_angular is None or b.total_angular is None:
        return False
    return sorted([a.total_angular, b.total_angular]) == [
        a.angular - 0.5,
        a.angular + 0.5,
    ]


def _with_orbital(matrix, size, identity):
    """matrix (2 w, 2 w) of the projector columns of a species on spinors,
    rows and columns (spin, column), with size columns of its Hubbard orbital
    before those of each spin: the identity there, or zero."""
    width = matrix.shape[0] // 2
    grown = width + size
    out = np.zeros((2 * grown, 2 * grown), dtype=complex)
    for s in range(2):
        for t in range(2):
            out[
                s * grown + size : (s + 1) * grown, t * grown + size : (t + 1) * grown
            ] = matrix[s * width : (s + 1) * width, t * width : (t + 1) * width]
    if identity:
        for s in range(2):
            out[s * grown : s * grown + size, s * grown : s * grown + size] = np.eye(
                size
            )
    return out


def _hubbard_blocks(kinds, angular, hubbard_of):
    """Of each atom where its packed pairs start, its width, and for a
    Hubbard atom where its orbital starts among its functions and its l."""
    rows, start = [], 0
    for s in kinds:
        width = sum(2 * ell + 1 for ell in angular[s])
        function = hubbard_of[s][0]
        first = (
            sum(2 * ell + 1 for ell in angular[s][:function]) if function >= 0 else -1
        )
        rows.append(
            (start, width, first, angular[s][function] if function >= 0 else -1)
        )
        start += width * (width + 1) // 2
    return rows, start


def _pair(width, a, b):
    """The index of the pair a <= b among the packed pairs of a block."""
    a, b = min(a, b), max(a, b)
    return a * width - a * (a - 1) // 2 + b - a


def _hubbard_start(kinds, angular, hubbard_of, electrons, spins, magmoms):
    """The first occupations (spins, pairs) as Quantum ESPRESSO starts them,
    of the electrons of each Hubbard orbital: with a moment the orbitals of
    the majority spin filled first, one electron each, the rest spread over
    the minority; without, spread over both."""
    rows, pairs = _hubbard_blocks(kinds, angular, hubbard_of)
    becsum = np.zeros((spins, pairs))
    for i, (s, (start, width, first, ell)) in enumerate(zip(kinds, rows)):
        if first < 0:
            continue
        total, d = electrons[s], 2 * ell + 1
        # of spinors (n, x, y, z), the majority along the moment
        moment = np.zeros(3) if magmoms is None else np.atleast_1d(magmoms[i])
        size = float(np.linalg.norm(moment))
        for m in range(first, first + d):
            k = start + _pair(width, m, m)
            if spins == 1:
                becsum[0, k] = total / d
            elif size == 0.0:
                becsum[0, k] = total / d if spins == 4 else total / 2 / d
                if spins == 2:
                    becsum[1, k] = total / 2 / d
            else:
                major, minor = min(1.0, total / d), max(0.0, (total - d) / d)
                if spins == 4:
                    becsum[0, k] = major + minor
                    becsum[1:, k] = (major - minor) * moment / size
                else:
                    up, down = (major, minor) if moment[0] > 0 else (minor, major)
                    becsum[0, k], becsum[1, k] = up, down
    return becsum


def _with_projector_pairs(full, pairs, kinds, angular, hubbard_of):
    """full (spins, pairs of every function) with the pairs (spins, pairs of
    the projectors alone) of each atom after the rows of its Hubbard orbital,
    which comes first."""
    out = np.array(full, dtype=float)
    rows, _ = _hubbard_blocks(kinds, angular, hubbard_of)
    at = 0
    for s, (start, width, first, ell) in zip(kinds, rows):
        m = 2 * ell + 1 if first == 0 else 0
        k = width - m
        count = k * (k + 1) // 2
        tail = start + m * width - m * (m - 1) // 2
        out[:, tail : tail + count] = pairs[:, at : at + count]
        at += count
    if at != pairs.shape[1]:
        raise ValueError("the occupations of the projectors of each atom")
    return out


def _hubbard_occupations(becsum, kinds, angular, hubbard_of, spins, imaginary=None):
    """n (spins, 2l + 1, 2l + 1) of each Hubbard atom, a spin channel each;
    of spinors (spins 4) n (2, 2, 2l + 1, 2l + 1) complex, n[s, t, x, y] =
    <phi_x s|rho|phi_y t>, of becsum (n, x, y, z) and the imaginary parts of
    the pairs x < y of each orbital (n, x, y, z in turn, twice as becsum)."""
    rows, _ = _hubbard_blocks(kinds, angular, hubbard_of)
    out, at = [], 0
    for start, width, first, ell in rows:
        if first < 0:
            continue
        d = 2 * ell + 1
        n = np.zeros((spins, d, d), dtype=complex if spins == 4 else float)
        for x in range(d):
            for y in range(d):
                k = start + _pair(width, first + x, first + y)
                n[:, x, y] = becsum[:, k] * (1.0 if x == y else 0.5)
        if spins != 4:
            out.append(n / (2.0 if spins == 1 else 1.0))
            continue
        upper = np.triu_indices(d, 1)
        for c in range(4):
            count = d * (d - 1) // 2
            part = 0.5 * np.asarray(imaginary[at : at + count])
            n[c][upper] += 1j * part
            n[c][upper[1], upper[0]] -= 1j * part
            at += count
        total, mx, my, mz = n
        out.append(0.5 * np.array([[total + mz, mx - 1j * my],
                                   [mx + 1j * my, total - mz]]))  # fmt: skip
    return out


# compute capabilities whose double precision runs at half the rate of single
# (P100, V100, A100, H100 and GH200, B200); the others, of cards for games and
# workstations, at 1/32 or 1/64
_FULL_DOUBLE = {(6, 0), (7, 0), (8, 0), (9, 0), (10, 0)}


def full_double() -> bool:
    """Whether the double precision of the current GPU runs at half the rate
    of its single: the NVIDIA GPUs of _FULL_DOUBLE, and the AMD GPUs HIP runs
    on (the Instinct series), whatever capability HIP reports for them."""
    _dft = loader.module()
    if _dft.api == "HIP":
        return True
    return tuple(_dft.device_capability()) in _FULL_DOUBLE


def _fixed_moment(
    moment, electrons, smearing, magmoms, spin_orbit, spiral, constraint, dielectric, phonon
) -> float:  # fmt: skip
    """The total moment a run holds, in Bohr magnetons, checked: ValueError
    for one that is not a finite number of at most the electrons, with fixed
    occupations for electrons of a spin that do not fill whole bands, and for
    what does not take a fixed moment (see run)."""
    if (
        isinstance(moment, bool)
        or not isinstance(moment, (int, float, np.integer, np.floating))
        or not math.isfinite(moment)
    ):
        raise ValueError(
            f"total_magnetization must be a number of Bohr magnetons, not {moment!r}"
        )
    moment = float(moment)
    refused = {
        "noncollinear spin (magmoms of vectors)": magmoms is not None and np.ndim(magmoms) == 2,
        "spin_orbit": bool(spin_orbit), "spin_spiral": spiral is not None,
        "constraint": constraint is not None, "dielectric": bool(dielectric),
        "phonon": phonon is not None,
    }  # fmt: skip
    if any(refused.values()):
        raise ValueError(
            "total_magnetization takes none of "
            + ", ".join(k for k, v in refused.items() if v)
            + ": it counts the electrons of spin up and down of collinear spins, "
            "each with its own Fermi level"
        )
    if abs(moment) > electrons + 1e-9:
        raise ValueError(
            f"total_magnetization of {moment:g} Bohr magnetons is more than the "
            f"{electrons:g} electrons hold"
        )
    up = 0.5 * (electrons + moment)
    if smearing == "fixed" and (
        abs(up - round(up)) > 1e-9 or abs(electrons - up - round(electrons - up)) > 1e-9
    ):
        raise ValueError(
            f"fixed occupations fill whole bands of each spin: {electrons:g} electrons "
            f"with total_magnetization {moment:g} are {up:g} of spin up and "
            f"{electrons - up:g} of spin down; use a smearing, or a moment that leaves "
            "whole numbers"
        )
    return moment


def mixed_precision(precision: str) -> bool:
    """Whether a run of this precision ("double", "mixed" or "auto") takes
    the single-precision steps on the current GPU: "auto" on GPUs whose double
    precision is a small part of their single."""
    if precision != "auto":
        return precision == "mixed"
    return not full_double()


def _in_plane(magmoms: np.ndarray, density: np.ndarray) -> bool:
    """Whether the moments (N, 3) and the density (n, mx, my, mz) of spinors
    have nothing along z."""
    return not np.any(magmoms[:, 2]) and not np.any(density[3])


def _density_cutoff(pseudos, cutoff: float) -> float:
    """The cutoff of the density by default, that of the bands cutoff."""
    return (8.0 if any(pp.ultrasoft for pp in pseudos) else 4.0) * cutoff


def _grids(
    cell, cutoff, density_cutoff, ops, grid=None, smooth_grid=None, products=None
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The FFT grids of the density and of the bands, those given or the
    smallest that hold their spheres and fit the fractional translations of
    the operations ops, as Quantum ESPRESSO's. Of a spiral, whose products of
    bands reach products, the one grid holds the sphere of the density and
    those products without aliasing into it: its reach plus theirs."""
    factors = (1, 1, 1) if ops is None else symmetries.fft_factors(ops)

    def fit(reach):
        return tuple(loader.module().fft_grid(cell, reach, factors))

    if grid is None:
        reach = density_cutoff
        if products is not None:
            wide = 0.125 * (math.sqrt(2.0 * density_cutoff) + products) ** 2
            reach = max(density_cutoff, wide)
        grid = fit(reach)
    if smooth_grid is None:
        one = products is not None or density_cutoff <= 4.0 * cutoff
        smooth_grid = grid if one else fit(4.0 * cutoff)
    return tuple(grid), tuple(smooth_grid)


def bands_by_default(
    electrons: float, smearing: str, magmoms: np.ndarray | None = None
) -> int:
    """The bands of each k-point and spin, or half those of spinors, where none
    are given: for electrons, of a fixed total moment twice those of the
    larger spin. With a smearing also the larger spin of the first moments of
    collinear spins (none of a fixed total moment), and four."""
    occupied = math.ceil(electrons / 2 - 1e-9)
    if smearing == "fixed":
        return occupied + max(4, math.ceil(0.1 * occupied))
    larger = electrons
    if magmoms is not None and np.ndim(magmoms) == 1:
        larger = max(electrons, electrons + abs(float(np.sum(magmoms))))
    return max(math.ceil(0.6 * electrons), math.ceil(larger / 2 - 1e-9) + 4)


def _waving(around: dict, cell, fractions, q) -> np.ndarray:
    """The weights of the spheres of constraint.py (K,) times exp(iq.r) at the
    place r of each point beside its atom, not folded into the cell: a change
    of the density with the wave vector q is its periodic part times that."""
    atom = np.repeat(np.arange(len(fractions)), np.diff(around["offsets"]))
    places = np.asarray(fractions)[atom] + around["vectors"] @ np.linalg.inv(cell)
    return around["weights"] * np.exp(2j * np.pi * (places @ np.asarray(q, float)))


def run(
    cell,
    positions,
    kinds,
    pseudos,
    cutoff: float,
    kgrid=(1, 1, 1),
    offset=(0.0, 0.0, 0.0),
    smearing: str = "fixed",
    sigma: float = 0.0,
    bands: int | None = None,
    density_cutoff: float | None = None,
    grid=None,
    beta: float = 0.7,
    kerker: float = 0.8,
    minimum: float = 0.0,
    history: int = 0,
    metric_weight: float = 20.0,
    energy_tolerance: float = 1e-8,
    density_tolerance: float = 1e-10,
    max_iterations: int = 100,
    davidson_iterations: int = 100,
    davidson_basis: int = 2,
    seed: int = 0,
    functional: str | None = None,
    magmoms=None,
    magnetic_beta: float = 1.6,
    stress: bool = True,
    basis_cell=None,
    correct_forces: bool = True,
    state=None,
    magnetic_kerker: float = 0.0,
    smooth_grid=None,
    onecenter=None,
    atomic_start: bool = True,
    symmetry: bool | symmetries.Symmetry | None = None,
    gamma: bool | None = None,
    comm=None,
    hubbard=None,
    kpoint_threads: int = 0,
    start_density=None,
    start_becsum=None,
    first_tolerance: float = 0.0,
    conditioning: float = 1e6,
    output_energies: bool = False,
    adaptive_damping: bool = False,
    kinetic: bool = False,
    dielectric: bool = False,
    dielectric_tolerance: float = 1e-10,
    phonon=None,
    bands_on_host: bool = False,
    spin_orbit: bool = False,
    start_tau=None,
    exchange_occupations=None,
    exchange_each_step: bool = False,
    exchange_single: bool | None = None,
    exchange_mesh=None,
    first_held: int = 0,
    preconditioner: str = "kerker",
    kpoints=None,
    weights=None,
    precision: str = "double",
    kernels: str = "mdapy",
    on_start=None,
    on_step=None,
    hold: float = 1e-2,
    hold_steps: int = 12,
    dipole=None,
    constraint=None,
    spin_spiral=None,
    spiral_centred: bool = False,
    spin_couplings=None,
    total_magnetization: float | None = None,
    charge: float = 0.0,
    excitation=None,
    followed=None,
    follow: bool = True,
    keep_exchange: bool = False,
    held_exchange=None,
    velocities: bool = False,
    window=None,
) -> dict:
    """The ground state of a cell of rows cell (bohr), atoms at fractional
    positions of species kinds (indices of pseudos), plane waves to cutoff
    (hartree) and the density to density_cutoff (4 cutoff by default, 8 with
    ultrasoft pseudopotentials) on grid (the FFT grid of the density cutoff
    by default); the bands on smooth_grid, that of 4 cutoff when the density
    takes more, else grid. The forces are in
    hartree / bohr, their mean taken out and kept as net_force; with stress,
    strain_derivative is dE/d epsilon (3, 3) of a homogeneous strain at fixed
    Miller indices, hartree. With correct_forces both are corrected for the
    change of the potential in the last step, the forces as in QE; basis_cell chooses the plane waves (and the
    sphere of the density), the cell by default, for differences of the energy
    at a fixed basis; state, a State of the module _dft, starts the run
    from the last one kept in it when they fit and keeps this one (its
    steps, 3 instead of 1, extrapolates the density to second order from the
    last three runs). With
    magmoms, the first
    moments of the atoms in Bohr magnetons, the spins are collinear; the
    eigenvalues and occupations are then (2, K, bands) and the density (2, n1,
    n2, n3), up and down. With magmoms (N, 3), vectors, they are noncollinear:
    bands of spinors, each of one electron (twice as many by default), the
    k-points without time reversal (with symmetry, spin-orbit coupling
    without magnetization keeps it), the symmetry that of the magnetic group,
    norm-conserving, ultrasoft or PAW pseudopotentials, also with
    spin-orbit; the eigenvalues and
    occupations (K, bands), the density (4, n1, n2, n3), n then the
    magnetization mx, my, mz, and magnetization the vector of the cell; with
    symmetry, mesh holds the whole mesh (kpoints) and the index of the
    irreducible k-point of each (star). With PAW datasets, onecenter(data,
    becsum) gives E^1 and D (spins, pairs) of an atom of paw.onecenter data from its
    occupations; the result then holds onecenter (E^1) and becsum, the
    occupations of all atoms (spins, pairs). With atomic_start the first
    bands are those of the pseudo-orbitals of the free atoms in the first
    potential (random ones fill up to the bands), else random. With symmetry
    (by default, never with basis_cell) the operations of the crystal reduce
    the k-points and make the density, the occupations of the projectors,
    the forces and the stress symmetric; the result holds their number as
    operations. With gamma (by default when the only k-point is Gamma) the
    bands are real, on half the plane waves; the
    result says which as gamma. With comm, an mpi4py communicator of several
    processes (each on its own GPU, chosen before), the pairs of spin and
    k-point are shared among them as pools, every process taking part with
    the same arguments; each gets the whole result. With hubbard, a mapping of
    species (indices of pseudos, norm-conserving) to the label of one of
    their pseudo-orbitals and U in hartree, DFT+U of Dudarev on those
    orbitals as Quantum ESPRESSO's atomic projectors, started from its
    occupations; the result then holds hubbard_energy and
    hubbard_occupations, n of each Hubbard atom (spins, 2l + 1, 2l + 1) in
    the order of the atoms. kpoint_threads host threads solve the k-points
    side by side on the GPU, each with its own Hamiltonian: 0 for as many as
    small cells of many k-points use, 1 for one. start_density, the
    density on grid (as the result's, (2, n1, n2, n3) with spin; without grid
    on any, taken to the one chosen by its Fourier components), replaces the
    superposition of the free atoms as the first input density; with
    first_tolerance (hartree) the bands of the first step are solved to that
    residual norm, as a non-self-consistent pass at its potential needs, and
    start_becsum, the occupations of the projectors (spins, pairs) as the
    result's becsum, replaces the first ones of PAW or DFT+U; with
    first_held only the first first_held bands of each k-point, those
    that may hold electrons; the others to the loose tolerance of empty bands.
    history, the steps Pulay's mixing keeps: 0 for 16 with noncollinear
    spins (59 noncollinear frames of iron converged in 0.69 of the steps of
    8, none in more) and 8 otherwise. conditioning bounds the condition
    number of the residual differences that Pulay's mixing combines:
    directions of smaller singular values are dropped. With output_energies the result holds output_energies, the
    Kohn-Sham free energy of the output density and occupations of each step
    (variational, where energies are the Harris-Foulkes functional of the
    inputs). With adaptive_damping each step is a trial,
    taken back and tried closer, at most five times, when neither its output
    energy nor its residual is below those of the step it came from (Herbst and Levitt,
    J. Comput. Phys. 459, 111127 (2022)), and the shares of the mixing
    adapt: the result holds output_energies, accepted (1 for the steps
    taken) and dampings (the factor on each step of the mixing); not with
    DFT+U. With kinetic (and always with r2scan) the result holds
    kinetic_density, tau_s = (1/2) sum_b f_b |grad psi_b|^2 of the last bands
    on the grid, shaped as the density (hartree / bohr^3), of spinors that of
    the charge (n1, n2, n3); start_tau, the first
    of r2scan, shaped likewise (Thomas and Fermi's of the first density by
    default). With dielectric, the response of the last bands of an
    insulator to a homogeneous electric field by density-functional
    perturbation theory (dft/response/dielectric.h): the result holds
    dielectric, epsilon_inf (3, 3) (polarization, field), born_charges (N, 3,
    3) (atom, field, force), dF/dE with the charges of the ions,
    dielectric_iterations, dielectric_residual (hartree, the root mean square
    of the change of the potential of the field, below dielectric_tolerance;
    of PAW also that of the one-center strengths, divided by their own root
    mean square over 1e-3 hartree where it is larger than that) and
    dielectric_converged; without or with collinear spins, not with
    noncollinear spin, symmetry, the real bands of Gamma, DFT+U, r2scan or
    hse, the dipole correction or band groups. With phonon, a
    dict of q (3,), a wave vector in fractions of the reciprocal vectors, and
    optionally tolerance (hartree, 1e-10), batch (the perturbations solved
    together, all by default), solver (the share of the last residual of
    the potential its bands are solved to, 0.001), mixing (0.7) and history (30,
    of Anderson's mixing of the potential of each perturbation), together
    (the k-points whose equations are solved in one launch: by default as
    many as fit when those of one do not fill the GPU, 1 for one), atoms (those
    displaced, all by default: the rows of the others are zero),
    time_reversal (at q = 0 without operations: kpoints hold one of k and -k,
    with the weight of both, and the response is that of the two), radii ((N,)
    bohr, of two spins: the inner radii of smooth spheres of constraint.py
    around the atoms, whose moments change by moment_response (N, 3 N) in the
    result, Bohr magnetons / bohr, that of atom I in the cell at R by it times
    exp(iq.R): complex but at q = 0, zero for the atoms not displaced) and
    operations (rotations (S, 3, 3) and translations (S, 3) of operations x
    -> R x + t on the fractional coordinates, and reversals (S,) bool: a
    group that takes q to itself, or with a true reversal to -q, joined then
    with time reversal, and the atoms displaced together to one another;
    kpoints are then the irreducible ones of the mesh under it, k and R^-T k
    (-R^-T k with reversal) one, with the weights of their stars, and the
    rows of dynamical are the sums over them alone, to be carried through
    the operations and averaged), the response of the last bands to the
    displacements of the atoms with that wave vector (dft/response/phonon.h),
    of an insulator or with a smearing: kpoints are then those of a mesh
    and, unless q is zero, after them each k + q with the weight zero; the
    result holds dynamical (3 N, 3 N) complex, the dynamical matrix d2E /
    du_Ia^* du_Jb of the cell in hartree / bohr^2 with the term of the ions
    (ewald.dynamical), atom J of the cell at R moving by u_Jb exp(iq.R),
    phonon_iterations, phonon_residual, phonon_converged, phonon_crossing
    (hartree / bohr^2: how much of the response sits where the density of a spin
    crosses zero, Potentials::crossing in dft/scf/potentials.h) and, of PAW,
    phonon_one_center_asymmetry (how far the change of the one-center
    strengths with the occupations is from symmetric); with keep in phonon
    also phonon_potential (3 N, spins, grid) complex, the periodic part of the
    change of the Hartree and exchange-correlation potential of every
    displacement, hartree / bohr, at q = 0 less the shift of the Fermi level.
    With that array as screened in phonon no response is solved: the result
    holds phonon_elements (spins, k-points, 3 N, bands, bands) complex,
    <psi_k+q,m|dV^p|psi_k,n> of the whole change of the potential, hartree /
    bohr, the bands n of k before the m of k + q, the first_held lowest of
    each (all without), norm-conserving on one grid; without spin
    or with collinear spins (magmoms (N,)), and with what dielectric takes,
    ultrasoft pseudopotentials and PAW datasets (without operations) and a
    second grid too. bands_on_host: the bands of every spin
    and k-point kept in pinned memory of the host, each copied to the GPU
    while it is solved or added up, for runs whose bands do not fit on the
    GPU; not with a hybrid, band groups, dielectric or phonon. preconditioner, of the residual of the total density: "kerker"
    (with kerker) or "ldos", from the local density of states at the Fermi
    level of each step (Herbst and Levitt, J. Phys.: Condens. Matter 33,
    085503 (2021)), for cells of metal and vacuum or insulator. kpoints (K, 3),
    fractions of the reciprocal vectors, replace the mesh of kgrid and offset
    and are taken as they are, none reduced or added (the symmetry, when on,
    or the operations given as symmetry, a Symmetry of symmetry.py, still acts
    on the density), with weights (K,) that add up to one, equal
    ones by default: with max_iterations 1, start_density and
    first_tolerance (and start_becsum with PAW), the bands at those k-points
    in the potential of that density. The result holds unconverged, the bands that Davidson left
    above their tolerance at each step, summed over the k-points, and
    top_occupation, the largest occupation of the highest band at the last
    step (a fraction of a full band).
    Converged with electrons in the highest band, the run solves more bands
    once in its last potential and, where they lower the occupied ones, goes
    on from them (not with band groups, spinors or hybrids); the result
    holds window_repairs, the k-points so taken up, summed over the checks, and
    electrons_above, the electrons of the cell that the bands above would hold
    at the Fermi level of the run (NaN where they were not solved). A field
    that meets its tolerances ends where the energies of the input and of the
    output of the step agree within energy_tolerance too; where they do not, it
    goes on for at most 15 steps, not into the last 15 of max_iterations, and to
    the next one that meets the tolerances, and ends there converged (hse at once). The result holds
    energy_difference, that of the output less that of the input (NaN of a
    field that never met its tolerances), and energies_agree. precision
    "mixed": the first steps in single precision (complex bands, spinors
    too, and the real ones of gamma), then double precision to the end; the result holds single (1 for
    the steps in single precision); "auto": mixed on GPUs of little double
    precision (mixed_precision). kernels "mdapy": the kernels of MDAPY where
    it has its own (the FFTs, the dense linear algebra, the eigensolver and
    the Cholesky factorization), "vendor": the GPU libraries of the vendor
    throughout, loaded here (InvalidParameter if they cannot be); the result
    holds it as kernels. on_start(setup), before the loop, gets a
    dict of what the run takes: grid, smooth_grid, density_cutoff (hartree),
    bands, kpoints (their number), operations, gamma, spins, electrons,
    kernels, mixed (the precision), history and spin_axis (with spin-orbit
    coupling the axis of the gradients of GGA, else None); on_step(step, energy, accuracy,
    magnetization, absolute_magnetization, fermi, davidson, single, accepted,
    held), after each step, its number from 1 and its values in hartree, as
    the result's histories (a log of the run). With spin the result holds
    magnetizations and absolute_magnetizations, the integrals of m and of |m|
    of the output density of each step over the cell, in Bohr magnetons.
    With moments, from the free atoms, the magnetization of the input density
    (and of the occupations of PAW and DFT+U) stays that of the first moments
    while the total density settles: until the Hartree energy of the residual
    of the total density is below hold (hartree per atom), for at most
    hold_steps steps (0 for none); in the potential of superposed atoms the
    bands do not carry the moments they are given, and mixing their
    magnetization loses the start. The history of the mixing starts anew when the moments are let
    go. Not from start_density or a state, nor with adaptive_damping or
    moments that are all zero. The result holds held (1 for the steps whose
    magnetization was not taken). dipole, (axis, start, width), corrects the
    field of the dipoles of the periodic images of a slab along the cell
    vector axis with the sawtooth of dipole.saw, as Quantum ESPRESSO's
    dipfield: its potential in that of each density, its energy in the
    energy, its field on the ions in the forces and its strain derivative in
    the stress; the result then holds dipole_energy (hartree, of the last
    input density), dipole (e bohr, of the output density, the ions positive)
    and dipole_field (E = 4 pi p / Omega). constraint, a dict of targets (N,)
    (Bohr magnetons), strength (hartree per Bohr magneton^2) and optionally
    multipliers (N,) (hartree per Bohr magneton, zeros by default), radii
    (N,) the inner radii of the spheres (bohr, Quantum ESPRESSO's rule by
    default) and shape ("smooth" or "linear"), holds the moment of each atom
    in its sphere near its target (constraint.py), with spin: the energy
    holds that of the constraint, the forces and the stress its terms as the
    spheres move with the atoms; the result then holds constraint_energy
    (hartree, of the last input density), constraint_moments and
    constraint_fields (of the output density) and constraint_radii. Of
    noncollinear spins the targets, multipliers, moments and fields are
    vectors (N, 3), the fields added to the magnetic potential B. With
    functional "hse", the hybrid HSE06, at Gamma (gamma, real bands) or on the
    mesh of kgrid and offset, the exchange of each k-point with every other of
    the whole mesh at k - k' + G (with symmetry on the irreducible k-points,
    the bands of the others their images, exchange_mesh, _exchange_mesh; of
    spinors the whole mesh), with spin or without, of spinors too: a field of
    PBE first, then a field from its bands (exchange_occupations, their
    occupations, or "state", those of the last hybrid run in the state, and a
    state) whose exact exchange is made again from the bands of each step
    (exchange_each_step; without, that of the bands it starts from all
    through), the latter at once from the state of such a field whose atoms
    were at most 0.03 angstrom away, root mean square, in at most three times
    max_iterations steps; exchange_single: at Gamma, the pairs of bands of all
    exchanges but the last in single precision, by default with a
    density_tolerance of _SINGLE_EXCHANGE or more;
    the result then holds exchange_energy (hartree) and hybrid_steps, the
    exact exchanges made, the energy that of the last bands with their own
    exact exchange. spin_spiral,
    three fractions of the reciprocal vectors q, a spin spiral of that wave
    vector by the generalized Bloch theorem, of magmoms vectors (those of
    the atoms of the cell given; the cell at R turns them by 2 pi q . R about
    z), norm-conserving, without spin-orbit coupling, symmetry, DFT+U,
    r2scan, hse, the response, the constraint or mixed precision: the spin up
    of each band on the plane waves k - q/2 + G and the spin down on k + q/2
    + G, each within the cutoff (spiral_centred: both on the plane waves of
    k, |k + G| within the cutoff, those of the ferromagnet in the frame that
    turns with the spiral); the density (n, mx, my, mz) and the fields
    those of the frame that turns with the spiral, the moments of atom I
    there those of magmoms turned back by 2 pi q . x_I, and magnetization (0,
    0, mz), as the transverse parts cancel over the crystal; the density
    cutoff by default the reach of the products of the bands, (sqrt(8
    cutoff) + |q|)^2 / 2, on one grid; of a flat spiral (no z of magmoms or
    of start_density) k and -k of the mesh of kgrid are one, whose spinors
    time reversal and half a turn of the spins about z take into each other;
    None or zeros for none. spin_couplings,
    spin_orbit.couplings of each pseudopotential, of magmoms vectors without
    spin_orbit: the result then holds band_couplings (K, bands, N, 3), of
    each band the expectation value on each atom of L_a S_z of the
    spin-orbit coupling, a = x, y, z of the crystal and S along the z of the
    spins (hartree, of one electron, whatever the occupation). charge, in e,
    positive with electrons removed: the cell holds the valence of its atoms
    less the charge, in a uniform background that makes it neutral; the
    energy is that of the ions, the electrons and the background (the terms
    of G = 0 of the Hartree energy and of the Ewald sum left out as for a
    neutral cell, that of the local potential with the electrons of the
    cell); not with dipole.
    total_magnetization, the moment M of the cell in Bohr magnetons, held:
    collinear spins with (electrons + M) / 2 electrons of spin up and
    (electrons - M) / 2 of spin down, each spin with its own Fermi level and
    its own term of the smearing in the free energy (with fixed occupations
    whole bands of each); magmoms still give the first moments, M / N on
    every atom without them, and M = 0 without them is the field without
    spin, both spins alike; by default the bands that hold the spin with
    more electrons. The result then holds spin_fermi_levels (2,), those of spin up
    and down (NaN of a spin without electrons), and fermi is their mean, the
    derivative of the free energy by the electrons at that moment, with
    fixed occupations the higher of the two; not with noncollinear spin,
    spin_orbit, spin_spiral, constraint, dielectric or phonon. excitation,
    orbitals of the ground state of total_magnetization with fixed occupations
    and the change of the occupation of each, an excited state at one k-point
    (excited.py: excited.normalized the orbitals, excited.field the runs it
    takes and what its result holds), without symmetry; its run from the
    bands of state takes followed, the orbitals (spin, band in the ground
    state, occupation, band of the state), whose bands it follows by their
    overlap, or by their index without follow, and gives followed_bands and
    followed_overlaps. keep_exchange, of a converged field of "hse", keeps the
    occupied bands of its mesh in the result as held_exchange (_held_exchange;
    None where several processes share the bands of a k-point). Given to a run
    of one step at the density of that field, held_exchange is the exact
    exchange of those bands, a fixed operator, in which the run finds its
    bands at any kpoints: every eigenvalue of the first first_held bands to
    4e-8 hartree in the rounds of the operator compressed on the bands
    (held_rounds, the most a k-point took); the energy and the forces of such
    a run leave the exact exchange out. velocities: the result holds velocities
    (spins, k-points, 3, bands, bands) complex, the matrix elements of the
    velocity (dft/response/velocity.h) between the first_held lowest of the last
    bands (all without), hartree atomic units: not with noncollinear spin,
    r2scan, hse, gamma, nor DFT+U with ultrasoft pseudopotentials. window,
    (low, high, width) in hartree, with max_iterations 1 and start_density: the
    density is that of the states between low and high among the first_held
    lowest bands, in place of the electrons, the edges steps of Gaussian
    smearing of the width, or low < e <= high with 0, and the result holds
    potential, the local potential of the bands on the grid, shaped as the
    density (of spinors V, Bx, By and Bz), hartree; the energy, the forces and
    the occupations then mean nothing."""
    if excitation is not None:
        arguments = dict(locals())
        return excited.field(run, arguments)
    if state is not None and followed is None and state.followed:
        state.clear()  # a ground state does not start from an excited one
    if functional == "hse":  # the hybrid, of the exact exchange of real bands
        arguments = dict(locals())
        soft = any(pp.ultrasoft for pp in pseudos)
        # negative occupations: the matrix of the exchange that is compressed
        # would lose its sign where a spin holds no other band
        refused = {"adaptive_damping": adaptive_damping, "dielectric": bool(dielectric),
                   # nor with held_exchange, whose change with the atoms it lacks
                   "phonon": phonon is not None,
                   "velocities": velocities,  # nor with held_exchange, whose part of dH/dk they lack
                   "smearing 'methfessel-paxton'": smearing == "methfessel-paxton",
                   "ultrasoft or PAW pseudopotentials with spinors, spin_orbit, hubbard or real bands":
                       soft and (np.ndim(magmoms) == 2 or spin_orbit or hubbard is not None or bool(gamma)),
                   "spin_spiral": spin_spiral is not None and bool(np.any(spin_spiral))}  # fmt: skip
        if soft:  # the exchange of augmented bands takes complex ones, at Gamma too
            arguments["gamma"] = False
        if any(refused.values()):
            raise ValueError(
                "hse takes none of "
                + ", ".join(k for k, v in refused.items() if v)
                + " yet"
            )
        if exchange_occupations is None and held_exchange is None:
            return _hybrid(arguments)
    spiral = None
    if spin_spiral is not None:
        spiral = np.asarray(spin_spiral, dtype=float).reshape(3)
        if not spiral.any():
            spiral = None
    if preconditioner not in ("kerker", "ldos"):
        raise ValueError("preconditioner must be 'kerker' or 'ldos'")
    if precision not in ("double", "mixed", "auto"):
        raise ValueError("precision must be 'double', 'mixed' or 'auto'")
    if kernels not in ("mdapy", "vendor"):
        raise ValueError("kernels must be 'mdapy' or 'vendor'")
    _dft = loader.module()
    if kernels == "vendor":
        loader.vendor_libraries(_dft)
    cell = np.ascontiguousarray(cell, dtype=float)
    positions = np.ascontiguousarray(positions, dtype=float)
    kinds = np.ascontiguousarray(kinds, dtype=np.int32)
    # of a spiral the reach of the products of the bands in the frame that
    # turns with it: the components of m there are those of the lab at G - q
    # and G + q
    products = None
    if spiral is not None:
        wave = float(np.linalg.norm(spiral @ (2 * math.pi * np.linalg.inv(cell).T)))
        products = math.sqrt(8.0 * cutoff) + wave
    if density_cutoff is None:
        # ultrasoft augmentation charges need more of the density
        density_cutoff = _density_cutoff(pseudos, cutoff)
        if products is not None:
            density_cutoff = max(density_cutoff, 0.5 * products**2)
    volume = abs(np.linalg.det(cell))
    # of a charged cell the valence less the charge; a uniform background
    # makes it neutral, in the terms of G = 0 left out (Hartree, Ewald)
    electrons = float(sum(pseudos[s].valence for s in kinds)) - charge
    if not electrons > 0:
        raise ValueError("the charge leaves no electrons")
    relativistic = [pseudos[s].spin_orbit for s in sorted(set(kinds))]
    if any(relativistic) and not spin_orbit:
        raise ValueError(
            "fully relativistic pseudopotentials take spin_orbit=True; their "
            "projectors of j = l - 1/2 and l + 1/2 act on spinors"
        )
    # with spin-orbit the bands are spinors: of moments along z without
    # vectors, of none without magnetization
    magnetized = True
    if spin_orbit:
        if magmoms is None:
            magmoms, magnetized = np.zeros((len(kinds), 3)), False
        elif np.ndim(magmoms) == 1:
            magmoms = np.outer(np.asarray(magmoms, dtype=float), [0.0, 0.0, 1.0])
    # of a fixed total moment the bands hold the spin with more electrons
    most = electrons
    if total_magnetization is not None:
        total_magnetization = _fixed_moment(
            total_magnetization, electrons, smearing, magmoms, spin_orbit, spiral,
            constraint, dielectric, phonon,
        )  # fmt: skip
        most = electrons + abs(total_magnetization)
        if magmoms is None:
            # collinear spins, the moment spread over the atoms: two spins
            # for a moment of zero too, the functional that of every moment
            magmoms = np.full(len(kinds), total_magnetization / len(kinds))
    default_bands = bands is None
    if bands is None:
        # a fixed total moment is in most
        held = spin_orbit or total_magnetization is not None
        bands = bands_by_default(most, smearing, None if held else magmoms)
    spins = 1
    if magmoms is not None:
        magmoms = np.asarray(magmoms, dtype=float)
        valence = np.array([pseudos[s].valence for s in kinds])
        # a vector for every atom: noncollinear spin, bands of spinors
        noncollinear = magmoms.shape == (len(kinds), 3)
        size = np.linalg.norm(magmoms, axis=1) if noncollinear else np.abs(magmoms)
        if (
            not (noncollinear or magmoms.shape == (len(kinds),))
            or (size > valence).any()
        ):
            raise ValueError("a moment for every atom, at most its valence")
        spins = 4 if noncollinear else 2
    if history == 0:
        history = 16 if spins == 4 else 8
    if history < 1:
        raise ValueError("history must be positive, or 0 for that of the spins")
    if functional == "r2scan":  # the meta-GGA, of the kinetic energy densities
        if spins == 4:
            raise ValueError("r2scan takes none of noncollinear spin yet")
        bare = [pp.element for pp in pseudos if pp.ultrasoft and pp.paw is None]
        if bare:
            raise ValueError(
                f"the ultrasoft pseudopotential of {', '.join(bare)} does not hold the "
                "partial waves of the atom, whose kinetic energy density r2scan takes "
                "with the charge they stand for: give a PAW dataset, such as the kjpaw "
                "files of pslibrary, or a norm-conserving pseudopotential"
            )
        pseudos = [
            core_kinetic.dataset(pp, functional_of([pp])) if pp.paw is not None else pp
            for pp in pseudos
        ]
    if functional in THERMAL:
        if smearing != "fermi-dirac" or not sigma > 0:
            raise ValueError(
                f"{functional} depends on the temperature of the electrons: smearing "
                "'fermi-dirac' of the width k_B T"
            )
        refused = {"PAW datasets": any(pp.paw is not None for pp in pseudos),
                   "dielectric": bool(dielectric), "phonon": phonon is not None,
                   "spin": functional == "kdt16" and spins != 1}  # fmt: skip
        if any(refused.values()):
            raise ValueError(
                f"{functional} takes none of "
                + ", ".join(k for k, v in refused.items() if v)
                + " yet"
            )
    if spiral is not None and spins != 4:
        raise ValueError(
            "spin_spiral takes the moments of the atoms as vectors (magmoms (N, 3))"
        )
    if spins == 4:
        # DFT+U with spin-orbit coupling of norm-conserving species only: with
        # an overlap S phi mixes the spins there
        refused = {"gamma": bool(gamma),
                   "hubbard with spin_orbit and ultrasoft or PAW pseudopotentials": hubbard is not None
                   and spin_orbit and any(pp.ultrasoft for pp in pseudos)}  # fmt: skip
        if any(refused.values()):
            raise ValueError(
                "noncollinear spin takes none of "
                + ", ".join(k for k, v in refused.items() if v)
                + " yet"
            )
        if default_bands:
            bands = 2 * bands  # each holds one electron
        if spiral is not None:
            refused = {"spin_orbit": bool(spin_orbit),
                       "ultrasoft or PAW pseudopotentials": any(pp.ultrasoft for pp in pseudos),
                       "symmetry": bool(symmetry), "hubbard": hubbard is not None,
                       "r2scan": functional == "r2scan", "dielectric": bool(dielectric),
                       "phonon": phonon is not None, "constraint": constraint is not None,
                       "mixed precision": precision == "mixed"}  # fmt: skip
            if any(refused.values()):
                raise ValueError(
                    "spin_spiral takes none of "
                    + ", ".join(k for k, v in refused.items() if v)
                    + " yet"
                )
            symmetry, precision = False, "double"
            # the moments in the frame that turns with the spiral: that of
            # atom I turned back by 2 pi q . x_I about z
            angle = 2 * math.pi * (positions @ spiral)
            c, s = np.cos(angle), np.sin(angle)
            magmoms = np.column_stack([
                c * magmoms[:, 0] + s * magmoms[:, 1], c * magmoms[:, 1] - s * magmoms[:, 0], magmoms[:, 2]
            ])  # fmt: skip
        if first_tolerance == 0.0:
            # the bands of every step tight, as no step is looser than the
            # first: loose ones break the symmetry of the first moments, whose
            # directions then relax slowly with spin-orbit coupling and not at
            # all without it (a turn of all of them). Loose from the second
            # step on, iron with the coupling along x ended with 2e-5 of its
            # moment along z, and a triangle of chromium 1e-3 out of its plane
            first_tolerance = 1e-6
    if dielectric:  # the response to an electric field, of the whole mesh
        refused = {"noncollinear spin": spins == 4, "symmetry": bool(symmetry), "gamma": bool(gamma),
                   "hubbard": hubbard is not None, "r2scan": functional == "r2scan",
                   "dipole": dipole is not None}  # fmt: skip
        if any(refused.values()):
            raise ValueError(
                "dielectric takes none of "
                + ", ".join(k for k, v in refused.items() if v)
                + " yet"
            )
        symmetry, gamma = False, False
    if phonon is not None:  # the response to displacements, of the whole mesh
        refused = {"spinors": spins == 4, "symmetry": bool(symmetry), "gamma": bool(gamma),
                   "hubbard": hubbard is not None, "r2scan": functional == "r2scan",
                   "dipole": dipole is not None, "comm": comm is not None,
                   "constraint": constraint is not None}  # fmt: skip
        if any(refused.values()):
            raise ValueError(
                "phonon takes none of "
                + ", ".join(k for k, v in refused.items() if v)
                + " yet"
            )
        symmetry, gamma = False, False
    ops = None
    if basis_cell is None and symmetries.wanted(symmetry):
        # of noncollinear moments the magnetic group
        if isinstance(symmetry, symmetries.Symmetry):
            ops = symmetry
        else:
            ops = symmetries.operations(cell, positions, kinds, magmoms)
        if len(ops) == 1:
            ops = None
    grid_chosen = grid is None
    grid, smooth_grid = _grids(
        cell, cutoff, density_cutoff, ops, grid, smooth_grid, products
    )
    if exchange_mesh is not None and ops is not None:
        ops = symmetries.on_grid(ops, smooth_grid)  # those of _exchange_mesh
    # the G of the sphere of the density in the order of the GPU's
    chooser = (
        cell if basis_cell is None else np.ascontiguousarray(basis_cell, dtype=float)
    )
    miller, _, _, _ = _dft.sphere(chooser, [0.0, 0.0, 0.0], density_cutoff, grid)
    local_s = core_s = atom_s = None
    if stress:
        local_f, core_f, atom_f, local_s, core_s, atom_s = form_factors(
            cell, pseudos, miller, True
        )
    else:
        local_f, core_f, atom_f = form_factors(cell, pseudos, miller)
    core_tau_f = core_tau_s = None
    if functional == "r2scan":
        core_tau_f, core_tau_s = core_tau_factors(cell, pseudos, miller, bool(stress))
    atom_g, moment_g = first_density(
        atom_f, positions, kinds, pseudos, miller, magmoms if spins == 2 else None
    )
    density = on_grid(atom_g, miller, grid)
    scale = electrons / (density.mean() * volume)
    density *= scale
    if spins == 2:
        moment = on_grid(moment_g, miller, grid) * scale
        density = np.stack([0.5 * (density + moment), 0.5 * (density - moment)])
    elif spins == 4:  # (n, mx, my, mz), each component as the collinear one
        parts = [density]
        for c in range(3):
            _, moment_c = first_density(
                atom_f, positions, kinds, pseudos, miller, magmoms[:, c]
            )
            parts.append(on_grid(moment_c, miller, grid) * scale)
        density = np.stack(parts)
    if start_density is not None:
        density = np.asarray(start_density, dtype=float)
        if grid_chosen and density.ndim == (3 if spins == 1 else 4):
            density = resampled(density, grid)
    qmax = math.sqrt(2 * cutoff) + 1.0
    tables = [radial.projector_table(pp, qmax, volume) for pp in pseudos]
    # the pseudo-orbitals of the free atoms, for the first bands
    orbitals = [
        (
            np.ascontiguousarray(radial.orbital_table(pp, qmax, volume)),
            [o.angular for o in pp.orbitals],
        )
        if pp.orbitals
        else (np.zeros((0, tables[i].shape[1])), [])
        for i, pp in enumerate(pseudos)
    ]
    angular = [[p.angular for p in pp.projectors] for pp in pseudos]
    dij = [np.ascontiguousarray(pp.dij, dtype=float) for pp in pseudos]
    hubbard_of = hubbard_electrons = None
    if hubbard:
        # the pseudo-orbital of each Hubbard species as one more projector
        # function of D = 0, the first, whose strengths the field fills with
        # v = U (1/2 - n); with an overlap the GPU holds S phi in its place
        hubbard_of = [(-1, 0.0)] * len(pseudos)
        hubbard_electrons = [0.0] * len(pseudos)
        for s, (label, u) in hubbard.items():
            pp = pseudos[s]
            found = [
                i
                for i, o in enumerate(pp.orbitals)
                if o.label.lower() == str(label).lower()
            ]
            labels = [o.label for o in pp.orbitals]
            if len(found) != 1 and not _orbital_pair(pp, found):
                raise ValueError(f"no single pseudo-orbital {label} among {labels}")
            table = radial.orbital_table(pp, qmax, volume)
            if len(found) == 1:
                table = table[found[0]]
            else:
                # of a fully relativistic species the orbitals of j = l - 1/2
                # and l + 1/2, as one of both spins: (l + 1) chi_{l+1/2} + l
                # chi_{l-1/2} over 2l + 1, as Quantum ESPRESSO's atomic_wfc_so_mag
                ell = pp.orbitals[found[0]].angular
                table = sum(
                    table[i]
                    * (ell + 1 if pp.orbitals[i].total_angular > ell else ell)
                    / (2 * ell + 1)
                    for i in found
                )
            tables[s] = np.ascontiguousarray(np.vstack([table, tables[s]]))
            angular[s] = [pp.orbitals[found[0]].angular] + angular[s]
            grown = np.zeros((len(angular[s]), len(angular[s])))
            grown[1:, 1:] = dij[s]
            dij[s] = grown
            hubbard_of[s] = (0, float(u))
            hubbard_electrons[s] = float(sum(pp.orbitals[i].occupation for i in found))
    charges = np.array([pseudos[s].valence for s in kinds])
    dipole_arguments = {}
    if dipole is not None:
        if charge != 0.0:
            raise ValueError("dipole takes no charge: a slab in a background")
        axis, start, width = int(dipole[0]), float(dipole[1]), float(dipole[2])
        dipole_arguments = dict(
            dipole_axis=axis, dipole_start=start, dipole_width=width,
            dipole_ions=dipoles.ions(positions, charges, axis, start, width),
        )  # fmt: skip
    spheres = constraint_arguments = None
    if constraint is not None:
        if spins == 1:
            raise ValueError("the constraint of the moments needs spin: give magmoms")
        targets = np.asarray(constraint["targets"], dtype=float)
        # of noncollinear spins the vectors (N, 3)
        each = (len(kinds), 3) if spins == 4 else (len(kinds),)
        radii = constraint.get("radii")
        if radii is None:
            radii = constraints.inner_radii(cell, positions, kinds)
        radii = np.asarray(radii, dtype=float)
        multipliers = constraint.get("multipliers")
        multipliers = (
            np.zeros(each)
            if multipliers is None
            else np.asarray(multipliers, dtype=float)
        )
        if (
            targets.shape != each
            or multipliers.shape != each
            or radii.shape != (len(kinds),)
        ):
            raise ValueError(
                "a target, a multiplier and a radius for each atom"
                + (" (vectors of noncollinear spin)" if spins == 4 else "")
            )
        spheres = constraints.spheres(
            cell, grid, positions, radii, constraint.get("shape", "smooth")
        )
        # the GPU takes the vectors component after component, (3, N)
        constraint_arguments = (
            spheres["offsets"], spheres["points"], spheres["weights"],
            np.ascontiguousarray(targets.T).reshape(-1), np.ascontiguousarray(multipliers.T).reshape(-1),
            float(constraint["strength"]),
        )  # fmt: skip
    e_ewald, f_ewald, s_ewald = _dft.ewald(
        cell,
        np.ascontiguousarray(positions @ cell),
        np.ascontiguousarray(charges, dtype=float),
    )
    mesh, flat = None, False
    if kpoints is not None:
        kpoints = np.ascontiguousarray(kpoints, dtype=float)
        if kpoints.ndim != 2 or kpoints.shape[1] != 3 or len(kpoints) == 0:
            raise ValueError("kpoints are (K, 3)")
        if weights is None:
            weights = np.full(len(kpoints), 1.0 / len(kpoints))
        weights = np.ascontiguousarray(weights, dtype=float)
        if weights.shape != (len(kpoints),) or abs(weights.sum() - 1.0) > 1e-9:
            raise ValueError("a weight for every k-point, adding up to one")
    elif weights is not None:
        raise ValueError("weights come with kpoints")
    elif ops is None:
        # noncollinear moments are not those of -k: no time reversal, but of a
        # flat spiral, whose bands at -k are those of k with the spins turned
        # by half a turn about z after it
        flat = spiral is not None and _in_plane(magmoms, density)
        kpoints, weights = _dft.monkhorst_pack(
            list(kgrid), list(offset), spins != 4 or flat
        )
    else:
        full, _ = _dft.monkhorst_pack(list(kgrid), list(offset), False)
        # magnetized spinors: k as tau R^T k, without time reversal
        reversal = spins != 4 or not magnetized
        kpoints, weights = symmetries.irreducible(full, ops.k_rotations(), reversal)
        kpoints, weights = np.ascontiguousarray(kpoints), np.ascontiguousarray(weights)
        if spins == 4:  # the whole mesh, for what needs the bands of each k-point
            owner = symmetries.stars(full, ops.k_rotations(), reversal)
            mesh = {"kpoints": np.asarray(full, dtype=float),
                    "star": np.searchsorted(np.unique(owner), owner)}  # fmt: skip
    at_gamma = len(kpoints) == 1 and not np.any(kpoints[0])
    if gamma is None:
        gamma = at_gamma and spins != 4
    elif gamma and not at_gamma:
        raise ValueError("real bands take the one k-point Gamma")
    ultrasoft = any(pp.ultrasoft for pp in pseudos)
    augmented = None
    if ultrasoft:
        # with phonon the augmentation at q + G too
        reach = 0.0
        if phonon is not None:
            reach = float(np.linalg.norm(
                np.asarray(phonon["q"], dtype=float).reshape(3) @ (2 * math.pi * np.linalg.inv(cell).T)
            ))  # fmt: skip
        if functional == "hse":
            # the pairs of bands at k - k' + G, k - k' within the reciprocal vectors
            b = 2 * math.pi * np.linalg.inv(cell)
            reach = float(np.linalg.norm(b, axis=0).sum())
            if held_exchange is not None:  # and with those held
                held = held_exchange["mesh"] or held_exchange
                apart = kpoints[:, None] - np.asarray(held["kpoints"])[None]
                reach = float(np.linalg.norm(apart @ b.T, axis=-1).max())
        augmented = [
            augmentation.terms(pp, math.sqrt(2 * density_cutoff) + 1 + reach, volume)
            if pp.ultrasoft
            else None
            for pp in pseudos
        ]
    becsum = callback = data = None
    paw_atoms = [i for i, s in enumerate(kinds) if pseudos[s].paw is not None]
    if paw_atoms:
        name = functional or functional_of(pseudos)
        becsum, callback, data = _paw(
            pseudos, kinds, paw_atoms, spins, magmoms, name, onecenter
        )
    if hubbard_of is not None:
        first_occupations = _hubbard_start(
            kinds, angular, hubbard_of, hubbard_electrons, spins, magmoms
        )
        if becsum is not None:  # those of PAW after the rows of each orbital
            first_occupations = _with_projector_pairs(
                first_occupations, becsum, kinds, angular, hubbard_of
            )
        becsum = first_occupations
    if start_becsum is not None:
        start_becsum = np.asarray(start_becsum, dtype=float)
        if becsum is None or start_becsum.shape != becsum.shape:
            raise ValueError(
                "start_becsum takes the occupations (spins, pairs) of PAW or DFT+U"
            )
        becsum = start_becsum
    mixed = mixed_precision(precision)
    if hold < 0 or hold_steps < 0:
        raise ValueError("hold and hold_steps must be 0 or more")
    holding = (
        spins != 1
        and start_density is None
        and not adaptive_damping
        and bool(np.any(magmoms != 0.0))
    )
    if on_start is not None:
        on_start({
            "grid": grid, "smooth_grid": smooth_grid, "density_cutoff": density_cutoff,
            "bands": bands, "kpoints": len(kpoints),
            "operations": 1 if ops is None else len(ops), "gamma": bool(gamma),
            "spins": spins, "electrons": electrons, "kernels": kernels, "mixed": mixed,
            "history": history,
            "spin_axis": _spin_axis(spins, magmoms, functional or functional_of(pseudos))
            if spin_orbit else None,
        })  # fmt: skip
    if density.shape != ((spins,) if spins != 1 else ()) + tuple(grid):
        raise ValueError("start_density on the grid of the run, with each spin")
    phonon_arguments, around = None, None  # the spheres of the response's moments
    if phonon is not None:
        if phonon.get("radii") is not None:
            if spins != 2:
                raise ValueError("radii of phonon: the moments of two spins")
            around = constraints.spheres(
                cell, grid, positions, phonon["radii"], "smooth"
            )
        # the form factors at |q + G| on the sphere of the fields of q
        wave = np.asarray(phonon["q"], dtype=float).reshape(3)
        indices = (
            _dft.wave_sphere(cell, wave.tolist(), density_cutoff, grid)
            if wave.any()
            else miller
        )
        norms = np.linalg.norm(
            (indices + wave) @ (2 * math.pi * np.linalg.inv(cell).T), axis=1
        )
        local_q = np.array(
            [radial.local_potential(pp, norms, volume) for pp in pseudos]
        )
        core_q = None
        if core_f is not None:
            core_q = np.array([
                np.zeros(len(norms))
                if pp.core is None
                else radial.radial_density(pp.core, pp, norms, volume, True)
                for pp in pseudos
            ])  # fmt: skip
        phonon_arguments = (
            [float(x) for x in wave], np.ascontiguousarray(local_q),
            None if core_q is None else np.ascontiguousarray(core_q),
            float(phonon.get("tolerance", 1e-10)), int(phonon.get("batch", 0)),
            float(phonon.get("solver", 0.001)), float(phonon.get("mixing", 0.7)),
            int(phonon.get("history", 30)),
            [int(a) for a in phonon.get("atoms", ())],
            None if phonon.get("operations") is None else phonon_operations(
                max(density_cutoff, 4.0 * cutoff), grid, positions, kinds, wave,
                *phonon["operations"], cell,
            ),
            int(phonon.get("together", -1)), bool(phonon.get("keep", False)),
            None if phonon.get("screened") is None
            else _pairs(phonon["screened"]).reshape(3 * len(kinds) * spins, -1),
            bool(phonon.get("time_reversal", False)),
            None if around is None else (
                around["offsets"], around["points"],
                _pairs(_waving(around, cell, positions, phonon["q"])).reshape(-1, 2),
            ),
        )  # fmt: skip
    spin_orbit_arrays = None
    if spin_orbit:  # D on spinors of each species, with F of a fully relativistic one
        spin_orbit_arrays = []
        for s, pp in enumerate(pseudos):
            # the rows of a Hubbard orbital first: D0 zero there, F the identity
            size = 0
            if hubbard_of is not None and hubbard_of[s][0] >= 0:
                size = 2 * angular[s][0] + 1
            strengths = spin_orbit_strengths(pp)
            if size:
                strengths = _with_orbital(strengths, size, False)
            if pp.spin_orbit:
                angles = spin_angles(pp)
                spin_orbit_arrays.append(
                    (strengths, _with_orbital(angles, size, True) if size else angles)
                )
            else:
                spin_orbit_arrays.append(strengths)
    pools, group, split = _split(comm, (spins if spins == 2 else 1) * len(kpoints))
    try:
        with together(comm):
            result = _dft.scf(
            cell, list(grid), cutoff, density_cutoff, tables, angular, dij, radial.DQ,
        positions, kinds, kpoints, weights, local_f, core_f, local_s, core_s,
        atom_f if correct_forces else None,
        atom_s if correct_forces else None,
        np.ascontiguousarray(density),
        e_ewald, spins, bands, electrons, functional or functional_of(pseudos),
        smearing, sigma, beta, kerker, minimum, magnetic_beta, history, metric_weight,
        energy_tolerance, density_tolerance, max_iterations, davidson_iterations,
        davidson_basis, seed,
        None if basis_cell is None else np.ascontiguousarray(basis_cell, dtype=float),
        state, magnetic_kerker, augmented,
        None if smooth_grid == grid else list(smooth_grid), callback, becsum,
        data if callback is None else None, orbitals if atomic_start else None,
        None if ops is None else symmetries.payload(ops), bool(gamma), pools,
        hubbard_of, int(kpoint_threads), float(first_tolerance), float(conditioning),
        bool(output_energies), bool(adaptive_damping), int(first_held),
        preconditioner == "ldos", mixed, kernels, on_step,
        float(hold), int(hold_steps) if holding else 0, **dipole_arguments,
        constraint=constraint_arguments, group=group,
        spin_axis=_spin_axis(spins, magmoms, functional or functional_of(pseudos)),
        band_axis=_parallel_axis(spins, magmoms),
        atom_axes=None if spins != 4 else [tuple(float(v) for v in m) for m in magmoms],
        start_tau=None if start_tau is None else np.ascontiguousarray(start_tau, dtype=float),
        kinetic=bool(kinetic),
        exchange_occupations=None
        if exchange_occupations is None or isinstance(exchange_occupations, str)
        else np.ascontiguousarray(exchange_occupations, dtype=float),
        exchange_each_step=bool(exchange_each_step),
        exchange_single=density_tolerance >= _SINGLE_EXCHANGE
        if exchange_single is None
        else bool(exchange_single),
        exchange_mesh=exchange_mesh,
        dielectric=bool(dielectric),
        dielectric_tolerance=float(dielectric_tolerance),
        spin_orbit=spin_orbit_arrays,
        magnetization=magnetized,
        phonon=phonon_arguments,
        bands_on_host=bool(bands_on_host),
        spiral=None if spiral is None else [float(x) for x in spiral],
        spiral_centred=bool(spiral_centred) and spiral is not None,
        spiral_flat=flat,
        spin_couplings=None
        if spin_couplings is None
        else [np.ascontiguousarray(x, dtype=float) for x in spin_couplings],
        total_magnetization=total_magnetization,
        followed=followed,
        follow=bool(follow),
        core_tau=core_tau_f,
        core_tau_slopes=core_tau_s,
        held_exchange=None if held_exchange is None else {
            "kpoints": held_exchange["kpoints"], "weights": held_exchange["weights"],
            "mesh": held_exchange["mesh"],
            "occupations": [f for each in held_exchange["occupations"] for f in each],
            "bands": [(m, c.reshape(len(c), c.size // max(len(c), 1)))
                      for each in held_exchange["bands"] for m, c in each],
        },
        velocities=bool(velocities),
        window=None if window is None else tuple(float(x) for x in window),
        )  # fmt: skip
    finally:
        for c in split:
            c.Free()
    if hubbard_of is not None:
        result["hubbard_occupations"] = _hubbard_occupations(
            result["becsum"], kinds, angular, hubbard_of, spins,
            result.pop("hubbard_imaginary", None),
        )  # fmt: skip
    else:  # the occupations of PAW come with it
        result.pop("hubbard_energy", None)
    if (
        "force_derivatives" in result
    ):  # the Born effective charges: the ions' Z_I on the diagonal
        valence = np.array([pseudos[k].valence for k in kinds], dtype=float)
        result["born_charges"] = np.asarray(result.pop("force_derivatives")) + valence[
            :, None, None
        ] * np.eye(3)
    if "phonon_potential" in result:
        kept = np.asarray(result["phonon_potential"])
        result["phonon_potential"] = (kept[..., 0] + 1j * kept[..., 1]).reshape(
            3 * len(kinds), spins, *grid
        )
    if "velocities" in result:
        held = int(first_held) or bands
        result["velocities"] = (
            np.asarray(result["velocities"])
            .view(complex)
            .reshape(spins if spins == 2 else 1, len(kpoints), 3, held, held)
        )
    if "phonon_elements" in result:
        flat = np.asarray(result["phonon_elements"]).view(complex)
        solved = int(first_held) or bands
        half = len(kpoints) // (2 if np.any(phonon["q"]) else 1)
        result["phonon_elements"] = flat.reshape(
            spins, half, 3 * len(kinds), solved, solved
        )
    if "phonon_moments" in result:
        # at fixed spheres, and each atom takes its own with it
        parts = np.asarray(result.pop("phonon_moments")) * volume / np.prod(grid)
        change = parts[..., 0].T
        if np.any(phonon["q"]):
            change = change + 1j * parts[..., 1].T
        up, down = density
        still = constraints.forces(around, up - down, volume, np.ones(len(kinds)))
        displaced = phonon.get("atoms")
        for i in range(len(kinds)) if displaced is None else displaced:
            change[i, 3 * i : 3 * i + 3] -= still[i]
        result["moment_response"] = change
    if "dynamical" in result:  # of the electrons: the ions' Ewald term with it
        electrons_part = np.asarray(result.pop("dynamical"))
        result["dynamical_electrons"] = (
            electrons_part[..., 0] + 1j * electrons_part[..., 1]
        )
        result["dynamical"] = result["dynamical_electrons"] + ewalds.dynamical(
            cell, positions @ cell, charges, phonon_arguments[0]
        )
    if spins == 1:
        for key in (
            "eigenvalues", "occupations", "density", "kinetic_density", "potential",
        ):  # fmt: skip
            if key in result:
                result[key] = result[key][0]
    elif (
        spins == 4
    ):  # one set of bands; the density (n, mx, my, mz); the moment a vector
        for key in ("eigenvalues", "occupations", "kinetic_density"):
            if key in result:
                result[key] = result[key][0]
        result["magnetization"] = result.pop("moment")
        if spiral is not None:  # of the crystal, the transverse parts cancel
            result["magnetization"] = np.array([0.0, 0.0, result["magnetization"][2]])
            result["spin_spiral"] = spiral
        if mesh is not None:
            result["mesh"] = mesh
    # the forces with those of the ions, less their mean: the net force of a
    # periodic cell is zero but for the grid
    if stress:
        result["strain_derivative"] = result["strain_derivative"] + s_ewald
    forces = result["forces"] + f_ewald
    if spheres is not None:
        # the energy of the constraint as the spheres move with the atoms; of
        # noncollinear spins that of each component of the vectors
        if spins == 4:
            for key in ("constraint_moments", "constraint_fields"):
                result[key] = (
                    np.asarray(result[key], dtype=float).reshape(3, -1).T.copy()
                )
            parts = [
                (result["density"][1 + c], result["constraint_fields"][:, c])
                for c in range(3)
            ]
        else:
            parts = [
                (
                    result["density"][0] - result["density"][1],
                    result["constraint_fields"],
                )
            ]
        for m, fields in parts:
            forces = forces + constraints.forces(spheres, m, volume, fields)
            if stress:
                result["strain_derivative"] = result[
                    "strain_derivative"
                ] + constraints.strain_derivative(spheres, m, volume, fields)
        result["constraint_radii"] = radii
    if dipole is not None:
        # the field of the dipole on the ions, and its energy as the strain
        # moves the charges with the cell
        field = float(result["dipole_field"])
        forces = forces + dipoles.forces(cell, charges, axis, field)
        if stress:
            result["strain_derivative"] = result[
                "strain_derivative"
            ] + dipoles.strain_derivative(cell, axis, field)
    if ops is not None:
        forces = symmetries.forces(ops, forces)
        if stress:
            result["strain_derivative"] = symmetries.tensor(
                ops, result["strain_derivative"]
            )
    result["kernels"] = kernels
    result["net_force"] = forces.mean(axis=0)
    result["forces"] = forces - result["net_force"]
    result.update(
        smooth_grid=smooth_grid,
        grid=grid, kpoints=kpoints, weights=weights, electrons=electrons, bands=bands,
        spins=spins, operations=1 if ops is None else len(ops),
    )  # fmt: skip
    return result


# the density_tolerance (hartree) from which the pairs of bands of the exact
# exchange are made in single precision: below, their rounding costs exchanges
# where the field is hard to converge (O2- in vacuum)
_SINGLE_EXCHANGE = 1e-9


def filled(ground: dict) -> list[np.ndarray]:
    """Of the result of run its occupations of each spin and k-point, (s, k) at
    s nk + k, to the last one of _LEFT_OUT or more: the bands that a run in
    real time takes."""
    occupations = np.asarray(ground["occupations"], dtype=float)
    out = []
    for row in occupations.reshape(-1, occupations.shape[-1]):
        some = np.flatnonzero(row > _LEFT_OUT)
        out.append(np.ascontiguousarray(row[: some[-1] + 1 if len(some) else 0]))
    return out


def own_rows(comm, rows: int) -> range:
    """Of rows pairs of spin and k-point, (s, k) at s nk + k, those that this
    process of an mpi4py communicator (None for one) holds the bands of, as
    run shares them where they are not fewer than the processes."""
    if comm is None:
        return range(rows)
    return range(comm.Get_rank(), rows, comm.Get_size())


def propagation(
    cell,
    positions,
    kinds,
    pseudos,
    velocities,
    ground: dict,
    cutoff: float,
    density_cutoff: float,
    bands=None,
    state=None,
    functional: str | None = None,
    tolerance: float = 1e-10,
    carried: bool = True,
    kernels: str = "mdapy",
    field: float = 0.0,
    symmetry: symmetries.Symmetry | None = None,
    comm=None,
    frozen: bool = False,
    **together: int,
):
    """The electrons of a ground state in real time, the atoms moving at
    velocities (N, 3), bohr per atomic unit of time: a Propagation of the GPU
    part (src/dft/propagation) of the result ground of run (its grid, kpoints,
    weights and occupations) of the same cell, atoms, pseudopotentials and
    cutoffs, without symmetry and with complex bands. The bands are arrays
    (count or more, plane waves) for each spin and k-point, or those of state, the
    State that the run filled, which is left empty. Bands of an occupation
    below _LEFT_OUT above the last fuller one stay behind. carried False: the
    projectors of an atom that moves without the phase of its motion. field:
    the largest vector potential of the run (atomic units); symmetry: the
    operations that keep it, under which the k-points are irreducible, of
    atoms at rest. comm: an mpi4py communicator of processes that share the
    rows of spin and k-point as those of run (own_rows), each with the bands of
    its own, the others not read, and make every call together. frozen: V_Hxc
    stays that of the start, for atoms at rest: independent electrons. together:
    dense_waves, the most plane waves of k-points that are worked on together
    (0 for none), and dense_bytes, the memory of their matrices, by default
    those of the GPU part."""
    _dft = loader.module()
    cell = np.ascontiguousarray(cell, dtype=float)
    grid = [int(n) for n in ground["grid"]]
    volume = abs(np.linalg.det(cell))
    miller, _, _, _ = _dft.sphere(cell, [0.0, 0.0, 0.0], density_cutoff, grid)
    local, core, _ = form_factors(cell, pseudos, miller)
    velocities = np.asarray(velocities, dtype=float)
    # the projectors of a moving atom reach |k + G| + |v|, and in a vector
    # potential |A| more
    qmax = math.sqrt(2 * cutoff) + 1.0 + np.linalg.norm(velocities, axis=1).max()
    qmax += field
    occupied = filled(ground)
    rows = own_rows(comm, len(occupied))
    none = np.zeros((0, 0), dtype=complex)
    occupied = [f if i in rows else f[:0] for i, f in enumerate(occupied)]
    if bands is not None:
        bands = [
            np.ascontiguousarray(b[: len(f)]) if len(f) else none
            for b, f in zip(bands, occupied)
        ]
    kinds = np.ascontiguousarray(kinds, dtype=np.int32)
    return _dft.Propagation(
        cell, grid, cutoff, density_cutoff,
        [radial.projector_table(pp, qmax, volume) for pp in pseudos],
        [[p.angular for p in pp.projectors] for pp in pseudos],
        [np.ascontiguousarray(pp.dij, dtype=float) for pp in pseudos], radial.DQ,
        np.ascontiguousarray(positions, dtype=float), kinds,
        np.array([float(pseudos[s].valence) for s in kinds]),
        np.ascontiguousarray(velocities @ np.linalg.inv(cell)),
        np.ascontiguousarray(ground["kpoints"], dtype=float),
        np.ascontiguousarray(ground["weights"], dtype=float),
        np.ascontiguousarray(local), None if core is None else np.ascontiguousarray(core),
        functional or functional_of(pseudos),
        len(occupied) // len(ground["kpoints"]), occupied,
        state=state, bands=bands, tolerance=tolerance, carried=carried, kernels=kernels,
        symmetry=None
        if symmetry is None or len(symmetry) == 1
        else symmetries.payload(symmetry),
        frozen=frozen,
        group=None if comm is None or comm.Get_size() == 1 else _group(comm),
        **together,
    )  # fmt: skip


def _exchange_mesh(arguments: dict, full: np.ndarray) -> dict | None:
    """Of a hybrid on the mesh full (K, 3) with the symmetry of the crystal:
    of each wave vector q the irreducible k-point k it is made from (owner,
    its index among them), the operation x -> R x + t and the sign s with q =
    s R^T k + G0 (rotation (K, 9), translation (K, 3), sign (K,), shift G0
    (K, 3)), and owner_index, the index in full of the first of its star;
    of the operations that keep the grid of the bands. None without symmetry,
    and of spinors (noncollinear spin or spin-orbit
    coupling), whose images are not those of bands of one component."""
    magmoms = arguments["magmoms"]
    spinors = arguments["spin_orbit"] or (magmoms is not None and np.ndim(magmoms) == 2)
    if (
        arguments["basis_cell"] is not None
        or spinors
        or not symmetries.wanted(arguments["symmetry"])
    ):
        return None
    ops = symmetries.operations(
        np.asarray(arguments["cell"], dtype=float),
        np.asarray(arguments["positions"], dtype=float),
        np.asarray(arguments["kinds"]),
        None if magmoms is None else np.asarray(magmoms, dtype=float),
    )
    cutoff, density_cutoff = arguments["cutoff"], arguments["density_cutoff"]
    if density_cutoff is None:
        density_cutoff = _density_cutoff(arguments["pseudos"], cutoff)
    # the grid of the bands, that of run
    _, smooth_grid = _grids(
        np.ascontiguousarray(arguments["cell"], dtype=float), cutoff, density_cutoff,
        ops, arguments["grid"], arguments["smooth_grid"],
    )  # fmt: skip
    ops = symmetries.on_grid(ops, smooth_grid)
    if len(ops) == 1:
        return None
    owner, operation, signs = symmetries.star_operations(full, ops.rotations, True)
    first = np.unique(owner)
    k = full[owner]
    rotations = ops.rotations[operation]
    image = signs[:, None] * np.einsum("qji,qj->qi", rotations, k)  # s R^T k
    shift = np.round(full - image).astype(np.int32)
    if np.abs(full - image - shift).max() > 1e-8:
        raise ValueError("a wave vector of the mesh is not the image of its first")
    return {
        "kpoints": np.ascontiguousarray(full),
        "owner": np.searchsorted(first, owner).astype(np.int32),
        "sign": signs.astype(np.int32),
        "rotation": np.ascontiguousarray(rotations.reshape(-1, 9), dtype=np.int32),
        "translation": np.ascontiguousarray(ops.translations[operation]),
        "shift": np.ascontiguousarray(shift),
        "owner_index": owner,
    }


def _held_exchange(arguments: dict, r: dict) -> dict | None:
    """The occupied bands of the converged field r of a hybrid, whose exact
    exchange acts on the bands of other k-points (held_exchange of run), on
    the processor and on every process: kpoints (K, 3) and weights (K,) of the
    field, mesh the whole mesh of its irreducible k-points (_exchange_mesh,
    None without), spinors, and of each spin the lists over the k-points of
    occupations (B,), of one state each, and of bands, the Miller indices (n,
    3) and the coefficients (B, n), of spinors (B, 2, n). None where the
    processes share the plane waves of the bands (band groups)."""
    state, comm = arguments["state"], arguments["comm"]
    kpoints = np.ascontiguousarray(r["kpoints"], dtype=float)
    occupations = np.asarray(r["occupations"], dtype=float)
    occupations = occupations.reshape(-1, len(kpoints), occupations.shape[-1])
    held = {
        "kpoints": kpoints,
        "weights": np.ascontiguousarray(r["weights"], dtype=float),
        "mesh": arguments["exchange_mesh"],
        "spinors": int(r["spins"]) == 4,
        "occupations": [],
        "bands": [],
    }
    for s, of_spin in enumerate(occupations):
        held["occupations"].append([])
        held["bands"].append([])
        for k, f in enumerate(of_spin):
            count = int(np.flatnonzero(f > 0.0)[-1]) + 1 if (f > 0.0).any() else 0
            try:
                miller, c = state.bands(s, k)
                pair = (np.ascontiguousarray(miller, np.int32), c[:count].copy())
            except ValueError:  # those of another process
                pair = None
            if comm is not None and comm.Get_size() > 1:
                owners = comm.allgather(pair is not None)
                if not any(owners):
                    return None
                pair = comm.bcast(pair, root=owners.index(True))
            held["occupations"][s].append(f[:count].copy())
            held["bands"][s].append(pair)
    return held


def _hybrid(arguments: dict) -> dict:
    """The loop of HSE06 (see run): PBE, then a field of the exact exchange
    made again from its bands, or, from the state of such a field, at once
    that field, without PBE."""
    tolerance = arguments["energy_tolerance"]
    if (
        arguments["kpoints"] is None
        and not arguments["gamma"]
        and tuple(arguments["kgrid"]) != (1, 1, 1)
    ):
        # the exchange sums over every k' of the zone: the whole mesh, for
        # the field of PBE as for that of HSE06, its bands the start of the
        # other; with symmetry the irreducible k-points and the images of
        # their bands at the others
        full, weights = loader.module().monkhorst_pack(
            list(arguments["kgrid"]), list(arguments["offset"]), False
        )
        full = np.asarray(full, dtype=float)
        mesh = _exchange_mesh(arguments, full)
        if mesh is None:
            arguments["kpoints"] = full
            arguments["weights"] = np.asarray(weights, dtype=float)
            arguments["symmetry"] = False
        else:
            first = np.unique(mesh["owner_index"])
            arguments["kpoints"] = np.ascontiguousarray(full[first])
            arguments["weights"] = np.bincount(mesh["owner"]) / len(full)
            arguments["exchange_mesh"] = {
                k: v for k, v in mesh.items() if k != "owner_index"
            }
    if arguments["state"] is None:
        arguments["state"] = loader.module().State()

    def finish(r):  # the energy of the last bands with their own exact exchange
        change = r["exchange_energy"] - r["exchange_ace"]
        r["energy"] = r["energy"] + change
        r["hybrid_steps"] = r["exchange_builds"]
        r["restarted"] = restarted
        r["converged"] = bool(r["converged"]) and abs(change) < tolerance
        if arguments["keep_exchange"] and r["converged"]:
            r["held_exchange"] = _held_exchange(arguments, r)
        return r

    each = dict(
        arguments,
        exchange_each_step=True,
        max_iterations=3 * arguments["max_iterations"],
    )
    if arguments["state"].hybrid:  # from the last hybrid field, without PBE
        restarted = True
        try:
            r = run(**dict(each, exchange_occupations="state"))
        except loader.module().NoHybridStart:
            pass  # other bands or k-points, or atoms far from where they were
        else:
            if finish(r)["converged"]:
                return r
    r = run(**dict(arguments, functional="pbe_pw"))
    restarted = r["restarted"]  # the fields after it all start from the one before
    if not r["converged"]:
        return r
    return finish(run(**dict(each, exchange_occupations=np.asarray(r["occupations"]))))


def _parallel_axis(spins, magmoms):
    """Of noncollinear spin, the direction of the first moment when every
    moment starts parallel or antiparallel to it, as Quantum ESPRESSO's
    compute_ux; None otherwise."""
    if spins != 4:
        return None
    size = np.linalg.norm(magmoms, axis=1)
    moving = magmoms[size > 1e-6]
    if len(moving) == 0:
        return None
    unit = moving / np.linalg.norm(moving, axis=1)[:, None]
    if (np.linalg.norm(np.cross(unit[0], unit), axis=1) ** 2 >= 1e-6).any():
        return None
    return tuple(float(x) for x in unit[0])


def _spin_axis(spins, magmoms, functional):
    """The axis of the smooth signed size of m in the gradients of GGA with
    spin-orbit coupling, the direction of moments that all start parallel
    (set for gradient functionals alone, HSE06 of the short-range PBE among
    them, as QE's compute_ux); None otherwise."""
    if not (functional.startswith("pbe") or functional == "hse"):
        return None
    return _parallel_axis(spins, magmoms)


# how the processes of a band group on one node pass their data: "nccl"
# (NCCL, when it can be loaded), "device" (their GPUs directly, by MDAPY's
# mailboxes) or "host"; "auto" takes NCCL if it loads, else "device"; the
# tests run each
_GROUP_TRANSPORT = "auto"


def _split(comm, pairs):
    """The pools and the band group of this process among those of an mpi4py
    communicator: as many pools as divide the processes without being more
    than the pairs of spin and k-point, the processes taken rank by rank, and
    the processes of each pool a band group that shares the plane waves of its
    bands. (rank, ranks, allreduce) of the pools, the sum over them of an array
    of each pool, and (rank, size, sum, exchange, gather, barrier, device,
    nccl) of the group (see the module _dft), None for one; and the communicators made,
    to free after the run."""
    if comm is None or comm.Get_size() == 1:
        return None, None, []
    from mpi4py import MPI

    size, rank = comm.Get_size(), comm.Get_rank()
    pools = max(d for d in range(1, min(size, max(pairs, 1)) + 1) if size % d == 0)
    members = size // pools
    pool, member = divmod(rank, members)
    split = []
    if members == 1:
        across = comm
    else:
        across = comm.Split(color=member, key=pool)  # one process of each pool
        within = comm.Split(color=pool, key=member)
        split = [across, within]

    def allreduce(x):
        out = np.empty_like(x)
        across.Allreduce(np.ascontiguousarray(x), out, op=MPI.SUM)
        return out

    pool_tuple = None if pools == 1 else (pool, pools, allreduce)
    if members == 1:
        return pool_tuple, None, split

    return pool_tuple, _group(within), split


def _group(within):
    """The processes of an mpi4py communicator of several as a group of the GPU
    part: (rank, size, sum, exchange, gather, barrier, device, nccl)."""
    from mpi4py import MPI

    member, members = within.Get_rank(), within.Get_size()

    # in place, on the pinned buffers of the run
    def total(x):  # the same bits on every process: reduced on one, sent to all
        if member == 0:
            within.Reduce(MPI.IN_PLACE, x, op=MPI.SUM, root=0)
        else:
            within.Reduce(x, None, op=MPI.SUM, root=0)
        within.Bcast(x, root=0)

    def exchange(send, sends, recv, recvs):
        within.Alltoallv([send, list(sends)], [recv, list(recvs)])

    def gather(send, recv, counts):
        within.Allgatherv(send, [recv, list(counts)])

    # device to device when the group shares a node: by NCCL, or the mailboxes
    node = within.Split_type(MPI.COMM_TYPE_SHARED)
    shared = node.Get_size() == members
    node.Free()
    nccl = None
    if _GROUP_TRANSPORT in ("nccl", "auto"):
        # NCCL takes one GPU for each process
        _dft = loader.module()
        gpus = within.allgather((MPI.Get_processor_name(), _dft.device_bus_id()))
        loads = within.allreduce(int(_dft.nccl_available()), op=MPI.MIN) == 1
        if loads and len(set(gpus)) == members:
            nccl = within.bcast(_dft.nccl_unique_id() if member == 0 else None, root=0)
        elif _GROUP_TRANSPORT == "nccl":
            raise RuntimeError(
                "a band group by NCCL takes one GPU for each process and NCCL "
                "(pip install nvidia-nccl-cu12)"
            )
    device = nccl is None and _GROUP_TRANSPORT != "host" and shared
    return member, members, total, exchange, gather, within.Barrier, device, nccl


def _paw(pseudos, kinds, paw_atoms, spins, magmoms, functional, onecenter):
    """The first occupations (spins, pairs) of all atoms, those of PAW atoms
    of their free atom; the callable of the one-center terms of all of them
    from onecenter of one, None without; and the one-center data of each
    species, None for those without PAW."""
    widths = [sum(2 * p.angular + 1 for p in pseudos[s].projectors) for s in kinds]
    offsets = np.cumsum([0] + [w * (w + 1) // 2 for w in widths])
    meta = functional == "r2scan"
    gga = functional.startswith("pbe") or functional == "hse" or meta
    data = [
        paw.onecenter(pp, gga, meta) if pp.paw is not None else None for pp in pseudos
    ]
    if functional == "hse":  # the exact exchange inside the spheres
        for d in data:
            if d is not None:
                d["fock"] = paw.fock_kernel(d)
    becsum = np.zeros((spins, offsets[-1]))
    for i in paw_atoms:
        moment = (
            0.0 if magmoms is None else magmoms[i] if spins == 4 else float(magmoms[i])
        )
        becsum[:, offsets[i] : offsets[i + 1]] = paw.initial_becsum(
            pseudos[kinds[i]], spins, moment
        )
    if onecenter is None:
        return becsum, None, data

    def callback(b):
        energy, d = 0.0, np.zeros_like(b)
        for i in paw_atoms:
            part = slice(offsets[i], offsets[i + 1])
            e, d[:, part] = onecenter(
                data[int(kinds[i])], np.ascontiguousarray(b[:, part])
            )
            energy += e
        return energy, d

    return becsum, callback, data
