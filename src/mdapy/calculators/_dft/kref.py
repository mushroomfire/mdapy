# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The error of the k-point mesh of a self-consistent field, modelled by a
reduced (Shirley) Hamiltonian on a fixed set of plane waves.

At the potential of the field every band of every k lives on one set of plane
waves, |G| <= sqrt(2 E_cut) + k_max, k within [-1/2, 1/2] of each reciprocal
vector (folding into the Wigner-Seitz cell instead made the error of the model
differ between the meshes: a control variate five times worse on aluminium).
The bands of a closed coarse mesh on that set, reduced by a
singular value decomposition to r functions B, give at any k the r x r
problem H_B(k) = A0 + k.A1 + k^2/2 + P(k)^H D P(k) (dft/reduced). The band
free energy of the model on two meshes, F(D) - F(mD), estimates the error of
the mesh D of the field. Norm-conserving pseudopotentials without spin, for
now. Atomic units throughout.
"""

import itertools
import math

import numpy as np

from . import loader, radial, scf


def folded(
    kpoints: np.ndarray, reciprocal: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The k-points (K, 3), fractions of the reciprocal vectors (rows of
    reciprocal, 1/bohr), moved by reciprocal lattice vectors to their shortest
    Cartesian vector, the Wigner-Seitz cell; and those lengths (K,)."""
    k = np.asarray(kpoints, dtype=float)
    k = k - np.round(k)
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype=float)
    candidates = k[:, None, :] + shifts[None]
    lengths = np.linalg.norm(candidates @ reciprocal, axis=2)
    best = np.argmin(lengths, axis=1)
    rows = np.arange(len(k))
    return candidates[rows, best], lengths[rows, best]


def hamiltonian(
    cell,
    positions,
    kinds,
    pseudos,
    density,
    grid,
    cutoff,
    density_cutoff,
    functional,
    k_max,
    kernels="mdapy",
    spin=0,
    smooth_grid=None,
    becsum=None,
):
    """The Hamiltonian of a fixed sphere of radius sqrt(2 cutoff) + k_max in the
    potential V_loc + V_H + V_xc of a density on the grid of the density, at
    Gamma: without spin (n1, n2, n3), or with collinear spins (2, n1, n2, n3),
    the potential of spin (0 up, 1 down). The bands on smooth_grid (the grid
    by default), the potential on its sphere of 4 cutoff. With ultrasoft
    pseudopotentials or PAW datasets (every species), the strengths D + int V
    Q_ab of each atom and the overlaps q; of PAW datasets plus the one-center
    D^1 - D~^1 of becsum (spins, pairs), the occupations of the field."""
    paw_atoms = any(pp.paw is not None for pp in pseudos)
    if paw_atoms and becsum is None:
        raise ValueError("PAW datasets take the occupations becsum of the field")
    ultrasoft = [pp.ultrasoft for pp in pseudos]
    if any(ultrasoft) and not all(ultrasoft):
        raise ValueError("ultrasoft pseudopotentials for every species or for none")
    density = np.asarray(density, dtype=float)
    if density.shape == tuple(grid):
        density = density[None]
    if density.shape[1:] != tuple(grid) or len(density) not in (1, 2):
        raise ValueError(
            "a density (n1, n2, n3) or (2, n1, n2, n3) on the grid of the bands"
        )
    if spin not in (0, 1) or spin >= len(density):
        raise ValueError("spin is 0, or 1 of two")
    _dft = loader.module()
    cell = np.ascontiguousarray(cell, dtype=float)
    positions = np.ascontiguousarray(positions, dtype=float)
    kinds = np.ascontiguousarray(kinds, dtype=np.int32)
    volume = abs(np.linalg.det(cell))
    miller = np.ascontiguousarray(
        _dft.sphere(cell, [0.0, 0.0, 0.0], density_cutoff, list(grid))[0],
        dtype=np.int32,
    )
    local_f, core_f, _ = scf.form_factors(cell, pseudos, miller)
    ones = np.ones(len(kinds))
    local = scf.on_grid(
        _dft.structure_sum(
            miller, positions, kinds, ones, np.ascontiguousarray(local_f)
        ),
        miller,
        grid,
    )
    core = None
    if core_f is not None:
        core = np.ascontiguousarray(
            scf.on_grid(
                _dft.structure_sum(
                    miller, positions, kinds, ones, np.ascontiguousarray(core_f)
                ),
                miller,
                grid,
            )
        )
    hxc, _ = _dft.potentials(
        cell, density_cutoff, functional, np.ascontiguousarray(density), core
    )
    v = local + hxc[spin]
    smooth = tuple(grid) if smooth_grid is None else tuple(smooth_grid)
    on_bands = v
    if smooth != tuple(
        grid
    ):  # the potential on the sphere of 4 cutoff of the grid of the bands
        near = np.asarray(
            _dft.sphere(cell, [0.0, 0.0, 0.0], 4.0 * cutoff, list(smooth))[0]
        )
        components = np.fft.fftn(v)[tuple(np.mod(near, grid).T)] / v.size
        on_bands = scf.on_grid(components, near, smooth)
    # the projectors at |k + G| up to the sphere's radius plus k_max
    qmax = math.sqrt(2.0 * cutoff) + 2.0 * k_max + 0.5
    tables = [
        np.ascontiguousarray(radial.projector_table(pp, qmax, volume)) for pp in pseudos
    ]
    angular = [[p.angular for p in pp.projectors] for pp in pseudos]
    dij = [np.ascontiguousarray(pp.dij, dtype=float) for pp in pseudos]
    h = _dft.Hamiltonian(
        cell,
        list(smooth),
        cutoff,
        tables,
        angular,
        dij,
        radial.DQ,
        positions,
        kinds,
        kernels=kernels,
    )
    h.set_potential(np.ascontiguousarray(np.real(on_bands)))
    if all(ultrasoft):
        onecenter = None
        if paw_atoms:
            onecenter = _onecenter(
                pseudos, kinds, becsum, len(density), functional, kernels
            )[spin]
        _ultrasoft(
            h,
            cell,
            positions,
            kinds,
            pseudos,
            density_cutoff,
            grid,
            v,
            kernels,
            onecenter,
        )
    h.set_fixed_sphere(k_max)
    h.set_k([0.0, 0.0, 0.0])
    return h


def _onecenter(pseudos, kinds, becsum, spins, functional, kernels):
    """The one-center strengths D^1 - D~^1 (spins, pairs) of PAW atoms from
    their occupations becsum (spins, pairs)."""
    from . import augmentation, paw

    _dft = loader.module()
    gga = functional.startswith("pbe") or functional == "hse"
    data = [paw.onecenter(pp, gga) for pp in pseudos]
    widths = [len(augmentation.functions(pseudos[k])) for k in kinds]
    becsum = np.ascontiguousarray(np.asarray(becsum, dtype=float).reshape(spins, -1))
    one = _dft.OneCenter(
        data, [int(k) for k in kinds], widths, spins, functional, kernels=kernels
    )
    _, d = one.compute(becsum)
    return np.asarray(d)


def _ultrasoft(
    h, cell, positions, kinds, pseudos, density_cutoff, grid, v, kernels, onecenter=None
):
    """The strengths D_ab = D0_ab + int V Q_ab of each atom (projector functions
    of one l and m take the ionic D0 of their projectors), plus the one-center
    terms (pairs) of PAW, and the overlaps q_ab of its species, as blocks of
    the atoms into the Hamiltonian."""
    from . import augmentation

    _dft = loader.module()
    volume = abs(np.linalg.det(cell))
    data = [
        augmentation.terms(pp, math.sqrt(2.0 * density_cutoff) + 1.0, volume)
        for pp in pseudos
    ]
    aug = _dft.Augmentation(
        cell, density_cutoff, list(grid), positions, kinds, data, kernels
    )
    miller = np.asarray(
        _dft.sphere(cell, [0.0, 0.0, 0.0], density_cutoff, list(grid))[0]
    )
    components = np.fft.fftn(v)[tuple(np.mod(miller, grid).T)] / v.size
    integrals = np.asarray(
        aug.strengths(np.ascontiguousarray(components, dtype=complex))
    )
    strengths, overlaps, offset = [], [], 0
    for kind in kinds:
        pp = pseudos[kind]
        functions = augmentation.functions(pp)
        pairs = augmentation.pairs(pp)
        width = len(functions)
        d = np.zeros((width, width))
        for a, (pa, la, ma) in enumerate(functions):
            for b, (pb, lb, mb) in enumerate(functions):
                if (la, ma) == (lb, mb):
                    d[a, b] = pp.dij[pa, pb]
        q = np.zeros((width, width))
        values = integrals[offset : offset + len(pairs)]
        if onecenter is not None:
            values = values + onecenter[offset : offset + len(pairs)]
        for (a, b), value, overlap in zip(pairs, values, aug.overlaps(kind)):
            d[a, b] += value
            q[a, b] = overlap
            if a != b:
                d[b, a] += value
                q[b, a] = overlap
        offset += len(pairs)
        strengths.append(d.ravel())
        overlaps.append(q.ravel())
    h.set_strengths(np.ascontiguousarray(np.concatenate(strengths)))
    h.set_overlaps(np.ascontiguousarray(np.concatenate(overlaps)))


def snapshots(
    h, kpoints: np.ndarray, bands: int, tolerance: float = 1e-8, seed: int = 0
) -> tuple[np.ndarray, list]:
    """The lowest bands at each k-point: the eigenvalues (K, bands) and the
    vectors, (bands, n) at each k-point; on a fixed sphere each band starts
    from that of the k-point before."""
    _dft = loader.module()
    rng = np.random.default_rng(seed)
    values, vectors, previous = [], [], None
    for k in kpoints:
        h.set_k([float(x) for x in k])
        n = len(h.miller)
        guess = 1e-3 * (rng.normal(size=(bands, n)) + 1j * rng.normal(size=(bands, n)))
        if previous is not None and previous.shape == guess.shape:
            guess += previous
        e, vec, _, converged, _ = _dft.davidson(
            h, np.ascontiguousarray(guess), tolerance, -1, tolerance, 300
        )
        if not converged:
            raise RuntimeError("a band of the basis did not converge")
        values.append(e)
        vectors.append(vec)
        previous = vec
    return np.array(values), vectors


def basis(vectors, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """The first rank left singular vectors of the bands of a fixed sphere,
    (count, n) or a list of such, as rows (rank, n), and their singular
    values, descending, on the GPU."""
    vectors = (
        np.concatenate(list(vectors))
        if not isinstance(vectors, np.ndarray)
        else vectors
    )
    if rank > min(vectors.shape):
        raise ValueError("the rank exceeds the bands or the plane waves of the basis")
    b, s = loader.module().Reduced.basis(
        np.ascontiguousarray(vectors, dtype=complex), rank
    )
    return np.asarray(b), np.asarray(s)


def eigenvalues(reduced, kpoints: np.ndarray, bands: int, rank: int = 0) -> np.ndarray:
    """The lowest bands (K, bands) of the reduced Hamiltonian at each k-point,
    solved on the GPU."""
    return np.asarray(
        reduced.eigenvalues(np.ascontiguousarray(kpoints, dtype=float), bands, rank)
    )


def free_energy(
    values: np.ndarray,
    weights: np.ndarray,
    electrons: float,
    smearing: str,
    sigma: float,
) -> float:
    """The band free energy f_max sum w_k f_kb e_kb - TS of one Fermi level:
    values (K, bands) without spin (two electrons a band), or (2, K, bands)
    of both spins (one each), weights (K,) of the k-points."""
    _dft = loader.module()
    values = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    spins = 2 if values.ndim == 3 else 1
    rows = values.reshape(-1, values.shape[-1])
    wk = np.tile(w, spins)
    f_max = 2.0 / spins
    f, _, entropy, _ = _dft.occupy(
        np.ascontiguousarray(rows),
        np.ascontiguousarray(wk),
        electrons,
        f_max,
        smearing,
        sigma,
    )
    return float(f_max * np.sum(wk[:, None] * np.asarray(f) * rows) + entropy)
