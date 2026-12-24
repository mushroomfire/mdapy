# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The Hamiltonian of one k-point in the potential of a self-consistent density,
its parts put together in Python, and its bands: a second way to those of a
field, and what the tests of the geometric phase take."""

import math

import numpy as np

from mdapy.calculators._dft import augmentation, loader, paw, radial, scf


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
    kernels="mdapy",
    spin=0,
    smooth_grid=None,
    becsum=None,
):
    """The Hamiltonian in the potential V_loc + V_H + V_xc of a density on the
    grid of the density, at Gamma: without spin (n1, n2, n3), or with collinear spins (2, n1, n2, n3),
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
    qmax = math.sqrt(2.0 * cutoff) + 0.5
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
    h.set_k([0.0, 0.0, 0.0])
    return h


def _onecenter(pseudos, kinds, becsum, spins, functional, kernels):
    """The one-center strengths D^1 - D~^1 (spins, pairs) of PAW atoms from
    their occupations becsum (spins, pairs)."""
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
    vectors, (bands, n) at each k-point."""
    _dft = loader.module()
    rng = np.random.default_rng(seed)
    values, vectors = [], []
    for k in kpoints:
        h.set_k([float(x) for x in k])
        n = len(h.miller)
        guess = 1e-3 * (rng.normal(size=(bands, n)) + 1j * rng.normal(size=(bands, n)))
        e, vec, _, converged, _ = _dft.davidson(
            h, np.ascontiguousarray(guess), tolerance, -1, tolerance, 300
        )
        if not converged:
            raise RuntimeError("a band did not converge")
        values.append(e)
        vectors.append(vec)
    return np.array(values), vectors
