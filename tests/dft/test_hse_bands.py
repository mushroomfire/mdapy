# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The bands of HSE06 at any wave vector, in the exact exchange of the
occupied bands of a field on its mesh. Off the mesh against the matrix of the
Hamiltonian of a small cell in NumPy, its exchange the sum over the bands held
and the plane waves without a grid or a compression, diagonalized: without
spin, with spin, of spinors and with spin-orbit coupling. On the mesh, the
eigenvalues of the field."""

import math

import numpy as np
import pytest

from mdapy.calculators._dft import radial, scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu
from dft.hamiltonians import local, ylm

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

HARTREE = 27.211386245988
FRACTION, SCREENING = 0.25, 0.106  # HSE06, of the exchange and in 1/bohr
CUTOFF = 5.0  # hartree
CELL = 5.13 * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
# no inversion and no other symmetry: every band and phase its own
POSITIONS = np.array([[0.0, 0.0, 0.0], [0.27, 0.235, 0.252]])
OFF = np.array([[0.13, -0.21, 0.34], [0.5, 0.25, 0.0]])  # not on the mesh


def kernel(q):
    """The screened interaction of wave vectors q (..., 3), hartree bohr^3."""
    g2 = (q * q).sum(axis=-1)
    safe = np.where(g2 > 1e-14, g2, 1.0)
    bare = 4 * math.pi / safe * -np.expm1(-safe / (4 * SCREENING**2))
    return np.where(g2 > 1e-14, bare, math.pi / SCREENING**2)


def exchange(cell, k, miller, held, spin):
    """The matrix of the exact exchange (times its fraction) between the plane
    waves miller at k, of spinors (2 n, 2 n): with the bands c_j of k',
    -1/Omega sum_j w_j sum_K v(k + G - k' - K) c_js(K) conj(c_jt(K + G' - G)).
    """
    b = 2 * math.pi * np.linalg.inv(cell).T
    n = len(miller)
    parts = held["bands"][spin][0][1].shape[1] if held["spinors"] else 1
    out = np.zeros((parts, n, parts, n), dtype=complex)
    for q, w, f, (of, c) in zip(
        held["kpoints"], held["weights"], held["occupations"][spin], held["bands"][spin]
    ):
        c = c.reshape(len(c), parts, -1)
        span = 1 + 2 * (np.abs(of).max() + 2 * np.abs(miller).max())
        box = np.zeros((len(c), parts, span, span, span), dtype=complex)
        box[:, :, of[:, 0], of[:, 1], of[:, 2]] = c
        v = kernel((k + miller[:, None] - q - of[None]) @ b)  # (G, K)
        for g in range(n):
            other = of[None] + miller[:, None] - miller[g]  # (G', K, 3)
            there = box[:, :, other[..., 0], other[..., 1], other[..., 2]]
            out[:, g] -= np.einsum(
                "j,jsK,K,jtgK->stg", w * f, c, v[g], there.conj(), optimize=True
            )
    volume = abs(np.linalg.det(cell))
    return FRACTION / volume * out.reshape(parts * n, parts * n)


def semilocal(cell, k, miller, pp, density, coupled):
    """The matrix of the kinetic energy, the pseudopotentials and the local
    potential of the density, one for each spin, or of spinors."""
    b = 2 * math.pi * np.linalg.inv(cell).T
    grid = density.shape[1:]
    sphere = _dft.sphere(cell, [0.0, 0.0, 0.0], 4 * CUTOFF, list(grid))[0]
    volume = abs(np.linalg.det(cell))
    ions, core = scf.radial_parts(cell, POSITIONS, [0, 0], [pp], sphere)[:2]
    v = scf.on_grid(ions, sphere, grid)
    core = None if core is None else scf.on_grid(core, sphere, grid)
    if len(density) == 4:
        hxc = _dft.potentials_noncollinear(cell, 4 * CUTOFF, "hse", density, core)[0]
    else:
        hxc = _dft.potentials(cell, 4 * CUTOFF, "hse", density, core)[0]
    q = (k + miller) @ b
    table = radial.projector_table(pp, math.sqrt(2 * CUTOFF) + 1.0, volume)
    radials = radial.interpolate(table, np.linalg.norm(q, axis=1))
    kinetic = np.diag(0.5 * (q * q).sum(axis=1)).astype(complex)
    n = len(miller)
    zero = np.zeros((n, n))
    size = sum(2 * p.angular + 1 for p in pp.projectors)
    if coupled:  # D on spinors, (2 size, 2 size)
        d = scf.spin_orbit_strengths(pp)
    else:
        d = np.zeros((size, size))
        first = np.cumsum([0] + [2 * p.angular + 1 for p in pp.projectors])
        for i, p in enumerate(pp.projectors):
            for j, s in enumerate(pp.projectors):
                if p.angular == s.angular:
                    for m in range(2 * p.angular + 1):
                        d[first[i] + m, first[j] + m] = pp.dij[i, j]
        if len(density) == 4:
            d = np.kron(np.eye(2), d)
    both = len(density) == 4
    nonlocal_ = np.zeros((2 * n, 2 * n) if both else (n, n), dtype=complex)
    for tau in POSITIONS:
        phase = np.exp(-2j * math.pi * ((k + miller) @ tau))
        beta = np.array([
            (-1j) ** p.angular * ylm(p.angular, m, q) * radials[i] * phase
            for i, p in enumerate(pp.projectors)
            for m in range(-p.angular, p.angular + 1)
        ])  # fmt: skip
        if both:
            beta = np.block([[beta, 0 * beta], [0 * beta, beta]])
        nonlocal_ += beta.T @ d @ beta.conj()
    if not both:
        return [kinetic + local(v + x, miller, grid) + nonlocal_ for x in hxc]
    bx, by, bz = (local(x, miller, grid) for x in hxc[1:])
    h = kinetic + local(v + hxc[0], miller, grid)
    return [
        np.block([[h + bz + zero, bx - 1j * by], [bx + 1j * by, h - bz]]) + nonlocal_
    ]


CASES = {
    "plain": ("Si_std.upf", {}),
    "spin": ("Si_std.upf", {"total_magnetization": 1.0, "smearing": "gaussian", "sigma": 0.02}),
    "spinors": ("Si_std.upf", {"magmoms": [[0.6, 0.0, 0.8], [0.6, 0.0, 0.8]],
                               "smearing": "gaussian", "sigma": 0.02}),
    "spin-orbit": ("pd-fr/Si_r.upf", {"spin_orbit": True}),
}  # fmt: skip


@pytest.fixture(scope="module", params=CASES)
def field(request):
    name, options = CASES[request.param]
    pp = read_upf(espresso.pseudo(name))
    common = dict(smearing="fixed", functional="hse", symmetry=False, stress=False,
                  # above that of 4 cutoff: no product of the bands wraps around
                  grid=(20, 20, 20), gamma=False, seed=1)  # fmt: skip
    common.update(options)
    r = scf.run(CELL, POSITIONS, [0, 0], [pp], CUTOFF, kgrid=(2, 2, 1), energy_tolerance=1e-11,
                density_tolerance=1e-14, keep_exchange=True, **common)  # fmt: skip
    assert r["converged"]
    return request.param, pp, common, r


def bands_of(field, kpoints, count):
    """The bands of a pass at the density of the field, (S, K, count)."""
    _, pp, common, r = field
    p = scf.run(CELL, POSITIONS, [0, 0], [pp], CUTOFF, kpoints=kpoints, max_iterations=1,
                davidson_iterations=300, first_tolerance=1e-7, first_held=count, bands=count + 6,
                start_density=r["density"], held_exchange=r["held_exchange"], **common)  # fmt: skip
    assert int(p["unconverged"][0]) == 0
    return np.asarray(p["eigenvalues"]).reshape(-1, len(kpoints), count + 6)[
        :, :, :count
    ], p


def test_off_the_mesh_against_the_matrix(field):
    name, pp, common, r = field
    spinors = name.startswith("spin") and name != "spin"
    count = 16 if spinors else 8
    found, _ = bands_of(field, OFF, count)
    density = np.asarray(r["density"]).reshape(-1, 20, 20, 20)
    for i, k in enumerate(OFF):
        miller = np.asarray(_dft.sphere(CELL, list(k), CUTOFF, [20] * 3)[0])
        for s, h in enumerate(
            semilocal(CELL, k, miller, pp, density, name == "spin-orbit")
        ):
            pbe = np.linalg.eigvalsh(h)[:count]
            h = h + exchange(CELL, k, miller, r["held_exchange"], s)
            np.testing.assert_allclose(h, h.conj().T, atol=1e-12)
            exact = np.linalg.eigvalsh(h)[:count]
            assert np.abs(exact - pbe).max() > 0.02  # the exchange matters
            np.testing.assert_allclose(
                found[s, i] * HARTREE, exact * HARTREE, atol=1e-6
            )


def test_on_the_mesh_the_bands_of_the_field(field):
    r = field[3]
    filled = np.asarray(r["occupations"]).reshape(-1, len(r["kpoints"]), r["bands"])
    e = np.asarray(r["eigenvalues"]).reshape(filled.shape)
    count = int((filled > 1e-3).any(axis=(0, 1)).sum())
    found, _ = bands_of(field, r["kpoints"], count)
    held = filled[:, :, :count] > 1e-3  # the empty ones of the field are loose
    np.testing.assert_allclose(
        found[held] * HARTREE, e[:, :, :count][held] * HARTREE, atol=2e-6
    )


FILES = {
    "norm-conserving": ("Si_std.upf", 4.0),
    "ultrasoft": ("pslibrary/Si.pbe-n-rrkjus_psl.1.0.0.UPF", 8.0),
    "PAW": ("pslibrary/Si.pbe-n-kjpaw_psl.1.0.0.UPF", 8.0),
}


@pytest.mark.parametrize("kind", FILES)
def test_the_bands_of_a_supercell(kind):
    """The exchange of a cell with a mesh of two is that of the cell twice as
    long at Gamma alone: at any K the bands of the long cell are those of the
    short one at the two k that fold onto it. The field of the long cell has
    real bands where the pseudopotential lets it. With augmentation the pairs
    of bands are cut at |G|, not |q + G|, of four times the cutoff, which is
    another set of waves in the two cells: 3e-6 eV at 8 hartree, 2e-8 at 14."""
    name, density = FILES[kind]
    pp = read_upf(espresso.pseudo(name))
    cutoff = 14.0
    grid = np.array([30, 30, 30]) if density == 4.0 else np.array([40, 40, 40])
    smooth = np.array([30, 30, 30])
    options = dict(functional="hse", smearing="fixed", stress=False, symmetry=False,
                   density_cutoff=density * cutoff)  # fmt: skip
    tight = dict(energy_tolerance=1e-13, density_tolerance=1e-15, keep_exchange=True)

    def solve(cell, positions, times, kpoints, count, **mesh):
        kinds = [0] * len(positions)
        grids = dict(
            grid=tuple(grid * [times, 1, 1]), smooth_grid=tuple(smooth * [times, 1, 1])
        )
        r = scf.run(cell, positions, kinds, [pp], cutoff, **mesh, **options, **grids, **tight)  # fmt: skip
        assert r["converged"]
        p = scf.run(cell, positions, kinds, [pp], cutoff, kpoints=np.array(kpoints), gamma=False,
                    max_iterations=1, davidson_iterations=300, first_tolerance=1e-7, first_held=count,
                    bands=count + 6, start_density=r["density"], start_becsum=r.get("becsum") if kind == "PAW" else None,
                    held_exchange=r["held_exchange"], **options, **grids)  # fmt: skip
        assert int(p["unconverged"][0]) == 0
        return np.asarray(p["eigenvalues"])[:, :count]

    long = np.array([0.31, 0.22, -0.17])  # K of the long cell
    short = [long * [0.5, 1, 1], long * [0.5, 1, 1] + [0.5, 0, 0]]
    one = solve(CELL, POSITIONS, 1, short, 8, kgrid=(2, 1, 1))
    double = np.concatenate([POSITIONS, POSITIONS + [1.0, 0, 0]]) * [0.5, 1, 1]
    two = solve(CELL * [[2.0], [1.0], [1.0]], double, 2, [long], 12)
    np.testing.assert_allclose(
        two[0] * HARTREE, np.sort(one.ravel())[:12] * HARTREE, atol=5e-7
    )


def test_the_bands_held_from_the_symmetry():
    """The bands held of the irreducible k-points and their images are those of
    the whole mesh: silicon, whose operations hold fractional translations."""
    pp = read_upf(espresso.pseudo("Si_std.upf"))
    positions = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    found = []
    for symmetry in (False, True):
        options = dict(functional="hse", stress=False, grid=(24, 24, 24))
        r = scf.run(CELL, positions, [0, 0], [pp], 8.0, kgrid=(3, 3, 3), symmetry=symmetry, keep_exchange=True,
                    energy_tolerance=1e-11, density_tolerance=1e-14, **options)  # fmt: skip
        assert (r["held_exchange"]["mesh"] is not None) == symmetry
        p = scf.run(CELL, positions, [0, 0], [pp], 8.0, kpoints=OFF, max_iterations=1, davidson_iterations=300,
                    first_tolerance=1e-7, first_held=8, bands=14, symmetry=False, gamma=False,
                    start_density=r["density"], held_exchange=r["held_exchange"], **options)  # fmt: skip
        found.append(np.asarray(p["eigenvalues"])[:, :8] * HARTREE)
        assert 1 < p["held_rounds"] < 12
    np.testing.assert_allclose(found[1], found[0], atol=1e-6)
