# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Spin spirals by the generalized Bloch theorem: the Hamiltonian of a spiral
of wave vector q against its matrix built in NumPy, the spin up on k - q/2 + G
and the spin down on k + q/2 + G, each within the cutoff; and at a fixed field
the spectra of the spiral at the M k-points K + (j + 1/2) q of a commensurate q
against the spectrum of the M-fold supercell at K with the field turned by q.r
about z, the densities of its bands those of the supercell turned back."""

import math

import numpy as np
import pytest

from mdapy.calculators._dft import radial

from dft import gpu
from dft.hamiltonians import Gaussians, local, reference

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
CUTOFF = 3.0


def _cell():
    half = 5.431 / 2 / BOHR
    return np.array([[0, half, half], [half, 0, half], [half, half, 0]])


def _hamiltonian(a, grid, positions, dij, spiral=None, centred=False):
    """The Hamiltonian of spinors of the Gaussian projectors on the atoms at
    positions (fractions of a), with a spiral of wave vector spiral; centred,
    both spins on the plane waves of k."""
    volume = abs(np.linalg.det(a))
    table = radial.projector_table(Gaussians, math.sqrt(2 * CUTOFF) + 1, volume)
    kinds = np.zeros(len(positions), dtype=np.int32)
    h = _dft.Hamiltonian(a, list(grid), CUTOFF, [table], [Gaussians.angular], [dij], radial.DQ,
                         np.ascontiguousarray(positions, dtype=float), kinds, spinor=True)  # fmt: skip
    if spiral is not None:
        h.set_spiral(list(spiral), centred)
    return h, table


def _grid(a, q):
    """The FFT grid of the density of the spiral: 4 CUTOFF widened by |q|."""
    b = 2 * math.pi * np.linalg.inv(a).T
    reach = math.sqrt(8 * CUTOFF) + np.linalg.norm(np.asarray(q) @ b)
    return tuple(_dft.fft_grid(a, 0.5 * reach**2))


def _dij():
    rng = np.random.default_rng(0)
    d = rng.normal(size=(5, 5))
    return d + d.T


def _matrix(h, a, grid, table, dij, positions, v, k, q):
    """The matrix of the spiral in NumPy on the rows of h, (2 n, 2 n)."""
    k, q = np.asarray(k, dtype=float), np.asarray(q, dtype=float)
    _, up = reference(h, a, grid, table, dij, positions, v[0], k - q / 2)
    _, down = reference(h, a, grid, table, dij, positions, v[0], k + q / 2)
    bx, by, bz = (local(v[i], h.miller, grid) for i in (1, 2, 3))
    return np.block([[up + bz, bx - 1j * by], [bx + 1j * by, down - bz]])


def _expected_mask(h, a, k, q, centred=False):
    b = 2 * math.pi * np.linalg.inv(a).T
    parts = []
    for sign in (-0.5, 0.5):
        g = (np.asarray(k) + (0.0 if centred else sign) * np.asarray(q) + h.miller) @ b
        parts.append(0.5 * (g * g).sum(axis=1) <= CUTOFF)
    return np.concatenate(parts)


@pytest.mark.parametrize("centred", [False, True])
@pytest.mark.parametrize("k", [[0, 0, 0], [0.125, -0.25, 0.375]])
def test_spiral_against_the_matrix_of_numpy(k, centred):
    a, q = _cell(), [0.1, -0.2, 0.3]
    grid = _grid(a, q)
    positions = np.array([[0.0, 0.0, 0.0], [0.27, 0.25, 0.25]])
    dij = _dij()
    h, table = _hamiltonian(a, grid, positions, dij, q, centred)
    h.set_k(k)
    rng = np.random.default_rng(1)
    v = rng.normal(size=(4, *grid))
    h.set_spinor_potential(v)
    n = len(h.miller)
    assert h.rows == 2 * n
    mask = h.spiral_mask.astype(bool)
    np.testing.assert_array_equal(mask, _expected_mask(h, a, k, q, centred))
    if centred:
        # both spins on the plane waves of k, those without a spiral
        bare, _ = _hamiltonian(a, grid, positions, dij)
        bare.set_k(k)
        np.testing.assert_array_equal(h.miller, bare.miller)
        assert mask.all()
    else:
        # the union of the two spheres: each row within the cutoff of one
        assert (mask[:n] | mask[n:]).all() and not mask.all()
    matrix = _matrix(h, a, grid, table, dij, positions, v, k, q)
    psi = rng.normal(size=(5, 2 * n)) + 1j * rng.normal(size=(5, 2 * n))
    psi[:, ~mask] = 0.0
    held = matrix[np.ix_(mask, mask)]
    out = h.apply(psi)
    np.testing.assert_allclose(
        out[:, mask], psi[:, mask] @ held.T, rtol=1e-10, atol=1e-10
    )
    np.testing.assert_array_equal(out[:, ~mask], 0.0)
    # the diagonal of the preconditioner: of each component its kinetic
    # energy, projectors and the mean of V, not Bz
    bz = np.real(np.diag(local(v[3], h.miller, grid)))
    plain = np.real(np.diag(matrix)) - np.concatenate([bz, -bz])
    np.testing.assert_allclose(h.diagonal[mask], plain[mask], rtol=1e-10, atol=1e-10)


def _spectrum(h, mask=None):
    rows = h.rows
    columns = h.apply(np.eye(rows, dtype=complex)).T  # column b is H e_b
    if mask is not None:
        columns = columns[np.ix_(mask, mask)]
    np.testing.assert_allclose(columns, columns.conj().T, atol=1e-11)
    values, vectors = np.linalg.eigh(columns)
    return values, vectors


@pytest.mark.parametrize("copies", [2, 3])
def test_spiral_spectrum_is_that_of_the_supercell(copies):
    a, q = _cell(), np.array([0.0, 0.0, 1.0 / copies])
    grid = _grid(a, q)
    positions = np.array([[0.0, 0.0, 0.0], [0.27, 0.25, 0.25]])
    dij = _dij()
    rng = np.random.default_rng(3)
    v = rng.normal(size=(4, *grid))
    # the supercell of copies cells along a3, its atoms and its grid
    big = a.copy()
    big[2] *= copies
    atoms = np.concatenate([
        np.column_stack([positions[:, :2], (positions[:, 2] + c) / copies]) for c in range(copies)
    ])  # fmt: skip
    big_grid = (grid[0], grid[1], copies * grid[2])
    # the field of the lab: V and Bz the cell's, B in the plane turned by q.r
    tiled = np.concatenate([v] * copies, axis=3)
    angle = 2 * math.pi * np.arange(big_grid[2]) / big_grid[2]
    lab = tiled.copy()
    lab[1] = np.cos(angle) * tiled[1] - np.sin(angle) * tiled[2]
    lab[2] = np.sin(angle) * tiled[1] + np.cos(angle) * tiled[2]
    supercell, _ = _hamiltonian(big, big_grid, atoms, dij)
    wave = np.array(
        [0.1, 0.2, 0.3]
    )  # K, fractions of the supercell's reciprocal vectors
    supercell.set_k(list(wave))
    supercell.set_spinor_potential(np.ascontiguousarray(lab))
    expected, big_vectors = _spectrum(supercell)
    spiral, _ = _hamiltonian(a, grid, positions, dij, q)
    found, states = [], []
    for j in range(copies):
        k = np.array([wave[0], wave[1], (wave[2] + j + 0.5) / copies])
        spiral.set_k(list(k))
        spiral.set_spinor_potential(v)
        mask = spiral.spiral_mask.astype(bool)
        values, vectors = _spectrum(spiral, mask)
        found.append(values)
        states.append((j, spiral.miller.copy(), mask, vectors[:, 0], values[0]))
    found = np.sort(np.concatenate(found))
    assert len(found) == len(expected)
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e-9)
    # the density of a band of the spiral, turned by q.r, is that of the
    # supercell band of the same coefficients
    j, miller, mask, vector, value = min(states, key=lambda s: s[4])
    n = len(miller)
    coefficients = np.zeros(2 * n, dtype=complex)
    coefficients[mask] = vector
    density = spiral_density(
        spiral_at(a, grid, positions, dij, q, wave, j, copies), coefficients, grid
    )
    index = {tuple(m): g for g, m in enumerate(supercell.miller)}
    big_n = len(supercell.miller)
    big_coefficients = np.zeros(2 * big_n, dtype=complex)
    for g, m in enumerate(miller):
        for s in range(2):
            c = coefficients[s * n + g]
            if c != 0:
                big_coefficients[
                    s * big_n + index[(m[0], m[1], copies * m[2] + j + s)]
                ] = c
    big_density = supercell.density(
        big_coefficients[None, :], np.ones(1), list(big_grid)
    ).reshape(4, *big_grid)
    turned = np.concatenate([density] * copies, axis=3) / copies
    rotated = turned.copy()
    rotated[1] = np.cos(angle) * turned[1] - np.sin(angle) * turned[2]
    rotated[2] = np.sin(angle) * turned[1] + np.cos(angle) * turned[2]
    np.testing.assert_allclose(
        big_density, rotated, rtol=0, atol=1e-10 * np.abs(big_density).max()
    )


def spiral_at(a, grid, positions, dij, q, wave, j, copies):
    h, _ = _hamiltonian(a, grid, positions, dij, q)
    h.set_k([wave[0], wave[1], (wave[2] + j + 0.5) / copies])
    return h


def spiral_density(h, coefficients, grid):
    return h.density(coefficients[None, :], np.ones(1), list(grid)).reshape(4, *grid)


def test_spiral_refusals():
    a = _cell()
    grid = _grid(a, [0, 0, 0.5])
    positions = np.array([[0.0, 0.0, 0.0]])
    volume = abs(np.linalg.det(a))
    table = radial.projector_table(Gaussians, math.sqrt(2 * CUTOFF) + 1, volume)
    collinear = _dft.Hamiltonian(a, list(grid), CUTOFF, [table], [Gaussians.angular], [_dij()], radial.DQ,
                                 positions, np.zeros(1, dtype=np.int32))  # fmt: skip
    with pytest.raises(Exception, match="spinor"):
        collinear.set_spiral([0, 0, 0.5])
    h, _ = _hamiltonian(a, grid, positions, _dij())
    h.set_spiral([0.0, 0.0, 0.0])  # none
    h.set_k([0.1, 0.2, 0.3])
    assert len(h.spiral_mask) == 0


TIGHT = dict(energy_tolerance=1e-12, density_tolerance=1e-13, symmetry=False)
OPTIONS = dict(cutoff=18.0, smearing="gaussian", sigma=0.02, beta=0.3, **TIGHT)


def _iron():
    """bcc iron in its cell of one atom."""
    b = 2.83 / 2 / BOHR
    return np.array([[-b, b, b], [b, -b, b], [b, b, -b]]), np.zeros((1, 3))


def _iron_pair():
    """Two atoms of bcc iron in the cubic cell, one moved off its site."""
    a = 2.83 / BOHR
    return np.eye(3) * a, np.array([[0.0, 0.0, 0.0], [0.52, 0.49, 0.51]])


def _mesh(n1, n2, n3, shift=0.0):
    k = np.array(
        [
            [i / n1, j / n2, c / n3 + shift]
            for i in range(n1)
            for j in range(n2)
            for c in range(n3)
        ]
    )
    return k, np.full(len(k), 1.0 / len(k))


def _turned(m, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.column_stack(
        [c * m[:, 0] - s * m[:, 1], s * m[:, 0] + c * m[:, 1], m[:, 2]]
    )


def _density_cutoff(cell, q):
    """That of a spiral by default: the reach of the products of its bands."""
    wave = np.linalg.norm(np.asarray(q) @ (2 * math.pi * np.linalg.inv(cell).T))
    return 0.5 * (math.sqrt(8 * OPTIONS["cutoff"]) + wave) ** 2


def _iron_pseudo():
    from mdapy.calculators._dft.upf import read_upf

    from dft import espresso

    return read_upf(espresso.pseudo("Fe_std.upf"))


def test_moments_along_z_are_those_of_spinors():
    """Moments along z do not turn: up on k - q/2 and down on k + q/2 of a
    mesh shifted by q/2 are the bands of the plain mesh, the same energy,
    stress and magnetization on the same grid."""
    from mdapy.calculators._dft import scf

    cell, x = _iron()
    q = (0.0, 0.0, 1.0 / 3.0)
    pp = _iron_pseudo()
    k, w = _mesh(2, 2, 6, 1.0 / 6.0)
    spiral = scf.run(cell, x, [0], [pp], kpoints=k, weights=w, magmoms=[[0.0, 0.0, 2.2]], spin_spiral=q,
                     functional="lda_pw", **OPTIONS)  # fmt: skip
    k, w = _mesh(2, 2, 6)
    grid = spiral["grid"]
    plain = scf.run(cell, x, [0], [pp], kpoints=k, weights=w, magmoms=[[0.0, 0.0, 2.2]], functional="lda_pw",
                    grid=grid, smooth_grid=grid, density_cutoff=_density_cutoff(cell, q), **OPTIONS)  # fmt: skip
    assert spiral["converged"] and plain["converged"]
    assert spiral["energy"] == pytest.approx(plain["energy"], abs=1e-10)
    # first order in what the bands lack of convergence: 2e-9 of either sign
    # however tight the tolerances
    np.testing.assert_allclose(
        spiral["strain_derivative"], plain["strain_derivative"], rtol=0, atol=1e-8
    )
    np.testing.assert_allclose(
        spiral["magnetization"], plain["magnetization"], rtol=0, atol=1e-8
    )
    np.testing.assert_array_equal(spiral["spin_spiral"], q)


@pytest.mark.parametrize("functional", ["lda_pw", "pbe_pw"])
def test_commensurate_spiral_is_the_supercell(functional):
    """A flat spiral of q = b3 / 3 against the cell three times as long with
    the moments turned by hand, on the same grid: energy per cell, forces,
    stress, with LDA and PBE."""
    from mdapy.calculators._dft import scf

    pp = _iron_pseudo()
    cell, x = _iron_pair()
    copies = 3
    q = np.array([0.0, 0.0, 1.0 / copies])
    # the moments of the atoms of the cell at the origin, each turned by
    # 2 pi q . x: a spiral of the atoms in phase with their positions
    m = np.array([[2.2, 0.0, 0.0], [2.2, 0.0, 0.0]])
    k, w = _mesh(2, 2, copies, 0.5 / copies)
    big_k, big_w = _mesh(2, 2, 1)
    options = dict(pseudos=[pp], functional=functional, **OPTIONS)
    spiral = scf.run(
        cell, x, [0, 0], kpoints=k, weights=w, magmoms=_turned(m, 2 * np.pi * (x @ q)),
        spin_spiral=q, **options,
    )  # fmt: skip
    assert spiral["converged"]
    grid = spiral["grid"]
    big = cell.copy()
    big[2] *= copies
    atoms = np.concatenate(
        [np.column_stack([x[:, :2], (x[:, 2] + c) / copies]) for c in range(copies)]
    )
    moments = np.concatenate(
        [_turned(m, 2 * np.pi * (x @ q + c * q[2])) for c in range(copies)]
    )
    big_grid = (grid[0], grid[1], copies * grid[2])
    # the density cutoff of the spiral: the core charge and the local
    # potential on the same sphere
    supercell = scf.run(big, atoms, [0] * len(atoms), kpoints=big_k, weights=big_w, magmoms=moments,
                        grid=big_grid, smooth_grid=big_grid, density_cutoff=_density_cutoff(cell, q),
                        **options)  # fmt: skip
    assert supercell["converged"]
    de = spiral["energy"] - supercell["energy"] / copies
    df = np.abs(spiral["forces"] - supercell["forces"][: len(x)]).max()
    ds = np.abs(
        spiral["strain_derivative"] - supercell["strain_derivative"] / copies
    ).max()
    print(f"\n{functional} spiral - supercell: E {de:.2e} Ha, F {df:.2e} Ha/bohr, dE/de {ds:.2e} Ha;"
          f" F {np.abs(spiral['forces']).max():.3e}; M {spiral['magnetization']} vs"
          f" {supercell['magnetization'] / copies}; steps {len(spiral['energies'])} {len(supercell['energies'])}")  # fmt: skip
    # the moments of the supercell turn slowly towards the spiral, a
    # difference of first order in the forces and the stress: 1.5e-7 at these
    # tolerances, 5e-9 at 1e-14 and 1e-16 in four times the steps
    assert abs(de) < 1e-9
    assert df < 5e-7
    assert ds < 5e-7


@pytest.mark.parametrize("functional", ["lda_pw", "lda_gdsmfb"])
def test_the_zone_boundary_is_the_collinear_antiferromagnet(functional):
    """A flat spiral of q = b3 / 2: the moments of neighbouring cells
    opposite, the collinear antiferromagnet of the cell twice as long; also
    of a functional of the electron temperature, 6300 K."""
    from mdapy.calculators._dft import scf

    pp = _iron_pseudo()
    cell, x = _iron()
    q = np.array([0.0, 0.0, 0.5])
    k, w = _mesh(2, 2, 4, 0.25)
    # converged far, as both take few steps: the stress is of first order in
    # what the field lacks, 2e-7 at the tolerances of the others
    options = dict(OPTIONS, energy_tolerance=1e-14, density_tolerance=1e-16)
    if functional == "lda_gdsmfb":  # with the bands of hot electrons in both
        options.update(smearing="fermi-dirac", bands=44)
    spiral = scf.run(cell, x, [0], [pp], kpoints=k, weights=w, magmoms=[[2.2, 0.0, 0.0]], spin_spiral=q,
                     functional=functional, **options)  # fmt: skip
    grid = spiral["grid"]
    big = cell.copy()
    big[2] *= 2
    atoms = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]])
    big_k, big_w = _mesh(2, 2, 2)
    big_grid = (grid[0], grid[1], 2 * grid[2])
    collinear = scf.run(big, atoms, [0, 0], [pp], kpoints=big_k, weights=big_w, magmoms=[2.2, -2.2],
                        functional=functional, grid=big_grid, smooth_grid=big_grid,
                        density_cutoff=_density_cutoff(cell, q), **options)  # fmt: skip
    assert spiral["converged"] and collinear["converged"]
    print(f"\nzone boundary - AFM: {spiral['energy'] - collinear['energy'] / 2:.2e} Ha")
    assert spiral["energy"] == pytest.approx(collinear["energy"] / 2, abs=1e-9)
    np.testing.assert_allclose(
        spiral["strain_derivative"],
        collinear["strain_derivative"] / 2,
        rtol=0,
        atol=1e-8,
    )


def test_forces_and_stress_of_a_spiral_against_differences():
    """An incommensurate flat spiral of PBE, of which no supercell is made:
    forces and dE/d epsilon against central differences of its energy, q held
    in the reciprocal cell as the cell strains; and its mirror: without
    spin-orbit coupling, turning every spin by pi about x takes the spiral of q
    to that of -q on the same k-points, the same energy, forces and stress."""
    from mdapy.calculators._dft import scf

    pp = _iron_pseudo()
    cell, x = _iron_pair()
    q = np.array([0.0, 0.0, 0.137])
    k, w = _mesh(2, 2, 2)
    m = np.array([[2.2, 0.0, 0.0], [2.2, 0.0, 0.0]])
    options = dict(kinds=[0, 0], pseudos=[pp], kpoints=k, weights=w, magmoms=_turned(m, 2 * np.pi * (x @ q)),
                   spin_spiral=q, functional="pbe_pw", **OPTIONS)  # fmt: skip
    r = scf.run(cell, x, **options)
    assert r["converged"]
    turned = dict(magmoms=_turned(m, -2 * np.pi * (x @ q)), spin_spiral=-q)
    mirror = scf.run(cell, x, **dict(options, **turned))
    assert mirror["converged"]
    de = r["energy"] - mirror["energy"]
    df = np.abs(r["forces"] - mirror["forces"]).max()
    ds = np.abs(r["strain_derivative"] - mirror["strain_derivative"]).max()
    print(f"\nq - (-q): E {de:.2e} Ha, F {df:.2e} Ha/bohr, dE/de {ds:.2e} Ha")
    # the same steps mirrored: 2e-13 hartree
    assert abs(de) < 1e-11
    assert df < 1e-10
    assert ds < 1e-10
    step = 1e-3

    def energy(y, strain=None):
        c = cell if strain is None else cell @ (np.eye(3) + strain)
        return scf.run(c, y, **options, grid=r["grid"], stress=False,
                       basis_cell=None if strain is None else cell)["energy"]  # fmt: skip

    for atom, axis in ((1, 0), (1, 2)):
        moved = [x.copy(), x.copy()]
        moved[0][atom] += step * np.linalg.inv(cell)[axis]
        moved[1][atom] -= step * np.linalg.inv(cell)[axis]
        fd = -(energy(moved[0]) - energy(moved[1])) / (2 * step)
        force = r["forces"][atom, axis] + r["net_force"][axis]
        print(f"force {atom} {axis}: {force:.9f}, differences {fd:.9f}")
        assert force == pytest.approx(fd, abs=1e-6)
    for a, b in ((2, 2), (0, 2)):
        e = np.zeros((3, 3))
        e[a, b] += 0.5e-4
        e[b, a] += 0.5e-4
        fd = (energy(x, e) - energy(x, -e)) / 2e-4
        print(f"dE/de {a}{b}: {r['strain_derivative'][a, b]:.9f}, differences {fd:.9f}")
        assert r["strain_derivative"][a, b] == pytest.approx(fd, abs=2e-7)


def test_a_flat_spiral_takes_k_and_minus_k_as_one():
    """Time reversal and half a turn of the spins about z take the spinors of
    a flat spiral at k into those at -k: half of the mesh gives the energy,
    the forces, the stress and the density of the whole one, that of no
    magnetization along z; a cone takes the whole mesh."""
    from mdapy.calculators._dft import scf

    pp = _iron_pseudo()
    cell, x = _iron_pair()
    q = np.array([0.0, 0.0, 0.137])
    m = _turned(np.array([[2.2, 0.0, 0.0], [2.2, 0.0, 0.0]]), 2 * np.pi * (x @ q))
    # with 2 x 2 x 3 neither the half nor the whole mesh converges
    counts = (2, 2, 4)
    options = dict(kinds=[0, 0], pseudos=[pp], spin_spiral=q, functional="pbe_pw", **OPTIONS)  # fmt: skip
    k, w = _dft.monkhorst_pack(list(counts), [0, 0, 0], False)
    whole = scf.run(cell, x, magmoms=m, kpoints=k, weights=w, **options)
    half = scf.run(cell, x, magmoms=m, kgrid=counts, **options)
    assert whole["converged"] and half["converged"]
    # of 2 x 2 x 4 the eight of time reversal and half of the others
    assert len(whole["kpoints"]) == 16 and len(half["kpoints"]) == 12
    de = half["energy"] - whole["energy"]
    df = np.abs(half["forces"] - whole["forces"]).max()
    ds = np.abs(half["strain_derivative"] - whole["strain_derivative"]).max()
    dn = np.abs(half["density"] - whole["density"]).max()
    along = np.abs(whole["density"][3]).max()
    print(f"\nhalf - whole mesh: E {de:.2e} Ha, F {df:.2e} Ha/bohr, dE/de {ds:.2e} Ha,"
          f" density {dn:.2e} of {np.abs(whole['density']).max():.2e}, mz of the whole {along:.2e}")  # fmt: skip
    assert abs(de) < 1e-11
    assert df < 1e-9 and ds < 1e-9 and dn < 1e-8
    assert not np.any(half["density"][3])
    cone = m + np.array([0.0, 0.0, 0.5])
    short = dict(options, energy_tolerance=1e-3, density_tolerance=1e-3)
    of_cone = scf.run(cell, x, magmoms=cone, kgrid=counts, **short)
    assert len(of_cone["kpoints"]) == 16
    assert np.abs(of_cone["density"][3]).max() > 1e-3


def test_the_calculator_with_a_spiral():
    """DFT(spin_spiral=q): the moments of the atoms in the frame that turns
    about each, the magnetization along z, what it refuses."""
    from mdapy import Box, System
    from mdapy.calculators import DFT
    from mdapy.errors import InvalidParameter

    from dft import espresso

    a = 2.83
    iron = System(np.array([[0.0, 0.0, 0.0], [a / 2, a / 2, a / 2]]), Box(np.eye(3) * a),
                  elements=["Fe", "Fe"])  # fmt: skip
    options = dict(kpoints=(2, 2, 2), smearing="gaussian", sigma=0.2, tolerance=1e-6,
                   pseudopotentials={"Fe": espresso.pseudo("Fe_std.upf")})  # fmt: skip
    q = (0.0, 0.0, 0.25)
    # the second atom in phase with the spiral: its moment turned by 2 pi q . x
    angle = 2 * np.pi * 0.125
    moments = np.array(
        [[2.0, 0.0, 0.0], [2.0 * np.cos(angle), 2.0 * np.sin(angle), 0.0]]
    )
    dft = DFT(500.0, **options, magmoms=moments, spin_spiral=q)
    result = dft.compute(iron, ("energy", "forces", "virial"))
    last = dft.last
    np.testing.assert_array_equal(last["spin_spiral"], q)
    assert last["magnetization"][:2] == pytest.approx([0.0, 0.0], abs=0.0)
    # the two atoms are alike: their moments as they started, in phase
    m = last["magnetic_moments"]
    assert np.abs(m[:, 2]).max() < 1e-6
    turned = np.arctan2(m[:, 1], m[:, 0])
    assert turned[1] - turned[0] == pytest.approx(angle, abs=1e-4)
    assert np.linalg.norm(m[0]) == pytest.approx(np.linalg.norm(m[1]), abs=1e-4)
    assert np.abs(result.forces).max() < 1e-4
    assert dft.last["parameters"]["arguments"]["spin_spiral"] == list(q)
    # a density cutoff above that of the spiral: the grid holds its sphere, and
    # the cores cut on it move the energy by 0.01 eV
    wide = DFT(500.0, **options, ecutrho=2500.0, magmoms=moments, spin_spiral=q)
    energy = wide.compute(iron).energy
    print(f"\necutrho 2500 eV - default: {energy - result.energy:.2e} eV")
    assert energy == pytest.approx(result.energy, abs=0.02)
    with pytest.raises(InvalidParameter, match="not computed"):
        dft._fixed_density(iron)
    with pytest.raises(InvalidParameter, match="as vectors"):
        DFT(500.0, **options, magmoms={"Fe": 2.0}, spin_spiral=q).compute(iron)
    for refused in (dict(spin_orbit=True), dict(symmetry=True), dict(relax_moments=True),
                    dict(constrain_moments=True), dict(precision="mixed"), dict(functional="hse")):  # fmt: skip
        with pytest.raises(InvalidParameter, match="spin_spiral takes none of"):
            DFT(500.0, **options, magmoms=moments, spin_spiral=q, **refused)
    with pytest.raises(InvalidParameter, match="three numbers"):
        DFT(500.0, **options, magmoms=moments, spin_spiral=(0.0, 0.5))
    # zeros: none
    assert (
        DFT(500.0, **options, magmoms=moments, spin_spiral=(0, 0, 0)).spin_spiral
        is None
    )
