# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The reduced Hamiltonian of a fixed set of plane waves (dft/reduced): its
matrices are the Galerkin image of H(k) and S(k) on the basis, the leading
blocks are those of the smaller bases, its eigenvalues interlace with the
rank and lie at or below those of the sphere of each k."""

import numpy as np
import pytest

from dft import gpu
from dft.hamiltonians import reference, setup

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

KPOINTS = np.array(
    [[0.0, 0.0, 0.0], [0.1, -0.2, 0.15], [0.25, 0.05, -0.1], [-0.3, 0.2, 0.05]]
)
K_MAX = 0.6  # 1/bohr: |k| of KPOINTS in silicon's cell is below 0.55


def fixed(potential=1.0, nonlocal_=1.0):
    parts = setup([0.0, 0.0, 0.0], potential=potential, nonlocal_=nonlocal_)
    h = parts[0]
    h.set_fixed_sphere(K_MAX)
    h.set_k([0.0, 0.0, 0.0])
    return h, parts


def orthonormal(n, r, seed=1):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(n, r)) + 1j * rng.normal(size=(n, r)))
    return np.ascontiguousarray(q.T)  # (r, n)


def test_the_matrices_are_the_galerkin_image():
    h, _ = fixed()
    n = len(h.miller)
    basis = orthonormal(n, 14)
    reduced = _dft.Reduced(h, basis)
    assert reduced.rank == 14 and reduced.plane_waves == n
    matrices, overlaps = reduced.matrices(KPOINTS)
    assert matrices.shape == (len(KPOINTS), 14, 14) and overlaps is None
    for k, m in zip(KPOINTS, matrices):
        h.set_k(list(k))
        assert len(h.miller) == n  # the same plane waves at every k
        exact = basis.conj() @ h.apply(basis).T
        np.testing.assert_allclose(m, exact, atol=1e-12 * np.abs(exact).max())
        np.testing.assert_allclose(m, m.conj().T, atol=0)
    # the matrices of the leading functions are the leading blocks
    leading, _ = reduced.matrices(KPOINTS, rank=5)
    np.testing.assert_allclose(
        leading, matrices[:, :5, :5], atol=1e-14 * np.abs(matrices).max()
    )


def test_the_overlap_is_the_galerkin_image():
    h, _ = fixed()
    rng = np.random.default_rng(2)
    widths = sum(2 * ell + 1 for ell in (0, 1, 1, 2, 3))
    q = rng.normal(size=(2, widths, widths))
    # positive semidefinite, so that S = 1 + P^H q P is positive definite
    h.set_overlaps(
        np.ascontiguousarray((0.05 * q @ q.transpose(0, 2, 1) / widths).reshape(-1))
    )
    n = len(h.miller)
    basis = orthonormal(n, 9, seed=3)
    matrices, overlaps = _dft.Reduced(h, basis).matrices(KPOINTS)
    for k, m, s in zip(KPOINTS, matrices, overlaps):
        h.set_k(list(k))
        np.testing.assert_allclose(
            m, basis.conj() @ h.apply(basis).T, atol=1e-12 * np.abs(m).max()
        )
        np.testing.assert_allclose(
            s, basis.conj() @ h.apply_overlap(basis).T, atol=1e-13
        )
    # the generalized problem on the GPU
    values = _dft.Reduced(h, basis).eigenvalues(KPOINTS, 5)
    np.testing.assert_allclose(
        values, generalized(matrices, overlaps)[:, :5], atol=1e-10
    )


def generalized(a, b):
    """The eigenvalues of a x = e b x by numpy, through the Cholesky factor."""
    out = []
    for x, y in zip(a, b):
        inverse = np.linalg.inv(np.linalg.cholesky(y))
        out.append(np.linalg.eigvalsh(inverse @ x @ inverse.conj().T))
    return np.array(out)


@pytest.mark.parametrize("n", [1, 3, 40, 150])
def test_the_lowest_of_generalized_problems_on_the_gpu(n):
    rng = np.random.default_rng(n + 100)
    x = rng.normal(size=(3, n, n)) + 1j * rng.normal(size=(3, n, n))
    a = x + x.conj().transpose(0, 2, 1)
    y = rng.normal(size=(3, n, n)) + 1j * rng.normal(size=(3, n, n))
    b = y @ y.conj().transpose(0, 2, 1) / n + np.eye(n)  # positive definite
    lowest = max(1, n // 3)
    values = _dft.Reduced.lowest_generalized(
        np.ascontiguousarray(a), np.ascontiguousarray(b), lowest
    )
    expected = generalized(a, b)[:, :lowest]
    np.testing.assert_allclose(values, expected, atol=1e-10 * np.abs(expected).max())
    with pytest.raises(ValueError, match="not positive definite"):
        _dft.Reduced.lowest_generalized(
            np.ascontiguousarray(a), np.ascontiguousarray(-b), lowest
        )


def test_free_electrons():
    """Without a potential and projectors the whole fixed set gives |k + G|^2 / 2."""
    h, parts = fixed(potential=0.0, nonlocal_=0.0)
    n = len(h.miller)
    matrices, _ = _dft.Reduced(h, np.eye(n, dtype=complex)).matrices(KPOINTS)
    b = 2 * np.pi * np.linalg.inv(parts[1]).T
    for k, m in zip(KPOINTS, matrices):
        expected = np.sort(0.5 * np.sum(((k + np.asarray(h.miller)) @ b) ** 2, axis=1))
        np.testing.assert_allclose(np.linalg.eigvalsh(m), expected, atol=1e-12)


def test_eigenvalues_interlace_and_bound_those_of_each_sphere():
    h, parts = fixed()
    n = len(h.miller)
    # the whole fixed set and a random half of it, rotated
    whole = _dft.Reduced(h, np.eye(n, dtype=complex))
    rotated = orthonormal(n, n, seed=4)
    part = _dft.Reduced(h, rotated)
    full, _ = whole.matrices(KPOINTS)
    big, _ = part.matrices(KPOINTS, rank=n // 2)
    small, _ = part.matrices(KPOINTS, rank=n // 4)
    _, a, grid, table, dij, positions, v = parts
    sphere = setup([0.0, 0.0, 0.0])[0]  # the sphere of each k
    for i, k in enumerate(KPOINTS):
        e = np.linalg.eigvalsh(full[i])
        e_big, e_small = np.linalg.eigvalsh(big[i]), np.linalg.eigvalsh(small[i])
        # Cauchy: the r lowest of a larger basis lie at or below those of a smaller
        assert np.all(e[: n // 2] <= e_big + 1e-10)
        assert np.all(e_big[: n // 4] <= e_small + 1e-10)
        # the sphere of k is a part of the fixed set
        sphere.set_k(list(k))
        _, matrix = reference(sphere, a, grid, table, dij, positions, v, k)
        own = np.linalg.eigvalsh(matrix)
        assert np.all(e[: len(own)] <= own + 1e-10)
        assert len(sphere.miller) < n


def test_what_it_refuses():
    h = setup([0.0, 0.0, 0.0])[0]
    with pytest.raises(ValueError, match="fixed sphere"):
        _dft.Reduced(h, np.eye(3, dtype=complex))
    h, _ = fixed()
    n = len(h.miller)
    with pytest.raises(ValueError, match="plane waves of the fixed sphere"):
        _dft.Reduced(h, np.eye(n - 1, dtype=complex))
    reduced = _dft.Reduced(h, orthonormal(n, 4))
    with pytest.raises(ValueError, match="rank above"):
        reduced.matrices(KPOINTS, rank=5)
    with pytest.raises(ValueError, match="k_max"):
        h.set_fixed_sphere(-1.0)


BOHR = 0.529177210903


def aluminium(kgrid=(4, 4, 4)):
    """The field of fcc aluminium off its site, on a mesh with symmetry off."""
    from mdapy.calculators._dft import scf
    from mdapy.calculators._dft.upf import read_upf

    from dft import espresso

    h = 4.05 / 2 / BOHR
    cell = np.array([[0, h, h], [h, 0, h], [h, h, 0]])
    pp = read_upf(espresso.pseudo("Al_std.upf"))
    r = scf.run(cell, [[0.0, 0.0, 0.0]], [0], [pp], 10.0, kgrid=kgrid, smearing="gaussian", sigma=0.02,
                energy_tolerance=1e-12, density_tolerance=1e-14, symmetry=False)  # fmt: skip
    assert r["converged"]
    return cell, pp, r


def test_the_potential_of_the_field():
    """kref's Hamiltonian at the density of the field gives its bands (on the
    sphere of each k), and at or below them on the fixed one."""
    from mdapy.calculators._dft import kref, scf

    cell, pp, r = aluminium()
    grid = tuple(r["grid"])
    args = (
        cell,
        [[0.0, 0.0, 0.0]],
        [0],
        [pp],
        r["density"],
        grid,
        10.0,
        40.0,
        scf.functional_of([pp]),
    )
    h = kref.hamiltonian(*args, k_max=0.5)
    h.set_fixed_sphere(0.0)  # the sphere of each k again
    kpoints = np.asarray(r["kpoints"])[:5]
    own, _ = kref.snapshots(h, kpoints, 6, tolerance=1e-10)
    occupied = (
        np.asarray(r["occupations"])[:5, :6] > 1e-8
    )  # the SCF solves empty bands loosely
    np.testing.assert_allclose(
        own[occupied], np.asarray(r["eigenvalues"])[:5, :6][occupied], atol=1e-8
    )
    reciprocal = 2 * np.pi * np.linalg.inv(cell).T
    k, lengths = kref.folded(kpoints, reciprocal)
    h = kref.hamiltonian(*args, k_max=float(lengths.max()) + 1e-9)
    wide, _ = kref.snapshots(h, k, 6, tolerance=1e-10)
    # more plane waves: at or below, by little where the electrons are
    assert np.all(wide <= own + 1e-9) and np.all(own - wide < 5e-3)
    assert np.all((own - wide)[occupied] < 1e-3)


def test_folding_into_the_wigner_seitz_cell():
    from mdapy.calculators._dft import kref

    h = 4.05 / 2 / BOHR
    cell = np.array([[0, h, h], [h, 0, h], [h, h, 0]])
    reciprocal = 2 * np.pi * np.linalg.inv(cell).T
    rng = np.random.default_rng(5)
    k = rng.uniform(-2, 2, size=(50, 3))
    f, lengths = kref.folded(k, reciprocal)
    assert np.allclose(np.round(f - k), f - k)  # moved by lattice vectors
    np.testing.assert_allclose(np.linalg.norm(f @ reciprocal, axis=1), lengths)
    for shift in np.array(list(np.ndindex(3, 3, 3))) - 1:  # no image nearer
        assert np.all(
            np.linalg.norm((f + shift) @ reciprocal, axis=1) >= lengths - 1e-12
        )


def test_the_model_of_a_mesh():
    """The basis of the bands of a closed coarse mesh: at full rank the model
    gives those bands at their k-points, elsewhere it lies at or above the
    exact bands of the fixed sphere and nears them with the rank; its band free
    energy on a mesh equals that of the exact bands to the same order."""
    from mdapy.calculators._dft import kref, scf

    cell, pp, r = aluminium()
    grid = tuple(r["grid"])
    reciprocal = 2 * np.pi * np.linalg.inv(cell).T
    coarse = (
        np.array(list(np.ndindex(3, 3, 3)), dtype=float) / 2 - 0.5
    )  # j/2, j = -1, 0, 1
    test = np.random.default_rng(6).uniform(-0.5, 0.5, size=(6, 3))
    coarse, lengths = kref.folded(coarse, reciprocal)
    test, more = kref.folded(test, reciprocal)
    k_max = float(max(lengths.max(), more.max())) + 1e-9
    h = kref.hamiltonian(cell, [[0.0, 0.0, 0.0]], [0], [pp], r["density"], grid, 10.0, 40.0,
                         scf.functional_of([pp]), k_max)  # fmt: skip
    values, vectors = kref.snapshots(h, coarse, 8, tolerance=1e-10)
    total = sum(len(v) for v in vectors)
    full, singular = kref.basis(vectors, total)
    assert np.all(np.diff(singular) <= 1e-12)
    reduced = _dft.Reduced(h, full)
    np.testing.assert_allclose(
        kref.eigenvalues(reduced, coarse, 6), values[:, :6], atol=1e-8
    )
    exact, _ = kref.snapshots(h, test, 6, tolerance=1e-10)
    errors = []
    for rank in (40, 80, total):
        model = kref.eigenvalues(reduced, test, 6, rank=rank)
        assert np.all(model >= exact - 1e-8)
        errors.append(np.abs(model - exact).max())
    assert errors[0] >= errors[1] >= errors[2] and errors[2] < 5e-3
    w = np.ones(len(test))
    f_model = kref.free_energy(
        kref.eigenvalues(reduced, test, 6), w, 3.0, "gaussian", 0.02
    )
    f_exact = kref.free_energy(exact, w, 3.0, "gaussian", 0.02)
    assert abs(f_model - f_exact) < 3 * errors[2]


def test_the_free_energy_of_an_insulator():
    from mdapy.calculators._dft import kref

    values = np.array([[-1.0, -0.5, 0.4], [-0.9, -0.4, 0.5]])
    f = kref.free_energy(values, np.array([1.0, 3.0]), 4.0, "gaussian", 1e-3)
    assert f == pytest.approx(2 * (0.25 * (-1.5) + 0.75 * (-1.3)), abs=1e-12)


@pytest.mark.parametrize("n", [1, 2, 5, 37, 200])
def test_the_lowest_eigenvalues_on_the_gpu(n):
    """Householder's tridiagonal form and bisection give numpy's eigenvalues:
    random Hermitian, real symmetric, diagonal (no reflection) and degenerate
    matrices."""
    rng = np.random.default_rng(n)
    x = rng.normal(size=(4, n, n)) + 1j * rng.normal(size=(4, n, n))
    matrices = [x[0] + x[0].conj().T, (x[1] + x[1].conj().T).real.astype(complex),
                np.diag(rng.normal(size=n)).astype(complex)]  # fmt: skip
    q, _ = np.linalg.qr(x[2])  # three values, each repeated
    matrices.append(q @ np.diag(np.repeat([-1.0, 0.5, 2.0], n)[:n]) @ q.conj().T)
    a = np.ascontiguousarray(np.array(matrices))
    lowest = max(1, n // 2)
    values = _dft.Reduced.lowest(a, lowest)
    expected = np.linalg.eigvalsh(a)[:, :lowest]
    np.testing.assert_allclose(
        values, expected, atol=1e-11 * np.abs(expected).max() + 1e-14
    )
    np.testing.assert_allclose(
        _dft.Reduced.lowest(a, n),
        np.linalg.eigvalsh(a),
        atol=1e-11 * np.abs(expected).max() + 1e-12,
    )


def test_the_eigenvalues_of_the_model_on_the_gpu():
    h, _ = fixed()
    reduced = _dft.Reduced(h, orthonormal(len(h.miller), 30))
    matrices, _ = reduced.matrices(KPOINTS, rank=20)
    values = reduced.eigenvalues(KPOINTS, 8, rank=20)
    np.testing.assert_allclose(values, np.linalg.eigvalsh(matrices)[:, :8], atol=1e-11)
    with pytest.raises(ValueError, match="from 1 to rank"):
        reduced.eigenvalues(KPOINTS, 21, rank=20)
    with pytest.raises(ValueError, match="1 to 1024"):
        _dft.Reduced.lowest(np.zeros((1, 1025, 1025), dtype=complex), 1)
    with pytest.raises(ValueError, match="from 1 to n"):
        _dft.Reduced.lowest(np.zeros((1, 3, 3), dtype=complex), 4)


def test_the_potentials_of_collinear_spins():
    """kref's Hamiltonian of each spin gives the bands of that spin of a field
    of iron with spin; the free energy of both spins has one Fermi level."""
    from mdapy.calculators._dft import kref, scf
    from mdapy.calculators._dft.upf import read_upf

    from dft import espresso

    h = 2.83 / 2 / BOHR
    cell = np.array([[-h, h, h], [h, -h, h], [h, h, -h]])
    pp = read_upf(espresso.pseudo("Fe_std.upf"))
    r = scf.run(cell, [[0.0, 0.0, 0.0]], [0], [pp], 25.0, kgrid=(3, 3, 3), smearing="gaussian", sigma=0.02,
                magmoms=[2.5], energy_tolerance=1e-12, density_tolerance=1e-14, symmetry=False)  # fmt: skip
    assert r["converged"] and r["magnetization"] > 1.0
    kpoints = np.asarray(r["kpoints"])[:4]
    for spin in (0, 1):
        ham = kref.hamiltonian(cell, [[0.0, 0.0, 0.0]], [0], [pp], r["density"], tuple(r["grid"]), 25.0, 100.0,
                               scf.functional_of([pp]), 0.5, spin=spin)  # fmt: skip
        ham.set_fixed_sphere(0.0)
        own, _ = kref.snapshots(ham, kpoints, 8, tolerance=1e-10)
        occupied = np.asarray(r["occupations"])[spin, :4, :8] > 1e-8
        np.testing.assert_allclose(
            own[occupied],
            np.asarray(r["eigenvalues"])[spin, :4, :8][occupied],
            atol=1e-8,
        )
    with pytest.raises(ValueError, match="spin is 0"):
        kref.hamiltonian(cell, [[0.0, 0.0, 0.0]], [0], [pp], r["density"][0], tuple(r["grid"]), 25.0, 100.0,
                         scf.functional_of([pp]), 0.5, spin=1)  # fmt: skip
    values = np.array([[[-1.0, 0.5]], [[-0.8, 0.6]]])  # one k-point, up then down
    assert kref.free_energy(values, np.ones(1), 2.0, "gaussian", 1e-4) == pytest.approx(
        -1.8, abs=1e-10
    )


def test_the_basis_on_the_gpu():
    """The leading left singular vectors of the gram matrix on the GPU span
    numpy's and have its singular values."""
    rng = np.random.default_rng(7)
    n, count, rank = 300, 120, 40
    # singular values falling over six decades
    u, _ = np.linalg.qr(rng.normal(size=(n, count)) + 1j * rng.normal(size=(n, count)))
    w, _ = np.linalg.qr(
        rng.normal(size=(count, count)) + 1j * rng.normal(size=(count, count))
    )
    s = np.logspace(0, -6, count)
    vectors = np.ascontiguousarray(((u * s) @ w.conj().T).T)  # (count, n)
    basis, singular = _dft.Reduced.basis(vectors, rank)
    np.testing.assert_allclose(singular, s[:rank], rtol=1e-9)
    np.testing.assert_allclose(basis.conj() @ basis.T, np.eye(rank), atol=1e-12)
    # the same subspace: the projectors agree
    exact = u[:, :rank]
    np.testing.assert_allclose(
        basis.T @ basis.conj(), exact @ exact.conj().T, atol=1e-8
    )
    with pytest.raises(ValueError, match="rank exceeds"):
        _dft.Reduced.basis(vectors, count + 1)


def test_the_error_of_the_mesh_of_aluminium():
    """ElectronicStructure.mesh_error against the exact band free energies of
    the field's potential on its mesh and on the one twice as dense."""
    import math

    from mdapy import Box, System
    from mdapy.calculators import DFT
    from mdapy.calculators._dft import kref
    from mdapy.properties.electronic import electronic_structure

    from dft import espresso

    a = 4.05
    cell = 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    aluminium = System(np.zeros((1, 3)), Box(cell), elements=["Al"])
    # near the converged cutoff: at a low one the fixed set of plane waves
    # shifts the model by a part of the error of the cutoff (0.5 meV/atom at 300 eV)
    dft = DFT(544.0, kpoints=(6, 6, 6), smearing="gaussian", sigma=0.2, tolerance=1e-9,
              pseudopotentials={"Al": espresso.pseudo("Al_std.upf")})  # fmt: skip
    structure = electronic_structure(aluminium, dft)
    error = structure.mesh_error()
    assert list(error.mesh) == [6, 6, 6] and list(error.denser) == [12, 12, 12]
    assert error.ranks[0] < error.ranks[1] and error.uncertainty >= 0
    assert not error.corrections.flags.writeable
    # the exact band free energies at the same potential, every band converged
    _dft = gpu.module()
    sums = []
    for n in (6, 12):
        k, w = (
            np.asarray(x) for x in _dft.monkhorst_pack([n, n, n], [0.0, 0.0, 0.0], True)
        )
        e = (
            structure.energies(k, bands=structure.bands)[0] + structure.fermi
        )  # eV, no spin
        sums.append(
            kref.free_energy(
                e / 27.211386245988, w, 3.0, "gaussian", 0.2 / 27.211386245988
            )
        )
    exact = (sums[1] - sums[0]) * 27.211386245988
    assert abs(exact) > 1e-3  # the mesh of 6 is far from converged
    assert error.correction == pytest.approx(
        exact, abs=max(3 * error.uncertainty, 2e-3 * math.fabs(exact)) + 1e-4
    )


def test_what_the_error_of_the_mesh_refuses():
    from mdapy import Box, System
    from mdapy.calculators import DFT
    from mdapy.errors import InvalidParameter
    from mdapy.properties.electronic import electronic_structure

    from dft import espresso

    cell = 0.5 * 4.05 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    aluminium = System(np.zeros((1, 3)), Box(cell), elements=["Al"])
    dft = DFT(300.0, kpoints=(3, 3, 3), smearing="gaussian", sigma=0.2,
              pseudopotentials={"Al": espresso.pseudo("Al_std.upf")})  # fmt: skip
    structure = electronic_structure(aluminium, dft)
    for fold in (1, 2.0, True):
        with pytest.raises(InvalidParameter, match="fold must be"):
            structure.mesh_error(fold)


def test_the_error_of_the_mesh_of_ultrasoft_iron():
    """With ultrasoft pseudopotentials and spin the corrections of the two ranks
    agree within their spread and the denser mesh is twice the field's."""
    from mdapy import Box, System
    from mdapy.calculators import DFT
    from mdapy.properties.electronic import electronic_structure

    from dft import espresso

    h = 2.83 / 2
    iron = System(
        np.zeros((1, 3)),
        Box(np.array([[-h, h, h], [h, -h, h], [h, h, -h]])),
        elements=["Fe"],
    )
    dft = DFT(544.0, kpoints=(4, 4, 4), smearing="gaussian", sigma=0.2, magmoms={"Fe": 2.5},
              pseudopotentials={"Fe": espresso.pseudo("pslibrary/Fe.pbe-spn-rrkjus_psl.1.0.0.UPF")})  # fmt: skip
    error = electronic_structure(iron, dft).mesh_error()
    assert list(error.denser) == [8, 8, 8]
    assert (
        np.all(np.isfinite(error.corrections))
        and error.uncertainty < 0.05 * abs(error.correction) + 1e-4
    )


def test_the_potential_and_strengths_of_ultrasoft_iron():
    """kref's Hamiltonian of ultrasoft iron (D + int V Q of each atom, the
    overlaps, the bands on the smooth grid) gives the bands of each spin of
    the field; the model of its bands solves the generalized problem."""
    from mdapy.calculators._dft import kref, scf
    from mdapy.calculators._dft.upf import read_upf

    from dft import espresso

    h = 2.83 / 2 / BOHR
    cell = np.array([[-h, h, h], [h, -h, h], [h, h, -h]])
    pp = read_upf(espresso.pseudo("pslibrary/Fe.pbe-spn-rrkjus_psl.1.0.0.UPF"))
    r = scf.run(cell, [[0.0, 0.0, 0.0]], [0], [pp], 20.0, kgrid=(3, 3, 3), smearing="gaussian", sigma=0.02,
                magmoms=[2.5], energy_tolerance=1e-12, density_tolerance=1e-14, symmetry=False)  # fmt: skip
    assert r["converged"] and tuple(r["grid"]) != tuple(r["smooth_grid"])
    kpoints = np.asarray(r["kpoints"])[:3]
    for spin in (0, 1):
        ham = kref.hamiltonian(cell, [[0.0, 0.0, 0.0]], [0], [pp], r["density"], tuple(r["grid"]), 20.0, 160.0,
                               scf.functional_of([pp]), 0.5, spin=spin, smooth_grid=tuple(r["smooth_grid"]))  # fmt: skip
        ham.set_fixed_sphere(0.0)
        own, _ = kref.snapshots(ham, kpoints, 10, tolerance=1e-10)
        occupied = np.asarray(r["occupations"])[spin, :3, :10] > 1e-8
        np.testing.assert_allclose(
            own[occupied],
            np.asarray(r["eigenvalues"])[spin, :3, :10][occupied],
            atol=1e-8,
        )
    # the model on the fixed sphere: at full rank the bands of its own k-points
    coarse = np.array(list(np.ndindex(3, 3, 3)), dtype=float) / 2 - 0.5
    k_max = (
        np.linalg.norm(coarse @ (2 * np.pi * np.linalg.inv(cell).T), axis=1).max()
        + 1e-9
    )
    ham = kref.hamiltonian(cell, [[0.0, 0.0, 0.0]], [0], [pp], r["density"], tuple(r["grid"]), 20.0, 160.0,
                           scf.functional_of([pp]), k_max, spin=0, smooth_grid=tuple(r["smooth_grid"]))  # fmt: skip
    values, vectors = kref.snapshots(ham, coarse, 10, tolerance=1e-10)
    total = sum(len(v) for v in vectors)
    basis, _ = kref.basis(vectors, min(total, len(ham.miller)))
    # the basis is orthonormal in the plain metric: S_B = 1 + P^H q P
    model = kref.eigenvalues(_dft.Reduced(ham, basis), coarse, 8)
    np.testing.assert_allclose(model, values[:, :8], atol=1e-7)


def test_the_strengths_of_paw_iron():
    """kref's Hamiltonian of PAW iron (D + int V Q + D^1 - D~^1 of the
    occupations of the field) gives the bands of each spin of the field."""
    from mdapy.calculators._dft import kref, scf
    from mdapy.calculators._dft.upf import read_upf

    from dft import espresso

    h = 2.83 / 2 / BOHR
    cell = np.array([[-h, h, h], [h, -h, h], [h, h, -h]])
    pp = read_upf(espresso.pseudo("pslibrary/Fe.pbe-spn-kjpaw_psl.1.0.0.UPF"))
    r = scf.run(cell, [[0.0, 0.0, 0.0]], [0], [pp], 20.0, kgrid=(3, 3, 3), smearing="gaussian", sigma=0.02,
                magmoms=[2.5], energy_tolerance=1e-12, density_tolerance=1e-14, symmetry=False)  # fmt: skip
    assert r["converged"]
    kpoints = np.asarray(r["kpoints"])[:3]
    for spin in (0, 1):
        ham = kref.hamiltonian(cell, [[0.0, 0.0, 0.0]], [0], [pp], r["density"], tuple(r["grid"]), 20.0, 160.0,
                               scf.functional_of([pp]), 0.5, spin=spin, smooth_grid=tuple(r["smooth_grid"]),
                               becsum=r["becsum"])  # fmt: skip
        ham.set_fixed_sphere(0.0)
        own, _ = kref.snapshots(ham, kpoints, 10, tolerance=1e-10)
        occupied = np.asarray(r["occupations"])[spin, :3, :10] > 1e-8
        np.testing.assert_allclose(
            own[occupied],
            np.asarray(r["eigenvalues"])[spin, :3, :10][occupied],
            atol=1e-8,
        )
    with pytest.raises(ValueError, match="take the occupations becsum"):
        kref.hamiltonian(cell, [[0.0, 0.0, 0.0]], [0], [pp], r["density"], tuple(r["grid"]), 20.0, 160.0,
                         scf.functional_of([pp]), 0.5, smooth_grid=tuple(r["smooth_grid"]))  # fmt: skip
