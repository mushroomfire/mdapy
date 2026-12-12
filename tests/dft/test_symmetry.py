# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The symmetry of crystals in the plane-wave DFT: on the processor, the
operations of spglib and the atoms they take each atom to, the irreducible
k-points of a mesh, the rotations of the real harmonics, forces and tensors
made symmetric, and the operations as the GPU takes them; with the GPU, runs
with symmetry against runs on the whole mesh without, and against pw.x 7.6
using its own symmetry on the same irreducible k-points."""

import sys
import warnings

import numpy as np
import pytest

from mdapy.calculators._dft import angular, paw, scf, symmetry
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu, paw_reference
from dft.test_paw import dataset

spglib = pytest.importorskip("spglib")

BOHR = 0.529177210903
KBAR = 294210.1


def fcc(a):
    h = a / 2 / BOHR
    return np.array([[0, h, h], [h, 0, h], [h, h, 0]])


def bcc(a):
    h = a / 2 / BOHR
    return np.array([[-h, h, h], [h, -h, h], [h, h, -h]])


DIAMOND = [[0, 0, 0], [0.25, 0.25, 0.25]]
SHIFTED = [
    [0.01, 0.01, 0.01],
    [0.25, 0.25, 0.25],
]  # D3d: inversion through their middle


def test_operations():
    ops = symmetry.operations(fcc(4.05), [[0, 0, 0]], [0])
    assert len(ops) == 48 and not ops.translations.any()
    ops = symmetry.operations(fcc(5.431), DIAMOND, [0, 0])
    assert len(ops) == 48
    assert (np.abs(ops.translations).sum(axis=1) > 1e-8).sum() == 24
    # the FFT grids of diamond fit translations of a quarter, as QE's
    assert symmetry.fft_factors(ops) == (4, 4, 4)
    assert symmetry.fft_factors(symmetry.operations(fcc(4.05), [[0, 0, 0]], [0])) == (
        1,
        1,
        1,
    )
    # each operation takes the atoms onto atoms
    cell = fcc(5.431)
    for r, t, atoms in zip(ops.rotations, ops.translations, ops.atoms):
        images = np.asarray(DIAMOND) @ r.T + t
        apart = images - np.asarray(DIAMOND)[atoms]
        np.testing.assert_allclose(apart - np.round(apart), 0.0, atol=1e-12)
    # C acts on Cartesian vectors as R on fractions, and is orthogonal
    for r, c in zip(ops.rotations, ops.cartesian):
        np.testing.assert_allclose(c @ c.T, np.eye(3), atol=1e-12)
        x = np.array([0.3, -0.1, 0.2])
        np.testing.assert_allclose(c @ (cell.T @ x), cell.T @ (r @ x), atol=1e-12)
    assert len(symmetry.operations(fcc(5.431), SHIFTED, [0, 0])) == 12
    # opposite moments on the two atoms of CsCl keep the operations of one
    # cube, not those that swap them
    ops = symmetry.operations(
        np.eye(3) * 5.4, [[0, 0, 0], [0.5, 0.5, 0.5]], [0, 0], [2.0, -2.0]
    )
    assert len(ops) == 48 and (ops.atoms == np.arange(2)).all()
    assert (
        len(symmetry.operations(np.eye(3) * 5.4, [[0, 0, 0], [0.5, 0.5, 0.5]], [0, 0]))
        == 96
    )


def test_irreducible_kpoints():
    ops = symmetry.operations(fcc(4.05), [[0, 0, 0]], [0])
    full = np.stack(np.meshgrid(*[np.arange(4) / 4] * 3, indexing="ij"), -1).reshape(
        -1, 3
    )
    k, w = symmetry.irreducible(full, ops.rotations)
    assert len(k) == 8 and w.sum() == pytest.approx(1.0)

    # the stars of the irreducible points cover the mesh, as their weights say
    def key(x):
        return tuple(np.round((x - np.floor(x + 1e-9)) * 1e6).astype(int))

    mesh = {key(x) for x in full}
    for point, weight in zip(k, w):
        star = {key(s * (r.T @ point)) for r in ops.rotations for s in (1, -1)}
        assert star <= mesh and len(star) == round(weight * len(full))
    # without symmetry, time reversal alone
    k1, w1 = symmetry.irreducible(full, np.eye(3, dtype=int)[None])
    assert len(k1) == 36 and np.all(w1 > 0)


def test_rotations_of_the_harmonics():
    ops = symmetry.operations(fcc(5.431), DIAMOND, [0, 0])
    blocks = symmetry.harmonics(ops.cartesian)
    rng = np.random.default_rng(2)
    v = rng.normal(size=(20, 3))
    for c, op in zip(ops.cartesian, blocks):
        y = angular.real_harmonics(3, v).T
        yr = angular.real_harmonics(3, v @ np.linalg.inv(c).T).T
        for ell, m in enumerate(op):
            part = slice(ell * ell, (ell + 1) * (ell + 1))
            np.testing.assert_allclose(m @ m.T, np.eye(2 * ell + 1), atol=1e-12)
            np.testing.assert_allclose(yr[:, part], y[:, part] @ m, atol=1e-12)
    # a representation: M(C1 C2) = M(C1) M(C2)
    c = ops.cartesian[5] @ ops.cartesian[9]
    k = int(np.argmin([np.abs(x - c).max() for x in ops.cartesian]))
    for ell in range(4):
        np.testing.assert_allclose(
            blocks[k][ell], blocks[5][ell] @ blocks[9][ell], atol=1e-12
        )


def test_available(monkeypatch):
    assert symmetry.available()
    monkeypatch.setitem(sys.modules, "spglib", None)
    assert not symmetry.available()


def test_wanted(monkeypatch):
    """The operations as symmetry says, by default whenever spglib is
    installed; without it a default over a mesh of more than one k-point
    warns, and nothing else does."""
    assert symmetry.wanted(None, 8) and symmetry.wanted(True, 8)
    assert not symmetry.wanted(False, 8)
    monkeypatch.setitem(sys.modules, "spglib", None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not symmetry.wanted(None, 1) and not symmetry.wanted(False, 8)
        assert symmetry.wanted(True, 8)
    with pytest.warns(UserWarning, match="every k-point of the mesh"):
        assert not symmetry.wanted(None, 8)


@pytest.mark.parametrize("old_handling", [True, False])
def test_the_identity_alone(monkeypatch, old_handling):
    """For a cell taken without symmetry, and where spglib finds none (two
    atoms on one point, which it refuses): it gives None or raises, as its
    setting says, which phonopy changes when it is imported."""
    monkeypatch.setattr(spglib.error, "OLD_ERROR_HANDLING", old_handling)
    ops = symmetry.identity(3)
    assert len(ops) == 1 and ops.rotations.dtype == np.int32
    np.testing.assert_array_equal(ops.rotations[0], np.eye(3))
    np.testing.assert_array_equal(ops.cartesian[0], np.eye(3))
    assert not ops.translations.any() and (ops.atoms == [[0, 1, 2]]).all()
    found = symmetry.operations(np.eye(3) * 5.0, [[0.1, 0, 0], [0.1, 0, 0]], [0, 0])
    assert len(found) == 1 and not found.translations.any()
    np.testing.assert_array_equal(found.rotations[0], np.eye(3))


def test_what_spglib_should_not_give(monkeypatch):
    """An operation that takes an atom to none, or to an atom of another kind,
    is refused."""
    cell, positions = np.eye(3) * 5.4, [[0, 0, 0], [0.5, 0.5, 0.5]]

    def gives(translation):
        found = {"rotations": np.eye(3, dtype=int)[None], "translations": np.array([translation])}  # fmt: skip
        monkeypatch.setattr(spglib, "get_symmetry", lambda *a, **k: found)

    gives([0.1, 0.0, 0.0])
    with pytest.raises(ValueError, match="takes an atom to none"):
        symmetry.operations(cell, positions, [0, 0])
    gives([0.5, 0.5, 0.5])
    assert (symmetry.operations(cell, positions, [0, 0]).atoms == [[1, 0]]).all()
    with pytest.raises(ValueError, match="takes an atom to another kind"):
        symmetry.operations(cell, positions, [0, 1])


def test_fft_factors_of_other_translations():
    """Halves along c (hcp), and none of a fifth, which no crystal has and QE
    drops."""

    def of(*translations):
        n = len(translations)
        return symmetry.fft_factors(
            symmetry.Symmetry(np.tile(np.eye(3, dtype=np.int32), (n, 1, 1)),
                              np.array(translations, dtype=float), np.tile(np.eye(3), (n, 1, 1)),
                              np.zeros((n, 1), dtype=np.int32))
        )  # fmt: skip

    assert of([0, 0, 0], [0, 0, 0.5]) == (1, 1, 2)
    assert of([1 / 3, 2 / 3, -0.25]) == (3, 3, 4)
    assert of([0.2, 0.0, 1 / 6]) == (1, 1, 6)
    a, c = 3.2 / BOHR, 5.2 / BOHR
    hcp = np.array([[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, c]])
    ops = symmetry.operations(hcp, [[1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75]], [0, 0])
    assert len(ops) == 24 and symmetry.fft_factors(ops) == (1, 1, 2)


def symmetric(ops, forces):
    """Whether the forces are those of the operations: C F_I = F_J."""
    return all(np.allclose(forces[atoms], forces @ c.T, rtol=0, atol=1e-12)
               for c, atoms in zip(ops.cartesian, ops.atoms))  # fmt: skip


def test_forces_made_symmetric():
    """The average over the operations is invariant under them and a
    projection: twice is once; forces of the symmetry are left as they are,
    the net force of a group with the inversion is zero, and an atom at a
    center of inversion feels none."""
    rng = np.random.default_rng(8)
    ops = symmetry.operations(fcc(5.431), SHIFTED, [0, 0])
    f = rng.normal(size=(2, 3))
    assert not symmetric(ops, f)
    once = symmetry.forces(ops, f)
    assert symmetric(ops, once)
    np.testing.assert_allclose(symmetry.forces(ops, once), once, rtol=0, atol=1e-14)
    along = np.array([[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]])  # along the axis of D3d
    np.testing.assert_allclose(symmetry.forces(ops, along), along, rtol=0, atol=1e-14)
    # with the inversion among the operations, no net force is left
    np.testing.assert_allclose(once.sum(0), 0.0, atol=1e-14)
    single = symmetry.operations(fcc(4.05), [[0, 0, 0]], [0])
    np.testing.assert_allclose(
        symmetry.forces(single, rng.normal(size=(1, 3))), 0.0, atol=1e-15
    )


def test_tensors_made_symmetric():
    """Cubic: a third of the trace times the identity. D3d: invariant under
    the operations, a + b n n^T of the axis n = (1, 1, 1) / sqrt(3)."""
    rng = np.random.default_rng(9)
    s = rng.normal(size=(3, 3))
    s = s + s.T
    cubic = symmetry.operations(fcc(5.431), DIAMOND, [0, 0])
    np.testing.assert_allclose(symmetry.tensor(cubic, s), np.trace(s) / 3 * np.eye(3), rtol=0, atol=1e-14)  # fmt: skip
    trigonal = symmetry.operations(fcc(5.431), SHIFTED, [0, 0])
    t = symmetry.tensor(trigonal, s)
    for c in trigonal.cartesian:
        np.testing.assert_allclose(c @ t @ c.T, t, rtol=0, atol=1e-14)
    n = np.ones(3) / np.sqrt(3)
    b = 1.5 * (n @ t @ n) - 0.5 * np.trace(t)
    a = (np.trace(t) - b) / 3
    np.testing.assert_allclose(
        t, a * np.eye(3) + b * np.outer(n, n), rtol=0, atol=1e-14
    )
    np.testing.assert_allclose(np.trace(t), np.trace(s), rtol=1e-14)


def test_the_payload_of_the_gpu():
    """The operations as the GPU takes them: R and R^-T as integers, the
    translations and atoms, and the blocks of the harmonics, l = 0 to 3, flat."""
    ops = symmetry.operations(fcc(5.431), DIAMOND, [0, 0])
    data = symmetry.payload(ops)
    k = len(ops)
    assert data["lmax"] == 3 and data["rotations"].shape == (k, 9)
    np.testing.assert_array_equal(data["rotations"].reshape(k, 3, 3), ops.rotations)
    inverse_t = data["inverse_transposes"].reshape(k, 3, 3)
    assert inverse_t.dtype == np.int32
    for r, rt in zip(ops.rotations, inverse_t):
        np.testing.assert_array_equal(rt.T @ r, np.eye(3))
    np.testing.assert_array_equal(data["translations"], ops.translations)
    np.testing.assert_array_equal(data["atoms"], ops.atoms)
    blocks = symmetry.harmonics(ops.cartesian)
    assert data["harmonics"].shape == (k, 1 + 9 + 25 + 49)
    for flat, op in zip(data["harmonics"], blocks):
        start = 0
        for ell, m in enumerate(op):
            size = (2 * ell + 1) ** 2
            np.testing.assert_array_equal(flat[start : start + size].reshape(2 * ell + 1, 2 * ell + 1), m)  # fmt: skip
            start += size
    assert all(a.flags.c_contiguous for a in data.values() if isinstance(a, np.ndarray))


def hcp(a, c):
    return (
        np.array([[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, c]], dtype=float)
        / BOHR
    )


MAGNETIC = {
    "bcc Fe along z": (2.83 / BOHR * np.eye(3), [[0, 0, 0], [0.5, 0.5, 0.5]], [[0, 0, 2.2]] * 2),
    "bcc Fe along xy": (2.83 / BOHR * np.eye(3), [[0, 0, 0], [0.5, 0.5, 0.5]], [[1.5, 1.5, 0]] * 2),
    "bcc Fe along xyz": (2.83 / BOHR * np.eye(3), [[0, 0, 0], [0.5, 0.5, 0.5]], [[1.2, 1.2, 1.2]] * 2),
    "bcc Fe tilted": (2.83 / BOHR * np.eye(3), [[0, 0, 0], [0.5, 0.5, 0.5]], [[0.6, 1.2, 1.8]] * 2),
    "bcc Fe antiferromagnetic": (2.83 / BOHR * np.eye(3), [[0, 0, 0], [0.5, 0.5, 0.5]],
                                 [[0, 0, 2.2], [0, 0, -2.2]]),
    "hcp Co along z": (hcp(2.5, 4.05), [[1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75]], [[0, 0, 1.6]] * 2),
    "hcp Co along x": (hcp(2.5, 4.05), [[1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75]], [[1.6, 0, 0]] * 2),
    "fcc 3Q": (3.52 / BOHR * np.eye(3), [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]],
               [[1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]]),
}  # fmt: skip


def as_set(rotations, translations, reversals):
    return {
        (tuple(np.asarray(r).ravel()), tuple(np.round(np.asarray(t) % 1.0, 6) % 1.0), int(tau))
        for r, t, tau in zip(rotations, translations, reversals)
    }  # fmt: skip


@pytest.mark.parametrize("name", list(MAGNETIC))
def test_magnetic_operations_against_spglib(name):
    """Moments as vectors: the operations of the crystal that keep them, some
    joined with time reversal, are spglib's magnetic group."""
    cell, positions, moments = MAGNETIC[name]
    kinds = [0] * len(positions)
    moments = np.asarray(moments, dtype=float)
    ops = symmetry.operations(cell, positions, kinds, moments)
    found = spglib.get_magnetic_symmetry(
        (cell, positions, kinds, moments), symprec=1e-5
    )
    reversals = np.where(found["time_reversals"], -1.0, 1.0)
    assert as_set(ops.rotations, ops.translations, ops.reversals) == as_set(
        found["rotations"], found["translations"], reversals
    )
    # each takes the moment of an atom to that of its image, reversed with time
    for c, atoms, tau in zip(ops.cartesian, ops.atoms, ops.reversals):
        image = np.sign(np.linalg.det(c)) * moments @ c.T
        np.testing.assert_allclose(image, tau * moments[atoms], atol=1e-10)
    # the matrices of the magnetization invert the operation on axial vectors
    for a, c, tau in zip(ops.axial(), ops.cartesian, ops.reversals):
        np.testing.assert_allclose(
            a @ (tau * np.linalg.det(c) * c), np.eye(3), atol=1e-12
        )
    payload = symmetry.payload(ops)
    np.testing.assert_array_equal(payload["axial"], ops.axial().reshape(-1, 9))


def test_magnetic_kpoints():
    """Iron magnetized along z: k equivalent to tau R^T k alone, no time
    reversal; without moments every operation and -k; the identity alone
    keeps tau 1."""
    cell, positions, moments = MAGNETIC["bcc Fe along z"]
    ops = symmetry.operations(cell, positions, [0, 0], np.asarray(moments, dtype=float))
    assert len(ops) == 32 and (ops.reversals < 0).sum() == 16
    np.testing.assert_array_equal(
        ops.k_rotations(), ops.rotations * ops.reversals[:, None, None]
    )
    mesh = np.stack(np.meshgrid(*[np.arange(8) / 8] * 3, indexing="ij"), -1).reshape(
        -1, 3
    )
    k, w = symmetry.irreducible(mesh, ops.k_rotations(), reversal=False)
    plain, _ = symmetry.irreducible(
        mesh, symmetry.operations(cell, positions, [0, 0]).rotations
    )
    assert len(k) == 75 and len(plain) == 35 and w.sum() == pytest.approx(1.0)
    # the stars: a k-point and every tau R^T k have the same first
    owner = symmetry.stars(mesh, ops.k_rotations(), reversal=False)
    np.testing.assert_array_equal(np.unique(owner), np.sort(np.unique(owner)))
    zero = symmetry.operations(cell, positions, [0, 0], np.zeros((2, 3)))
    assert len(zero) == 96 and (zero.reversals == 1).all()
    np.testing.assert_array_equal(symmetry.identity(2).reversals, [1.0])


def ultrasoft_or_nc(name):
    return (
        dataset(name.split()[0])
        if "PAW" in name
        else read_upf(espresso.pseudo(f"{name.split()[0]}_std.upf"))
    )


CASES = {
    "Al fcc": (
        fcc(4.05),
        [[0, 0, 0]],
        dict(kgrid=(4, 4, 4), smearing="fermi-dirac", sigma=0.00225),
    ),
    "Si diamond": (fcc(5.431), DIAMOND, dict(kgrid=(3, 3, 3), smearing="fixed")),
    "Si shifted": (fcc(5.431), SHIFTED, dict(kgrid=(3, 3, 3), smearing="fixed")),
    "Si PAW diamond": (fcc(5.431), DIAMOND, dict(kgrid=(3, 3, 3), smearing="fixed")),
    "Fe PAW bcc": (
        bcc(2.87),
        [[0, 0, 0]],
        dict(kgrid=(4, 4, 4), smearing="gaussian", sigma=0.01, magmoms=[2.5]),
    ),
}


@pytest.mark.parametrize("name", list(CASES))
def test_with_and_without_symmetry(name):
    """The same on the irreducible k-points as on the whole mesh. With PAW
    the quadrature of the one-center terms is not cubic, and a run without
    symmetry keeps a trace of that, as in QE: 1e-8 hartree in iron."""
    gpu.device()
    cell, positions, options = CASES[name]
    pp = ultrasoft_or_nc(name)
    cutoff = 15.0 if "Fe" in name else 12.0
    runs = [
        scf.run(cell, positions, [0] * len(positions), [pp], cutoff, functional="pbe_pw",
                energy_tolerance=1e-12, density_tolerance=1e-14, symmetry=s, **options)
        for s in (True, False)
    ]  # fmt: skip
    a, b = runs
    assert (
        a["operations"] > 1
        and b["operations"] == 1
        and len(a["kpoints"]) < len(b["kpoints"])
    )
    tolerance = 3e-8 if "PAW" in name else 1e-12
    assert a["energy"] == pytest.approx(b["energy"], abs=tolerance)
    np.testing.assert_allclose(a["forces"], b["forces"], atol=1e-8)
    np.testing.assert_allclose(
        a["strain_derivative"],
        b["strain_derivative"],
        atol=3e-7 if "PAW" in name else 1e-7,
    )
    if "magmoms" in options:
        assert a["magnetization"] == pytest.approx(b["magnetization"], abs=1e-6)
    if name == "Si shifted":
        assert np.abs(b["forces"]).max() > 1e-2


def test_without_spglib(monkeypatch):
    """By default without spglib: the whole mesh, as with symmetry=False, and
    a warning that says so."""
    gpu.device()
    cell, positions, options = CASES["Si diamond"]
    pp = ultrasoft_or_nc("Si diamond")
    monkeypatch.setitem(sys.modules, "spglib", None)
    with pytest.warns(UserWarning, match="spglib is not installed"):
        found = scf.run(cell, positions, [0, 0], [pp], 12.0, stress=False, **options)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plain = scf.run(
            cell, positions, [0, 0], [pp], 12.0, stress=False, symmetry=False, **options
        )
    assert found["operations"] == plain["operations"] == 1
    assert (
        len(found["kpoints"]) == len(plain["kpoints"]) == 14
    )  # 27 with k and -k as one
    assert found["energy"] == pytest.approx(plain["energy"], abs=1e-12)


@pytest.mark.parametrize("name", ["Si PAW diamond", "Fe PAW bcc"])
def test_against_pw_with_symmetry(name):
    gpu.device()
    cell, positions, options = CASES[name]
    element = name.split()[0]
    path = espresso.pseudo(
        {
            "Si": "pslibrary/Si.pbe-n-kjpaw_psl.1.0.0.UPF",
            "Fe": "pslibrary/Fe.pbe-spn-kjpaw_psl.1.0.0.UPF",
        }[element]
    )
    pp = read_upf(path)
    cutoff, dual = (20.0 if element == "Fe" else 15.0), 8.0
    first = scf.run(cell, positions, [0] * len(positions), [pp], cutoff, functional="pbe_pw", density_cutoff=dual * cutoff,
                    energy_tolerance=1e-10, stress=False, **options)  # fmt: skip
    magmoms = options.get("magmoms")
    qe = espresso.run(
        cell, positions, [element] * len(positions), {element: path}, cutoff, first["kpoints"], first["weights"],
        options["smearing"], options.get("sigma", 0.0), conv_thr=1e-13, magmoms=magmoms, beta=0.3, maxstep=300,
        extra=f", ecutrho = {2 * dual * cutoff:.10f}", symmetric=True,
    )  # fmt: skip
    assert "48 Sym. Ops." in qe["text"]
    # the grids chosen with the symmetry are those of pw.x with it
    assert tuple(first["grid"]) == qe["grid"]
    assert tuple(first["smooth_grid"]) == qe["smooth_grid"]
    r = scf.run(cell, positions, [0] * len(positions), [pp], cutoff, functional="pbe_pw", density_cutoff=dual * cutoff,
                grid=qe["grid"], smooth_grid=qe["smooth_grid"], energy_tolerance=1e-12, density_tolerance=1e-14,
                **options)  # fmt: skip
    energy = r["energy"]
    if magmoms is not None:
        energy += espresso.rounded_gamma(r, cell, positions, [0], [pp], dual * cutoff)
        energy += paw_reference.rounded_gamma(paw.onecenter(pp, True), r["becsum"])
        assert r["magnetization"] == pytest.approx(qe["magnetization"], abs=1e-5)
    assert energy == pytest.approx(qe["energy"], abs=1e-8 * len(positions))
    np.testing.assert_allclose(r["forces"], qe["forces"], atol=1e-7)
    volume = abs(np.linalg.det(cell))
    np.testing.assert_allclose(
        -r["strain_derivative"] / volume * KBAR, qe["stress"] * KBAR, atol=0.02
    )
