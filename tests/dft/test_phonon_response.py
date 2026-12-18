# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The response to the displacements of the atoms with a wave vector by
density-functional perturbation theory: the dynamical matrices against
Quantum ESPRESSO's ph.x 7.6 run live on the same cell, pseudopotentials,
cutoff, mesh and smearing, at Gamma and off it, of silicon off its sites
(LDA and PBE, with the core charge), of aluminium with each smearing (the
shift of the Fermi level at Gamma) and of polar SiC; one atom on its site
against the second difference of MDAPY's own energy; against central
differences of MDAPY's own forces with a wave frozen in a supercell;
Hermitian, the sum rule of a translation at Gamma, unchanged as the atoms
move together and turning with the cell; solved in batches; what it
refuses."""

import numpy as np
import pytest

from mdapy.calculators._dft import scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
FCC = 0.5 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)
BCC = 0.5 * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], dtype=float)


def crystal(name):
    """The cell (rows, bohr), the fractional positions, the symbols, the
    cutoff (hartree) and the bands of a test crystal, its atoms off their
    sites of symmetry but that of iron."""
    if name == "si":
        positions = np.array([[0.0, 0.0, 0.0], [0.26, 0.24, 0.255]])
        return 5.43 / BOHR * FCC, positions, ["Si", "Si"], 10.0, 8
    if name == "fe":  # bcc iron on its site, with its 3s and 3p electrons
        return 2.87 / BOHR * BCC, np.zeros((1, 3)), ["Fe"], 18.0, 16
    if name == "sic":
        positions = np.array([[0.0, 0.0, 0.0], [0.26, 0.23, 0.255]])
        return 4.36 / BOHR * FCC, positions, ["Si", "C"], 14.0, 8
    # two atoms of aluminium in a tetragonal cell
    cell = 4.05 / BOHR * np.array([[0.5, 0.5, 0.0], [-0.5, 0.5, 0.0], [0.0, 0.0, 1.0]])
    positions = np.array([[0.0, 0.0, 0.0], [0.52, 0.47, 0.51]])
    return cell, positions, ["Al", "Al"], 8.0, 10


def mesh(n, q=(0.0, 0.0, 0.0)):
    """The k-points of a mesh of n a side through Gamma and their weights,
    for ph.x, and with each k + q after them at the weight zero, for MDAPY."""
    k = np.indices((n, n, n)).reshape(3, -1).T / n
    w = np.full(len(k), 1.0 / len(k))
    if not np.any(q):
        return k, w, k, w
    return k, w, np.concatenate([k, k + np.asarray(q)]), np.concatenate([w, 0 * w])


def response(name, q, n=2, functional="pbe_pw", smearing="fixed", sigma=0.0,
             shift=(0.0, 0.0, 0.0), turn=None, batch=0, tolerance=1e-11):  # fmt: skip
    """MDAPY's dynamical matrix (hartree / bohr^2) of a test crystal at q on
    the mesh of n a side, the atoms moved together by shift and the crystal
    turned by the matrix turn, and what ph.x takes for the same."""
    cell, positions, symbols, cutoff, bands = crystal(name)
    positions = positions + np.asarray(shift)
    if turn is not None:
        cell = cell @ np.asarray(turn).T
    species = list(dict.fromkeys(symbols))
    files = {s: espresso.pseudo(f"{s}_std.upf") for s in species}
    pps = [read_upf(files[s]) for s in species]
    kinds = [species.index(s) for s in symbols]
    k, w, kk, ww = mesh(n, q)
    common = dict(bands=bands, stress=False, functional=functional, smearing=smearing, sigma=sigma)  # fmt: skip
    ground = scf.run(cell, positions, kinds, pps, cutoff, kgrid=(n, n, n), symmetry=False,
                     energy_tolerance=1e-12, density_tolerance=1e-14, **common)  # fmt: skip
    assert ground["converged"]
    # a few bands more than the response takes, which need not converge
    r = scf.run(cell, positions, kinds, pps, cutoff, kpoints=kk, weights=ww, max_iterations=1,
                davidson_iterations=300, start_density=ground["density"], first_tolerance=1e-11,
                first_held=bands,
                phonon={"q": q, "tolerance": tolerance, "batch": batch},
                **{**common, "bands": bands + 4})  # fmt: skip
    assert r["phonon_converged"] and int(r["unconverged"][0]) == 0
    assert r["phonon_residual"] < tolerance
    reference = dict(cell=cell, positions=positions, symbols=symbols, files=files, cutoff=cutoff,
                     kpoints=k, weights=w, smearing=smearing, sigma=sigma,
                     extra=f"nbnd = {bands}" + (", input_dft = 'sla+pw'" if functional == "lda_pw" else ""))  # fmt: skip
    return r, reference


def ph(reference, q):
    """ph.x's dynamical matrix at q, hartree / bohr^2."""
    qe = espresso.run(**reference, conv_thr=1e-14, threads=8, phonon="tr2_ph = 1e-17", phonon_q=q)  # fmt: skip
    return qe["dynamical"]


@pytest.mark.parametrize(
    "functional, q",
    [("lda_pw", (0.0, 0.0, 0.0)), ("pbe_pw", (0.0, 0.0, 0.0)), ("lda_pw", (0.5, 0.0, 0.0)),
     ("pbe_pw", (0.25, -0.5, 0.125))],
)  # fmt: skip
def test_silicon_against_ph(functional, q):
    r, reference = response("si", q, functional=functional)
    d = r["dynamical"]
    # Hermitian before anything makes it so
    assert np.abs(d - d.conj().T).max() < 1e-9
    expected = ph(reference, q)
    assert np.abs(expected).max() > 0.05
    np.testing.assert_allclose(d, expected, atol=2e-6)
    if not np.any(q):  # real, and a translation of the crystal costs nothing
        assert np.abs(d.imag).max() < 1e-10
        sums = d.real.reshape(2, 3, 2, 3).sum(axis=2)
        assert np.abs(sums).max() < 1e-5
    elif not np.any(np.mod(2 * np.asarray(q), 1.0)):  # q and -q are one wave vector
        assert np.abs(d.imag).max() < 1e-7
    else:
        assert np.abs(d.imag).max() > 1e-3


@pytest.mark.parametrize(
    "smearing, q",
    [("gaussian", (0.0, 0.0, 0.0)), ("marzari-vanderbilt", (0.0, 0.0, 0.0)),
     ("methfessel-paxton", (0.5, 0.0, 0.0)), ("fermi-dirac", (0.0, 0.5, 0.5)),
     ("marzari-vanderbilt", (0.25, 0.0, -0.125))],
)  # fmt: skip
def test_aluminium_against_ph(smearing, q):
    """A metal: the occupations of the perturbed bands with each smearing,
    and at Gamma the shift of the Fermi level, which the displacement of one
    atom of the two moves."""
    sigma = 0.01 if smearing == "fermi-dirac" else 0.02
    r, reference = response("al", q, n=3, smearing=smearing, sigma=sigma)
    d = r["dynamical"]
    assert np.abs(d - d.conj().T).max() < 1e-8
    expected = ph(reference, q)
    np.testing.assert_allclose(d, expected, atol=3e-6)


@pytest.mark.parametrize("q", [(0.25, 0.5, -0.125), (0.5, 0.5, 0.0)])
def test_silicon_carbide_against_ph(q):
    """A polar crystal off Gamma, where the field of its longitudinal modes
    is in the response. At half a reciprocal lattice vector q and -q are one
    wave vector and the matrix is real; the changes of the density and of the
    potentials are kept on the sphere of G, as ph.x keeps them, which q + G
    and -q + G do not fill alike, so that with carbon at 14 hartree an
    imaginary part of 1.5e-5 is left: ph.x takes it away by time reversal,
    and so do the phonons of a mesh (properties/_dynamical.py)."""
    r, reference = response("sic", q)
    d = r["dynamical"]
    if not np.any(np.mod(2 * np.asarray(q), 1.0)):
        assert 1e-6 < np.abs(d.imag).max() < 5e-5
        d = d.real
    np.testing.assert_allclose(d, ph(reference, q), atol=2e-6)


@pytest.mark.parametrize("functional", ["pbe_pw", "pbesol"])
def test_one_atom_on_its_site_against_the_energy(functional):
    """A crystal of one atom on its site of symmetry at Gamma: its matrix is
    what the grid of exchange and correlation leaves of a translation, the
    second derivative of the energy as the atom moves against the grid,
    here from two displacements extrapolated. The gradient of the density
    vanishes at grid points of high symmetry, where the functionals drop
    their gradient corrections and the kernel must not (PBE without
    polarization does not tell: its two corrections cancel there). bcc iron
    without spin."""
    cell, positions, symbols, cutoff, bands = crystal("fe")
    pps = [read_upf(espresso.pseudo(f"{symbols[0]}_std.upf"))]
    smearing = "marzari-vanderbilt"

    def energy(h):
        moved = positions + np.array([h, 0.0, 0.0]) @ np.linalg.inv(cell)
        ground = scf.run(cell, moved, [0], pps, cutoff, kgrid=(3, 3, 3), symmetry=False,
                         energy_tolerance=1e-13, density_tolerance=1e-15, bands=bands, stress=False,
                         functional=functional, smearing=smearing, sigma=0.02)  # fmt: skip
        assert ground["converged"]
        return ground["energy"]

    zero = energy(0.0)
    near, far = ((energy(h) + energy(-h) - 2 * zero) / h**2 for h in (0.0025, 0.005))
    expected = near + (near - far) / 3
    r, _ = response("fe", (0.0, 0.0, 0.0), n=3, functional=functional, smearing=smearing,
                    sigma=0.02)  # fmt: skip
    d = r["dynamical"]
    assert abs(expected) > 1e-3
    np.testing.assert_allclose(d, expected * np.eye(3), atol=1.5e-6)


def test_silicon_against_a_frozen_wave():
    """Against MDAPY's own forces: the atoms of one kind displaced by
    cos(q.R) in the supercell of 2 x 2 x 1 cells that holds q = (1/2, 1/2, 0),
    the central differences of the forces on the atoms of its first cell,
    of two sizes and extrapolated, are a column of the dynamical matrix."""
    q = np.array([0.5, 0.5, 0.0])
    r, reference = response("si", q)
    d = r["dynamical"]
    assert np.abs(d.imag).max() < 1e-7  # q and -q are one wave vector
    cell, positions, cutoff = (
        reference["cell"],
        reference["positions"],
        reference["cutoff"],
    )
    pps = [read_upf(reference["files"]["Si"])]
    primitive = scf.run(cell, positions, [0, 0], pps, cutoff, kgrid=(2, 2, 2), symmetry=False,
                        bands=8, stress=False, energy_tolerance=1e-12, density_tolerance=1e-14)  # fmt: skip
    grid = primitive["density"].shape
    repeats = np.array([2, 2, 1])
    cells = np.array([[i, j, 0] for i in range(2) for j in range(2)])
    signs = (-1.0) ** cells.sum(axis=1)
    big = cell * repeats[:, None]
    inside = np.concatenate([(positions + c) / repeats for c in cells])
    column = 5  # the second atom along z

    def forces(h):
        moved = inside.copy()
        moved[1::2] += signs[:, None] * (np.array([0.0, 0.0, h]) @ np.linalg.inv(big))
        found = scf.run(big, moved, [0] * 8, pps, cutoff, kpoints=np.array([[0, 0, 0], [0, 0, 0.5]]),
                        weights=np.array([0.5, 0.5]), symmetry=False, bands=32, stress=False,
                        grid=(2 * grid[0], 2 * grid[1], grid[2]), correct_forces=False,
                        energy_tolerance=1e-13, density_tolerance=1e-15)  # fmt: skip
        assert found["converged"]
        return np.asarray(found["forces"])[:2].ravel()

    h = 0.02
    near = -(forces(h) - forces(-h)) / (2 * h)
    far = -(forces(2 * h) - forces(-2 * h)) / (4 * h)
    expected = (4 * near - far) / 3
    assert np.abs(expected).max() > 0.1
    np.testing.assert_allclose(d.real[:, column], expected, atol=5e-7)


def test_invariances():
    q = (0.5, 0.0, 0.25)
    d = response("si", q, functional="lda_pw")[0]["dynamical"]
    # the atoms moved together: the same matrix, the phases being those of the cells
    moved = response("si", q, functional="lda_pw", shift=(0.13, -0.21, 0.37))[0]["dynamical"]  # fmt: skip
    np.testing.assert_allclose(moved, d, atol=2e-6)
    # the crystal turned: the blocks turn with it
    angle = 0.7
    turn = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0],
                     [0.0, 0.0, 1.0]]) @ np.diag([1.0, 1.0, -1.0])  # fmt: skip
    turned = response("si", q, functional="lda_pw", turn=turn)[0]["dynamical"]
    expected = np.einsum("ax,ixjy,by->iajb", turn, d.reshape(2, 3, 2, 3), turn)
    np.testing.assert_allclose(turned.reshape(2, 3, 2, 3), expected, atol=2e-6)
    # the perturbations solved four and two, not the six together
    again = response("si", q, functional="lda_pw", batch=4)[0]["dynamical"]
    np.testing.assert_allclose(again, d, atol=1e-8)


def test_what_it_refuses():
    cell, positions, symbols, cutoff, bands = crystal("si")
    pps = [read_upf(espresso.pseudo("Si_std.upf"))]
    k, w, kk, ww = mesh(2, (0.5, 0.0, 0.0))
    phonon = {"q": (0.5, 0.0, 0.0)}
    with pytest.raises(ValueError, match="phonon takes none of spin"):
        scf.run(cell, positions, [0, 0], pps, cutoff, kpoints=kk, weights=ww, magmoms=[1.0, 0.0],
                smearing="gaussian", sigma=0.01, phonon=phonon)  # fmt: skip
    with pytest.raises(ValueError, match="phonon takes none of symmetry, gamma"):
        scf.run(cell, positions, [0, 0], pps, cutoff, kpoints=kk, weights=ww, symmetry=True,
                gamma=True, phonon=phonon)  # fmt: skip
    # the bands of k alone, without those of k + q
    with pytest.raises(ValueError, match="every k and k\\+q"):
        scf.run(cell, positions, [0, 0], pps, cutoff, kpoints=k[:3], weights=np.full(3, 1 / 3),
                bands=bands, max_iterations=1, phonon=phonon)  # fmt: skip
    # a metal without a smearing: one atom of silicon, whose two full bands
    # reach above the empty ones of other wave vectors
    with pytest.raises(ValueError, match="a metal takes a smearing"):
        scf.run(cell, positions[:1], [0], pps, cutoff, kpoints=kk, weights=ww, bands=bands,
                max_iterations=1, phonon=phonon)  # fmt: skip
    # with a smearing, the highest band must be empty
    with pytest.raises(RuntimeError, match="more bands"):
        scf.run(cell, positions, [0, 0], pps, cutoff, kpoints=kk, weights=ww, bands=4,
                smearing="gaussian", sigma=0.05, max_iterations=1, phonon=phonon)  # fmt: skip
