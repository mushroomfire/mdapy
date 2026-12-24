# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The response to the displacements of the atoms with a wave vector by
density-functional perturbation theory: the dynamical matrices against
Quantum ESPRESSO's ph.x 7.6 run live on the same cell, pseudopotentials,
cutoff, mesh and smearing, at Gamma and off it, of silicon off its sites
(LDA and PBE, with the core charge), of aluminium with each smearing (the
shift of the Fermi level at Gamma), of polar SiC and, with two spins, of
iron, of nickel and of an antiferromagnetic insulator; two spins without
moments against none; one atom on its site against the second difference of
MDAPY's own energy; with ultrasoft pseudopotentials, of silicon and of
aluminium on one grid and with the bands on a smooth one, and of iron with
two spins against the energy; with PAW datasets, of silicon, of aluminium
and of iron with two spins, and of iron with a gradient correction against
MDAPY's own forces; against central differences of MDAPY's own forces with
a wave frozen in a supercell; atoms whose electrons are all of one spin,
against their forces;
off Gamma at cutoffs where the two programs meet, as ph.x cuts the changes at
|G| and MDAPY at |q + G| (test_hessian.py compares a wave vector with the cell
that repeats it, at any cutoff); Hermitian, the sum rule of a translation at Gamma, unchanged as the atoms
move together and turning with the cell; solved in batches; what it
refuses."""

import numpy as np
import pytest

from mdapy.calculators._dft import constraint, scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu, public

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
FCC = 0.5 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)
BCC = 0.5 * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], dtype=float)
# the first moments of the magnetic crystals, Bohr magnetons an atom
MOMENTS = {"fe": [3.0], "fe2": [3.0, 3.0], "ni": [1.0], "h2": [1.0, -1.0]}
# the ultrasoft pseudopotentials of pslibrary 1.0.0 and the cutoffs (hartree) of their crystals
ULTRASOFT = {"Si": "pslibrary/Si.pbe-n-rrkjus_psl.1.0.0.UPF", "Al": "pslibrary/Al.pbe-n-rrkjus_psl.1.0.0.UPF",
             "Fe": "pslibrary/Fe.pbe-spn-rrkjus_psl.1.0.0.UPF"}  # fmt: skip
ULTRASOFT_CUTOFF = {"si": 12.5, "al": 12.5, "fe": 20.0, "fe2": 20.0}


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
        return 4.36 / BOHR * FCC, positions, ["Si", "C"], 20.0, 8
    if name == "fe2":  # two atoms of it in the cube, one off its site
        positions = np.array([[0.0, 0.0, 0.0], [0.52, 0.47, 0.51]])
        return 2.87 / BOHR * np.eye(3), positions, ["Fe", "Fe"], 18.0, 30
    if name == "h2":  # hydrogen on the sites of rock salt, far apart, one off its site
        positions = np.array([[0.0, 0.0, 0.0], [0.52, 0.47, 0.51]])
        return 5.0 / BOHR * FCC, positions, ["H", "H"], 15.0, 4
    if name == "ni":  # fcc nickel
        return 3.52 / BOHR * FCC, np.zeros((1, 3)), ["Ni"], 18.0, 16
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
             shift=(0.0, 0.0, 0.0), turn=None, batch=0, tolerance=1e-11, magmoms=None,
             ultrasoft=False, density=4.0, state=None, cutoff=None):  # fmt: skip
    """MDAPY's dynamical matrix (hartree / bohr^2) of a test crystal at q on
    the mesh of n a side, the atoms moved together by shift and the crystal
    turned by the matrix turn, with two spins from the first moments magmoms,
    and what ph.x takes for the same; with ultrasoft the pseudopotentials of
    pslibrary (its PAW datasets with "paw") at their cutoff, the cutoff of
    the density density times that of the bands (above 4 the bands on a
    smooth grid of their own); the bands kept in state; cutoff in place of
    that of the crystal."""
    cell, positions, symbols, usual, bands = crystal(name)
    positions = positions + np.asarray(shift)
    if turn is not None:
        cell = cell @ np.asarray(turn).T
    species = list(dict.fromkeys(symbols))
    files = {s: f"{s}_std.upf" for s in species}
    if ultrasoft:  # "paw" for the PAW datasets of the same library
        files = {s: ULTRASOFT[s] for s in species}
    if ultrasoft == "paw":
        files = {s: f.replace("rrkjus", "kjpaw") for s, f in files.items()}
    files = {s: espresso.pseudo(f) for s, f in files.items()}
    if cutoff is None:
        cutoff = ULTRASOFT_CUTOFF[name] if ultrasoft else usual
    pps = [read_upf(files[s]) for s in species]
    kinds = [species.index(s) for s in symbols]
    k, w, kk, ww = mesh(n, q)
    common = dict(bands=bands, stress=False, functional=functional, smearing=smearing, sigma=sigma,
                  density_cutoff=density * cutoff)  # fmt: skip
    if magmoms is not None:
        common["magmoms"] = magmoms
    ground = scf.run(cell, positions, kinds, pps, cutoff, kgrid=(n, n, n), symmetry=False,
                     energy_tolerance=1e-12, density_tolerance=1e-14, **common)  # fmt: skip
    assert ground["converged"]
    # a few bands more than the response takes, which need not converge
    r = scf.run(cell, positions, kinds, pps, cutoff, kpoints=kk, weights=ww, max_iterations=1,
                davidson_iterations=300, start_density=ground["density"],
                start_becsum=ground.get("becsum"), first_tolerance=1e-11, first_held=bands,
                phonon={"q": q, "tolerance": tolerance, "batch": batch}, state=state,
                **{**common, "bands": bands + 4})  # fmt: skip
    assert r["phonon_converged"] and int(r["unconverged"][0]) == 0
    assert r["phonon_residual"] < tolerance
    reference = dict(cell=cell, positions=positions, symbols=symbols, files=files, cutoff=cutoff,
                     kpoints=k, weights=w, smearing=smearing, sigma=sigma, magmoms=magmoms,
                     extra=f"nbnd = {bands}, ecutrho = {2 * density * cutoff}"
                     + (", input_dft = 'sla+pw'" if functional == "lda_pw" else ""))  # fmt: skip
    return r, reference


def ph(reference, q, **settings):
    """ph.x's dynamical matrix at q, hartree / bohr^2."""
    qe = espresso.run(**reference, conv_thr=1e-14, threads=8, phonon="tr2_ph = 1e-17", phonon_q=q,
                      **settings)  # fmt: skip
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
    wave vector and the matrix is real, as the changes hold the plane waves
    of |q + G| within the cutoff, which q + G and -q + G fill alike."""
    r, reference = response("sic", q)
    d = r["dynamical"]
    if not np.any(np.mod(2 * np.asarray(q), 1.0)):
        assert np.abs(d.imag).max() < 1e-7
    np.testing.assert_allclose(d, ph(reference, q), atol=2e-6)


@pytest.mark.parametrize(
    "name, functional, q",
    [("si", "pbe_pw", (0.25, -0.5, 0.125)), ("si", "lda_pw", (0.0, 0.0, 0.0)),
     ("al", "pbe_pw", (0.0, 0.0, 0.0)), ("al", "pbe_pw", (0.25, 0.0, -0.125))],
)  # fmt: skip
def test_two_spins_without_moments(name, functional, q):
    """Two spins that hold the same electrons: the matrix without spin, of an
    insulator and of a metal, whose Fermi level shifts at Gamma for both."""
    settings = {} if name == "si" else dict(n=3, smearing="marzari-vanderbilt", sigma=0.02)  # fmt: skip
    one = response(name, q, functional=functional, **settings)[0]["dynamical"]
    two = response(name, q, functional=functional, magmoms=[0.0, 0.0], **settings)[0]["dynamical"]  # fmt: skip
    np.testing.assert_allclose(two, one, atol=2e-8)


@pytest.mark.parametrize(
    "name, n, smearing, functional, q",
    [("fe2", 2, "marzari-vanderbilt", "pbe_pw", (0.0, 0.0, 0.0)),
     ("fe", 3, "methfessel-paxton", "lda_pw", (1 / 3, 0.0, -1 / 3)),
     ("ni", 3, "fermi-dirac", "lda_pw", (1 / 3, 0.0, -1 / 3))],
)  # fmt: skip
def test_magnetic_metals_against_ph(name, n, smearing, functional, q):
    """Two spins with a moment, each in its own potential: two atoms of bcc
    iron off their sites at Gamma, where the Fermi level of both spins
    shifts, with PBE and the core charge; one atom of iron and of fcc nickel
    at a general wave vector with LDA. (With PBE the kernels of the
    gradients of the two programs part, by 1e-6 to 3e-6 for atoms off their
    sites; for one atom on its site, where the gradient of the density
    vanishes at grid points, by 3e-5 for iron and 2e-3 of 0.6 for nickel at
    this wave vector: test_one_atom_on_its_site_against_the_energy.) The one
    atom at 45 hartree, where the plane waves that ph.x leaves out at q no
    longer count (2e-3 for iron and 0.04 for nickel at 18); ph.x of iron with
    the symmetry of the crystal, for its time, of nickel without: with it
    ph.x is 3.9e-6 from itself, and MDAPY is within 2e-7 of the forces of
    pw.x with the atoms displaced (on a density grid of 54, which their cells
    take)."""
    sigma = 0.01 if smearing == "fermi-dirac" else 0.02
    r, reference = response(name, q, n=n, functional=functional, smearing=smearing, sigma=sigma,
                            magmoms=MOMENTS[name], cutoff=None if name == "fe2" else 45.0)  # fmt: skip
    assert abs(r["magnetization"]) > 0.3 * len(MOMENTS[name])
    d = r["dynamical"]
    assert np.abs(d - d.conj().T).max() < 2e-8
    expected = ph(reference, q, beta=0.3, maxstep=300, symmetric=name == "fe")
    assert np.abs(expected).max() > 0.05
    np.testing.assert_allclose(d, expected, atol=5e-6 if name == "fe2" else 3e-6)
    if name == "fe2":
        # a translation of the crystal costs nothing but what the grid of
        # exchange and correlation leaves at this cutoff, as for ph.x
        sums = [np.abs(m.reshape(2, 3, 2, 3).sum(axis=2)).max() for m in (d, expected)]
        assert sums[0] < 5e-3 and abs(sums[0] - sums[1]) < 1e-5


@pytest.mark.parametrize("q", [(0.0, 0.0, 0.0), (1 / 3, 0.0, 1 / 3)])
def test_an_antiferromagnetic_insulator_against_ph(q):
    """Two spins with opposite moments and a gap: hydrogen far apart, one
    electron of each spin on its own atom. With full and empty bands, the
    same with a smearing far narrower than the gap, and ph.x with that."""
    r, _ = response("h2", q, n=3, magmoms=MOMENTS["h2"])
    assert abs(r["magnetization"]) < 1e-8 and r["absolute_magnetization"] > 1.0
    smeared, reference = response("h2", q, n=3, smearing="gaussian", sigma=0.005, magmoms=MOMENTS["h2"])  # fmt: skip
    d = r["dynamical"]
    np.testing.assert_allclose(d, smeared["dynamical"], atol=1e-10)
    expected = ph(reference, q)
    assert np.abs(expected).max() > 0.01
    # PBE: the kernels of the gradients of the two programs part (3e-7 with LDA)
    np.testing.assert_allclose(d, expected, atol=3e-6)


@pytest.mark.parametrize(
    "name, functional, smearing, magnetic",
    [("fe", "pbe_pw", "marzari-vanderbilt", True),
     ("ni", "pbe_pw", "gaussian", True),
     ("fe", "pbesol", "marzari-vanderbilt", True),
     ("fe", "pbesol", "marzari-vanderbilt", False)],
)  # fmt: skip
def test_one_atom_on_its_site_against_the_energy(name, functional, smearing, magnetic):
    """A crystal of one atom on its site of symmetry at Gamma: its matrix is
    what the grid of exchange and correlation leaves of a translation, the
    second derivative of the energy as the atom moves against the grid,
    here from two displacements extrapolated. The gradient of the density
    vanishes at grid points of high symmetry, where the functionals drop
    their gradient corrections and the kernel must not (PBE without
    polarization does not tell: its two corrections cancel there)."""
    cell, positions, symbols, cutoff, bands = crystal(name)
    pps = [read_upf(espresso.pseudo(f"{symbols[0]}_std.upf"))]
    moments = MOMENTS[name] if magnetic else None
    extra = {} if moments is None else {"magmoms": moments}

    def energy(h):
        moved = positions + np.array([h, 0.0, 0.0]) @ np.linalg.inv(cell)
        ground = scf.run(cell, moved, [0], pps, cutoff, kgrid=(3, 3, 3), symmetry=False,
                         energy_tolerance=1e-13, density_tolerance=1e-15, bands=bands, stress=False,
                         functional=functional, smearing=smearing, sigma=0.02, **extra)  # fmt: skip
        assert ground["converged"]
        return ground["energy"]

    zero = energy(0.0)
    near, far = ((energy(h) + energy(-h) - 2 * zero) / h**2 for h in (0.0025, 0.005))
    expected = near + (near - far) / 3
    r, _ = response(name, (0.0, 0.0, 0.0), n=3, functional=functional, smearing=smearing,
                    sigma=0.02, magmoms=moments)  # fmt: skip
    d = r["dynamical"]
    assert abs(expected) > 1e-3
    np.testing.assert_allclose(d, expected * np.eye(3), atol=1.5e-6)


@pytest.mark.parametrize(
    "name, n, functional, smearing, q, cutoff, density",
    [("si", 2, "pbe_pw", "fixed", (0.0, 0.0, 0.0), 12.5, 4.0),
     ("si", 2, "lda_pw", "fixed", (0.25, -0.5, 0.125), 30.0, 8.0),
     ("si", 2, "pbe_pw", "fixed", (0.25, -0.5, 0.125), 12.5, 24.0),
     ("al", 3, "pbe_pw", "marzari-vanderbilt", (0.0, 0.0, 0.0), 12.5, 6.0),
     ("al", 3, "pbe_pw", "fermi-dirac", (0.25, 0.0, -0.125), 12.5, 8.0),
     ("al", 3, "pbe_pw", "methfessel-paxton", (1 / 3, 0.0, -1 / 3), 12.5, 8.0)],
)  # fmt: skip
def test_ultrasoft_against_ph(name, n, functional, smearing, q, cutoff, density):
    """Ultrasoft pseudopotentials: the overlap in the equations of the
    changed bands and the part of them that keeps the bands orthonormal, the
    augmentation of the changed density at q + G and its change with the
    bands fixed, the change of the strengths of the projectors with the
    potential; an insulator and a metal (at Gamma the local density of states
    with its augmentation), at wave vectors that the mesh holds and that it
    does not (where the two orders of a pair of bands of k and k + q are
    taken as ph.x takes them), on one grid and with the bands on a smooth
    grid of their own. Off Gamma the density to a cutoff where the plane
    waves that ph.x leaves out no longer count; with PBE they still do at 24
    times that of the bands, by some 5e-6, hence 1e-5 (the forces of pw.x
    itself on displaced atoms are MDAPY's matrix to 1e-6 at any cutoff)."""
    sigma = 0.0 if smearing == "fixed" else 0.01 if smearing == "fermi-dirac" else 0.02
    r, reference = response(name, q, n=n, functional=functional, smearing=smearing, sigma=sigma,
                            ultrasoft=True, density=density, cutoff=cutoff)  # fmt: skip
    d = r["dynamical"]
    assert np.abs(d - d.conj().T).max() < 1e-8
    expected = ph(reference, q)
    assert np.abs(expected).max() > 0.02
    np.testing.assert_allclose(d, expected, atol=1e-5 if density == 24.0 else 3e-6)


def test_a_smooth_grid_of_the_bands_against_ph():
    """Norm-conserving with the density on a finer grid than the bands: the
    changes of the potential reach the bands through the smooth sphere, and
    the changed density of the bands the dense grid."""
    q = (0.25, -0.5, 0.125)
    r, reference = response("si", q, density=6.0)
    assert tuple(r["smooth_grid"]) != tuple(r["grid"])
    expected = ph(reference, q)
    np.testing.assert_allclose(r["dynamical"], expected, atol=3e-6)


def test_ultrasoft_iron_against_the_energy():
    """Ultrasoft with two spins, the strengths of the projectors of each
    spin from its own potential: one atom of ferromagnetic iron on its site
    at Gamma, against the second difference of MDAPY's own energy as the atom
    moves against the grid (which the augmentation charges make three times
    stiffer than with the norm-conserving pseudopotential)."""
    cell, positions, symbols, _, bands = crystal("fe")
    cutoff = ULTRASOFT_CUTOFF["fe"]
    pps = [read_upf(espresso.pseudo(ULTRASOFT["Fe"]))]

    def energy(h):
        moved = positions + np.array([h, 0.0, 0.0]) @ np.linalg.inv(cell)
        ground = scf.run(cell, moved, [0], pps, cutoff, density_cutoff=4 * cutoff, kgrid=(3, 3, 3),
                         symmetry=False, energy_tolerance=1e-12, density_tolerance=1e-14, bands=bands,
                         stress=False, functional="pbe_pw", smearing="marzari-vanderbilt", sigma=0.02,
                         magmoms=MOMENTS["fe"])  # fmt: skip
        assert ground["converged"]
        return ground["energy"]

    zero = energy(0.0)
    near, far = ((energy(h) + energy(-h) - 2 * zero) / h**2 for h in (0.0025, 0.005))
    expected = near + (near - far) / 3
    r, _ = response("fe", (0.0, 0.0, 0.0), n=3, smearing="marzari-vanderbilt", sigma=0.02,
                    magmoms=MOMENTS["fe"], ultrasoft=True)  # fmt: skip
    assert abs(r["magnetization"]) > 1.0 and abs(expected) > 5e-3
    np.testing.assert_allclose(r["dynamical"], expected * np.eye(3), atol=1e-6)


@pytest.mark.parametrize(
    "name, n, functional, smearing, q, cutoff, density, off",
    [("si", 2, "lda_pw", "fixed", (0.0, 0.0, 0.0), 12.5, 4.0, 3e-6),
     ("si", 2, "pbe_pw", "fixed", (0.0, 0.0, 0.0), 12.5, 8.0, 3e-6),
     ("si", 2, "lda_pw", "fixed", (0.25, -0.5, 0.125), 30.0, 8.0, 3e-6),
     ("si", 2, "pbe_pw", "fixed", (0.25, -0.5, 0.125), 12.5, 24.0, 1e-5),
     ("al", 3, "pbe_pw", "marzari-vanderbilt", (1 / 3, 0.0, -1 / 3), 12.5, 8.0, 3e-6),
     ("fe", 3, "lda_pw", "marzari-vanderbilt", (1 / 3, 0.0, -1 / 3), 20.0, 16.0, 2e-5)],
)  # fmt: skip
def test_paw_against_ph(name, n, functional, smearing, q, cutoff, density, off):
    """PAW datasets: what ultrasoft pseudopotentials take, the one-center
    strengths in those of the projectors, and their change with the
    occupations of the pairs of projectors, which change with the bands,
    with the projectors of the atom moved and with the Fermi level; an
    insulator and a metal, on one grid and with the bands on a smooth one,
    and one atom of iron with two spins and LDA. Off Gamma as with ultrasoft
    pseudopotentials: what ph.x leaves out counts for silicon with PBE by some
    5e-6 at 24 times the cutoff of the bands, for iron by 2e-5 at 16."""
    sigma = 0.0 if smearing == "fixed" else 0.02
    moments = MOMENTS[name] if name == "fe" else None
    r, reference = response(name, q, n=n, functional=functional, smearing=smearing, sigma=sigma,
                            ultrasoft="paw", density=density, cutoff=cutoff, magmoms=moments)  # fmt: skip
    d = r["dynamical"]
    assert np.abs(d - d.conj().T).max() < 1e-8
    # the second derivative of the one-center energy: symmetric, with a
    # gradient correction but for what the divergence of its flux leaves
    assert (
        0.0
        < r["phonon_one_center_asymmetry"]
        < (1e-6 if functional == "lda_pw" else 5e-6)
    )
    expected = ph(reference, q, **({"beta": 0.3, "maxstep": 300} if moments else {}))
    assert np.abs(expected).max() > 0.02
    np.testing.assert_allclose(d, expected, atol=off)


def test_paw_iron_against_its_forces():
    """PAW with two spins and a gradient correction: one atom of
    ferromagnetic iron on its site at Gamma, against the central differences
    of MDAPY's own force on it (with the mean that the field takes off) as
    it moves against the grid, along x and along z. The forces decide here,
    not the energy: the one-center terms of a gradient correction are
    integrated over directions about the z axis, and where the pseudo-density
    of the minority spin of this dataset passes through zero near the nucleus
    the gradient correction ends on a surface that those directions resolve
    poorly, so that the forces along x and y are not the slope of the energy
    to the last digit (along z they are): the second difference of the
    energy is 0.0039168 along the three axes, the slope of the forces that
    along z and 0.0038879 along x and y, and the matrix follows the forces
    (ultrasoft iron, and PAW iron without spin or with LDA, are cubic to
    3e-7)."""
    cell, positions, symbols, _, bands = crystal("fe")
    cutoff = ULTRASOFT_CUTOFF["fe"]
    pps = [read_upf(espresso.pseudo(ULTRASOFT["Fe"].replace("rrkjus", "kjpaw")))]

    def force(h, axis):
        moved = positions + h * np.eye(3)[axis] @ np.linalg.inv(cell)
        ground = scf.run(cell, moved, [0], pps, cutoff, density_cutoff=4 * cutoff, kgrid=(3, 3, 3),
                         symmetry=False, energy_tolerance=1e-12, density_tolerance=1e-14, bands=bands,
                         stress=False, functional="pbe_pw", smearing="marzari-vanderbilt", sigma=0.02,
                         magmoms=MOMENTS["fe"])  # fmt: skip
        assert ground["converged"]
        return (np.asarray(ground["forces"]) + np.asarray(ground["net_force"]))[0, axis]

    r, _ = response("fe", (0.0, 0.0, 0.0), n=3, smearing="marzari-vanderbilt", sigma=0.02,
                    magmoms=MOMENTS["fe"], ultrasoft="paw")  # fmt: skip
    d = r["dynamical"]
    assert abs(r["magnetization"]) > 1.0
    assert 1e-5 < r["phonon_one_center_asymmetry"] < 1e-4
    assert np.abs(d - np.diag(np.diag(d))).max() < 1e-8
    for axis in (0, 2):
        near, far = (
            -(force(h, axis) - force(-h, axis)) / (2 * h) for h in (0.0025, 0.005)
        )
        expected = near + (near - far) / 3
        assert abs(expected) > 2e-3
        assert d[axis, axis].real == pytest.approx(expected, abs=2e-6)


@pytest.mark.parametrize(
    "ultrasoft, density, off", [(False, 4.0, 3e-7), (True, 8.0, 1e-6), ("paw", 8.0, 1e-6)]
)  # fmt: skip
def test_silicon_against_a_frozen_wave(ultrasoft, density, off):
    """Against MDAPY's own forces: the atoms of one kind displaced by
    cos(q.R) in the supercell of 2 x 2 x 1 cells that holds q = (1/2, 1/2, 0),
    the central differences of the forces on the atoms of its first cell,
    of two sizes and extrapolated, are a column of the dynamical matrix;
    norm-conserving, ultrasoft and PAW, with PBE, at cutoffs where ph.x, which
    cuts the changes at |G|, is off by 2e-5 with augmentation."""
    q = np.array([0.5, 0.5, 0.0])
    r, reference = response("si", q, ultrasoft=ultrasoft, density=density)
    d = r["dynamical"]
    assert np.abs(d.imag).max() < 1e-7  # q and -q are one wave vector
    cell, positions, cutoff = (
        reference["cell"],
        reference["positions"],
        reference["cutoff"],
    )
    pps = [read_upf(reference["files"]["Si"])]
    primitive = scf.run(cell, positions, [0, 0], pps, cutoff, kgrid=(2, 2, 2), symmetry=False,
                        density_cutoff=density * cutoff, bands=8, stress=False, energy_tolerance=1e-12, density_tolerance=1e-14)  # fmt: skip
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
                        density_cutoff=density * cutoff,
                        energy_tolerance=1e-13, density_tolerance=1e-15)  # fmt: skip
        assert found["converged"]
        return np.asarray(found["forces"])[:2].ravel()

    h = 0.01
    near = -(forces(h) - forces(-h)) / (2 * h)
    far = -(forces(2 * h) - forces(-2 * h)) / (4 * h)
    expected = (4 * near - far) / 3
    assert np.abs(expected).max() > 0.1
    np.testing.assert_allclose(d.real[:, column], expected, atol=off)


@pytest.mark.parametrize(
    "name, kind, counts, offset",
    [("si", "", (3, 2, 2), (0.0, 0.0, 0.0)),
     ("si", "rrkjus", (3, 2, 2), (0.0, 0.0, 0.0)),
     ("si", "rrkjus", (2, 2, 3), (0.5, 0.5, 0.5)),
     ("si", "kjpaw", (3, 2, 1), (0.0, 0.5, 0.0)),
     ("al", "rrkjus", (3, 2, 2), (0.0, 0.0, 0.0)),
     ("fe2", "rrkjus", (1, 2, 3), (0.0, 0.0, 0.0)),
     ("fe2", "rrkjus", (2, 3, 2), (0.5, 0.0, 0.5)),
     ("fe2", "kjpaw", (3, 2, 2), (0.0, 0.0, 0.0))],
)  # fmt: skip
def test_opposite_wave_vectors_at_gamma(name, kind, counts, offset):
    """At q = 0 one of k and -k with the weight of both gives the matrix of
    the whole mesh: norm-conserving, ultrasoft and PAW, an insulator, a metal
    and two spins, the atoms off their sites; meshes with and without Gamma,
    of odd and even counts, some k on a face of the zone and so their own
    opposites. Both responses in the potential of one density."""
    cell, positions, symbols, cutoff, bands = crystal(name)
    file = f"{symbols[0]}_std.upf"
    if kind:
        cutoff = ULTRASOFT_CUTOFF[name]
        file = ULTRASOFT[symbols[0]].replace("rrkjus", kind)
    metal = name != "si"
    common = dict(density_cutoff=(8.0 if kind else 4.0) * cutoff, stress=False, functional="pbe_pw",
                  smearing="marzari-vanderbilt" if metal else "fixed", sigma=0.02 if metal else 0.0,
                  magmoms=MOMENTS.get(name))  # fmt: skip
    pps, kinds = [read_upf(espresso.pseudo(file))], [0, 0]
    half, whole = (
        _dft.monkhorst_pack(list(counts), list(offset), r) for r in (True, False)
    )
    k, w = np.asarray(half[0]), np.asarray(half[1])
    alone = np.abs(2 * k - np.rint(2 * k)).max(axis=1) < 1e-9
    assert len(whole[0]) == np.prod(counts) == 2 * len(k) - alone.sum()
    np.testing.assert_allclose(w * np.prod(counts), np.where(alone, 1.0, 2.0))
    ground = scf.run(cell, positions, kinds, pps, cutoff, kpoints=k, weights=w, symmetry=False, bands=bands,
                     energy_tolerance=1e-12, density_tolerance=1e-14, **common)  # fmt: skip
    assert ground["converged"]
    if name in MOMENTS:
        assert abs(ground["magnetization"]) > 2.0
    found = []
    for (points, weights), reversal in ((half, True), (whole, False)):
        r = scf.run(cell, positions, kinds, pps, cutoff, kpoints=np.asarray(points),
                    weights=np.asarray(weights), max_iterations=1, davidson_iterations=300,
                    start_density=ground["density"], start_becsum=ground.get("becsum"),
                    first_tolerance=1e-11, first_held=bands, bands=bands + 4,
                    phonon={"q": (0.0, 0.0, 0.0), "tolerance": 1e-11, "time_reversal": reversal},
                    **common)  # fmt: skip
        assert r["phonon_converged"] and int(r["unconverged"][0]) == 0
        found.append(r["dynamical"])
        if reversal:  # of the electrons; the sum of the ions rounds
            assert not r["dynamical_electrons"].imag.any()
    print(name, kind, counts, offset, "half - whole", np.abs(found[0] - found[1]).max(),
          "imaginary of the whole", np.abs(found[1].imag).max(), "of", np.abs(found[1]).max())  # fmt: skip
    assert np.abs(found[1]).max() > 0.02
    np.testing.assert_allclose(found[0], found[1], atol=1e-9)


@pytest.mark.parametrize("kind", ["", "rrkjus", "kjpaw"])
def test_the_change_of_the_moments_against_differences(kind):
    """dM_I / du of the moments of smooth spheres that move with their
    atoms, two atoms of iron off their sites: against central differences of
    the moments of the self-consistent fields of moved atoms, of two steps
    extrapolated to none; with norm-conserving, ultrasoft and PAW files. The
    part of the moving sphere alone is far above what the two part by."""
    cell, positions, symbols, cutoff, bands = crystal("fe2")
    file = f"{symbols[0]}_std.upf"
    if kind:
        cutoff = ULTRASOFT_CUTOFF["fe2"]
        file = ULTRASOFT["Fe"].replace("rrkjus", kind)
    pps, kinds = [read_upf(espresso.pseudo(file))], [0, 0]
    common = dict(density_cutoff=(8.0 if kind else 4.0) * cutoff, stress=False, functional="pbe_pw",
                  smearing="marzari-vanderbilt", sigma=0.02, magmoms=MOMENTS["fe2"])  # fmt: skip
    k, w = (np.asarray(x) for x in _dft.monkhorst_pack([1, 2, 3], [0.0] * 3, True))
    radii = np.full(2, 0.8 / 1.2 / BOHR)
    volume = abs(np.linalg.det(cell))

    def field(moved, start=None):
        started = (
            {}
            if start is None
            else dict(start_density=start["density"], start_becsum=start.get("becsum"))
        )
        r = scf.run(cell, moved, kinds, pps, cutoff, kpoints=k, weights=w, symmetry=False, bands=bands,
                    energy_tolerance=1e-12, density_tolerance=1e-14, max_iterations=200, **started, **common)  # fmt: skip
        assert r["converged"]
        return r

    def moments(r, moved):
        around = constraint.spheres(cell, r["grid"], moved, radii, "smooth")
        return constraint.moments(around, r["density"][0] - r["density"][1], volume)

    ground = field(positions)
    r = scf.run(cell, positions, kinds, pps, cutoff, kpoints=k, weights=w, max_iterations=1,
                davidson_iterations=300, start_density=ground["density"],
                start_becsum=ground.get("becsum"), first_tolerance=1e-11, first_held=bands,
                bands=bands + 4, phonon={"q": (0.0, 0.0, 0.0), "tolerance": 1e-11,
                                         "time_reversal": True, "radii": radii}, **common)  # fmt: skip
    assert r["phonon_converged"] and int(r["unconverged"][0]) == 0
    found = r["moment_response"]
    assert found.shape == (2, 6)
    around = constraint.spheres(cell, ground["grid"], positions, radii, "smooth")
    sphere = constraint.forces(around, ground["density"][0] - ground["density"][1], volume, np.ones(2))  # fmt: skip
    for atom, axis in ((0, 0), (1, 2)):
        slopes = []
        for h in (0.005, 0.01):
            ends = []
            for sign in (1, -1):
                moved = positions.copy()
                moved[atom] += sign * h * np.eye(3)[axis] @ np.linalg.inv(cell)
                ends.append(moments(field(moved, ground), moved))
            slopes.append((ends[0] - ends[1]) / (2 * h))
        expected = slopes[0] + (slopes[0] - slopes[1]) / 3
        ours = found[:, 3 * atom + axis]
        print(kind, atom, axis, "response", ours, "differences", expected, "the two steps part by",
              np.abs(slopes[0] - slopes[1]).max(), "of the sphere", sphere[atom, axis])  # fmt: skip
        assert np.abs(expected).max() > 0.01
        np.testing.assert_allclose(ours, expected, atol=1e-4)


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


def test_the_bands_kept_for_a_restart():
    """The response is made of the last bands, also when they are kept in a
    state for the next run."""
    state = _dft.State()
    kept = response("si", (0.0, 0.0, 0.0), functional="lda_pw", state=state)[0]
    plain = response("si", (0.0, 0.0, 0.0), functional="lda_pw")[0]
    assert len(state.bands(0, 0)[1]) == kept["bands"]
    np.testing.assert_allclose(kept["dynamical"], plain["dynamical"], atol=1e-9)


def one_spin(atoms, sign=1, q=(0.0, 0.0, 0.0), n=1, together=-1, paw=False):
    """The response of one or three hydrogen atoms in a box (the three in a
    triangle without symmetry, far enough apart that their electrons all have
    one spin), up or down as sign, and a function of the forces (with the
    mean that the field takes off) of other positions; with paw a PAW dataset,
    the density at 12 times the cutoff of the bands."""
    cell = np.diag([12.0, 12.4, 9.0])
    positions = np.array([[3.4, 3.6, 4.4], [8.1, 4.2, 4.7], [5.3, 8.3, 4.1]])[:atoms]
    file = (
        public.path("H.pbe-kjpaw_psl.1.0.0.UPF")
        if paw
        else espresso.pseudo("H_std.upf")
    )
    pps, cutoff = [read_upf(file)], 20.0
    common = dict(bands=atoms + 3, stress=False, functional="lda_pw", smearing="gaussian", sigma=0.002,
                  density_cutoff=(12 if paw else 4) * cutoff, magmoms=[float(sign)] * atoms)  # fmt: skip

    def field(x):
        r = scf.run(cell, x @ np.linalg.inv(cell), [0] * atoms, pps, cutoff, kgrid=(n, 1, 1), symmetry=False,
                    energy_tolerance=1e-10 if paw else 1e-12, density_tolerance=1e-11 if paw else 1e-14,
                    **common)  # fmt: skip
        assert r["converged"]
        assert r["magnetization"] == pytest.approx(sign * atoms, abs=1e-9)
        return r

    def forces(x):
        r = field(x)
        return np.asarray(r["forces"]) + np.asarray(r["net_force"])

    ground = field(positions)
    k, w = _dft.monkhorst_pack([n, 1, 1], [0.0, 0.0, 0.0], False)
    k, w = np.asarray(k), np.asarray(w)
    if np.any(q):
        k, w = np.concatenate([k, k + np.asarray(q)]), np.concatenate([w, 0 * w])
    r = scf.run(cell, positions @ np.linalg.inv(cell), [0] * atoms, pps, cutoff, kpoints=k, weights=w,
                max_iterations=1, davidson_iterations=300, start_density=ground["density"],
                start_becsum=ground.get("becsum"),
                first_tolerance=1e-11, first_held=atoms + 1,
                phonon={"q": q, "tolerance": 1e-11, "together": together}, **common)  # fmt: skip
    assert r["phonon_converged"] and int(r["unconverged"][0]) == 0
    assert abs(r["magnetization"]) == pytest.approx(atoms, abs=1e-9)
    return np.asarray(r["dynamical"]), positions, forces


@pytest.mark.parametrize("paw", [False, True])
@pytest.mark.parametrize("atoms", [1, 3])
def test_a_spin_without_electrons_against_the_forces(atoms, paw):
    """One hydrogen atom, and three with parallel spins: the other spin holds
    no electron. The matrix at Gamma against central differences of MDAPY's
    own forces; of one atom it is what the grid leaves of the sum rule. With
    norm-conserving pseudopotentials and with PAW."""
    d, positions, forces = one_spin(atoms, paw=paw)
    expected = np.zeros((3 * atoms, 3))
    for axis in range(3):
        slopes = []
        for h in (0.02, 0.04):
            there, back = positions.copy(), positions.copy()
            there[0, axis] += h
            back[0, axis] -= h
            slopes.append(-(forces(there) - forces(back)).ravel() / (2 * h))
        expected[:, axis] = slopes[0] + (slopes[0] - slopes[1]) / 3
    assert np.abs(d.imag).max() < 1e-9
    if atoms == 3:
        assert np.abs(expected).max() > 1e-3
    np.testing.assert_allclose(d.real[:, :3], expected, atol=1e-7)


@pytest.mark.parametrize("q", [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)])
def test_the_spin_without_electrons_may_be_either(q):
    """All spins up or all down, the wave vectors one after the other or
    several together: the same matrix, Hermitian."""
    up = one_spin(3, 1, q, n=2, together=1)[0]
    assert np.abs(up).max() > 1e-3
    np.testing.assert_allclose(up, up.conj().T, atol=1e-8)
    for sign, together in [(-1, 1), (1, 8)]:
        other = one_spin(3, sign, q, n=2, together=together)[0]
        np.testing.assert_allclose(other, up, atol=1e-8)


def test_what_it_refuses():
    cell, positions, symbols, cutoff, bands = crystal("si")
    pps = [read_upf(espresso.pseudo("Si_std.upf"))]
    k, w, kk, ww = mesh(2, (0.5, 0.0, 0.0))
    phonon = {"q": (0.5, 0.0, 0.0)}
    with pytest.raises(ValueError, match="phonon takes none of spinors"):
        scf.run(cell, positions, [0, 0], pps, cutoff, kpoints=kk, weights=ww,
                magmoms=[[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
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
    # one of k and -k is of the response at q = 0, and of no operations
    with pytest.raises(ValueError, match="with their opposites"):
        scf.run(cell, positions, [0, 0], pps, cutoff, kpoints=kk, weights=ww, bands=bands,
                max_iterations=1, phonon={**phonon, "time_reversal": True})  # fmt: skip
    one = (np.eye(3, dtype=int)[None], np.zeros((1, 3)), np.zeros(1, dtype=bool))
    with pytest.raises(ValueError, match="with their opposites"):
        scf.run(cell, positions, [0, 0], pps, cutoff, kpoints=k, weights=w, bands=bands, max_iterations=1,
                phonon={"q": (0.0, 0.0, 0.0), "operations": one, "time_reversal": True})  # fmt: skip
    # the moments of spheres are of two spins
    with pytest.raises(ValueError, match="radii of phonon"):
        scf.run(cell, positions, [0, 0], pps, cutoff, kpoints=k, weights=w, bands=bands, max_iterations=1,
                phonon={"q": (0.0, 0.0, 0.0), "radii": np.ones(2)})  # fmt: skip
    # ultrasoft pseudopotentials with operations
    soft = [read_upf(espresso.pseudo(ULTRASOFT["Si"]))]
    with pytest.raises(ValueError, match="operations with ultrasoft pseudopotentials"):
        scf.run(cell, positions, [0, 0], soft, cutoff, kpoints=kk, weights=ww,
                phonon={**phonon, "operations": one})  # fmt: skip
