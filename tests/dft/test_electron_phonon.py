# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The electron-phonon coupling by perturbation theory. The elements of the
first-order potentials against MDAPY's own levels of displaced crystals: a
wave frozen in a supercell parts two levels k and k + q that are one by the
symmetry, by twice the element, and at Gamma each level moves from the Fermi
level by its diagonal element; a translation couples no levels of one energy;
sums over degenerate bands that another start of the solver leaves alone. The
coupling of each phonon against Quantum ESPRESSO's ph.x 7.6 with the same
mesh and Gaussians. ElectronicStructure.electron_phonon of aluminium: with and
without the symmetry of the crystal, its sums, and what it refuses."""

import math
import re
import warnings

import numpy as np
import pytest

import mdapy
from mdapy.calculators import DFT
from mdapy.calculators._dft import scf
from mdapy.calculators._dft.upf import read_upf
from mdapy.errors import InvalidParameter
from mdapy.properties import _electron_phonon as coupling
from mdapy.properties.electronic import electronic_structure

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

HARTREE = 27.211386245988
BOHR = 0.529177210903
FCC = 0.5 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)
CUTOFF = 10.0
SETTINGS = dict(stress=False, functional="pbe_pw", smearing="marzari-vanderbilt", sigma=0.02,
                symmetry=False, gamma=False)  # fmt: skip
# two atoms of aluminium off their sites in a tetragonal cell
PAIR = 4.05 / BOHR * np.array([[0.5, 0.5, 0.0], [-0.5, 0.5, 0.0], [0.0, 0.0, 1.0]])
SITES = np.array([[0.0, 0.0, 0.0], [0.52, 0.47, 0.51]])


@pytest.fixture(scope="module")
def aluminium():
    return espresso.pseudo("Al_std.upf")


def mesh(counts):
    counts = np.asarray(counts)
    return np.indices(tuple(counts)).reshape(3, -1).T / counts


def ground(cell, positions, pp, counts, bands, **settings):
    r = scf.run(cell, positions, [0] * len(positions), [pp], CUTOFF, kgrid=counts, bands=bands,
                energy_tolerance=1e-13, density_tolerance=1e-15, **SETTINGS, **settings)  # fmt: skip
    assert r["converged"]
    return r


def at_density(cell, positions, pp, field, k, weights, bands, held, seed=1, **settings):
    """One pass at the density of a field: held bands converged of bands."""
    return scf.run(cell, positions, [0] * len(positions), [pp], CUTOFF, kpoints=k, weights=weights,
                   max_iterations=1, davidson_iterations=300, start_density=field["density"],
                   first_tolerance=1e-10, first_held=held, grid=field["density"].shape,
                   bands=bands, seed=seed, **SETTINGS, **settings)  # fmt: skip


def with_partners(k, q):
    """k, after them each k + q, and the weights."""
    w = np.full(len(k), 1.0 / len(k))
    if not np.any(q):
        return k, w
    return np.concatenate([k, k + q]), np.concatenate([w, 0 * w])


def respond(cell, positions, pp, field, counts, q, bands, held):
    k, w = with_partners(mesh(counts), q)
    r = at_density(cell, positions, pp, field, k, w, bands, held,
                   phonon={"q": q, "tolerance": 1e-11, "keep": True})  # fmt: skip
    assert r["phonon_converged"]
    return r


def elements(cell, positions, pp, field, k, q, potential, bands, held, seed=1):
    """<k+q m|dV^p|k n> (K, 3 N, n, m) and the levels (K or 2 K, bands)."""
    kk, w = with_partners(np.atleast_2d(k), q)
    r = at_density(cell, positions, pp, field, kk, w, bands, held, seed=seed,
                   phonon={"q": q, "screened": potential})  # fmt: skip
    assert "dynamical" not in r
    return r["phonon_elements"][0], np.asarray(r["eigenvalues"])


def test_frozen_wave_parts_the_levels(aluminium):
    """q = L of fcc aluminium, half its first reciprocal vector: in the cell
    of two atoms that move by u and -u the levels of k and k + q, equal on a
    twofold axis through -q / 2, part by 2 u |<k + q|dV|k>|."""
    pp = read_upf(aluminium)
    cell = 4.05 / BOHR * FCC
    q, counts = np.array([0.5, 0.0, 0.0]), (4, 4, 4)
    field = ground(cell, np.zeros((1, 3)), pp, counts, 8, grid=(20, 20, 20))
    potential = respond(cell, np.zeros((1, 3)), pp, field, counts, q, 12, 8)[
        "phonon_potential"
    ]
    assert potential.shape == (3, 1, 20, 20, 20)
    reciprocal = 2 * np.pi * np.linalg.inv(cell).T
    axes = np.array([[1, -1, 0], [1, 0, -1], [0, 1, -1], [1, 1, 0], [1, 0, 1], [0, 1, 1.0]])  # fmt: skip
    axis = axes[np.abs(axes @ (q @ reciprocal)) < 1e-9][0] * 2 * np.pi * BOHR / 4.05
    k = np.array([-q / 2 + x * axis @ np.linalg.inv(reciprocal) for x in (0.1, 0.23)])
    d, levels = elements(cell, np.zeros((1, 3)), pp, field, k, q, potential, 12, 6)
    np.testing.assert_allclose(levels[:2, :3], levels[2:, :3], atol=1e-8)
    big = np.diag([2, 1, 1]) @ cell
    for direction in (0, 1):
        parted = []
        for u in (0.01, 0.02):
            move = np.zeros((2, 3))
            move[0, direction], move[1, direction] = u, -u
            sites = np.array([[0, 0, 0], [0.5, 0, 0]]) + move @ np.linalg.inv(big)
            frozen = ground(big, sites, pp, (2, 4, 4), 16, grid=(40, 20, 20))
            r = at_density(
                big, sites, pp, frozen, k * [2, 1, 1], np.full(2, 0.5), 20, 14
            )
            nearest = np.abs(r["eigenvalues"][:, None, :] - levels[:2, :3, None]).argsort(axis=2)[..., :2]  # fmt: skip
            pair = np.take_along_axis(r["eigenvalues"][:, None, :], nearest, axis=2)
            parted.append(np.abs(pair[..., 1] - pair[..., 0]) / (2 * u))
        limit = (4 * parted[0] - parted[1]) / 3  # u -> 0
        ours = np.abs(np.einsum("knn->kn", d[:, direction, :3, :3]))
        assert ours.max() > 0.05
        np.testing.assert_allclose(ours, limit, atol=1e-6)


@pytest.fixture(scope="module")
def pair(aluminium):
    """Two atoms off their sites and the change of the potential at Gamma."""
    pp = read_upf(aluminium)
    field = ground(PAIR, SITES, pp, (4, 4, 3), 12)
    r = respond(PAIR, SITES, pp, field, (4, 4, 3), np.zeros(3), 16, 12)
    return pp, field, r["phonon_potential"]


def test_levels_follow_the_diagonal_elements(pair):
    pp, field, potential = pair
    k = np.array([[0.13, 0.21, 0.07], [0.33, -0.18, 0.29]])
    d, levels = elements(PAIR, SITES, pp, field, k, np.zeros(3), potential, 16, 8)
    for p in (1, 5):
        slope = 0.0
        for steps, weight in ((1, 2 / 3), (-1, -2 / 3), (2, -1 / 12), (-2, 1 / 12)):
            move = np.zeros((2, 3))
            move[p // 3, p % 3] = 0.01 * steps
            sites = SITES + move @ np.linalg.inv(PAIR)
            moved = ground(PAIR, sites, pp, (4, 4, 3), 12, grid=field["density"].shape)
            r = at_density(PAIR, sites, pp, moved, k, np.full(2, 0.5), 16, 8)
            slope = slope + weight / 0.01 * (r["eigenvalues"][:, :6] - moved["fermi"])
        ours = np.einsum("knn->kn", d[:, p, :6, :6])
        assert np.abs(ours).max() > 1e-3
        np.testing.assert_allclose(ours, slope, atol=1e-7)
    # a translation of the crystal: <m|[grad, H]|n>, nothing between a level and itself
    whole = d[:, :3] + d[:, 3:]
    assert (
        np.abs(np.einsum("kpnn->kpn", whole)).max() < 1e-6 < 1e-2 < np.abs(whole).max()
    )
    apart = levels[:, :8, None] - levels[:, None, :8]
    momentum = whole / np.where(np.abs(apart) < 1e-6, 1.0, apart)[:, None]
    np.testing.assert_allclose(
        momentum, -momentum.conj().transpose(0, 1, 3, 2), atol=1e-5
    )


def test_degenerate_bands_and_the_start(aluminium):
    """The bands of another start of the solver: other phases and, of the
    threefold level at Gamma, another basis; the squares summed over the level
    are the same, the single elements are not."""
    pp = read_upf(aluminium)
    cell = 4.05 / BOHR * FCC
    q, counts = np.array([0.25, 0.25, 0.0]), (4, 4, 4)
    field = ground(cell, np.zeros((1, 3)), pp, counts, 8)
    potential = respond(cell, np.zeros((1, 3)), pp, field, counts, q, 12, 8)["phonon_potential"]  # fmt: skip
    k = np.zeros((1, 3))
    found = [
        elements(cell, np.zeros((1, 3)), pp, field, k, q, potential, 14, 8, seed=s)
        for s in (1, 7)
    ]
    levels = found[0][1][0, :8]
    sets = np.cumsum(np.concatenate([[0], np.diff(levels) > 1e-5]))
    assert np.bincount(sets).max() > 1 and levels[7] < found[0][1][0, 8] - 1e-5
    # of k + q the bands below the last gap
    whole = np.flatnonzero(np.diff(found[0][1][1, :9]) > 1e-5)[-1] + 1
    assert whole >= 4
    alone, summed = [], []
    for d, _ in found:
        d = d[..., :whole]
        products = np.einsum("pnm,rnm->prn", d[0].conj(), d[0])
        alone.append(products)
        summed.append(np.stack([products[..., sets == s].sum(-1) for s in range(sets[-1] + 1)]))  # fmt: skip
    assert np.abs(alone[0] - alone[1]).max() > 1e-6
    np.testing.assert_allclose(summed[0], summed[1], atol=1e-8)


@pytest.mark.parametrize("q", [(1 / 3, 0.0, 0.0), (1 / 3, 1 / 3, 0.0)])
def test_modes_against_ph(aluminium, q):
    """The couplings of the six phonons of a wave vector of the two atoms
    with the double Gaussians of ph.x on the mesh of the field, its Fermi
    levels and densities of states."""
    pp, counts = read_upf(aluminium), (6, 6, 6)
    q = np.array(q)
    field = ground(PAIR, SITES, pp, counts, 12)
    r = respond(PAIR, SITES, pp, field, counts, q, 16, 12)
    k = mesh(counts)
    d, levels = elements(PAIR, SITES, pp, field, k, q, r["phonon_potential"], 16, 12)
    text = espresso.run(PAIR, SITES, ["Al", "Al"], {"Al": aluminium}, CUTOFF, k, np.full(len(k), 1 / len(k)),
                        smearing="marzari-vanderbilt", sigma=0.02, conv_thr=1e-13, threads=1, phonon_q=q,
                        extra="nbnd = 14,",
                        phonon="fildvscf = 'dv', tr2_ph = 1e-17, electron_phonon = 'simple', el_ph_sigma = 0.02, "
                        "el_ph_nsigma = 4")["ph"]  # fmt: skip
    parts = text.split("Gaussian Broadening:")[1:]
    assert len(parts) == 4
    scale = HARTREE / BOHR
    for part in parts:
        sigma = float(part.split()[0]) * 0.5 * HARTREE
        density, fermi = (float(x) for x in re.search(r"DOS =\s*(\S+) .*Ef=\s*(\S+) eV", part).groups())  # fmt: skip
        theirs = np.array([[float(x) for x in m] for m in re.findall(
            r"lambda\(\s*\d+\)=\s*(\S+)\s+gamma=\s*(\S+) GHz", part)])  # fmt: skip
        first = levels[: len(k), :12] * HARTREE - fermi
        second = levels[len(k) :, :12] * HARTREE - fermi
        # of these levels, as Methfessel and Paxton's first order holds six
        # electrons and counts their states; the double delta is of Gaussians
        x = -first / sigma
        gauss = np.exp(-(x**2)) / np.sqrt(np.pi)
        held = 0.5 + 0.5 * np.vectorize(math.erf)(x) + 0.5 * x * gauss
        np.testing.assert_allclose(2 * held.sum() / len(k), 6.0, atol=1e-4)
        states = ((1.5 - x**2) * gauss).sum() / (sigma * len(k))
        np.testing.assert_allclose(states, density / (0.5 * HARTREE), rtol=1e-4)
        still = np.zeros((*first.shape, 3))
        w = coupling.fermi_tensor(first, second, d * scale, *coupling.widths(still, still, sigma))  # fmt: skip
        # ph.x's masses of 1 amu
        f, ours = coupling.mode_couplings(w, r["dynamical"] * HARTREE / BOHR**2, np.ones(2), states)  # fmt: skip
        assert ours.max() > 0.05
        np.testing.assert_allclose(ours, theirs[:, 0], atol=1e-4 + 2e-4 * ours.max())


def crystal():
    cell = 4.05 * FCC
    return mdapy.System(np.zeros((1, 3)), mdapy.Box(cell), elements=["Al"])


@pytest.fixture(scope="module")
def coupled(aluminium):
    dft = DFT(8 * HARTREE, kpoints=(6, 6, 6), smearing="marzari-vanderbilt", sigma=0.3,
              pseudopotentials={"Al": aluminium}, tolerance=1e-10)  # fmt: skip
    structure = electronic_structure(crystal(), dft)
    return structure, structure.electron_phonon(2, mesh=10, temperature=3000.0)


def test_aluminium(coupled):
    structure, r = coupled
    assert r.wave_vectors.shape == (8, 3) and r.frequencies.shape == (8, 3)
    np.testing.assert_allclose(
        r.frequencies[1:],
        structure.phonons(2).frequencies(r.wave_vectors)[1:],
        atol=5e-3,
    )
    # the three translations at Gamma couple nothing
    assert (r.mode_couplings[0] == 0).all() and (r.mode_couplings[1:] > 0).all()
    assert 0.2 < r.coupling_constant < 0.8
    # the moment from the modes and from the trace, which needs no phonon
    omega = 2 * np.pi * r.frequencies * coupling._HBAR * 1e12
    moment = (r.mode_couplings * omega**2).sum(axis=1).mean() * 1e6
    np.testing.assert_allclose(moment, r.coupling_moment, rtol=2e-3)
    # G at low temperature is Allen's constant
    g = r.coupling([300.0, 3000.0])
    assert 4e17 < g[0] < 7e17
    rate = np.pi * 8.617333262e-5 * r.coupling_moment * 1e-6 / coupling._HBAR
    allen = rate * r.fermi_density / r.volume * 1.602176634e11
    np.testing.assert_allclose(g[0], allen, rtol=0.02)
    with pytest.raises(InvalidParameter, match="higher temperature"):
        r.coupling(20000.0)


def test_without_symmetry(coupled):
    """Every wave vector up to time reversal solved, each on a mesh of its
    own: the stars agree within the error of the mesh, the frequencies much
    better."""
    structure, r = coupled
    whole = structure.electron_phonon(2, mesh=10, temperature=3000.0, symmetry=False)
    np.testing.assert_allclose(whole.frequencies, r.frequencies, atol=5e-3)
    np.testing.assert_allclose(whole.coupling_moment, r.coupling_moment, rtol=0.1)
    np.testing.assert_allclose(whole.mode_couplings, r.mode_couplings, atol=0.25 * r.mode_couplings.max())  # fmt: skip


def test_refusals(aluminium, coupled, monkeypatch):
    structure, _ = coupled
    for given in ({"temperature": 0.0}, {"sigma": -1.0}, {"mesh": 0}):
        with pytest.raises(InvalidParameter):
            structure.electron_phonon(2, **given)
    with (
        pytest.warns(UserWarning, match="not a multiple"),
        pytest.raises(InvalidParameter),
    ):
        structure.electron_phonon(4, mesh=0)  # stops after the warning
    settings = dict(kpoints=(2, 2, 2), pseudopotentials={"Al": aluminium})
    magnet = DFT(8 * HARTREE, smearing="gaussian", sigma=0.3, magmoms=[0.1], **settings)
    with warnings.catch_warnings():  # the moment of aluminium is gone
        warnings.simplefilter("ignore")
        magnetic = electronic_structure(crystal(), magnet)
    with pytest.raises(InvalidParameter, match="does not take magmoms"):
        magnetic.electron_phonon(2)
    insulating = DFT(8 * HARTREE, smearing="fixed", **settings)
    monkeypatch.setattr(structure, "_ElectronicStructure__calculator", insulating)
    with pytest.raises(InvalidParameter, match="metal"):
        structure.electron_phonon(2)
