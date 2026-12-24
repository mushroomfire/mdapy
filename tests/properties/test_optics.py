# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The dielectric function of independent electrons without the DFT, on bands
of local empirical pseudopotentials in plane waves, whose velocity is k + G:
the relation of Kramers and Kronig against a closed form, the surfaces in
tetrahedra against the moments of a simplex, the plasma frequency of free
electrons, the sum of all transitions of a crystal against its number of
electrons, the static limit against the plain sum, the symmetry, degenerate
bands turned among themselves, the scissors, the temperature of the
electrons, and what is refused."""

import itertools
import math
import types

import numpy as np
import pytest

import mdapy
from mdapy import units
from mdapy.calculators import DFT
from mdapy.calculators._dft import loader, symmetry
from mdapy.errors import CalculationFailed, InvalidParameter
from mdapy.properties import _electronic, _optics
from mdapy.properties._hot_electrons import _Short
from mdapy.properties._phonons import _mesh, _tetrahedra, _tetrahedron_density
from mdapy.properties.electronic import electronic_structure

HARTREE = 27.211386245981  # eV
BOHR = 0.529177210544  # Å
SILICON = 5.43 / BOHR
ALUMINIUM = 4.04 / BOHR
# the form factors of Cohen and Bergstresser (1966) in hartree by |G|^2, and
# two of aluminium
SI_FORM = {3: -0.105, 8: 0.02, 11: 0.04}
AL_FORM = {3: 0.243 / HARTREE, 4: 0.765 / HARTREE}


def cube():
    """The 48 operations of the cube, (48, 3, 3)."""
    out = []
    for p in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            out.append(np.eye(3)[list(p)] * np.array(signs)[:, None])
    return np.array(out)


class Model:
    """An fcc crystal of lattice parameter a in bohr with a local potential."""

    def __init__(self, a, form, shift, cutoff, electrons):
        self.a, self.electrons = a, electrons
        # rows, 1/bohr
        unit = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], dtype=float)
        self.reciprocal = 2 * np.pi / a * unit
        m = np.indices((9, 9, 9)).reshape(3, -1).T - 4
        # all that |k + G|^2 / 2 < cutoff takes of a k in the cell around zero
        length = math.sqrt(2 * cutoff) + math.sqrt(3) * math.pi / a * 2
        m = m[((m @ self.reciprocal) ** 2).sum(axis=1) < length**2]
        self.cutoff = cutoff
        self.g = m @ self.reciprocal
        difference = m[:, None] - m[None]
        square = np.rint(((difference @ unit) ** 2).sum(axis=-1)).astype(int)
        phase = np.cos((difference @ self.reciprocal) @ (np.ones(3) * shift * a))
        self.potential = np.zeros(square.shape)
        for size, value in form.items():
            self.potential[square == size] = value
        self.potential *= phase

    def hamiltonian(self, k, shift=0.0):
        """k + G of the basis of k, and the Hamiltonian in it, at k + shift."""
        q = ((k + 0.5) % 1 - 0.5) @ self.reciprocal + self.g
        kept = 0.5 * (q**2).sum(axis=1) < self.cutoff - 1e-9
        q = q[kept] + shift
        h = self.potential[np.ix_(kept, kept)] + np.diag(0.5 * (q**2).sum(axis=1))
        return q, h

    def bands(self, k, bands):
        """The bands at k (K, 3) in eV, and their velocities in eV Å."""
        e = np.empty((len(k), bands))
        v = np.zeros((len(k), 3, bands, bands))
        for i, one in enumerate(k):
            q, h = self.hamiltonian(one)
            values, c = np.linalg.eigh(h)
            count = min(bands, len(values))
            c = c[:, :count]
            # above a basis that is not that large, bands without transitions
            e[i, :count], e[i, count:] = values[:count], values[-1] + 2
            v[i, :, :count, :count] = np.einsum("gn,ga,gm->anm", c, q, c, optimize=True)
        return e[None] * HARTREE, v[None].astype(complex) * HARTREE * BOHR

    def given(self, n, bands, symmetric=True):
        """The arguments of _dielectric_function after the photon energies."""
        counts = np.array([n] * 3)
        k = _mesh(counts)
        basis = self.reciprocal
        # R of k' = R^T k in fractions, and the Cartesian rotation it is
        operations = cube() if symmetric else np.eye(3)[None]
        turned = np.linalg.inv(basis.T) @ operations @ basis.T
        rotations = np.rint(turned.transpose(0, 2, 1)).astype(np.int32)
        owner, index, _ = symmetry.star_operations(k, rotations, symmetric)
        first, where = np.unique(owner, return_inverse=True)
        e, v = self.bands(k[first], bands)
        return (
            e,
            v,
            where,
            operations[index],
            counts,
            basis / BOHR,
            self.electrons,
            2.0,
        )

    @property
    def plasma(self):
        """The squared plasma frequency of all its electrons in eV^2."""
        return 4 * np.pi * self.electrons / (self.a**3 / 4) * HARTREE**2


def silicon(cutoff=4.0):
    return Model(SILICON, SI_FORM, 0.125, cutoff, 8)


def aluminium(form=AL_FORM, electrons=3):
    return Model(ALUMINIUM, form, 0.0, 3.0, electrons)


W = np.arange(0.05, 5.0, 0.05)


def test_kramers_kronig_of_a_closed_form():
    # x (1 - x^2) up to 1: 2/pi P int x^2 (1 - x^2) / (x^2 - w^2)
    x = np.linspace(0, 1, 2001)
    w = np.array([1e-6, 0.1003, 0.5, 0.77, 1.5, 30.0])
    exact = (
        2 / math.pi
        * (2 / 3 - w**2 + 0.5 * w * (1 - w**2) * np.log(np.abs((1 - w) / (1 + w))))
    )  # fmt: skip
    out = _optics._kramers_kronig(x, (x * (1 - x**2))[:, None], w)[:, 0]
    np.testing.assert_allclose(out, exact, atol=1e-6)


def test_kramers_kronig_and_back():
    # the imaginary part from the real one: -2w/pi P int (re - 1) / (x^2 - w^2)
    x = np.linspace(0, 40, 8001)
    values = x * np.exp(-((x - 3) ** 2)) + x * np.exp(-((x + 3) ** 2))
    values[-1] = 0
    middle = 0.5 * (x[1:] + x[:-1])  # the poles halfway between the points
    real = _optics._kramers_kronig(x, values[:, None], middle)[:, 0]
    for w in (1.0, 2.5, 3.0, 5.0):
        back = -2 * w / math.pi * np.sum(real / (middle**2 - w**2)) * (x[1] - x[0])
        assert back == pytest.approx(np.interp(w, x, values), abs=2e-3)


def test_the_sections_of_a_tetrahedron():
    rng = np.random.default_rng(3)
    corners = np.array([[2, 0, 3, 1]])
    for _ in range(5):
        e = np.sort(rng.random(4))
        w = rng.random(4)
        count = 40000
        step = (e[3] - e[0]) / count
        x = e[0] + (np.arange(count) + 0.5) * step
        parts = np.stack([np.ones(4), e, w], axis=1)
        out = _optics._surfaces(e, parts, corners, x[0], count, step)
        np.testing.assert_allclose(
            out[:, 0], _tetrahedron_density(*e, x), rtol=1e-7, atol=1e-9
        )
        # a function that is the energy is the energy on the section
        np.testing.assert_allclose(out[:, 1], out[:, 0] * x, rtol=1e-9)
        # moments of a simplex: the mean of w, and of w e
        assert out[:, 2].sum() * step == pytest.approx(w.mean(), abs=1e-6)
        product = (w.sum() * e.sum() + w @ e) / 20
        assert (out[:, 2] @ x) * step == pytest.approx(product, abs=1e-6)
    # nothing beside the grid, and nothing of a flat band
    assert not _optics._surfaces(e, parts, corners, 2.0, 5).any()
    assert not _optics._surfaces(np.full(4, 0.5), parts, corners, 0.0, 200).any()
    with pytest.raises(ValueError, match="no point of the mesh"):
        _optics._surfaces(e, parts, corners + 1, 0.0, 5)
    with pytest.raises(ValueError, match="inconsistent"):
        _optics._surfaces(e, parts, corners, 0.0, 5, step=0.0)


def test_the_components_turn_as_the_tensor():
    rng = np.random.default_rng(1)
    q, _ = np.linalg.qr(rng.normal(size=(5, 3, 3)))
    components = rng.random(6)
    tensor = _optics._tensor(components)
    np.testing.assert_allclose(
        _optics._tensor(_optics._turns(q) @ components),
        q @ tensor @ q.transpose(0, 2, 1),
        atol=1e-14,
    )


def test_free_electrons():
    model = aluminium(form={}, electrons=1)
    r = _optics._dielectric_function(W, *model.given(16, 6), damping=0.1)
    np.testing.assert_allclose(
        r.plasma_frequency, np.eye(3) * model.plasma, atol=0.02 * model.plasma
    )
    # no transitions: the plane waves of a degenerate set are free carriers
    drude = np.trace(r.plasma_frequency) / 3 / (W * (W + 0.1j))
    np.testing.assert_allclose(r.epsilon_static, np.eye(3), atol=1e-9)
    np.testing.assert_allclose(r.epsilon[:, 0, 0], 1 - drude, rtol=1e-7)
    # sigma(0) = eps0 wp^2 tau
    low = _optics._dielectric_function(
        np.array([1e-6]), *model.given(8, 6), damping=0.1
    )
    frequency = units.ELEMENTARY_CHARGE / (units.PLANCK_SI / (2 * math.pi))
    assert low.conductivity[0, 0, 0].real == pytest.approx(
        8.8541878188e-12 * low.plasma_frequency[0, 0] / 0.1 * frequency, rel=1e-6
    )


def test_the_plasma_frequency_of_aluminium_and_its_mesh():
    # cold carriers within 3 % of a mesh of 60^3 (13.12 eV) at 24^3
    model = aluminium()
    given = model.given(24, 6)
    cold = _optics._dielectric_function(np.array([1.0]), *given, damping=0.1)
    assert math.sqrt(cold.plasma_frequency[0, 0]) == pytest.approx(13.12, rel=0.03)
    # to 0 K as the temperature falls
    warm = _optics._dielectric_function(np.array([1.0]), *given, damping=0.1, kt=0.01)
    np.testing.assert_allclose(
        np.diag(warm.plasma_frequency), np.diag(cold.plasma_frequency), rtol=0.01
    )


def test_all_transitions_of_silicon():
    model = silicon(cutoff=3.0)
    given = model.given(6, 75)
    r = _optics._dielectric_function(np.arange(0.01, 100, 0.01), *given, sigma=0.1)
    # every element at the least zero, and isotropic
    imaginary = r.epsilon.imag
    assert np.einsum("waa->wa", imaginary).min() > -1e-12
    np.testing.assert_allclose(r.epsilon, r.epsilon[:, :1, :1] * np.eye(3), atol=1e-6)
    # int w eps2 = pi/2 wp^2 of all electrons, as the potential is local; the
    # finite basis takes from it the curvature of the bands at a fixed basis,
    # here by differences
    d = 1e-3
    curvature = 0.0
    k = _mesh(np.array([6] * 3))
    for one in k:
        for shift in np.eye(3) * d:
            up, here, down = (
                np.linalg.eigvalsh(model.hamiltonian(one, x)[1])[:4].sum()
                for x in (shift, 0.0, -shift)
            )
            curvature += 2 * (up - 2 * here + down) / d**2 / 3 / len(k)
    total = np.trapezoid(r.energies * imaginary[:, 0, 0], r.energies)
    share = 1 - curvature / model.electrons
    assert abs(share - 1) < 0.1
    assert total == pytest.approx(0.5 * math.pi * model.plasma * share, rel=1e-3)


def test_silicon_by_tetrahedra():
    model = silicon()
    given = model.given(12, 14)
    w = np.concatenate([[1e-4], W])
    r = _optics._dielectric_function(w, *given)
    assert (r.plasma_frequency == 0).all()
    assert r.bands == 14 and r.mesh.dtype == np.int32
    # the line at zero energy against the sum over the mesh: the error of
    # linear tetrahedra falls with the square of their size
    fine = _optics._dielectric_function(w, *model.given(24, 14))
    error = [abs(x.epsilon[0, 0, 0].real - x.epsilon_static[0, 0]) for x in (r, fine)]
    assert error[1] < 0.25 and 3 < error[0] / error[1] < 5
    e = given[0][0]
    direct = (e[:, 4] - e[:, 3]).min()
    assert np.abs(r.epsilon[w < direct - 0.02].imag).max() < 1e-12
    # Gaussians have the sum over the mesh
    g = _optics._dielectric_function(w, *given, sigma=0.3)
    np.testing.assert_allclose(g.epsilon_static, r.epsilon_static, rtol=1e-12)
    np.testing.assert_allclose(g.epsilon[0].real, g.epsilon_static, atol=0.06)


def test_the_symmetry_changes_nothing():
    model = silicon()
    for sigma in (None, 0.2):
        with_it = _optics._dielectric_function(W, *model.given(6, 14), sigma=sigma)
        without = _optics._dielectric_function(
            W, *model.given(6, 14, symmetric=False), sigma=sigma
        )
        np.testing.assert_allclose(with_it.epsilon, without.epsilon, atol=1e-8)
        np.testing.assert_allclose(
            with_it.epsilon_static, without.epsilon_static, atol=1e-9
        )


def test_degenerate_bands_and_spins():
    # any choice of the bands of a degenerate set, and two equal spins
    e, v, *rest = aluminium().given(6, 8)
    rng = np.random.default_rng(0)
    turned = v.copy()
    sets = _optics._same_set(e)
    assert (np.diff(sets) == 0).sum() > 10
    for k in range(e.shape[1]):
        u = np.eye(8, dtype=complex)
        for one in np.unique(sets[0, k]):
            at = np.flatnonzero(sets[0, k] == one)
            block = rng.normal(size=(len(at),) * 2) + 1j * rng.normal(
                size=(len(at),) * 2
            )
            u[np.ix_(at, at)] = np.linalg.qr(block)[0]
        turned[0, k] = u.conj().T @ v[0, k] @ u
    options = {"damping": 0.1, "kt": 0.3}
    first = _optics._dielectric_function(W[:20], e, v, *rest, **options)
    second = _optics._dielectric_function(W[:20], e, turned, *rest, **options)
    np.testing.assert_allclose(second.epsilon, first.epsilon, rtol=1e-9, atol=1e-7)
    both = _optics._dielectric_function(
        W[:20], np.repeat(e, 2, 0), np.repeat(v, 2, 0), *rest[:-1], 1.0, **options
    )
    np.testing.assert_allclose(both.epsilon, first.epsilon, rtol=1e-9, atol=1e-7)
    # the two spins as pairs of one set of bands, mixed
    u = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))[0]
    u = np.kron(np.eye(8), u)
    mixed = u.conj().T @ np.kron(v, np.eye(2)) @ u
    pairs = _optics._dielectric_function(
        W[:20], np.repeat(e, 2, 2), mixed, *rest[:-1], 1.0, **options
    )
    np.testing.assert_allclose(pairs.epsilon, first.epsilon, rtol=1e-9, atol=1e-7)


def test_scissors():
    given = silicon().given(8, 14)
    plain = _optics._dielectric_function(W, *given)
    moved = _optics._dielectric_function(W + 0.65, *given, scissors=0.65)
    np.testing.assert_allclose(moved.epsilon.imag, plain.epsilon.imag, atol=1e-8)
    # by Levine and Allan (1989) a shift lowers the constant
    assert moved.epsilon_static[0, 0] < plain.epsilon_static[0, 0] - 1
    e, v = given[0][0], given[1][0]
    weights = np.bincount(given[2]) / len(given[2])
    # the static sum, element by element
    total = 0.0
    for n, m in itertools.product(range(4), range(4, 14)):
        d = e[:, m] - e[:, n]
        r2 = (np.abs(v[:, :, n, m]) ** 2).mean(axis=1) / d**2
        total += np.sum(weights * r2 / (d + 0.65))
    volume = (SILICON * BOHR) ** 3 / 4
    assert moved.epsilon_static[0, 0] == pytest.approx(
        1 + 16 * math.pi * HARTREE * BOHR / volume * total, rel=1e-10
    )


def test_a_temperature():
    # nothing is excited across the gap of silicon at 300 K
    given = silicon().given(8, 14)
    cold = _optics._dielectric_function(W, *given)
    warm = _optics._dielectric_function(W, *given, kt=units.BOLTZMANN * 300)
    np.testing.assert_allclose(warm.epsilon, cold.epsilon, atol=1e-4)
    assert (warm.plasma_frequency == 0).all()
    # at 1 eV carriers of both kinds
    hot = _optics._dielectric_function(W[:20], *silicon().given(8, 40), kt=1.0,
                                       damping=0.2)  # fmt: skip
    assert hot.plasma_frequency[0, 0] > 1
    # the chemical potential holds the electrons, of a metal too
    for model, n, kt in ((silicon(), 8, 1.0), (aluminium(), 12, 0.5)):
        e, _, where, _, counts, reciprocal, electrons, _ = model.given(n, 12)
        mu, gapped = _optics._chemical_potential(
            e, where, _tetrahedra(counts, reciprocal), electrons / 2, kt
        )
        assert gapped == (electrons == 8)
        f = 1 / (1 + np.exp(np.clip((e[0, where] - mu) / kt, None, 500)))
        assert 2 * f.sum() / len(where) == pytest.approx(electrons, abs=0.03)


def test_refused():
    si, al = silicon().given(4, 8), aluminium().given(8, 6)
    with pytest.raises(InvalidParameter, match="needs damping"):
        _optics._dielectric_function(W[:5], *al)
    with pytest.raises(InvalidParameter, match="have no gap"):
        _optics._dielectric_function(W[:5], *al, damping=0.1, scissors=0.5)
    with pytest.raises(InvalidParameter, match="at a temperature"):
        _optics._dielectric_function(W[:5], *si, kt=0.01, scissors=0.5)
    with pytest.raises(_Short):
        _optics._dielectric_function(np.array([200.0]), *si)
    with pytest.raises(_Short):
        _optics._dielectric_function(W[:5], *al, damping=0.1, kt=3.0)
    # flat bands, those of a molecule in a large cell
    e, v, *rest = si
    flat = np.broadcast_to(e[:, :1], e.shape)
    with pytest.raises(InvalidParameter, match="give sigma"):
        _optics._dielectric_function(W[:5], flat, v, *rest)
    _optics._dielectric_function(W[:5], flat, v, *rest, sigma=0.1)


def test_what_follows_from_epsilon():
    n = np.array([1.5 + 0.0j, 0.2 + 3.0j])
    epsilon = (n**2)[:, None, None] * np.eye(3)
    made = {
        "energies": np.array([1.0, 2.0]),
        "epsilon_static": np.eye(3),
        "plasma_frequency": np.zeros((3, 3)),
        "mesh": np.ones(3, dtype=np.int32),
        "bands": 1,
    }
    r = _optics.DielectricFunction(epsilon=epsilon, **made)
    np.testing.assert_allclose(r.refractive_index[:, 1], n)
    np.testing.assert_allclose(r.reflectivity[0], 0.04)
    np.testing.assert_allclose(
        r.reflectivity[1], (0.8**2 + 9) / (1.2**2 + 9), rtol=1e-12
    )
    # 4 pi kappa / wavelength, 1239.84 nm at 1 eV
    np.testing.assert_allclose(
        r.absorption[:, 2], [0.0, 4 * math.pi * 3 / 619.920992e-9], rtol=1e-8
    )
    np.testing.assert_allclose(r.energy_loss[:, 0], -np.imag(1 / n**2), atol=1e-15)
    assert r.conductivity[1, 0, 0].real > 0
    with pytest.raises(ValueError):
        r.epsilon[0] = 0
    tilted = epsilon.copy()
    tilted[:, 0, 1] = tilted[:, 1, 0] = 0.1
    r = _optics.DielectricFunction(epsilon=tilted, **made)
    assert r.energy_loss.shape == (2, 3)
    for name in ("refractive_index", "reflectivity", "absorption"):
        with pytest.raises(InvalidParameter, match="turn the crystal"):
            getattr(r, name)


FERMI = 3.0  # eV: the calculator gives energies from another zero


def structure(monkeypatch, model, bands, **settings):
    """The ElectronicStructure of a model: a calculator whose bands are its."""
    atoms = 2 if model.electrons == 8 else 1
    cell = 2 * np.pi * np.linalg.inv(model.reciprocal).T
    fractions = (
        np.array([[0.125] * 3, [-0.125] * 3]) if atoms == 2 else np.zeros((1, 3))
    )
    corners, _ = model.bands(np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]), bands)
    level = _level(model)
    field = {
        "fermi": FERMI + level, "spins": 1, "bands": bands, "moments": None, "hubbard": None,
        "pseudos": [types.SimpleNamespace(ultrasoft=False, functional="PBE", valence=model.electrons // atoms)],
        "kinds": [0] * atoms, "positions": fractions, "cell": cell, "symmetric": True,
        "reciprocal": model.reciprocal / BOHR, "occupations": (corners < level).astype(float),
    }  # fmt: skip
    calls = []

    def solved(self, ground, k, count, **options):
        calls.append((len(k), count))
        return model.bands(np.asarray(k), count)[0] + FERMI

    def velocities(self, ground, k, count):
        calls.append((len(k), count))
        e, v = model.bands(np.asarray(k), count)
        return e + FERMI, v

    monkeypatch.setattr(loader, "module", lambda: types.SimpleNamespace())
    monkeypatch.setattr(DFT, "_fixed_density", lambda self, system: field)
    monkeypatch.setattr(DFT, "_bands", solved)
    monkeypatch.setattr(DFT, "_velocities", velocities)
    name = "Si" if atoms == 2 else "Al"
    system = mdapy.System(
        fractions @ cell * BOHR, mdapy.Box(cell * BOHR), elements=[name] * atoms
    )
    options = settings or {"smearing": "gaussian", "sigma": 0.1}
    dft = DFT(300.0, pseudopotentials={name: "x.upf"}, kpoints=(1, 1, 1), **options)
    return electronic_structure(system, dft), calls


def _level(model):
    """The Fermi level, in eV: the top of the valence bands of silicon."""
    if model.electrons == 8:
        return model.bands(np.zeros((1, 3)), 8)[0][0, 0, 3] + 1e-6
    return 11.6


def test_the_function_of_a_structure(monkeypatch):
    model = silicon(cutoff=3.0)
    bands, calls = structure(monkeypatch, model, 8)
    r = bands.dielectric_function(W, mesh=8)
    given = model.given(8, r.bands)
    direct = _optics._dielectric_function(W, *given, operations=cube())
    np.testing.assert_allclose(r.epsilon, direct.epsilon, atol=1e-8)
    np.testing.assert_allclose(r.epsilon_static, direct.epsilon_static, atol=1e-8)
    assert r.mesh.tolist() == [8, 8, 8] and not r.plasma_frequency.any()
    # more bands than the field's, found at few wave vectors, and the stars alone
    assert calls[0] == (8, 8) and calls[-1] == (given[0].shape[1], r.bands)
    assert r.bands > 8 and sum(count > 8 for count, _ in calls) == 1
    # with its own photon energies and mesh, a shift and a width
    monkeypatch.setattr(_electronic, "_OPTICAL_SPACING", 0.5)
    monkeypatch.setattr(_optics, "_MISSED", 1.0)
    r = bands.dielectric_function(sigma=0.2, scissors=0.6, bands=60)
    np.testing.assert_allclose(r.energies, np.linspace(0.01, 20, 2000), rtol=1e-12)
    assert r.mesh.tolist() == [5, 5, 5] and r.bands == 60
    with pytest.raises(CalculationFailed, match="8 bands reach .* give more bands"):
        bands.dielectric_function([30.0], mesh=2, bands=8)


def test_a_metal_of_a_structure(monkeypatch):
    bands, calls = structure(monkeypatch, aluminium(), 6)
    with pytest.raises(InvalidParameter, match="0.03 to 0.08 eV"):
        bands.dielectric_function(1.5, mesh=8)
    assert not calls  # before any band is solved
    cold = bands.dielectric_function(1.5, mesh=12, damping=0.05)
    assert cold.epsilon.shape == (1, 3, 3) and cold.plasma_frequency[0, 0] > 100
    # that of a cubic crystal, though the tetrahedra lie along one diagonal
    for tensor in (cold.epsilon[0], cold.plasma_frequency, cold.epsilon_static):
        np.testing.assert_allclose(tensor, tensor[0, 0] * np.eye(3), atol=1e-9 * abs(tensor[0, 0]))  # fmt: skip
    assert 0.5 < cold.reflectivity[0, 0] < 1.0
    # with another basis of the reciprocal lattice, as spglib's primitive cell
    # has, they are not cubic themselves
    skewed = aluminium()
    skewed.reciprocal = np.array([[0, 1, 1], [0, 1, 0], [-1, 0, 0]]) @ skewed.reciprocal
    given = skewed.given(12, 6)
    tilted, turned = (
        _optics._dielectric_function(
            np.array([1.5]), *given, damping=0.05, operations=x
        )
        for x in (None, cube())
    )
    diagonal = np.diag(tilted.epsilon[0].imag)
    assert diagonal.max() > 1.5 * diagonal.min()
    with pytest.raises(InvalidParameter, match="not principal axes"):
        _ = tilted.reflectivity
    np.testing.assert_allclose(turned.epsilon[0], np.trace(tilted.epsilon[0]) / 3 * np.eye(3), atol=1e-7)  # fmt: skip
    np.testing.assert_allclose(turned.plasma_frequency, np.trace(tilted.plasma_frequency) / 3 * np.eye(3), atol=1e-7)  # fmt: skip
    hot, _ = structure(monkeypatch, aluminium(), 6, electron_temperature=10000.0)
    r = hot.dielectric_function(1.5, mesh=12, damping=0.05)
    assert r.bands > cold.bands
    assert math.sqrt(r.plasma_frequency[0, 0]) == pytest.approx(13.39, rel=0.02)


@pytest.mark.parametrize(
    ("given", "words"),
    [
        ({"energies": [1.0, 0.0]}, "energies must be positive"),
        ({"energies": [np.nan]}, "energies must be positive"),
        ({"energies": []}, "energies must be positive"),
        ({"energies": [[1.0]]}, "energies must be positive"),
        ({"sigma": 0.0}, "sigma must be positive"),
        ({"damping": -0.1}, "damping must be positive"),
        ({"scissors": -0.1}, "scissors must not be negative"),
        ({"bands": 0}, "bands must be at least 1"),
        ({"mesh": 0}, "mesh"),
    ],
)
def test_refused_by_a_structure(monkeypatch, given, words):
    bands, calls = structure(monkeypatch, silicon(cutoff=2.0), 8)
    with pytest.raises(InvalidParameter, match=words):
        bands.dielectric_function(**given)
    assert not calls
