# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The energy loss with ultrasoft pseudopotentials and PAW datasets. On the
processor: the charges of the pairs, their kernel, the symmetry and two spins, of
fields whose potential is a model. On the GPU the same against NumPy, and
aluminum and silicon."""

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.calculators._dft import (
    angular,
    augmentation,
    augmented,
    energy_loss,
    loader,
    paw,
    radial,
    rpa,
    scf,
)  # fmt: skip
from mdapy.calculators._dft import symmetry as symmetries
from mdapy.calculators._dft.upf import read_upf
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell

from dft import gpu, public
from dft import rpa_reference as reference
from dft.test_energy_loss import METAL, potential_of_model, wave_kernel

pytestmark = pytest.mark.filterwarnings(
    "ignore:the mesh is coarse", "ignore:a momentum transfer of"
)
W = np.linspace(0.1, 1.2, 12)
CARBON, ALUMINUM = "C.pbe-n-kjpaw_psl.1.0.0.UPF", "al_pbe_v1.uspp.F.UPF"


class OneCenter:
    """The one-center terms of the GPU by a quadratic energy, that of the
    electrostatics, and about the occupations of the first call, the field's,
    STRONG times it: of carbon it is too small to be seen."""

    STRONG = 1000

    def __init__(self, species, kinds, widths, spins, functional, kernels):
        self.kernels = [paw.fock_kernel(species[s]) for s in kinds]
        self.offsets = np.cumsum([0] + [w * (w + 1) // 2 for w in widths])

    def compute(self, becsum):
        d = np.zeros_like(becsum)
        if not hasattr(self, "first"):
            self.first = becsum.sum(axis=0)
        total = self.first + self.STRONG * (becsum.sum(axis=0) - self.first)
        for k, a, b in zip(self.kernels, self.offsets[:-1], self.offsets[1:]):
            d[:, a:b] = k @ total[a:b]
        return None, d


@pytest.fixture
def on_processor(monkeypatch):
    def kernel(cell, cutoff, functional, rho, core, q, components, kernels):
        return wave_kernel(cell, rho.shape[1:], cutoff, rho, q, components).T

    part = SimpleNamespace(
        Rpa=reference.Calls, sphere=reference.sphere, occupy=reference.occupy,
        exchange_correlation_kernel=kernel, OneCenter=OneCenter,
        memory=lambda: {"free": 16e9, "reserved": 0.0, "in_use": 0.0},
        fft_grid=lambda cell, cutoff: (11, 11, 11),
    )  # fmt: skip
    monkeypatch.setattr(loader, "module", lambda: part)
    return part


@pytest.fixture(params=["processor", "gpu"])
def where(request):
    """The module of the GPU, and that which stands in for it."""
    return gpu.device() if request.param == "gpu" else request.getfixturevalue("on_processor")  # fmt: skip


def model(monkeypatch, name, strengths=(1.0,), electrons=4.0, shift=0.0):
    """Two atoms of a dataset in the potential and the density of a model."""
    cell, grid, v = potential_of_model(strengths)
    v[-1] += shift
    spins = len(v)
    density = (0.03 - 0.02 * v) / spins * np.array([1.0, 0.6])[:spins, None, None, None]
    monkeypatch.setattr(rpa, "field", lambda ground, functional: (v, 0.0))
    monkeypatch.setattr(rpa, "densities", lambda ground: (density, None, None))
    pp = read_upf(public.path(name))
    becsum = None
    if pp.paw is not None:
        becsum = np.tile(paw.initial_becsum(pp, spins, 0.5), (1, 2))
    return {
        "cell": cell, "grid": grid, "pseudos": [replace(pp, valence=electrons)], "kinds": [0, 0],
        "positions": np.array([[0.0] * 3, [0.25] * 3]), "moments": None,
        "spins": spins, "symmetric": True, "density_cutoff": 8.0, "becsum": becsum,
    }  # fmt: skip


def loss(ground, mesh, q, cutoff=2.0, response=0.8, **settings):
    return energy_loss.inverse_dielectric(
        ground, "pbe_pw", cutoff, np.array(mesh), np.atleast_2d(q).astype(float), W, 0.05,
        response, **settings,
    )  # fmt: skip


@pytest.mark.parametrize("name", [CARBON, ALUMINUM])
@pytest.mark.parametrize("adiabatic", [True, False])
def test_the_symmetry_changes_nothing(monkeypatch, on_processor, name, adiabatic):
    """On the mesh, off it, beyond the first zone, and where time reversal
    alone keeps the wave vector."""
    ground = model(monkeypatch, name)
    q = [[0.5, 0.5, 0.0], [0.2, 0.2, 0.2], [0.5, 1.0, 0.5], [0.3, 0.1, 0.0]]
    settings = {"adiabatic": adiabatic, **({} if name == CARBON else METAL)}
    some = loss(ground, [2] * 3, q, **settings)
    ground["symmetric"] = False
    every = loss(ground, [2] * 3, q, **settings)
    np.testing.assert_allclose(some[0], every[0], rtol=1e-7)
    np.testing.assert_allclose(some[1], every[1], rtol=1e-7)


@pytest.mark.parametrize("name", [CARBON, ALUMINUM])
def test_two_spins_in_one_potential_are_none(monkeypatch, on_processor, name):
    q = [[0.5, 0.0, 0.0], [0.3, 0.1, 0.0]]
    pair, one = (
        loss(model(monkeypatch, name, s), [2, 1, 1], q, adiabatic=False, **METAL)
        for s in ((1.0, 1.0), (1.0,))
    )
    np.testing.assert_allclose(pair[0], one[0], rtol=1e-7)
    np.testing.assert_allclose(pair[1], one[1], rtol=1e-7)


def direct(ground, counts, q, spins, adiabatic=True):
    """1 / eps and the sum rule from every pair of bands, the whole matrices
    of the projectors of an atom and every pair of them for the one-center terms,
    with no use of time reversal."""
    cell, grid, pp = ground["cell"], ground["grid"], ground["pseudos"][0]
    b = 2 * math.pi * np.linalg.inv(cell).T
    volume = abs(np.linalg.det(cell))
    v, density = rpa.field(None, None)[0], rpa.densities(None)[0]
    functions = augmentation.functions(pp)
    w = len(functions)
    gaunt = angular.gaunt(pp.lmax)
    weights = radial.simpson_weights(pp.rab[: pp.kkbeta])

    def charges(waves, shape=False):
        """int Q_ab(r) exp(-i p.r) dr for each wave vector p, (n, w, w)."""
        size = np.linalg.norm(waves, axis=1)
        y = angular.real_harmonics(2 * pp.lmax, waves)
        out = np.zeros((len(waves), w, w), dtype=complex)
        for x, (i, la, ma) in enumerate(functions):
            for z, (j, lb, mb) in enumerate(functions):
                for ell in range(abs(la - lb), la + lb + 1, 2):
                    f = pp.augmentation.get((min(i, j), max(i, j), ell), 0 * pp.r)
                    if shape:
                        f = pp.paw.ae_waves[i] * pp.paw.ae_waves[j] - pp.paw.ps_waves[i] * pp.paw.ps_waves[j]  # fmt: skip
                    t = radial.transforms([f[: pp.kkbeta]], [ell], pp.r[: pp.kkbeta], weights, size)[0]  # fmt: skip
                    for m in range(-ell, ell + 1):
                        c = gaunt[angular.index(la, ma), angular.index(lb, mb), angular.index(ell, m)]  # fmt: skip
                        out[:, x, z] += 4 * math.pi * (-1j) ** ell * c * t * y[angular.index(ell, m)]  # fmt: skip
        return out

    bare = np.array([
        [pp.dij[i, j] * (la == lb and ma == mb) for j, lb, mb in functions]
        for i, la, ma in functions
    ])  # fmt: skip
    overlap = np.kron(np.eye(2), charges(np.zeros((1, 3)))[0].real)
    m = reference.sphere(cell, np.zeros(3), 8.0)[0]
    parts = np.fft.fftn(v, axes=(1, 2, 3))[(slice(None), *np.mod(m, grid).T)] / np.prod(grid)  # fmt: skip
    q_g = charges(m @ b)
    upper = np.triu_indices(w)
    inside_all = None
    if pp.paw is not None:  # the strengths of the field itself
        own = [augmented.Species.of(pp)]
        centers = augmented._centers(
            ground, "pbe_pw", own, [0, 0], [w, w], spins, "mdapy"
        )
        inside_all = centers.compute(np.ascontiguousarray(ground["becsum"]))[1]
    strengths, k_all = [], np.zeros((2, len(upper[0]), len(upper[0])))
    for s in range(spins):
        blocks = np.zeros((2 * w, 2 * w))
        for i, tau in enumerate(ground["positions"]):
            d = np.einsum("g,gab->ab", parts[s].conj() * np.exp(-2j * math.pi * m @ tau), q_g).real  # fmt: skip
            if pp.paw is not None:
                k_all[i] = paw.fock_kernel(paw.onecenter(pp, True))
                n = len(upper[0])
                inside = np.zeros((w, w))
                inside[upper] = inside_all[s, i * n : (i + 1) * n]
                d = d + inside + np.triu(inside, 1).T
            blocks[i * w : (i + 1) * w, i * w : (i + 1) * w] = bare + d
        strengths.append(blocks)
    qmax = math.sqrt(4) + 1
    table = radial.projector_table(pp, qmax, volume)
    mesh = rpa.Mesh.of(counts, symmetries.identity(2))

    def bands(k):
        m = reference.sphere(cell, k, 2.0)[0]
        calls = reference.Calls(
            cell, (12,) * 3, 2.0, [table], [[p.angular for p in pp.projectors]], None, None,
            ground["positions"], [0, 0], np.zeros((1, 2, 2, 2)),
        )  # fmt: skip
        beta = calls.projectors(k, m)
        root = np.linalg.cholesky(np.eye(len(m)) + beta.conj().T @ overlap @ beta)
        back = np.linalg.inv(root).conj().T
        found = []
        for s in range(spins):
            between = np.mod(m[:, None] - m[None], grid)
            h = (np.fft.fftn(v[s]) / v[s].size)[tuple(np.moveaxis(between, -1, 0))]
            h = h + np.diag(0.5 * np.square((m + k) @ b).sum(axis=1)) + beta.conj().T @ strengths[s] @ beta  # fmt: skip
            e, c = np.linalg.eigh(back.conj().T @ h @ back)
            found.append((m, e, back @ c, beta @ back @ c))
        return found

    first = [bands(k) for k in mesh.k]
    second = [bands(k + q) for k in mesh.k]
    e = np.concatenate([x[1] for k in first for x in k])
    electrons = 2 * ground["pseudos"][0].valence * len(mesh.k)
    low, high = -3.0, 3.0
    for _ in range(100):
        level = 0.5 * (low + high)
        f = 1 / (1 + np.exp(np.clip((e - level) / 0.03, -700, 700)))
        low, high = (level, high) if 2 / spins * f.sum() < electrons else (low, level)
    g = reference.sphere(cell, q, 0.8)[0]
    n, z = len(g), W + 0.05j
    head = int(np.flatnonzero((g == 0).all(axis=1))[0])
    extra = 2 * w * w if pp.paw is not None else 0
    size = n + extra + 1
    q_rows, real = charges((g + q) @ b), None
    if extra:
        real = charges((q @ b)[None], True)[0]
    chi0 = np.zeros((len(z), spins * size, spins * size), dtype=complex)
    moment = 0.0
    for one, two in zip(first, second):
        for s in range(spins):
            (m, e1, c1, b1), (m2, e2, c2, b2) = one[s], two[s]
            at = {tuple(x): i for i, x in enumerate(m2.tolist())}
            rho = np.zeros((size, len(e1), len(e2)), dtype=complex)
            for i, x in enumerate(g):
                pairs = [(a, at[tuple(y)]) for a, y in enumerate((m + x).tolist()) if tuple(y) in at]  # fmt: skip
                a, c = np.array(pairs).T
                rho[i] = c1[a].conj().T @ c2[c]
            rho[-1] = rho[head]
            for i, tau in enumerate(ground["positions"]):
                part = slice(i * w, (i + 1) * w)
                left, right = b1[part].conj(), b2[part]
                phase = np.exp(-2j * math.pi * (g + q) @ tau)
                rho[:n] += np.einsum("g,gab,an,bm->gnm", phase, q_rows, left, right, optimize=True)  # fmt: skip
                if extra:
                    rho[n + i * w * w : n + (i + 1) * w * w] = np.einsum("an,bm->abnm", left, right).reshape(w * w, len(e1), len(e2))  # fmt: skip
                    rho[-1] += phase[head] * np.einsum(
                        "ab,an,bm->nm", real, left, right
                    )
                else:
                    rho[-1] = rho[head]
            f1, f2 = (1 / (1 + np.exp(np.clip((x - level) / 0.03, -700, 700))) for x in (e1, e2))  # fmt: skip
            d = e2[None] - e1[:, None]
            rows = rho.reshape(size, -1)
            # on a mesh of this q every ordered pair; off it those from k
            weight = f1[:, None] * (1 - f2[None]) / (len(mesh.k) * volume) * 2 / spins
            part = slice(s * size, (s + 1) * size)
            for i, x in enumerate(z):
                factor = weight * (1 / (x - d) - 1 / (x + d))
                chi0[i, part, part] += (rows * factor.ravel()) @ rows.conj().T
            moment += (weight * d * np.abs(rho[-1]) ** 2).sum()
    square = np.square(q @ b).sum()
    kernel = np.zeros((spins * size, spins * size), dtype=complex)
    coulomb = 4 * math.pi / np.square((g + q) @ b).sum(axis=1)
    grid_part = np.tile(np.diag(coulomb), (spins, spins)).astype(complex)
    if adiabatic:
        grid_part = grid_part + wave_kernel(cell, grid, 8.0, density, q, g)
    places = np.concatenate([np.arange(n) + s * size for s in range(spins)])
    kernel[np.ix_(places, places)] = grid_part
    if extra:  # of the whole matrices a b, each pair a < b a half in both orders
        spread = np.zeros((w * w, len(upper[0])))
        for e, (x, y) in enumerate(zip(*upper)):
            spread[x * w + y, e] = spread[y * w + x, e] = 1.0
        for i in range(2):
            block = (
                (OneCenter.STRONG if adiabatic else 1)
                * volume
                * spread
                @ k_all[i]
                @ spread.T
            )
            for s in range(spins):
                for t in range(spins):
                    a, c = n + s * size + i * w * w, n + t * size + i * w * w
                    kernel[a : a + w * w, c : c + w * w] = block
    heads = np.zeros(spins * size)
    heads[size - 1 :: size] = 1
    chi = np.array([
        heads @ np.linalg.solve(np.eye(len(kernel)) - x @ kernel, x @ heads) for x in chi0
    ])  # fmt: skip
    return 1 + 4 * math.pi / square * chi, 2 * volume / square * moment


@pytest.mark.parametrize("name", [CARBON, ALUMINUM])
def test_the_response_is_the_sum_over_every_pair(monkeypatch, where, name):
    """On the processor with a one-center kernel large enough to be seen, on
    the GPU that of the electrostatics alone."""
    adiabatic = where.Rpa is reference.Calls
    ground = model(monkeypatch, name, (1.0, 0.4), electrons=1.5, shift=0.05)
    ground["symmetric"] = False
    for q in ([0.5, 0.0, 1 / 3], [0.3, 0.2, 0.1]):
        found, electrons = loss(ground, (2, 1, 3), q, adiabatic=adiabatic, **METAL)
        exact, moment = direct(ground, (2, 1, 3), np.array(q), 2, adiabatic)
        np.testing.assert_allclose(found[0], exact, atol=2e-4 * np.abs(exact - 1).max())
        assert electrons[0] == pytest.approx(moment, rel=1e-7)


def test_what_has_no_augmentation_or_no_overlap(monkeypatch, on_processor):
    """A potential on a coarser grid keeps its components, and a dataset whose
    partial waves need no channel has none."""
    _, _, v = potential_of_model((1.0, 0.4))
    coarse = energy_loss._on_grid(v, (10, 9, 9))
    m = np.array([[1, 1, 1], [0, 0, 0], [2, 2, 0], [-1, 3, 1]])
    for x, y in zip(v, coarse):
        parts = [np.fft.fftn(f)[tuple(np.mod(m, f.shape).T)] / f.size for f in (x, y)]
        np.testing.assert_allclose(*parts, atol=1e-15)
    channels, kernel = augmented._channels(np.zeros((1, 3, 1, 3)), np.array([[0, 0], [0, 1], [1, 1]]))  # fmt: skip
    assert channels.shape == (0, 3) and kernel.shape == (1, 0, 1, 0)
    # a level that the threshold would cut is kept whole
    near = np.diag([2.0, 1.001, 0.999])[None, :, None] * augmented._LEAST
    channels, kernel = augmented._channels(near, np.array([[0, 0], [1, 1], [2, 2]]))
    assert len(channels) == 3
    np.testing.assert_allclose(
        np.einsum("ce,cd,df->ef", channels, kernel[0, :, 0], channels), near[0, :, 0], atol=1e-12
    )  # fmt: skip


# --- the GPU -----------------------------------------------------------------


def crystal(name, encut=250.0, **settings):
    gpu.device()
    lattice, a, file = {
        "C": ("diamond", 3.567, CARBON), "Al": ("fcc", 4.05, ALUMINUM),
        "Fe": ("bcc", 2.87, "Fe.pbe-spn-kjpaw_psl.1.0.0.UPF"),
    }[name]  # fmt: skip
    system = primitive_cell(build_crystal(lattice, a, elements=name))
    dft = DFT(encut, pseudopotentials={name: public.path(file)}, tolerance=1e-10, **settings)  # fmt: skip
    return dft, electronic_structure(system, dft)


HARTREE = 27.211386245988
SMEARED = {"kpoints": (3, 3, 3), "smearing": "fermi-dirac", "sigma": 0.3}


@pytest.mark.parametrize(
    ("name", "settings"),
    [
        ("C", {"kpoints": (2, 2, 2), "smearing": "fixed"}),
        ("Al", SMEARED),
        ("Fe", {**SMEARED, "encut": 500.0, "magmoms": {"Fe": 2.3}}),
    ],
)
def test_the_bands_are_those_of_the_field(name, settings):
    """All bands of the dense matrices, whose overlap and strengths the host
    makes, against the lowest of the solver of the field, of each spin."""
    dft, structure = crystal(name, **settings)
    ground = structure._ElectronicStructure__fixed
    k = np.array([[0.0, 0.0, 0.0], [0.25, 0.1, 0.0]])
    reference_bands = dft._bands(ground, k, 8) / HARTREE
    functional = scf.functional_of(ground["pseudos"])
    full = rpa.Crystal.of(ground, functional, dft.encut / HARTREE, None, "mdapy")
    full, added = energy_loss._augmented(full, ground, functional, False, "mdapy")
    calls = full.bands([1, 1, 1]).calls
    calls.set_augmentation(added.overlaps, added.strengths, added.left, added.right)
    for s in range(full.spins):
        for i, x in enumerate(k):
            found = calls.solve(len(k) * s + i, s, x.tolist())
            np.testing.assert_allclose(found[:8], np.atleast_3d(reference_bands.reshape(full.spins, 2, -1))[s, i, :8], atol=1e-9)  # fmt: skip


@pytest.mark.parametrize("name", ["C", "Fe"])
def test_the_symmetry_changes_nothing_in_a_crystal(name):
    """PAW: with the one-center kernel of the functional, the channels turned
    with the atoms, those of iron of two spins."""
    settings = {"C": {"kpoints": (2, 2, 2), "smearing": "fixed"},
                "Fe": {**SMEARED, "kpoints": (2, 2, 2), "encut": 400.0, "magmoms": {"Fe": 2.3}}}[name]  # fmt: skip
    dft, structure = crystal(name, **settings)
    ground = structure._ElectronicStructure__fixed
    q = np.array([[0.5, 0.5, 0.0], [0.5, 1.0, 0.5]])
    functional = scf.functional_of(ground["pseudos"])
    cutoff = {"C": 120.0, "Fe": 50.0}[name]
    w = np.arange(2.0, 40.0, 4.0) / HARTREE
    given = {} if name == "C" else {"smearing": "fermi-dirac", "sigma": 0.3 / HARTREE}
    some, every = (
        energy_loss.inverse_dielectric(
            {**ground, "symmetric": x}, functional, dft.encut / HARTREE, np.array([2] * 3),
            q, w, 1.0 / HARTREE, cutoff / HARTREE, **given,
        )
        for x in (True, False)
    )  # fmt: skip
    np.testing.assert_allclose(some[0], every[0], atol=2e-5)
    np.testing.assert_allclose(some[1], every[1], rtol=1e-5)
