# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The energy loss at finite momentum transfers. On the processor: the nodes of
the spectrum, free electrons against the sum over their plane waves, the
symmetry, two spins, wave vectors beyond the mesh, the sum rule, and the result.
On the GPU: models against NumPy, and aluminum and silicon."""

import math
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.calculators._dft import energy_loss, loader, radial, rpa
from mdapy.calculators._dft import symmetry as symmetries
from mdapy.errors import InvalidParameter
from mdapy.properties.electronic import EnergyLoss, electronic_structure
from mdapy.properties.phonons import primitive_cell
from mdapy.visualization import plot

from dft import espresso, gpu
from dft import rpa_reference as reference
from dft.test_rpa import Process

# the meshes of these tests are small
pytestmark = pytest.mark.filterwarnings(
    "ignore:the mesh is coarse", "ignore:a momentum transfer of"
)
HARTREE = 27.211386245988
ETA = 0.05


def test_the_nodes_reach_beyond_the_transitions():
    energy = energy_loss.nodes(1.0, 0.02, 30.0)
    assert energy[0] == 0 and energy[-1] > 30.0 and (np.diff(energy) > 0).all()
    assert np.diff(energy[energy < 1.1]).max() == pytest.approx(0.001)
    assert len(energy) < 2000
    # a transition shared by two of them keeps its response
    z = np.linspace(0.01, 1.0, 60) + 0.02j
    for d in (0.0304, 0.7005, 3.3, 29.0):
        high = np.searchsorted(energy, d)
        t = (d - energy[high - 1]) / (energy[high] - energy[high - 1])
        one = np.zeros(len(energy))
        one[high - 1 : high + 1] = 1 - t, t
        shared = (1 / (z[:, None] - energy) - 1 / (z[:, None] + energy)) @ one
        exact = 1 / (z - d) - 1 / (z + d)
        assert np.abs(shared - exact).max() < 7e-4 * np.abs(exact).max()


def test_the_default_mesh():
    """Coarse, of the symmetry of the crystal, and such that q joins its points."""
    cell = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0.0]]) * 5.0
    # another basis of the same lattice, its vectors not alike
    cell = np.array([[1, 0, 0], [0, 1, 0], [-1, 1, 1]]) @ cell
    ground = {"cell": cell, "positions": np.zeros((1, 3)), "kinds": [0], "moments": None, "symmetric": True}  # fmt: skip
    lengths = np.linalg.norm(2 * math.pi * np.linalg.inv(cell).T, axis=1)
    spacing = lengths.max() / 9.5

    def mesh(q, **other):
        q = np.atleast_2d(np.array(q, dtype=float))
        return energy_loss.mesh_of({**ground, **other}, q, lengths, spacing).tolist()

    assert mesh([0.123, 0.0, 0.0]) == [10] * 3  # nothing near joins it
    assert mesh([0.25, 0.0, 0.0]) == [12] * 3
    assert mesh([[0.25, 0.0, 0.0], [0.0, 1 / 3, 1.0]]) == [12] * 3
    assert mesh([1 / 16, 0.0, 0.0]) == [10] * 3  # 16 is too many
    free = mesh([0.25, 0.0, 0.0], symmetric=False)
    assert free[0] % 4 == 0 and len(set(free)) > 1
    assert (lengths / np.array(free) <= spacing + 1e-12).all()
    tall = {"cell": np.diag([5.0, 5.0, 12.0]), "positions": np.zeros((1, 3))}
    lengths = 2 * math.pi / np.array([5.0, 5.0, 12.0])
    assert mesh([0.25, 0.0, 0.5], **tall) == [8, 8, 4]


def test_the_occupations_at_a_level():
    energies = np.array([-1.0, 0.1, 0.2, 9.0])
    half = energy_loss._occupations(energies, 0.1, "gaussian", 0.1)
    assert half == pytest.approx([1.0, 0.5, math.erfc(1.0) / 2, 0.0])
    fermi = energy_loss._occupations(energies, 0.1, "fermi-dirac", 0.1)
    assert fermi == pytest.approx([1.0, 0.5, 1 / (1 + math.e), 0.0], abs=2e-5)


def potential_of_model(strengths=(1.0,)):
    """The lattice of silicon with a local potential for each spin."""
    cell = 5.13 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0.0]])
    grid = (12, 12, 12)
    r = np.stack(np.meshgrid(*(np.arange(n) / n for n in grid), indexing="ij"), -1)
    waves = np.indices((7, 7, 7)).reshape(3, -1).T - 3
    length = np.square(waves @ np.linalg.inv(cell).T * 10.26).sum(axis=1)
    v = np.zeros(grid)
    for m, square in zip(waves, np.rint(length)):
        for atom in (0.0, 0.25):
            strength = {3: -0.08, 8: 0.015, 11: 0.03}.get(square, 0.0)
            v += strength * np.cos(2 * math.pi * (r - atom) @ m)
    return cell, grid, np.array([x * v for x in strengths])


def model(monkeypatch, strengths=(1.0,), electrons=4.0, shift=0.0):
    """The field of potential_of_model, its density a smooth one of its own."""
    cell, grid, v = potential_of_model(strengths)
    v[-1] += shift
    spins = len(v)
    density = (0.03 - 0.02 * v) / spins * np.array([1.0, 0.6])[:spins, None, None, None]
    monkeypatch.setattr(rpa, "field", lambda ground, functional: (v, 0.0))
    monkeypatch.setattr(rpa, "densities", lambda ground: (density, None, None))
    monkeypatch.setattr(radial, "projector_table", lambda *_: np.zeros((1, 1601)))
    atom = SimpleNamespace(
        valence=electrons, projectors=[SimpleNamespace(angular=0)], dij=np.zeros((1, 1)),
        ultrasoft=False, functional="PBE",
    )  # fmt: skip
    return {
        "cell": cell, "grid": grid, "pseudos": [atom], "kinds": [0, 0],
        "positions": np.array([[0.0] * 3, [0.25] * 3]), "moments": None,
        "spins": spins, "symmetric": True, "density_cutoff": 8.0,
    }  # fmt: skip


def wave_kernel(cell, grid, cutoff, density, q, miller):
    """What stands in for the kernel of the GPU: a local one, f(r) =
    -n^(-2/3), between two spins a tenth of it."""
    f = -((density.sum(axis=0)) ** (-2 / 3))
    parts = np.fft.fftn(f) / f.size
    between = np.mod(miller[:, None] - miller[None], f.shape)
    one = parts[tuple(np.moveaxis(between, -1, 0))]
    spins = len(density)
    return np.kron(np.full((spins, spins), 0.1) + 0.9 * np.eye(spins), one)


@pytest.fixture
def on_processor(monkeypatch):
    """The part of the GPU by NumPy."""

    def kernel(cell, cutoff, functional, rho, core, q, components, kernels):
        return wave_kernel(cell, rho.shape[1:], cutoff, rho, q, components).T

    part = SimpleNamespace(
        Rpa=reference.Calls, sphere=reference.sphere, occupy=reference.occupy,
        exchange_correlation_kernel=kernel,
        memory=lambda: {"free": 16e9, "reserved": 0.0, "in_use": 0.0},
        fft_grid=lambda cell, cutoff: (24, 24, 24),
    )  # fmt: skip
    monkeypatch.setattr(loader, "module", lambda: part)
    return part


@pytest.fixture(params=["processor", "gpu"])
def where(request):
    """The module of the GPU, and that which stands in for it."""
    return gpu.device() if request.param == "gpu" else request.getfixturevalue("on_processor")  # fmt: skip


W = np.linspace(0.1, 1.2, 23)


def loss(ground, mesh, q, cutoff=2.0, response=0.8, **settings):
    return energy_loss.inverse_dielectric(
        ground, "pbe_pw", cutoff, np.array(mesh), np.atleast_2d(q).astype(float), W, ETA,
        response, **settings,
    )  # fmt: skip


METAL = {"smearing": "fermi-dirac", "sigma": 0.03}


def test_the_response_is_the_sum_over_every_pair(monkeypatch, where):
    """Two spins in different potentials, of a metal, at a wave vector of the
    mesh beyond the first zone: against the sum over the ordered pairs of NumPy
    and the whole inverse of the equation of Dyson."""
    ground = model(monkeypatch, (1.0, 0.4), electrons=1.5, shift=0.05)
    counts, q = (2, 1, 3), np.array([-0.5, 0.0, 2 / 3])
    found, electrons = loss(ground, counts, q, **METAL)
    cell, grid = ground["cell"], ground["grid"]
    fields = rpa.field(None, None)[0]
    mesh = rpa.Mesh.of(counts, symmetries.identity(2))
    spheres = [loader.module().sphere(cell, k.tolist(), 2.0, list(grid))[0] for k in mesh.k]  # fmt: skip

    def hamiltonian(v):
        parts = np.fft.fftn(v) / v.size

        def at(k, m):
            between = np.mod(m[:, None] - m[None], grid)
            kinetic = 0.5 * np.square((m + k) @ crystal_b).sum(axis=1)
            return parts[tuple(np.moveaxis(between, -1, 0))] + np.diag(kinetic)

        return at

    crystal_b = 2 * math.pi * np.linalg.inv(cell).T
    crystals = [reference.Crystal(cell, counts, spheres, hamiltonian(v), lambda e: e * 0) for v in fields]  # fmt: skip
    e = np.concatenate([x for c in crystals for x in c.e])
    low, high = -2.0, 3.0
    for _ in range(100):
        level = 0.5 * (low + high)
        f = 1 / (1 + np.exp(np.clip((e - level) / 0.03, -700, 700)))
        low, high = (level, high) if f.sum() < 3.0 * len(mesh.k) else (low, level)
    for c in crystals:
        c.f = [1 / (1 + np.exp(np.clip((x - level) / 0.03, -700, 700))) for x in c.e]
    index = int(np.ravel_multi_index((1, 0, 2), counts))
    first_zone = mesh.k[index]
    g = loader.module().sphere(cell, first_zone.tolist(), 0.8, list(grid))[0]
    n = len(g)
    z = W + 1j * ETA
    x = [c.polarizability(index, g, z, 1.0) for c in crystals]
    chi0 = np.zeros((len(z), 2 * n, 2 * n), dtype=complex)
    chi0[:, :n, :n], chi0[:, n:, n:] = x
    square = np.square((g + first_zone) @ crystal_b).sum(axis=1)
    kernel = np.kron(np.ones((2, 2)), np.diag(4 * math.pi / square)).astype(complex)
    density = rpa.densities(None)[0]
    if hasattr(loader.module(), "potential_response_q_spins"):
        r = np.stack(np.meshgrid(*(np.arange(n) / n for n in grid), indexing="ij"), -1)
        for column in range(2 * n):
            change = np.zeros((2, *grid), dtype=complex)
            change[column // n] = np.exp(2j * math.pi * r @ g[column % n])
            part = loader.module().potential_response_q_spins(
                cell, 8.0, "pbe_pw", density, first_zone.tolist(), change
            )[1]
            part = np.fft.fftn(part, axes=(1, 2, 3)) / np.prod(grid)
            kernel[:, column] += part[(slice(None), *np.mod(g, grid).T)].ravel()
    else:
        kernel += wave_kernel(cell, grid, 8.0, density, first_zone, g)
    chi = np.linalg.inv(np.linalg.inv(chi0) - kernel)
    head = int(np.flatnonzero((g + first_zone == q).all(axis=1) | (np.abs(g + first_zone - q).max(axis=1) < 1e-9))[0])  # fmt: skip
    both = chi[:, [head, head, head + n, head + n], [head, head + n, head, head + n]]
    exact = 1 + 4 * math.pi / square[head] * both.sum(axis=1)
    # the shares of the nodes are all that parts them
    np.testing.assert_allclose(found[0], exact, atol=2e-3 * np.abs(exact - 1).max())
    moment = sum(
        ((c.f[i][:, None] - c.f[j][None]) * (c.e[j][None] - c.e[i][:, None]) * np.abs(rho[0]) ** 2).sum()
        for c in crystals
        for i in range(len(mesh.k))
        for j, rho in [c.products(i, index, g[head][None])]
    )  # fmt: skip
    assert electrons[0] == pytest.approx(moment / (len(mesh.k) * square[head]), rel=1e-7)  # fmt: skip


def test_free_electrons(monkeypatch, where):
    """Each plane wave by itself: chi0 is a sum over them, the response one
    of the random-phase approximation without local fields, and the sum rule
    exact."""
    ground = model(monkeypatch, (0.0,), electrons=1.5)
    cutoff, n, q = 2.5, 3, np.array([1 / 3, 1 / 3, 2 / 3])
    given = {"smearing": "fermi-dirac", "sigma": 0.05}
    found, electrons = loss(ground, [n] * 3, q, cutoff, 0.5, adiabatic=False, **given)
    assert electrons[0] == pytest.approx(3.0, rel=1e-5)
    b = 2 * math.pi * np.linalg.inv(ground["cell"]).T
    m = (np.indices((31,) * 3).reshape(3, -1).T - 15) / n
    e = 0.5 * np.square(m @ b).sum(axis=1)
    low, high = 0.0, 2.0
    near = e < 1.5
    m, e = m[near], e[near]
    for _ in range(60):
        level = 0.5 * (low + high)
        f = 1 / (1 + np.exp(np.clip((e - level) / 0.05, -700, 700)))
        low, high = (level, high) if 2 * f.sum() < 3 * n**3 else (low, level)
    square = np.square(q @ b).sum()
    d = (m @ b) @ (q @ b) + square / 2
    z = W + 1j * ETA
    volume = abs(np.linalg.det(ground["cell"]))
    chi0 = np.array([2 * (f * (1 / (x - d) - 1 / (x + d))).sum() for x in z]) / (n**3 * volume)  # fmt: skip
    exact = 1 / (1 - 4 * math.pi / square * chi0)
    np.testing.assert_allclose(found[0], exact, atol=2e-3 * np.abs(exact).max())


@pytest.mark.parametrize("electrons", [4.0, 1.5])
def test_the_symmetry_changes_nothing(monkeypatch, on_processor, electrons):
    ground = model(monkeypatch, electrons=electrons)
    settings = {} if electrons == 4 else METAL
    # of the mesh, off it, and one that only an operation with time reversal keeps
    q = [[0.5, 0.5, 0.0], [0.2, 0.2, 0.2], [0.5, 1.0, 0.5]]
    some = loss(ground, [2] * 3, q, **settings)
    ground["symmetric"] = False
    every = loss(ground, [2] * 3, q, **settings)
    np.testing.assert_allclose(some[0], every[0], rtol=1e-8)
    np.testing.assert_allclose(some[1], every[1], rtol=1e-8)
    assert np.abs(some[0][0] - some[0][1]).max() > 0.01
    if electrons == 4:
        assert (-some[0].imag > -1e-12).all()


def test_two_spins_in_one_potential_are_none(monkeypatch, on_processor):
    q = [[0.5, 0.0, 0.0], [0.3, 0.1, 0.0]]
    pair, one = (
        loss(model(monkeypatch, s), [2, 1, 1], q, adiabatic=False)
        for s in ((1.0, 1.0), (1.0,))
    )
    np.testing.assert_allclose(pair[0], one[0], rtol=1e-9)
    np.testing.assert_allclose(pair[1], one[1], rtol=1e-9)


@pytest.mark.parametrize("electrons", [4.0, 1.5])
def test_the_bands_solved_at_k_plus_q_are_those_of_the_mesh(
    monkeypatch, where, electrons
):
    """A wave vector of the mesh, its bands solved one by one as of any other."""
    ground = model(monkeypatch, (1.0, 1.0), electrons=electrons)
    settings = {} if electrons == 4 else METAL
    q = [[0.5, 1.0, 0.5], [0.5, 0.5, 0.0]]
    joined = loss(ground, [2] * 3, q, **settings)
    monkeypatch.setattr(energy_loss, "_ON_MESH", -1.0)
    solved = loss(ground, [2] * 3, q, **settings)
    np.testing.assert_allclose(solved[0], joined[0], rtol=1e-8)
    np.testing.assert_allclose(solved[1], joined[1], rtol=1e-8)


def test_two_processes(monkeypatch, on_processor):
    ground = model(monkeypatch, electrons=1.5)
    q = [[0.5, 0.0, 0.5], [0.1, 0.0, 0.0]]
    one = loss(ground, [2] * 3, q, **METAL)
    shared = SimpleNamespace(parts=[None, None], barrier=threading.Barrier(2, timeout=60))  # fmt: skip

    def run(rank):
        return loss(ground, [2] * 3, q, comm=Process(rank, shared), **METAL)

    with ThreadPoolExecutor(2) as pool:
        for two in pool.map(run, (0, 1)):
            np.testing.assert_allclose(two[0], one[0], rtol=1e-9)
            np.testing.assert_allclose(two[1], one[1], rtol=1e-9)


def test_a_density_that_vanishes(monkeypatch, on_processor):
    ground = model(monkeypatch, (1.0, 1.0))
    density = rpa.densities(None)[0]
    density[1, 3, 3, 3] = 1e-9
    with pytest.raises(ValueError, match='of the electrons with spin down falls .* kernel="rpa"'):  # fmt: skip
        loss(ground, [1] * 3, [0.5, 0.0, 0.0])
    assert np.isfinite(loss(ground, [1] * 3, [0.5, 0.0, 0.0], adiabatic=False)[0]).all()
    # the charge of a core counts as density, and without spin half of it is each
    core = np.full(density.shape[1:], 1e-3)
    monkeypatch.setattr(rpa, "densities", lambda ground: (density, core, None))
    loss(ground, [1] * 3, [0.5, 0.0, 0.0])
    alone = np.full((1, 12, 12, 12), 1.5e-5)
    monkeypatch.setattr(rpa, "densities", lambda ground: (alone, None, None))
    with pytest.raises(ValueError, match="the density falls"):
        loss(model_of_one(ground), [1] * 3, [0.5, 0.0, 0.0])


def model_of_one(ground):
    return {**ground, "spins": 1}


def test_the_loss_of_a_structure(monkeypatch, on_processor):
    """In eV and 1/Å, through the calculator."""
    ground = model(monkeypatch)
    on_processor.device_count, on_processor.set_device = lambda: 1, lambda _: None
    bohr = units.BOHR if hasattr(units, "BOHR") else 0.529177210544
    b = 2 * math.pi * np.linalg.inv(ground["cell"] * bohr).T
    field = {
        **ground, "fermi": 0.0, "bands": 4, "hubbard": None, "mesh": np.array([1, 1, 1]),
        "reciprocal": b,
    }  # fmt: skip
    monkeypatch.setattr(DFT, "_fixed_density", lambda self, system: field)
    dft = DFT(54.0, smearing="fixed", pseudopotentials={"Si": "Si.upf"})
    system = primitive_cell(build_crystal("diamond", 5.43, elements="Si"))
    structure = electronic_structure(system, dft)
    energies = W * HARTREE
    given = {"mesh": 2, "broadening": ETA * HARTREE, "cutoff": 20.0}
    result = structure.energy_loss(b[0] / 2, energies, **given)
    direct = energy_loss.inverse_dielectric(
        ground, "pbe", 54.0 / HARTREE, np.array([2] * 3), np.array([[0.5, 0, 0]]), W, ETA,
        20.0 / HARTREE,
    )  # fmt: skip
    np.testing.assert_allclose(result.inverse_epsilon, direct[0], rtol=1e-6)
    assert result.f_sum == pytest.approx(direct[1])
    assert result.temperature == 0 and result.mesh.tolist() == [2, 2, 2]
    assert not result.loss.flags.writeable or result.loss.shape == (1, len(W))
    bare = structure.energy_loss(b[0] / 2, energies, kernel="rpa", **given)
    assert np.abs(bare.loss - result.loss).max() > 1e-3
    # by default 0.05 to 50 eV, and 0.1 1/Å between the wave vectors
    seen = {}

    def computes(self, ground, mesh, q, energies, *rest):
        seen.update(mesh=mesh, energies=energies, rest=rest)
        return np.ones((len(q), len(energies)), dtype=complex), np.ones(len(q))

    monkeypatch.setattr(DFT, "_energy_loss", computes)
    monkeypatch.setattr(dft, "encut", 300.0)
    structure.energy_loss([1.0, 0.0, 0.0])
    assert seen["energies"][[0, -1]] == pytest.approx([0.05, 50.0])
    assert (np.linalg.norm(b, axis=1) / seen["mesh"] <= 0.1).all()
    assert len(set(seen["mesh"].tolist())) == 1  # of a cubic crystal
    assert seen["rest"] == (0.5, 80.0, True)
    # two warnings: a momentum below two steps, and steps too long for the width
    step = float(np.linalg.norm(b, axis=1).max()) / 20
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        structure.energy_loss([2.01 * step, 0.0, 0.0], mesh=20)
        with pytest.raises(UserWarning, match="shorter than two steps"):
            structure.energy_loss([1.99 * step, 0.0, 0.0], mesh=20)
        wide = 2 * 3.0 * step
        structure.energy_loss([3.0, 0.0, 0.0], mesh=20, broadening=1.01 * wide)
        with pytest.raises(UserWarning, match=f"or a broadening of {wide:.2g} eV"):
            structure.energy_loss([3.0, 0.0, 0.0], mesh=20, broadening=0.99 * wide)


@pytest.mark.parametrize(
    ("q", "settings", "message"),
    [
        ([0.0, 0.0, 0.0], {}, "dielectric_function"),
        ([1.0, 0.0], {}, r"\(Q, 3\)"),
        ([math.nan, 0.0, 0.0], {}, r"\(Q, 3\)"),
        ([1.0, 0.0, 0.0], {"energies": [0.0, 1.0]}, "energies"),
        ([1.0, 0.0, 0.0], {"broadening": 0.0}, "broadening"),
        ([1.0, 0.0, 0.0], {"kernel": "gga"}, "kernel"),
        ([1.0, 0.0, 0.0], {"cutoff": 60.0}, "cutoff"),
        ([1.0, 0.0, 0.0], {"mesh": 0, "cutoff": 20.0}, "mesh"),
        ([5.0, 0.0, 0.0], {"cutoff": 30.0, "mesh": 1}, "energy_loss: a wave vector lies beyond"),
    ],
)  # fmt: skip
def test_what_is_refused(monkeypatch, on_processor, q, settings, message):
    ground = model(monkeypatch)
    on_processor.device_count, on_processor.set_device = lambda: 1, lambda _: None
    b = 2 * math.pi * np.linalg.inv(ground["cell"] * 0.529177210544).T
    field = {**ground, "fermi": 0.0, "bands": 4, "hubbard": None, "mesh": np.ones(3), "reciprocal": b}  # fmt: skip
    monkeypatch.setattr(DFT, "_fixed_density", lambda self, system: field)
    dft = DFT(54.0, smearing="fixed", pseudopotentials={"Si": "Si.upf"})
    system = primitive_cell(build_crystal("diamond", 5.43, elements="Si"))
    with pytest.raises(InvalidParameter, match=message):
        electronic_structure(system, dft).energy_loss(q, **settings)


def result_of(loss, energies, temperature=0.0):
    return EnergyLoss(
        q=np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]), energies=energies,
        inverse_epsilon=1 - 1j * np.array(loss), f_sum=np.ones(2), volume=16.6,
        temperature=temperature, broadening=0.5, mesh=np.ones(3, dtype=np.int32),
    )  # fmt: skip


def test_the_plasmon_and_the_structure_factor():
    energies = np.arange(0.05, 400.0, 0.05)
    # a plasmon without damping but its width: -Im 1/eps of wp^2 / ((w + i eta)^2 - wp^2)
    wp, eta = 15.0, 0.1
    loss = -(wp**2 / ((energies + 1j * eta) ** 2 - wp**2)).imag
    result = result_of([loss, energies], energies)
    assert result.plasmon_energies[0] == pytest.approx(wp, abs=1e-3)
    assert math.isnan(result.plasmon_energies[1])  # still rising at the end
    assert not result.q.flags.writeable
    # the first moment: N Q^2 / 2, here with the density of the plasma frequency
    e2, hbar2_over_m = HARTREE * 0.529177210544, HARTREE * 0.529177210544**2
    electrons = 16.6 * wp**2 / (4 * math.pi * e2 * hbar2_over_m)
    moment = np.trapezoid(energies * result.structure_factor[0], energies)
    assert moment == pytest.approx(electrons * hbar2_over_m / 2, rel=2e-3)
    # detailed balance: S(w) - S(-w) = S(w) (1 - exp(-w / kT)) is that at 0 K
    hot = result_of([loss, energies], energies, 20000.0)
    kt = units.BOLTZMANN * 20000.0
    np.testing.assert_allclose(
        hot.structure_factor * (1 - np.exp(-energies / kt)), result.structure_factor
    )


def test_the_curves_are_drawn():
    result = result_of([[0.0, 1.0, 0.5], [0.0, 0.5, 1.0]], np.array([1.0, 2.0, 3.0]))
    ax = plot.energy_loss(result, lw=0.5)
    assert [x.get_label() for x in ax.lines] == ["1.00 1/Å", "2.00 1/Å"]
    np.testing.assert_allclose(ax.lines[1].get_ydata(), [0.0, 0.5, 1.0])
    assert ax.get_xlabel() == "energy loss (eV)"


# --- the GPU -----------------------------------------------------------------


def crystal(name, encut=250.0, **settings):
    gpu.device()
    lattice, a = {"Si": ("diamond", 5.43), "Al": ("fcc", 4.05)}[name]
    system = primitive_cell(build_crystal(lattice, a, elements=name))
    dft = DFT(encut, pseudopotentials={name: espresso.pseudo(f"{name}_std.upf")}, **settings)  # fmt: skip
    return electronic_structure(system, dft)


def test_silicon_with_and_without_its_symmetry_and_spin():
    """At a wave vector of low symmetry, with the translations of diamond."""
    given = {"kpoints": (2, 2, 2), "smearing": "gaussian", "sigma": 0.05, "tolerance": 1e-10}  # fmt: skip
    one = crystal("Si", **given)
    b = one._ElectronicStructure__fixed["reciprocal"]
    q = np.array([[2, 1, 0], [1, 1, 1]]) / 2 @ b
    w = np.arange(2.0, 40.0, 2.0)
    result = one.energy_loss(q, w, mesh=2, broadening=1.0)
    field = one._ElectronicStructure__fixed
    every = energy_loss.inverse_dielectric(
        {**field, "symmetric": False}, "pbe_pw", 250.0 / HARTREE, np.array([2] * 3),
        q @ np.linalg.inv(b), w / HARTREE, 1.0 / HARTREE, 80.0 / HARTREE,
        smearing="gaussian", sigma=0.05 / HARTREE,
    )  # fmt: skip
    np.testing.assert_allclose(result.inverse_epsilon, every[0], atol=1e-5)
    two = crystal("Si", magmoms={"Si": 0.0}, **given).energy_loss(q, w, mesh=2, broadening=1.0)  # fmt: skip
    np.testing.assert_allclose(two.inverse_epsilon, result.inverse_epsilon, atol=1e-5)
    np.testing.assert_allclose(two.f_sum, result.f_sum, atol=1e-5)
    # the loss holds its sum rule, here over what the nodes reach
    assert (result.loss > 0).all()


def test_the_relations_of_the_loss_of_aluminum():
    """Kramers and Kronig, and the sum rule of the loss."""
    structure = crystal("Al", kpoints=(6, 6, 6), smearing="fermi-dirac", sigma=0.3)
    b = structure._ElectronicStructure__fixed["reciprocal"]
    q = np.array([0, 1, 1]) / 6 @ b
    w = np.arange(0.05, 400.0, 0.05)
    found = structure.energy_loss(q, w, mesh=6)
    below = structure.energy_loss(q, 1e-3, mesh=6).inverse_epsilon[0, 0].real
    loss = found.loss[0]
    # beyond the last energy the loss of the width falls as 1 / w^3
    shape = np.trapezoid(loss / w, w)
    assert 1 - 2 / math.pi * shape == pytest.approx(below, abs=1e-3)
    e2 = HARTREE * 0.529177210544
    square = HARTREE * 0.529177210544**2
    plasma = 4 * math.pi * e2 * square / found.volume
    moment = np.trapezoid(w * loss, w) + 4 * 0.25 * plasma * found.f_sum[0] / w[-1]
    assert moment == pytest.approx(math.pi / 2 * plasma * found.f_sum[0], rel=5e-3)
    assert found.f_sum[0] == pytest.approx(3.0, rel=0.03)
