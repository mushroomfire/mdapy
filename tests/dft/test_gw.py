# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The quasiparticle energies of the GW approximation. On the processor: the
self-energy on the contour against the sum over its poles, the lattice sum of an
anisotropic crystal, the solutions of the equation, and the whole calculation on
bands by NumPy, with and without symmetry. On the GPU: the response at complex
frequencies, the screened interaction and its elements of random Hamiltonians
against NumPy, and silicon as two atoms, as a supercell and turned in space."""

import math
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from mdapy import Box, System
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.calculators._dft import gw, rpa
from mdapy.errors import InvalidParameter
from mdapy.properties.electronic import (
    QuasiparticleBandStructure,
    electronic_structure,
)
from mdapy.properties.phonons import primitive_cell
from mdapy.transform import replicate

from dft import espresso, gpu
from dft import rpa_reference as reference
from dft.test_rpa import Process, _model, _random, on_processor  # noqa: F401

HARTREE = 27.211386245988


def _problem(count=7, seed=0):
    """Bands on both sides of a gap, and an interaction of a few poles."""
    rng = np.random.default_rng(seed)
    bands = np.sort(np.concatenate([-rng.uniform(0.1, 1, count), rng.uniform(0.1, 3, 3 * count)]))  # fmt: skip
    held = bands < 0
    poles = rng.uniform(0.25, 2.0, 5)
    strength = 0.02 * rng.uniform(size=(len(bands), 5))
    side = np.where(held, 1.0, -1.0)[:, None]

    def exact(energies):
        x = np.asarray(energies)[:, None, None] - bands[:, None]
        return (strength / (x + side * poles)).sum(axis=(1, 2))

    def screened(z):  # (K, F, M)
        z = np.asarray(z, dtype=complex)[:, None, None]
        m = (strength * 2 * poles / (z * z - poles**2)).sum(axis=2).real
        return np.stack([m, 2 * m], axis=1)

    return bands, held, exact, screened


@pytest.mark.parametrize("seed", range(4))
def test_the_contour_is_the_sum_over_the_poles(seed):
    bands, held, exact, screened = _problem(seed=seed)
    w, weights = rpa.frequencies(40, gw._SCALE)
    w, weights = np.append(gw._STILL, w), np.append(0.0, weights)
    top, bottom = bands[held].max(), bands[~held].min()
    # within the gap, on the bands at its edges and a little beyond: no pole of the
    # response is near
    near = np.concatenate([np.linspace(top, bottom, 9), [top - 0.1, bottom + 0.1]])
    real = np.linspace(0, 0.2, 401)[1:]
    found = gw.correlation(
        near, bands, held, screened(1j * w), w, weights, screened(real), real, 0
    )
    np.testing.assert_allclose(found[0], exact(near), atol=2e-5)
    np.testing.assert_allclose(found[1], 2 * found[0], rtol=1e-12)
    # no band has a pole at the energy of an edge: no real frequencies there
    none = np.zeros((0, 2, len(bands)))
    edges = np.array([top, bottom])
    still = gw.correlation(edges, bands, held, screened(1j * w), w, weights, none[:, :, :0], real[:0], 0)  # fmt: skip
    np.testing.assert_allclose(still[0], exact(edges), atol=1e-7)


def test_an_energy_on_a_band_is_between_those_beside_it():
    bands, held, _, screened = _problem()
    w, weights = rpa.frequencies(16, gw._SCALE)
    w, weights = np.append(gw._STILL, w), np.append(0.0, weights)
    real = np.linspace(0, 1.2, 1201)[1:]
    for band in (0, int(held.sum()) - 1, int(held.sum()), int(held.sum()) + 2):
        e = bands[band] + np.array([-1e-7, 0.0, 1e-7])
        found = gw.correlation(
            e, bands, held, screened(1j * w), w, weights, screened(real + 0.01j), real, 0
        )[0]  # fmt: skip
        assert np.ptp(found) < 1e-5


def test_the_real_frequencies_reach_the_deepest_state():
    for top in (0.0, 0.3, 2.0):
        z = gw.real_frequencies(top, 0.05)
        assert z[-1].real >= top and z[0].real == pytest.approx(gw._STEP)
        steps = np.diff(z.real, prepend=0.0)
        below = z.real + steps < 0.05
        np.testing.assert_allclose(z.imag[~below], gw._WIDTH * steps[~below])
        assert below.any() and (z.imag[below] == gw._STILL).all()
        assert (np.diff(steps) > -1e-15).all()


def test_the_lattice_sum_in_a_metric():
    cell = 3.8 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0.3]])
    mesh, around = np.array([2, 3, 2]), gw.directions()
    bare = -rpa.madelung(cell, mesh)
    found, given = gw.head(np.array([np.eye(3), 7 * np.eye(3)]), cell, mesh, around)
    assert given == pytest.approx(bare)
    np.testing.assert_allclose(found, [0, bare / 7 - bare], atol=1e-10)
    # a direct sum: int - sum of exp(-s q.eps.q) 4 pi / (q.eps.q), which the
    # Gaussian makes short, and what it leaves out at q = 0
    eps = np.diag([2.0, 5.0, 11.0]) + 0.5
    b = 2 * math.pi * np.linalg.inv(cell * mesh[:, None]).T
    g = (np.indices((81, 81, 81)).reshape(3, -1).T - 40.0) @ b
    along = np.einsum("ga,ab,gb->g", g, eps, g)
    along = along[along > 1e-12]
    volume = abs(np.linalg.det(b)) / (2 * math.pi) ** 3  # 1 / (N Omega)
    values = []
    for s in (0.1, 0.05):
        whole = 4 * math.pi / (2 * math.pi) ** 3 * 2 * math.pi * math.sqrt(math.pi / s)
        whole /= math.sqrt(np.linalg.det(eps))
        values.append(whole - volume * (4 * math.pi * np.exp(-s * along) / along).sum())
    # without the Gaussian the term at q = 0 would be that of 1 - exp(-s q.eps.q)
    values = [v + 4 * math.pi * volume * s for v, s in zip(values, (0.1, 0.05))]
    assert values[0] == pytest.approx(values[1], rel=1e-8)
    assert gw.head(eps[None], cell, mesh, around)[0][0].real + bare == pytest.approx(values[0], rel=1e-8)  # fmt: skip
    # with an imaginary part the average over the directions: exact in the
    # isotropic limit
    odd = gw.head((3 + 1j) * np.eye(3)[None], cell, mesh, around)[0][0]
    assert odd == pytest.approx(bare / (3 + 1j) - bare, rel=1e-12)


def test_the_directions_average():
    around = gw.directions()
    q, weights = around[:, :3], around[:, 3]
    np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1.0)
    np.testing.assert_allclose((q * weights[:, None]).T @ q, np.eye(3) / 3, atol=1e-14)


def test_the_limit_is_that_of_the_energy():
    tails = np.array([1.0, 1.2, 1.5, 1.9, 2.4, 3.0, 3.8, 4.9])
    values = np.random.default_rng(0).normal(size=8)
    limit, half = gw.fits(tails) @ values
    assert (limit, abs(limit - half)) == pytest.approx(rpa.extrapolated(tails, values))


def test_the_equation_with_several_solutions():
    # S_c = a^2 / (E - p), of a pole with a small width: two solutions as of a
    # quadratic equation, and one on the pole itself, of no weight
    offsets = np.arange(-4.0, 4.0001, 0.02)
    a, p, width = 1.0, -0.513, 0.05
    shift, y = p + 1.0, offsets - p
    found = gw.solutions(shift, offsets, a**2 * y / (y * y + width**2))
    assert len(found) == 3 and found[2, 1] < 0
    for (e, z), y in zip(found, 0.5 + math.sqrt(1.25) * np.array([1.0, -1.0])):
        assert e == pytest.approx(p + y, abs=5e-3)
        assert z == pytest.approx(1 / (1 + a**2 / y**2), abs=5e-3)
    # one alone, and none
    line = gw.solutions(1.0, offsets, -0.25 * offsets)
    np.testing.assert_allclose(line, [[0.8, 0.8]], atol=1e-10)
    assert gw.solutions(90.0, offsets, 0 * offsets).shape == (0, 2)


def test_the_split_shells():
    for z, valence, shell in (
        (31, 13, "3d"), (32, 14, "3d"), (49, 13, "4d"), (82, 14, "5d"), (72, 26, "4f"),
        (57, 3, "5d"), (22, 4, "3d"),
    ):  # fmt: skip
        assert gw.split_shell(z, valence)[0] == shell
    for z, valence in (
        (31, 3), (31, 21), (30, 20), (14, 4), (20, 2), (22, 12), (49, 3), (56, 10),
        (72, 12), (82, 4), (8, 6),
    ):  # fmt: skip
        assert gw.split_shell(z, valence) is None


# --- bands by NumPy -----------------------------------------------------------

CUTOFF = 2.0
FEW = gw.directions(4)


@pytest.fixture
def model(monkeypatch, on_processor):  # noqa: F811
    def make(spins=1, **given):
        ground = _model(monkeypatch, spins)
        # exact for the isotropic tensors here, and faster
        monkeypatch.setattr(gw, "directions", lambda: FEW)
        monkeypatch.setattr(
            gw, "_valence_potential",
            lambda ground, functional: np.full((spins, 12, 12, 12), -0.3),
        )  # fmt: skip
        return {**ground, **given}

    return make


def _quasi(ground, mesh=(2, 2, 2), k=None, bands=(0, 7), **given):
    return gw.quasiparticles(ground, "pbe", CUTOFF, np.array(mesh), k, bands, **given)


NAMES = ("energies", "errors", "exchange", "correlation", "renormalization", "kohn_sham", "semilocal", "dielectric")  # fmt: skip


def test_with_and_without_symmetry(model):
    k = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.5], [-0.5, 1.0, 0.0]])
    some, every = _quasi(model(), k=k), _quasi(model(symmetric=False), k=k)
    for name in NAMES:
        np.testing.assert_allclose(some[name], every[name], atol=2e-9)
    np.testing.assert_allclose(some["semilocal"], -0.3, atol=1e-12)
    default = _quasi(model())
    assert default["kpoints"].shape == (3, 3)  # Γ, X and L
    np.testing.assert_allclose(default["energies"][0, 0], some["energies"][0, 0], atol=1e-10)  # fmt: skip


def test_bands_of_a_part_of_a_level(model):
    """A level is taken whole, whatever bands of it are asked for."""
    k = np.zeros((1, 3))
    whole, part = _quasi(model(), k=k), _quasi(model(), k=k, bands=(2, 4))
    np.testing.assert_allclose(part["energies"], whole["energies"][:, :, 2:5], atol=1e-12)  # fmt: skip
    assert part["bands"].tolist() == [2, 4]
    default = _quasi(model(), k=k, bands=None, mesh=(1, 1, 1))
    assert default["bands"].tolist() == [0, 7] and default["held"].tolist() == [4]


def test_two_spins_and_two_processes(model):
    given = {"mesh": (2, 1, 1), "bands": (2, 5)}
    one = _quasi(model(), **given)
    pair = _quasi(model(2), **given)
    for name in NAMES[:-1]:
        for spin in range(2):
            np.testing.assert_allclose(pair[name][spin], one[name][0], atol=1e-9)
    ground = model()
    shared = SimpleNamespace(parts=[None, None], barrier=threading.Barrier(2, timeout=60))  # fmt: skip
    with ThreadPoolExecutor(2) as pool:
        for two in pool.map(lambda rank: _quasi(ground, comm=Process(rank, shared), **given), (0, 1)):  # fmt: skip
            for name in NAMES:
                np.testing.assert_allclose(two[name], one[name], atol=1e-10)
    given["k"] = np.array([[0.1, 0.3, 0.0], [0.5, 0.0, 0.0]])
    one = _quasi(ground, **given)
    with ThreadPoolExecutor(2) as pool:
        for two in pool.map(lambda rank: _quasi(ground, comm=Process(rank, shared), **given), (0, 1)):  # fmt: skip
            for name in NAMES:
                np.testing.assert_allclose(two[name], one[name], atol=1e-10)


@pytest.mark.parametrize(("kept", "symmetric"), [(True, True), (False, False)])
def test_points_of_the_mesh_as_if_beyond_it(model, monkeypatch, kept, symmetric):
    """The bands at k + q solved for, kept or made again, are those of the mesh."""
    k = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.5], [-0.5, 1.0, 0.0]])
    ground = model(symmetric=symmetric)
    mesh = _quasi(ground, k=k)
    monkeypatch.setattr(gw, "_ON_MESH", -1.0)
    if not kept:
        monkeypatch.setattr(gw, "_ROOM", 0.0)
    found = _quasi(ground, k=k)
    for name in NAMES:
        np.testing.assert_allclose(found[name], mesh[name], atol=2e-9)
    np.testing.assert_array_equal(found["kpoints"], k)


def test_wave_vectors_beyond_the_mesh(model, monkeypatch):
    """Images of one wave vector, and one of the mesh beside them."""
    k = np.array([0.15, 0.4, -0.3])
    ground = model()
    r = rpa.Crystal.of(ground, "pbe", CUTOFF, None, "mdapy").operations.k_rotations()[-1]  # fmt: skip
    every = np.array([k, k + [1, 0, -2], -(r.T @ k), [0.5, 0, 0], r.T @ k])
    some = _quasi(ground, (2, 1, 1), every[:2], (2, 5))
    plain = _quasi(model(symmetric=False), (2, 2, 2), every, (2, 5))
    found = _quasi(ground, (2, 2, 2), every, (2, 5))
    mesh = _quasi(ground, (2, 2, 2), every[3:4], (2, 5))
    for name in NAMES[:-1]:
        x = found[name][0]
        np.testing.assert_allclose(x, plain[name][0], atol=2e-9)
        np.testing.assert_allclose(x[[1, 2, 4]], x[[0, 0, 0]], atol=2e-9)
        np.testing.assert_allclose(x[3], mesh[name][0, 0], atol=1e-10)
        np.testing.assert_allclose(some[name][0, 1], some[name][0, 0], atol=1e-10)
    assert np.abs(found["energies"][0, 3] - found["energies"][0, 0]).max() > 1e-3


@pytest.mark.parametrize("step", [1, 2])
def test_the_whole_is_the_sum_over_the_poles_of_the_response(model, monkeypatch, step):
    """One cutoff without a window and a few directions of q: then the poles of
    the response are the roots of D^2 + L+ L, and S_x and S_c plain sums. With a
    step of 2 the states are between the two wave vectors of the mesh."""
    monkeypatch.setattr(gw, "fits", lambda tails: np.array([[1.0] + [0.0] * 7] * 2))
    monkeypatch.setattr(rpa, "window", np.ones_like)
    # what a state adds with itself at q = 0 is the subject of another test
    monkeypatch.setattr(gw, "head", lambda x, *_: (np.zeros(x.shape[:2]), 0.0))
    half = math.sqrt(0.5)
    around = np.array([[1.0, 0, 0, 0.4], [0, half, half, 0.35], [0.6, 0, 0.8, 0.25]])  # fmt: skip
    ground = model(symmetric=False)
    monkeypatch.setattr(gw, "directions", lambda: around)
    counts, first, last = np.array([2, 1, 1]), 3, 4
    lines = np.array([[0.0, 0, 0], [0.5, 0, 0]]) + [0.5 * (step - 1) / step, 0, 0]
    found = _quasi(ground, counts, lines, (first, last))
    cell = ground["cell"]
    v = np.fft.fftn(rpa.field(ground, "pbe")[0][0]) / 1728

    def hamiltonian(k, m):
        between = np.mod(m[:, None] - m[None], 12)
        kinetic = 0.5 * np.square((m + k) @ (2 * math.pi * np.linalg.inv(cell).T)).sum(1)  # fmt: skip
        return v[tuple(np.moveaxis(between, -1, 0))] + np.diag(kinetic)

    # the wave vectors of a mesh with those between, those of the mesh the even ones
    fine = counts * [step, 1, 1]
    spheres = [
        reference.sphere(cell, [x / (2 * step), 0, 0], CUTOFF)[0]
        for x in range(2 * step)
    ]
    crystal = reference.Crystal(
        cell, fine, spheres, hamiltonian, lambda e: (np.arange(len(e)) < 4) * 1.0
    )
    scale = 1 / (2 * crystal.volume)

    def of_band(state, band):
        """S_c and S_x of one state but for its part with itself at q = 0."""
        e, total, exchange = crystal.e[state][band], 0.0, 0.0
        for q in range(0, 2 * step, step):
            point = crystal.points[q] / fine
            g, kinetic = reference.sphere(cell, point, CUTOFF / 2)[:2]
            g, size = g[kinetic > 1e-12], np.sqrt(2 * kinetic[kinetic > 1e-12])
            root = math.sqrt(4 * math.pi) / size
            j, r = crystal.products(state, q, g)
            w = root[:, None] * r[:, band]
            rows, d = [], []
            for i in range(0, 2 * step, step):
                there, rho = crystal.products(i, q, g)
                gap = crystal.e[there][None, 4:] - crystal.e[i][:4, None]
                part = root[:, None, None] * rho[:, :4, 4:]
                if q == 0:
                    slopes = crystal.velocities(i)[:, :4, 4:] / gap
                    part = np.concatenate([math.sqrt(4 * math.pi) * slopes, part])
                rows.append((part * np.sqrt(4 * scale * gap)).reshape(len(part), -1))
                d.append(gap.ravel())
            rows, d = np.concatenate(rows, axis=1), np.concatenate(d)
            x = e - crystal.e[j]
            side = np.where(np.arange(len(x)) < 4, 1.0, -1.0)
            g, kinetic = reference.sphere(cell, point, 4 * CUTOFF)[:2]
            g, kinetic = g[kinetic > 1e-12], kinetic[kinetic > 1e-12]
            squares = np.abs(crystal.products(state, q, g)[1][:, band, :4]) ** 2
            exchange -= scale * (2 * math.pi / kinetic @ squares).sum()
            for *way, share in around if q == 0 else [(0, 0, 0, 1.0)]:
                left = rows
                if q == 0:
                    left = np.concatenate([(np.array(way) @ rows[:3])[None], rows[3:]])
                roots, modes = np.linalg.eigh(np.diag(d**2) + left.conj().T @ left)
                roots = np.sqrt(roots)
                body = w.conj().T @ (left @ modes)[len(left) - len(w) :]
                terms = np.abs(body) ** 2 * scale / (2 * roots)
                total += share * (terms / (x[:, None] + side[:, None] * roots)).sum()
        return total, exchange

    bare = -rpa.madelung(cell, counts)
    for state in range(2):
        place = step * state + step - 1
        e = crystal.e[place]
        for k, band in enumerate((first, last)):
            level = np.flatnonzero(np.abs(e - e[band]) < 1e-6)
            total, exchange = np.mean([of_band(place, b) for b in level], axis=0)
            got = found["exchange"][0, state, k] + (bare if band < 4 else 0)
            assert got == pytest.approx(exchange, abs=1e-9)
            energies, values = found["tables"][0][state][k]
            middle = len(energies) // 2
            assert energies[middle] == pytest.approx(e[band], abs=1e-12)
            assert values[middle] == pytest.approx(total, abs=1e-6)


# --- through the calculator ---------------------------------------------------


@pytest.fixture
def silicon(monkeypatch, model, on_processor):  # noqa: F811
    ground = model()
    on_processor.device_count, on_processor.set_device = lambda: 1, lambda _: None
    for atom in ground["pseudos"]:
        atom.ultrasoft, atom.functional, atom.element = False, "PBE", "Si"
    field = {
        **ground, "fermi": 1.5, "energy": -200.0, "entropy": 0.0, "bands": 4,
        "hubbard": None, "mesh": np.array([1, 1, 1]),
        "reciprocal": 2 * math.pi * np.linalg.inv(ground["cell"] * 0.529177).T,
    }  # fmt: skip
    monkeypatch.setattr(DFT, "_fixed_density", lambda self, system: field)
    dft = DFT(54.0, smearing="fixed", pseudopotentials={"Si": "Si.upf"})
    system = primitive_cell(build_crystal("diamond", 5.43, elements="Si"))
    return electronic_structure(system, dft), ground


def test_the_result(silicon, monkeypatch):
    structure, ground = silicon
    found = structure.gw(bands=[2, 5])
    direct = gw.quasiparticles(ground, "pbe", 54.0 / HARTREE, np.ones(3), None, (2, 5))
    for name in ("energies", "kohn_sham"):
        np.testing.assert_allclose(
            getattr(found, name), direct[name] * HARTREE - 1.5, atol=1e-9
        )
    for name in ("exchange", "correlation", "semilocal", "errors", "cutoffs"):
        np.testing.assert_allclose(getattr(found, name), direct[name] * HARTREE)
    assert found.fermi == 1.5 and found.mesh.tolist() == [1, 1, 1]
    e = found.energies[0, 0]
    assert found.gap == found.direct_gap == pytest.approx(e[2:].min() - e[:2].max())
    # the equation holds at the energy
    parts = found.kohn_sham + found.exchange + found.correlation - found.semilocal
    np.testing.assert_allclose(found.energies, parts, atol=1e-6)
    energies, values = found.self_energy(0, 3)
    assert np.interp(found.energies[0, 0, 1], energies, values) == pytest.approx(
        found.correlation[0, 0, 1], abs=1e-2
    )
    values[:] = 0  # a copy
    assert found.self_energy(0, 3)[1].any()
    for which in ((0, 1), (0, 6), (1, 3), (-1, 3), (0, 3, 1)):
        with pytest.raises(InvalidParameter, match="self_energy: .* must be from"):
            found.self_energy(*which)
    assert structure.gw(bands=[1, 3]).gap == math.inf


def test_along_a_path(silicon):
    """Each wave vector once, in the order of the path, and what is off the mesh
    as by gw."""
    structure, _ = silicon
    path = [[("X", (0.5, 0, 0)), ("G", (0, 0, 0)), ("X", (0.5, 0, 0))], [("G", (0, 0, 0)), ("Y", (0, 0.5, 0))]]  # fmt: skip
    found = structure.gw_band_structure(path, points=3, bands=[3, 4])
    assert isinstance(found, QuasiparticleBandStructure)
    line = np.array([[0.5, 0, 0], [0.25, 0, 0], [0, 0, 0], [0, 0.25, 0], [0, 0.5, 0]])
    at = [0, 1, 2, 2, 1, 0, 2, 3, 4]
    np.testing.assert_allclose(found.kpoints, line[at])
    one = structure.gw(line, bands=[3, 4])
    for name in ("energies", "kohn_sham", "errors", "renormalization"):
        np.testing.assert_allclose(getattr(found, name), getattr(one, name)[:, at], atol=1e-9)  # fmt: skip
    for a, b in zip(found.self_energy(7, 4), one.self_energy(3, 4)):
        np.testing.assert_allclose(a, b, atol=1e-9)
    assert [name for _, name in found.labels] == ["X", "G", "X|G", "Y"]
    steps = np.diff(found.distances)
    assert steps[2] == steps[5] == 0 and (np.delete(steps, [2, 5]) > 0).all()
    assert found.gap == one.gap


def test_bands_that_cross_beyond_the_mesh(silicon, monkeypatch):
    structure, _ = silicon
    monkeypatch.setattr(gw._Beyond, "edges", property(lambda _: (1.0, 0.5), lambda *_: None), raising=False)  # fmt: skip
    with pytest.raises(InvalidParameter, match="a gap on the mesh, but not at the wave"):  # fmt: skip
        structure.gw([0.1, 0.0, 0.0], bands=[3, 4])


def test_doubtful_energies_are_told(silicon, monkeypatch):
    structure, _ = silicon
    structure._ElectronicStructure__fixed["symmetric"] = False
    monkeypatch.setattr(gw, "LEAST_RENORMALIZATION", 0.999)
    with pytest.warns(UserWarning, match=r"2 of 2 energies are doubtful, the first of band 3 at \[0.0, 0.0, 0.0\]"):  # fmt: skip
        assert structure.gw(bands=[3, 4]).doubtful.all()
    with warnings.catch_warnings():  # a band away from the gap is marked alone
        warnings.simplefilter("error")
        assert structure.gw(bands=[0, 0]).doubtful.all()


def test_an_energy_beyond_the_table_is_on_the_line(silicon, monkeypatch):
    structure, _ = silicon
    structure._ElectronicStructure__fixed["symmetric"] = False
    whole = structure.gw(bands=[3, 4])
    monkeypatch.setattr(gw, "solutions", lambda *_: np.zeros((0, 2)))
    with pytest.warns(UserWarning, match="doubtful"):
        line = structure.gw(bands=[3, 4])
    np.testing.assert_allclose(line.energies, whole.energies, atol=0.1)


@pytest.mark.parametrize(
    ("given", "words"),
    [
        ({"cutoff": 40.0}, "cutoff must be positive and at most two thirds"),
        ({"kpoints": [0.0, 0.0]}, r"kpoints are \(K, 3\)"),
        ({"bands": [3]}, "bands are the first and the last band"),
        ({"bands": [5, 3]}, "bands lie between 0 and"),
        ({"bands": [0, 9999]}, "bands lie between 0 and"),
        ({"bands": [0, 113], "kpoints": [0.5, 0, 0]}, "bands lie between 0 and"),
    ],
)
def test_what_is_not_there(silicon, given, words):
    with pytest.raises(InvalidParameter, match=words):
        silicon[0].gw(**given)


def test_what_does_not_go(silicon, on_processor):  # noqa: F811
    structure, ground = silicon
    atom = structure._ElectronicStructure__fixed["pseudos"][0]
    atom.element, atom.valence = "Ga", 13.0
    with pytest.raises(InvalidParameter, match="of Ga holds 3d electrons and leaves 3s and 3p in its core"):  # fmt: skip
        structure.gw()
    atom.element, atom.valence = "Al", 3.0  # six electrons: no gap
    with pytest.raises(InvalidParameter, match="metals are not taken"):
        structure.gw()
    atom.element, atom.valence = "Si", 4.0
    on_processor.memory = lambda: {"free": 1e9, "reserved": 0, "in_use": 0}
    with pytest.raises(InvalidParameter, match="gw: all .* a smaller cell"):
        structure.gw()


def test_the_potential_of_the_valence(monkeypatch, on_processor):  # noqa: F811
    """What is left of both potentials without that of Hartree."""
    grid = (8, 8, 8)
    x = np.arange(8) / 8
    wave = np.cos(2 * math.pi * x)[:, None, None] * np.ones(grid)
    density = 0.3 + 0.1 * wave
    hartree = 4 * math.pi / (2 * math.pi / 5.0) ** 2 * 0.1 * wave

    def potentials(cell, cutoff, functional, rho):
        return -2.0 * rho + hartree, None

    on_processor.potentials = potentials
    ground = {"cell": 5.0 * np.eye(3), "density_cutoff": 4.0, "grid": grid, "density": density}  # fmt: skip
    found = gw._valence_potential(ground, "pbe")
    np.testing.assert_allclose(found, -2.0 * density[None], atol=1e-12)


# --- the GPU -----------------------------------------------------------------


@pytest.mark.parametrize("spins", [1, 2])
def test_the_elements_are_those_of_numpy(spins):
    def occupations(e):
        return (np.arange(len(e)) < 3) * 1.0

    counts = (3, 1, 2)
    _dft, response, crystals = _random(spins, counts, occupations)
    e, mesh = response.solve(), response.mesh
    response.occupy(np.broadcast_to(occupations(e[0, 0]), e.shape))
    full, w = 2.0 / spins, np.array([1e-6, 0.4])
    z = np.array([0.3 + 0.05j, 1.1 + 0.2j])
    every = np.arange(len(mesh.points), dtype=np.int32)
    around = np.array([[1.0, 0, 0, 0.7], [0, 0.6, 0.8, 0.3]])
    shares = np.array([[1.5, -0.5], [0.0, 1.0]])
    for q in (0, 1, 3):
        zero = q == 0
        g, kinetic, _, _ = _dft.sphere(response.cell, mesh.k[q].tolist(), 0.9, response.grid)  # fmt: skip
        g, kinetic = np.ascontiguousarray(g[kinetic > 1e-12]), kinetic[kinetic > 1e-12]
        n, roots = len(g), 1 / np.sqrt(2 * kinetic)
        calls = response.calls
        calls.begin(g, roots, w, zero, z.tolist())
        second, shift = mesh.moved(q)
        for s in range(spins):
            calls.add(s, every, second, shift, 2 * full / (len(every) * response.volume))  # fmt: skip
        # the imaginary frequencies of NumPy, w -> -i z
        both = np.append(w, -1j * z)
        exact = sum(c.response(q, g, both, full) for c in crystals)
        x = calls.matrices().transpose(0, 2, 1)
        np.testing.assert_allclose(x, exact, atol=1e-7 * np.abs(exact).max())
        windows = np.array([np.linspace(1, 0.3, n), np.linspace(0.9, 0.5, n)])
        sizes = np.array([n, n - 4], dtype=np.int32)
        tensors = calls.screen(sizes, windows, shares, around)
        numpy = SimpleNamespace(
            x=exact.transpose(0, 2, 1), g=g, w=both, zero=zero, count=2
        )
        found = reference.Calls.screen(numpy, sizes, windows, shares, around)
        assert tensors.shape == ((2, 4, 3, 3) if zero else (2, 0, 3, 3))
        if zero:
            np.testing.assert_allclose(tensors, found, rtol=1e-6, atol=1e-6)
        # in another order of the components, with phases, and conjugated or not
        order = np.random.default_rng(q).permutation(n)
        rng = np.random.default_rng(1)
        phases = np.exp(2j * math.pi * rng.uniform(size=n))
        for conjugate, (s, k, first, count) in zip((False, True), ((0, 1, 0, 3), (spins - 1, 4, 2, 2))):  # fmt: skip
            j, rho = crystals[s].products(k, q, g[order])
            assert j == second[k]
            kept = len(crystals[s].e[j])
            states = [s, k, j, first, count]
            a, b = calls.elements(
                states, shift[k].tolist(), np.ascontiguousarray(g[order]), phases,
                conjugate, 2, 9,
            )  # fmt: skip
            rho = rho[:, first : first + count]
            rho = (rho.conj() if conjugate else rho) * (phases * roots * math.sqrt(4 * math.pi))[:, None, None]  # fmt: skip
            m = np.einsum("gnm,fkgh,hnm->fkmn", rho.conj(), numpy.left, rho, optimize=True).real  # fmt: skip
            top = 1e-7 * np.abs(m).max()
            np.testing.assert_allclose(a.reshape(2, 2, kept, count), m[:2], atol=top)
            np.testing.assert_allclose(b.reshape(2, 2, 7, count), m[2:, :, 2:9], atol=top)  # fmt: skip
            # the exchange
            size = calls.exchange_grid
            v = np.random.default_rng(2).uniform(size=np.prod(size))
            box = np.stack(np.unravel_index(np.arange(len(v)), size), -1)
            half = np.array(size) // 2
            _, rho = crystals[s].products(k, q, (box + half) % size - half)
            squares = np.square(np.abs(rho[:, first : first + count, :3])).sum(axis=2)
            np.testing.assert_allclose(calls.exchange_of(states, shift[k].tolist(), v), v @ squares, rtol=1e-9)  # fmt: skip
    v = np.random.default_rng(3).uniform(size=np.prod(response.grid))
    c, m = crystals[0].c[2], crystals[0].spheres[2]
    box = np.zeros((4, *response.grid), dtype=complex)
    box[(slice(None), *np.mod(m, response.grid).T)] = c[:, 1:5].T
    squares = np.abs(np.fft.ifftn(box, axes=(1, 2, 3)) * len(v)) ** 2
    np.testing.assert_allclose(
        response.calls.expectations([0, 2, 0, 1, 4], v),
        (squares * v.reshape(response.grid)).mean(axis=(1, 2, 3)), rtol=1e-9,
    )  # fmt: skip


@pytest.mark.parametrize("spins", [1, 2])
def test_the_real_bands_of_gamma_give_what_the_complex_ones_do(spins):
    def occupations(e):
        return (np.arange(len(e)) < 3) * 1.0

    w, z = np.array([1e-6, 0.4]), np.array([0.3 + 0.05j, 1.1 + 0.2j])
    around = np.array([[1.0, 0, 0, 0.7], [0, 0.6, 0.8, 0.3]])
    shares, one = np.array([[1.5, -0.5], [0.0, 1.0]]), np.zeros(1, dtype=np.int32)
    none, found = np.zeros((1, 3), dtype=np.int32), []
    for real in (False, True):
        _dft, response, _ = _random(spins, (1, 1, 1), occupations, real=real)
        calls, e = response.calls, response.solve()
        assert type(calls).__name__ == ("GammaRpa" if real else "Rpa")
        response.occupy(np.broadcast_to(occupations(e[0, 0]), e.shape))
        g, kinetic, _, _ = _dft.sphere(response.cell, [0.0] * 3, 0.9, response.grid)
        g, kinetic = np.ascontiguousarray(g[kinetic > 1e-12]), kinetic[kinetic > 1e-12]
        order = np.argsort(kinetic, kind="stable")
        g, kinetic = np.ascontiguousarray(g[order]), kinetic[order]
        n = len(g)
        calls.begin(g, 1 / np.sqrt(2 * kinetic), w, True, z.tolist())
        for s in range(spins):
            calls.add(s, one, one, none, 0.3)
        # a process without a share adds nothing
        calls.add(0, one[:0], one[:0], none[:0], 0.3)
        x = calls.matrices()
        calls.set_matrices(x)
        if real:
            # the functions of the rows: the limits, then cosine and sine of each G
            half = [m for m in g.tolist() if m[::-1] > [0, 0, 0]]
            at = {tuple(m): i for i, m in enumerate(g.tolist())}
            turn = np.zeros((n + 3, n + 3), dtype=complex)
            turn[:3, :3] = np.eye(3)
            for i, m in enumerate(half):
                a, b = 3 + at[tuple(m)], 3 + at[tuple(-np.array(m))]
                turn[3 + 2 * i, [a, b]] = math.sqrt(0.5)
                turn[4 + 2 * i, [a, b]] = np.array([-1j, 1j]) * math.sqrt(0.5)
            x = np.concatenate([x[:2], x[2::2] + 1j * x[3::2]])
            was = np.einsum("ai,fij,bj->fab", turn, found[0][0].transpose(0, 2, 1), turn.conj())  # fmt: skip
            # the limits come with a factor i or -i, which their wings lose
            np.testing.assert_allclose(x[:, :3, :3], was[:, :3, :3], atol=1e-9)
            np.testing.assert_allclose(x[:, 3:, 3:], was[:, 3:, 3:], atol=1e-9)
            np.testing.assert_allclose(np.abs(x[:, :3, 3:]), np.abs(was[:, :3, 3:]), atol=1e-9)  # fmt: skip
            x = found[0][0]
        windows = np.stack([1 - 0.5 * kinetic, 0.9 - 0.3 * kinetic])
        sizes = np.array([n, (kinetic < kinetic[-1] - 1e-9).sum()], dtype=np.int32)
        assert sizes[1] < n
        parts = [x, e, calls.screen(sizes, windows, shares, around)]
        v = np.random.default_rng(1).uniform(size=response.grid)
        phase = np.ones(n, dtype=complex)
        box = np.stack(np.meshgrid(*(np.rint(np.fft.fftfreq(i, 1 / i)) for i in calls.exchange_grid), indexing="ij"), axis=-1)  # fmt: skip
        coulomb = rpa.coulomb(np.square(box @ response.reciprocal).sum(-1)).ravel()
        for s in range(spins):
            states = [s, 0, 0, 1, 4]
            parts += calls.elements(states, [0, 0, 0], g, phase, False, 2, 7)
            parts.append(calls.exchange_of(states, [0, 0, 0], coulomb))
            parts.append(calls.expectations(states, v.ravel()))
        found.append(parts)
        if real:
            with pytest.raises(ValueError, match="the components of Gamma"):
                calls.elements([0, 0, 0, 1, 4], [0, 0, 0], g, 1j * phase, False, 2, 7)
            for wrong in ([0, 0, 1, 1, 4], [0, 0, 0, 1, 9999]):
                with pytest.raises(ValueError, match="Gamma alone|were not kept"):
                    calls.exchange_of(wrong, [0, 0, 0], coulomb)
            with pytest.raises(ValueError, match="those of Gamma"):
                calls.solve(0, 0, [0.5, 0, 0])
            with pytest.raises(ValueError, match="both G and -G"):
                calls.begin(g[1:], 1 / np.sqrt(2 * kinetic[1:]), w, True)
    for a, b in zip(*found):
        np.testing.assert_allclose(b, a, atol=1e-9 * max(1, np.abs(a).max()))


def _structure(system, encut=200.0, elements=("Si",), **settings):
    gpu.device()
    settings = {"smearing": "fixed", "kpoints": (2, 2, 2), "tolerance": 1e-10, **settings}  # fmt: skip
    files = {x: espresso.pseudo(f"{x}_std.upf") for x in elements}
    return electronic_structure(system, DFT(encut, pseudopotentials=files, **settings))


def _diamond():
    return primitive_cell(build_crystal("diamond", 5.43, elements="Si"))


def test_silicon_with_and_without_its_symmetry_and_spins():
    structure = _structure(_diamond())
    some = structure.gw()
    field = structure._ElectronicStructure__fixed
    every = gw.quasiparticles(
        {**field, "symmetric": False}, "pbe_pw", 200 / HARTREE, field["mesh"],
        some.kpoints, (0, 7),
    )  # fmt: skip
    for name in ("exchange", "correlation", "semilocal", "errors"):
        np.testing.assert_allclose(getattr(some, name), every[name] * HARTREE, atol=2e-6)  # fmt: skip
    assert 0.5 < some.gap < 2.0 and 2.5 < some.direct_gap < 3.5
    two = _structure(_diamond(), magmoms={"Si": 0.0}, smearing="gaussian", sigma=0.01)
    pair = two.gw()
    for spin in range(2):
        np.testing.assert_allclose(pair.energies[spin] + pair.fermi, some.energies[0] + some.fermi, atol=1e-4)  # fmt: skip


def test_silicon_in_real_arithmetic(monkeypatch):
    """A cell with Γ alone: real bands against the complex ones."""
    part, results = gpu.device(), []
    cell = replicate(_diamond(), (2, 1, 1))
    for kind in (part.GammaRpa, part.Rpa):
        monkeypatch.setattr(part, "GammaRpa", kind)
        results.append(
            _structure(cell, encut=150.0, kpoints=(1, 1, 1)).gw(bands=[4, 11])
        )
    a, b = results
    for name in ("energies", "exchange", "correlation", "semilocal", "errors", "dielectric"):  # fmt: skip
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), atol=1e-7)


def test_silicon_is_its_supercell():
    """The wave vectors of a mesh are those of the repeated cell at Γ."""
    one = _structure(_diamond()).gw()
    large = replicate(_diamond(), (2, 2, 2))
    many = _structure(large, kpoints=(1, 1, 1)).gw(bands=[28, 35])
    # the highest level at Γ and, folded back, the lowest empty one at X
    top, bottom = one.energies.max(axis=(0, 1))[3], one.energies.min(axis=(0, 1))[4]
    assert many.energies[0, 0, 3] + many.fermi == pytest.approx(top + one.fermi, abs=2e-3)  # fmt: skip
    assert many.energies[0, 0, 4] + many.fermi == pytest.approx(bottom + one.fermi, abs=2e-3)  # fmt: skip


@pytest.mark.parametrize("kept", [True, False])
def test_silicon_beyond_its_mesh(monkeypatch, kept):
    """Wave vectors of the mesh as if it did not hold them, one between them with
    its images and without symmetry, and a path."""
    structure = _structure(_diamond())
    k = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.0, 0.5], [0.15, 0.4, -0.3]])
    mesh, one = structure.gw(k[:3]), structure.gw(k[3])
    monkeypatch.setattr(gw, "_ON_MESH", -1.0)
    if not kept:
        monkeypatch.setattr(gw, "_ROOM", 0.0)
    found = structure.gw(k)
    for name in ("energies", "exchange", "correlation", "errors", "semilocal"):
        x = getattr(found, name)[0]
        np.testing.assert_allclose(x[:3], getattr(mesh, name)[0], atol=2e-6)
        np.testing.assert_allclose(x[3], getattr(one, name)[0, 0], atol=2e-6)
    field = structure._ElectronicStructure__fixed
    plain = gw.quasiparticles(
        {**field, "symmetric": False}, "pbe_pw", 200 / HARTREE, field["mesh"], k[3:], (0, 7),
    )  # fmt: skip
    for name in ("exchange", "correlation"):
        np.testing.assert_allclose(getattr(one, name), plain[name] * HARTREE, atol=2e-6)


def test_an_anisotropic_crystal_turned_in_space():
    """The average over the directions of q and the lattice sum hold no axis."""
    cell = (
        2.715 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]) @ np.diag([1.0, 1.0, 1.15])
    )
    turn = np.linalg.qr(np.random.default_rng(4).normal(size=(3, 3)))[0]
    turn *= np.sign(np.linalg.det(turn))
    found = []
    for r in (np.eye(3), turn):
        vectors = cell @ r.T
        system = System(
            np.array([[0.0] * 3, [0.25] * 3]) @ vectors, Box(vectors), elements=["Si"] * 2
        )  # fmt: skip
        found.append(_structure(system, kpoints=(2, 2, 1)).gw([[0, 0, 0], [0.5, 0, 0]]))
    a, b = found
    np.testing.assert_allclose(b.dielectric, turn @ a.dielectric @ turn.T, atol=1e-3)
    assert np.ptp(np.linalg.eigvalsh(a.dielectric)) > 1
    np.testing.assert_allclose(b.energies + b.fermi, a.energies + a.fermi, atol=1e-3)
