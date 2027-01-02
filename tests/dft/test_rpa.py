# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The energy with exact exchange and the correlation of the random-phase
approximation. On the processor: the frequencies against the exact energy of a
transition, the energy of the infinite electron gas against that of Perdew and
Wang, the parts of the sums over wave vectors, and the images of the bands. On
the GPU: the response and the exchange of random Hamiltonians against NumPy, the
empty lattice against the electron gas, and silicon."""

import math
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.calculators._dft import loader, radial, rpa
from mdapy.calculators._dft import symmetry as symmetries
from mdapy.errors import InvalidParameter
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell

from dft import espresso, gpu, hamiltonians
from dft import rpa_reference as reference

HARTREE = 27.211386245988
FCC = 3.8 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0.0]])


def test_the_frequencies_give_the_exact_energy_of_a_transition():
    scale = rpa.frequency_scale(16, 0.15, 60.0)
    d = np.geomspace(0.15, 60.0, 77)
    for errors in rpa._pair_errors(16, scale, d, 0.1 / (1 + d) ** 2):
        assert np.abs(errors).max() * HARTREE < 1e-5
    coarse = rpa._pair_errors(8, scale, d, 0.1 / (1 + d) ** 2)[0]
    assert np.abs(coarse).max() * HARTREE > 1e-5


def test_the_logarithm_is_the_plasmon_formula_and_its_second_order_mp2():
    # a random problem of pairs: the sum of the modes less that of the pairs,
    # and in second order -2 |V|^2 / (D + D')
    rng = np.random.default_rng(1)
    m, d = 0.15 * rng.normal(size=(5, 8)), rng.uniform(0.1, 2.0, 8)
    v = m.T @ m
    w, weights = rpa.frequencies(200, 1.0)
    x = np.array([(m * (4 * d / (d**2 + y**2))) @ m.T for y in w])
    modes = np.linalg.eigvalsh(np.diag(d**2) + 4 * np.sqrt(np.outer(d, d)) * v)
    energy = np.linalg.slogdet(np.eye(5) + x)[1] - np.trace(x, axis1=1, axis2=2)
    plasmons = (np.sqrt(modes) - d).sum() / 2 - np.trace(v)
    assert weights @ energy / (2 * math.pi) == pytest.approx(plasmons, rel=1e-10)
    second = -0.5 * np.einsum("wij,wji->w", x, x) @ weights / (2 * math.pi)
    assert second == pytest.approx(-2 * (v**2 / (d[:, None] + d)).sum(), rel=1e-10)


@pytest.mark.parametrize("rs", [1.0, 2.0, 5.0])
def test_the_infinite_electron_gas(rs):
    # the fit of Perdew and Wang, Phys. Rev. B 45, 13244 (1992), to the energies
    # of the random-phase approximation, its constants as in libxc 5.1.7 (MPL-2.0)
    series = 5.1486 * rs**0.5 + 1.6483 * rs + 0.23647 * rs**1.5 + 0.20614 * rs**1.75
    fit = math.log1p(1 / (2 * 0.031091 * series))
    fit *= -2 * 0.031091 * (1 + 0.082477 * rs)
    assert reference.infinite_gas(rs) == pytest.approx(fit, abs=7e-5)


def test_the_window_falls_over_the_last_fifth():
    x = np.array([0.0, 0.8, 0.9, 1.0, 3.0])
    np.testing.assert_allclose(rpa.window(x), [1, 1, 0.5, 0, 0], atol=1e-15)


def test_the_tail_is_the_sum_over_the_lattice():
    cell, mesh = FCC + np.diag([0.0, 0.3, 0.6]), np.array([2, 1, 3])
    cutoffs = np.array([3.0, 2.0])
    b = 2 * math.pi * np.linalg.inv(cell).T / mesh[:, None]
    g = np.indices((121, 61, 181)).reshape(3, -1).T - [60, 30, 90]
    square = np.square(g[g.any(axis=1)] @ b).sum(axis=1)
    top = 60.0  # inside the box
    square = square[square < top]
    far = math.sqrt(top)
    for cutoff, tail in zip(cutoffs, rpa.lattice_tail(cell, mesh, cutoffs)):
        lost = 1 - rpa.window(square / (2 * cutoff)) ** 2
        beyond = abs(np.linalg.det(cell)) / (6 * math.pi**2 * far**3)
        direct = (lost * square**-3.0).sum() / mesh.prod() + beyond
        assert tail == pytest.approx(direct, rel=2e-3)
    value, error = rpa.extrapolated(np.arange(8.0), 3 - 2 * np.arange(8.0))
    assert (value, error) == pytest.approx((3.0, 0.0), abs=1e-12)


def test_the_constants_of_the_coulomb_interaction():
    # the Madelung constant of a cubic cell
    cubic = rpa.madelung(5.0 * np.eye(3), [2, 2, 2])
    assert cubic == pytest.approx(-2.837297479480620 / 10.0, rel=1e-10)
    # of the interaction within a radius: continuous at zero
    close = rpa.coulomb(np.array([0.0, 1e-8, 4.0]), 3.0)
    assert close[0] == pytest.approx(close[1], rel=1e-6)
    assert close[2] == pytest.approx(math.pi * (1 - math.cos(6.0)))
    assert rpa.coulomb(np.array([0.0, 4.0])).tolist() == [0.0, math.pi]


def test_the_average_over_the_directions():
    turn = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
    tensor = turn @ np.diag([2.0, 2.0, 5.0]) @ turn.T
    # ln(2 + 3 z^2) over z
    r = math.sqrt(2 / 3)
    exact = math.log(5.0) - 2 + 2 * r * math.atan(1 / r)
    found = rpa.directional_logarithm(np.array([tensor, 7 * np.eye(3)]))
    np.testing.assert_allclose(found, [exact, math.log(7.0)], rtol=1e-8)


def test_the_images_of_the_bands():
    """Bands that an operation with a translation and time reversal move have
    the density that it moves."""
    cell = 7.0 * np.eye(3)
    r, t = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]), np.array([0.25, 0.5, 0.0])
    ops = symmetries.Symmetry(
        np.array([np.eye(3, dtype=int), r]), np.array([np.zeros(3), t]),
        np.array([np.eye(3), r]), np.zeros((2, 1), dtype=int),
    )  # fmt: skip
    mesh = rpa.Mesh.of([3, 3, 2], ops)
    assert mesh.weights.sum() == pytest.approx(1.0)
    assert len(mesh.first) < len(mesh.points)
    rng = np.random.default_rng(3)
    all_g = np.indices((7, 7, 7)).reshape(3, -1).T - 3

    def sphere(k):
        return all_g[np.square((k + all_g) @ np.linalg.inv(cell)).sum(1) < 0.05]

    x = rng.uniform(size=(5, 3))
    for i, k in enumerate(mesh.k):
        k_first = mesh.k[mesh.first[mesh.owner[i]]]
        m, m_first = sphere(k), sphere(k_first)
        c = rng.normal(size=len(m_first)) + 1j * rng.normal(size=len(m_first))
        op = mesh.operation[i]
        source, phase = rpa.image(
            k, m, k_first, m_first, ops.rotations[op], ops.translations[op],
            mesh.sign[i],
        )  # fmt: skip
        moved = c[source] * phase
        if mesh.sign[i] < 0:
            moved = moved.conj()
        density = np.abs(np.exp(2j * math.pi * x @ m.T) @ moved)
        at = x @ ops.rotations[op].T + ops.translations[op]
        np.testing.assert_allclose(
            density, np.abs(np.exp(2j * math.pi * at @ m_first.T) @ c), atol=1e-12
        )
    with pytest.raises(ValueError, match="other plane waves"):
        rpa.image(k, m[:-1], k_first, m_first, np.eye(3, dtype=int), np.zeros(3), 1.0)


def test_a_cell_that_does_not_fit_the_memory():
    def memory():
        return {"free": 12e9, "reserved": 3e9, "in_use": 1e9}

    gpu_part = SimpleNamespace(memory=memory)
    rpa._check_memory(gpu_part, 270.0, 15.0, 7.5, 8, 16)
    with pytest.raises(ValueError, match="the GPU has 14.0 GB: a smaller cell"):
        rpa._check_memory(gpu_part, 2700.0, 15.0, 7.5, 8, 16)


def test_k_plus_q_comes_back_into_the_mesh():
    mesh = rpa.Mesh.of([3, 1, 2], symmetries.identity(1))
    for q in range(6):
        index, shift = mesh.moved(q)
        np.testing.assert_allclose(mesh.k + mesh.k[q], mesh.k[index] + shift)


@pytest.fixture
def on_processor(monkeypatch):
    """The part of the GPU by NumPy."""

    def memory():
        return {"free": 16e9, "reserved": 0.0, "in_use": 0.0}

    part = SimpleNamespace(
        Rpa=reference.Calls, GammaRpa=reference.Calls, sphere=reference.sphere, occupy=reference.occupy,
        memory=memory, fft_grid=lambda cell, cutoff: (24, 24, 24),
    )  # fmt: skip
    monkeypatch.setattr(loader, "module", lambda: part)
    return part


@pytest.mark.parametrize("where", ["processor", "gpu"])
def test_the_empty_lattice_is_the_electron_gas(where, request):
    if where == "gpu":
        _dft = gpu.device()
    else:
        _dft = request.getfixturevalue("on_processor")
    rs, kt = 2.07, 0.01
    n, cutoff, reach = (4, 5.5, 2.0) if where == "gpu" else (2, 3.6, 1.5)
    cell = reference.fcc_gas(rs)
    largest = 0.5 * (reach * reference.fermi_wave_vector(rs)) ** 2
    w, weights = rpa.frequencies(16, 0.43)
    correlation, exchange, level = reference.empty_lattice(rs, kt, n, largest, w, weights)  # fmt: skip
    grid = _dft.fft_grid(cell, 4 * cutoff)
    ops = symmetries.operations(cell, np.zeros((1, 3)), [0])
    none = np.zeros((1, 1601))
    arguments = (
        cell, grid, cutoff, [none], [[0]], [np.zeros((1, 1))], radial.DQ,
        np.zeros((1, 3)), np.zeros(1, dtype=np.int32), np.zeros((1, *grid)),
    )  # fmt: skip
    mesh = rpa.Mesh.of([n, n, n], ops)
    response = rpa.Response(arguments, cell, tuple(grid), cutoff, mesh, ops, 1)
    f = 1 / (1 + np.exp(np.minimum((response.solve() - level) / kt, 700)))
    response.occupy(f)
    assert response.exchange(2.0, None) == pytest.approx(exchange, rel=1e-8)
    squared = 4 * math.pi * 3 / response.volume  # of the plasma frequency
    curvature = response.curvature(2.0)
    np.testing.assert_allclose(curvature, squared * np.eye(3), rtol=1e-6, atol=1e-8)
    found = response.correlation(2.0, np.array([largest]), w, weights, True, curvature)
    plasmon = weights @ np.log1p(squared / w**2) / (2 * math.pi)
    assert plasmon == pytest.approx(math.sqrt(squared) / 2, rel=1e-2)
    exact = correlation + plasmon / n**3
    assert found["energies"][0] == pytest.approx(exact, rel=1e-7)


class Process:
    """Process rank of two that are threads: their sums."""

    def __init__(self, rank, shared):
        self.rank, self.shared = rank, shared

    def Get_size(self):  # noqa: N802
        return 2

    def Get_rank(self):  # noqa: N802
        return self.rank

    def Allreduce(self, mine, total):  # noqa: N802
        self.shared.parts[self.rank] = mine
        self.shared.barrier.wait()
        total[...] = self.shared.parts[0] + self.shared.parts[1]
        self.shared.barrier.wait()


def _model(monkeypatch, spins=1, electrons=4.0):
    """Silicon's lattice with local potentials in place of a field."""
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
    v = np.array([v] * spins)
    monkeypatch.setattr(rpa, "field", lambda ground, functional: (v, -2.0))
    monkeypatch.setattr(radial, "projector_table", lambda *_: np.zeros((0, 1)))
    atom = SimpleNamespace(valence=electrons, projectors=[], dij=np.zeros((0, 0)))
    return {
        "cell": cell, "grid": grid, "pseudos": [atom], "kinds": [0, 0],
        "positions": np.array([[0.0] * 3, [0.25] * 3]), "moments": None,
        "spins": spins, "symmetric": True,
    }  # fmt: skip


def test_an_insulator_with_and_without_its_symmetry(monkeypatch, on_processor):
    ground = _model(monkeypatch)
    some = rpa.energy(ground, "pbe", 2.0, [2] * 3, [3] * 3, count=4)
    ground["symmetric"] = False
    every = rpa.energy(ground, "pbe", 2.0, [2] * 3, [3] * 3, count=4)
    assert not some["metal"] and some["mesh"].tolist() == [2, 2, 2]
    for name in ("exchange", "correlation", "dielectric", "correlations"):
        np.testing.assert_allclose(some[name], every[name], rtol=1e-9, atol=1e-10)
    assert some["exchange"] < some["correlation"] < 0


def test_two_spins_in_one_potential_are_none(monkeypatch, on_processor):
    pair, one = (
        rpa.energy(_model(monkeypatch, n), "pbe", 2.0, [2, 1, 1], count=4)
        for n in (2, 1)
    )
    for name in ("exchange", "correlation", "dielectric"):
        np.testing.assert_allclose(pair[name], one[name], rtol=1e-9, atol=1e-10)


def test_a_metal_and_two_processes(monkeypatch, on_processor):
    ground = _model(monkeypatch, electrons=1.5)
    given = {"count": 5, "smearing": "fermi-dirac", "sigma": 0.02}
    one = rpa.energy(ground, "pbe", 2.0, [2] * 3, None, 1.2, **given)
    assert one["metal"] and np.linalg.eigvalsh(one["plasma"]).min() >= 0
    assert one["exchange_mesh"].tolist() == [2, 2, 2]
    shared = SimpleNamespace(parts=[None, None], barrier=threading.Barrier(2, timeout=60))  # fmt: skip

    def run(rank):
        comm = Process(rank, shared)
        return rpa.energy(ground, "pbe", 2.0, [2] * 3, None, 1.2, comm=comm, **given)

    with ThreadPoolExecutor(2) as pool:
        for two in pool.map(run, (0, 1)):
            for name in ("exchange", "correlation", "dielectric", "plasma"):
                np.testing.assert_allclose(two[name], one[name], rtol=1e-9, atol=1e-12)
    with pytest.raises(ValueError, match="takes the mesh of its correlation"):
        rpa.energy(ground, "pbe", 2.0, [2] * 3, [3] * 3, **given)
    atom = SimpleNamespace(valence=1.0, projectors=[], dij=np.zeros((0, 0)))
    with pytest.raises(ValueError, match="no gap"):
        rpa.energy({**ground, "pseudos": [atom]}, "pbe", 2.0, [2] * 3, count=5)


def test_the_field_of_the_bands(monkeypatch, on_processor):
    """The potential of the density with the cores, the energy of that without."""
    grid = (6, 6, 6)
    rng = np.random.default_rng(0)
    density = rng.uniform(size=grid)
    given = []

    def potentials(cell, cutoff, functional, rho, core=None):
        given.append(core)
        return 2 * rho, (0.1, -3.0 if core is None else -5.0, 0.0)

    on_processor.potentials = potentials
    on_processor.structure_sum = lambda m, x, kinds, one, f: f[0].astype(complex)
    waves = reference.sphere(4.0 * np.eye(3), np.zeros(3), 4.0)[0]
    still = (waves == 0).all(axis=1).astype(float)  # a constant each
    monkeypatch.setattr(rpa.scf, "form_factors", lambda *_: (0.5 * still[None], 0.2 * still[None], None))  # fmt: skip
    ground = {
        "cell": 4.0 * np.eye(3), "grid": grid, "density_cutoff": 4.0, "kinds": [0],
        "density": density, "positions": np.zeros((1, 3)), "pseudos": [None],
    }  # fmt: skip
    potential, energy = rpa.field(ground, "pbe")
    np.testing.assert_allclose(potential, 2 * density[None] + 0.5)
    np.testing.assert_allclose(given[0], np.full(grid, 0.2))
    assert energy == -3.0 and given[1] is None


def test_the_energy_of_a_structure(monkeypatch, on_processor):
    """The parts in eV, through the calculator."""
    ground = _model(monkeypatch)
    on_processor.device_count, on_processor.set_device = lambda: 1, lambda _: None
    for atom in ground["pseudos"]:
        atom.ultrasoft, atom.functional = False, "PBE"
    field = {
        **ground, "fermi": 0.0, "energy": -200.0, "entropy": -0.2, "bands": 4, "hubbard": None,
        "mesh": np.array([1, 1, 1]),
    }  # fmt: skip
    monkeypatch.setattr(DFT, "_fixed_density", lambda self, system: field)
    dft = DFT(54.0, smearing="fixed", pseudopotentials={"Si": "Si.upf"})
    system = primitive_cell(build_crystal("diamond", 5.43, elements="Si"))
    structure = electronic_structure(system, dft)
    result = structure.rpa(exchange_mesh=2, frequencies=3, cutoff=30.0)
    direct = rpa.energy(ground, "pbe", 54.0 / HARTREE, [1] * 3, [2] * 3, 30.0 / HARTREE, 3)  # fmt: skip
    assert result.exchange == pytest.approx(direct["exchange"] * HARTREE)
    assert result.semilocal == pytest.approx(-2.0 * HARTREE)
    parts = result.exchange + result.correlation - result.semilocal
    assert result.energy == pytest.approx(-199.9 + parts)
    assert result.energy + result.entropy_term / 2 == pytest.approx(-200.0 + parts)
    assert result.cutoffs[0] == pytest.approx(30.0)
    with pytest.raises(InvalidParameter, match="cutoff must be positive"):
        structure.rpa(cutoff=40.0)
    with pytest.raises(InvalidParameter, match="frequencies"):
        structure.rpa(frequencies=0)
    monkeypatch.setattr(on_processor, "memory", lambda: {"free": 1e9, "reserved": 0, "in_use": 0})  # fmt: skip
    with pytest.raises(InvalidParameter, match="rpa: all .* a smaller cell"):
        structure.rpa()


# --- the GPU -----------------------------------------------------------------


def _random(spins, counts, occupations, cutoff=1.6, real=False):
    """The Rpa of random potentials, or the one of real bands, and its reference of
    each spin."""
    _dft = gpu.device()
    k = np.zeros(3)
    _, a, grid, table, dij, positions, v = hamiltonians.setup(k, cutoff, 0.3, 0.3)
    fields = np.array([v, 0.7 * v[::-1]])[:spins]
    kinds = np.zeros(len(positions), dtype=np.int32)
    arguments = (
        a, grid, cutoff, [table], [hamiltonians.ANGULAR], [dij], radial.DQ, positions,
        kinds, np.ascontiguousarray(fields),
    )  # fmt: skip
    mesh = rpa.Mesh.of(counts, symmetries.identity(2))
    response = rpa.Response(
        arguments,
        a,
        tuple(grid),
        cutoff,
        mesh,
        symmetries.identity(2),
        spins,
        real=real,
    )
    spheres = [_dft.sphere(a, x.tolist(), cutoff, grid)[0] for x in mesh.k]
    crystals = [
        reference.Crystal(
            a, counts, spheres,
            lambda x, m, field=field: hamiltonians.reference(
                SimpleNamespace(miller=m), a, grid, table, dij, positions, field, x
            )[1],
            occupations,
        )
        for field in fields
    ]  # fmt: skip
    return _dft, response, crystals


def _metallic(e):
    return 1 / (1 + np.exp(np.minimum((e - np.sort(e)[3]) / 0.05, 700)))


@pytest.mark.parametrize("spins", [1, 2])
def test_the_response_and_the_exchange_are_those_of_numpy(spins):
    counts = (3, 1, 2)
    _dft, response, crystals = _random(spins, counts, _metallic)
    e = response.solve()
    mesh, few = response.mesh, e.shape[2]
    first = mesh.first
    f = np.array([[x.f[i][:few] for i in first] for x in crystals])
    np.testing.assert_allclose(e, [[x.e[i][:few] for i in first] for x in crystals], atol=1e-10)  # fmt: skip
    response.occupy(f)
    full, w = 2.0 / spins, np.array([0.05, 1.3])
    every = np.arange(len(mesh.points), dtype=np.int32)
    for q in (0, 1, 3):
        zero = q == 0
        g, kinetic, _, _ = _dft.sphere(response.cell, mesh.k[q].tolist(), 0.9, response.grid)  # fmt: skip
        g, kinetic = np.ascontiguousarray(g[kinetic > 1e-12]), kinetic[kinetic > 1e-12]
        scale = 2 * full / (len(every) * response.volume)
        response.calls.begin(g, 1 / np.sqrt(2 * kinetic), w, zero)
        second, shift = mesh.moved(q)
        for s in range(spins):
            response.calls.add(s, every, second, shift, scale)
        x = response.calls.matrices().transpose(0, 2, 1)
        exact = sum(c.response(q, g, w, full) for c in crystals)
        np.testing.assert_allclose(x, exact, atol=1e-7 * np.abs(exact).max())
        # the determinants with a window, and of q = 0 the head
        left = np.array([np.linspace(1, 0.3, len(g)), np.ones(len(g))])
        sizes = np.array([len(g) - 4, len(g)], dtype=np.int32)
        ln, trace, head, bare = response.calls.determinants(sizes, left, np.array([1, 0], dtype=np.int32))  # fmt: skip
        extra = 3 if zero else 0
        for c, size in enumerate(sizes):
            for place, y in enumerate((1, 0)):
                t = np.concatenate([np.ones(extra), left[c, :size]])
                part = exact[y][: extra + size, : extra + size] * np.outer(t, t)
                body = part[extra:, extra:]
                whole = np.eye(len(part)) + part
                assert ln[c, place] == pytest.approx(np.linalg.slogdet(whole[extra:, extra:])[1], rel=1e-7)  # fmt: skip
                assert trace[c, place] == pytest.approx(np.trace(body).real, rel=1e-7)
                if zero:
                    inverse = np.linalg.inv(np.linalg.inv(whole)[:3, :3]).real
                    # the real parts alone of the tensor
                    wings = whole[:3, 3:] @ np.linalg.solve(
                        whole[3:, 3:], whole[3:, :3]
                    )
                    inverse = (whole[:3, :3] - wings).real
                    np.testing.assert_allclose(head[c, place], inverse, rtol=1e-6, atol=1e-6)  # fmt: skip
                    np.testing.assert_allclose(bare[c, place], part[:3, :3].real, rtol=1e-6, atol=1e-6)  # fmt: skip
        size = response.calls.exchange_grid
        box = np.stack(np.unravel_index(np.arange(0, np.prod(size), 97), size), -1)
        signed = (box + np.array(size) // 2) % size - np.array(size) // 2
        for s, c in enumerate(crystals):
            squares = response.calls.exchange(s, every, second, shift)
            np.testing.assert_allclose(squares[tuple(box.T)], c.squares(q, signed), atol=1e-11)  # fmt: skip


def test_the_sum_rule_of_numpy():
    """What the second derivatives of H hold and the transitions take."""
    _, response, (crystal,) = _random(1, (2, 1, 1), _metallic)
    e = response.solve()
    response.occupy(np.array([[crystal.f[i][: e.shape[2]] for i in response.mesh.first]]))  # fmt: skip
    found = response.curvature(2.0)
    step, total = 1e-2, np.zeros((3, 3))
    shifts = [np.linalg.solve(crystal.b.T, step * x) for x in np.eye(3)]
    for i, point in enumerate(crystal.points):
        k, m = point / crystal.counts, crystal.spheres[i]

        def at(x, k=k, m=m):
            return crystal.hamiltonian(k + x, m)

        for a in range(3):
            for b in range(3):
                h = at(shifts[a] + shifts[b]) + at(-shifts[a] - shifts[b])
                h = (h - at(shifts[a] - shifts[b]) - at(shifts[b] - shifts[a])) / (4 * step**2)  # fmt: skip
                c = crystal.c[i]
                total[a, b] += crystal.f[i] @ np.einsum("gn,gh,hn->n", c.conj(), h, c).real  # fmt: skip
    total *= 8 * math.pi / (len(crystal.points) * crystal.volume)
    np.testing.assert_allclose(found, total, rtol=1e-3, atol=1e-3 * abs(total).max())


def _silicon(**settings):
    gpu.device()
    settings = {"smearing": "fixed", "kpoints": (2, 2, 2), **settings}
    system = primitive_cell(build_crystal("diamond", 5.43, elements="Si"))
    dft = DFT(200.0, pseudopotentials={"Si": espresso.pseudo("Si_std.upf")}, **settings)
    return electronic_structure(system, dft)


def test_silicon_with_and_without_its_symmetry():
    structure = _silicon()
    some = structure.rpa(mesh=3, exchange_mesh=3, frequencies=6)
    fixed = structure._ElectronicStructure__fixed
    every = rpa.energy({**fixed, "symmetric": False}, "pbe_pw", 200 / HARTREE, [3] * 3,
                       [3] * 3, count=6)  # fmt: skip
    assert some.exchange == pytest.approx(every["exchange"] * HARTREE, abs=1e-5)
    correlations = every["correlations"] * HARTREE
    np.testing.assert_allclose(some.correlations, correlations, atol=1e-5)
    assert some.energy == pytest.approx(
        fixed["energy"] - some.semilocal + some.exchange + some.correlation
    )
    assert some.entropy_term == 0  # an insulator: no smearing to remove
    assert some.plasma_frequency.tolist() == np.zeros((3, 3)).tolist()


def test_silicon_of_two_equal_spins():
    # the two fields part by what is left to converge: 1.4e-5 eV in the exchange
    # at the default tolerance, 4e-9 at 1e-12
    given = {"smearing": "fermi-dirac", "sigma": 0.02, "tolerance": 1e-10}
    one = _silicon(**given).rpa(frequencies=6, exchange_mesh=2)
    two = _silicon(magmoms={"Si": 0.0}, **given).rpa(frequencies=6, exchange_mesh=2)
    assert two.exchange == pytest.approx(one.exchange, abs=1e-5)
    np.testing.assert_allclose(two.correlations, one.correlations, atol=1e-5)
    np.testing.assert_allclose(two.dielectric, one.dielectric, rtol=1e-6, atol=1e-6)


def test_all_bands_are_those_of_the_iterations():
    structure = _silicon()
    fixed = structure._ElectronicStructure__fixed
    potential, _ = rpa.field(fixed, "pbe_pw")
    cutoff = 200 / HARTREE
    pseudos = fixed["pseudos"]
    volume = abs(np.linalg.det(fixed["cell"]))
    calls = loader.module().Rpa(
        np.ascontiguousarray(fixed["cell"]), list(fixed["grid"]), cutoff,
        [radial.projector_table(p, math.sqrt(2 * cutoff) + 1, volume) for p in pseudos],
        [[x.angular for x in p.projectors] for p in pseudos],
        [np.ascontiguousarray(p.dij) for p in pseudos], radial.DQ,
        np.ascontiguousarray(fixed["positions"]),
        np.ascontiguousarray(fixed["kinds"], dtype=np.int32), potential,
    )  # fmt: skip
    k = [0.31, 0.12, 0.05]
    e = calls.solve(0, 0, k, 8)[:8] * HARTREE
    np.testing.assert_allclose(
        e, structure.energies(k, bands=8)[0] + structure.fermi, atol=1e-6
    )


def test_silicon_at_imaginary_frequencies_is_its_spectrum():
    """Without local fields: the relation of Kramers and Kronig."""
    structure = _silicon()
    fixed = structure._ElectronicStructure__fixed
    found = rpa.energy(fixed, "pbe_pw", 200 / HARTREE, [3] * 3, [1] * 3, count=8)
    energies = np.arange(0.01, 140.0, 0.01)
    spectrum = structure.dielectric_function(energies, mesh=3, sigma=0.05)
    loss = np.trace(spectrum.epsilon, axis1=1, axis2=2).imag / 3
    w = found["frequencies"] * HARTREE
    direct = 1 + 2 / math.pi * 0.01 * (energies * loss / (energies**2 + w[:, None] ** 2)).sum(1)  # fmt: skip
    bare = np.trace(found["bare"], axis1=1, axis2=2) / 3
    np.testing.assert_allclose(bare - 1, direct - 1, rtol=5e-3)
    assert (np.trace(found["dielectric"], axis1=1, axis2=2) / 3 < bare).all()
