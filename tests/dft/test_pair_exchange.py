# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The exchange interactions of every pair of magnetic atoms. On the processor, of
bands in two model potentials by NumPy: the energy of a turn of all moments, zero;
crystals with and without their symmetry, of one atom and as cells of two; the
transverse kernel of a functional of known derivatives; the pairs and stars of known
interactions; what is refused and what is warned of. On the GPU: the response of
random Hamiltonians against NumPy; the energies of moments held at small angles in
noncollinear fields, whose path shares no part with that of the response, for LDA,
PBE and DFT+U; and orders that the interactions of another one predict."""

import itertools
import math
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from mdapy import Box, System
from mdapy.calculators import DFT, SpinHamiltonian
from mdapy.calculators._dft import loader, radial, rpa, transverse
from mdapy.calculators._dft import symmetry as symmetries
from mdapy.errors import InvalidParameter
from mdapy.properties.magnetism import pair_exchange, spin_waves

from dft import espresso, gpu, hamiltonians, test_rpa
from dft import rpa_reference as reference
from dft.test_rpa import Process

on_processor = test_rpa.on_processor

OLD_ERRORS = "ignore:Set OLD_ERROR_HANDLING:DeprecationWarning"
HARTREE = 27.211386245988
BOHR = 0.529177210903
SIDE, CUTOFF, SIGMA = 5.0, 3.0, 0.03


def _gaussians(cell, grid, positions, heights, width):
    """The sum of Gaussians of these heights about the positions."""
    x = np.stack(np.meshgrid(*(np.arange(n) / n for n in grid), indexing="ij"), -1)
    out = np.zeros(grid)
    for at, height in zip(positions, heights):
        for image in itertools.product((-2, -1, 0, 1, 2), repeat=3):
            d = (x - at - image) @ cell
            out += height * np.exp(-(d**2).sum(axis=-1) / width**2)
    return out


def _magnet(monkeypatch, part, splittings=(0.5, 0.5), cell=None, counts=(2, 2, 2), orbital=False):  # fmt: skip
    """Atoms of one electron on a body-centred lattice whose bands are those of
    Gaussian wells that the spins see with a splitting, and their own density;
    with an orbital each has DFT+U on a p shell. cell: the cubic one of two
    atoms, or the primitive one this often along its last vector."""
    grid, positions = (16, 16, 16), np.array([[0.0] * 3, [0.5] * 3])
    if cell is None:
        cell = SIDE * np.eye(3)
    else:
        grid, positions = (16, 16, 16 * cell), np.zeros((cell, 3))
        positions[:, 2] = np.arange(cell) / cell
        cell = SIDE / 2 * np.array([[-1, 1, 1], [1, -1, 1], [cell, cell, -1.0 * cell]])
    well = _gaussians(cell, grid, positions, [-1.0] * len(positions), 1.6)
    split = _gaussians(cell, grid, positions, splittings, 1.6)
    v = np.array([well - split, well + split])
    count = len(positions)
    atom = SimpleNamespace(
        valence=1.0, projectors=[], dij=np.zeros((0, 0)), ultrasoft=False, functional="PW",
        orbitals=[SimpleNamespace(label="2P", angular=1)],
    )  # fmt: skip
    moments = np.sign(splittings)
    monkeypatch.setattr(rpa, "field", lambda ground, functional: (v, 0.0))
    monkeypatch.setattr(radial, "projector_table", lambda *_: np.zeros((0, 1601)))
    reach = radial.DQ * np.arange(1601)
    monkeypatch.setattr(
        radial,
        "orbital_table",
        lambda *_: 0.2 * (reach * np.exp(-(reach**2) / 2))[None],
    )
    ground = {
        "cell": cell, "grid": grid, "pseudos": [atom], "kinds": [0] * count,
        "positions": positions, "moments": np.array(splittings), "spins": 2, "symmetric": True,
        "density_cutoff": 4 * CUTOFF, "hubbard": {0: ("2p", 0.1)} if orbital else None,
        # the occupations of the three orbitals of an atom, diagonal
        "becsum": np.array([
            np.concatenate([(0.3 + s * m * 0.2) * np.array([1, 0, 0, 1, 0, 1.0]) for m in moments])
            for s in (1, -1)
        ]),
    }  # fmt: skip
    # the density of the bands of the mesh
    crystal = rpa.Crystal.of(ground, "lda_pw", CUTOFF, None, "mdapy")
    crystal = rpa.Crystal(**{**crystal.__dict__, "operations": symmetries.identity(count)})  # fmt: skip
    bands = crystal.bands(counts)
    energies = bands.solve()
    f = part.occupy(energies.reshape(-1, energies.shape[2]), np.tile(bands.mesh.weights, 2),
                    float(count), 1.0, "fermi-dirac", SIGMA)[0].reshape(energies.shape)  # fmt: skip
    density = np.zeros((2, *grid))
    for s in range(2):
        for i in range(len(bands.mesh.points)):
            boxes = bands.calls._bands(s, i, np.zeros(3, dtype=int), grid)[1]
            density[s] += np.einsum("n,nxyz->xyz", f[s, bands.mesh.owner[i]], np.abs(boxes[: f.shape[2]]) ** 2)  # fmt: skip
    density /= len(bands.mesh.points) * abs(np.linalg.det(cell))
    monkeypatch.setattr(rpa, "densities", lambda ground: (density, None, None))
    return ground


def _pairs(ground, mesh=(1, 1, 1), counts=(2, 2, 2), sites=None, follow=(), radius=1.9, bands=10**6, **more):  # fmt: skip
    count = len(ground["positions"])
    sites = np.arange(count) if sites is None else np.array(sites)
    return transverse.pairs(
        ground, "lda_pw", CUTOFF, np.array(counts), np.array(mesh), sites,
        np.array(follow, dtype=int), np.full(count, radius), bands, "fermi-dirac", SIGMA, **more,
    )  # fmt: skip


@pytest.mark.parametrize("splittings", [(0.5, 0.5), (0.5, -0.5), (0.6, 0.4)])
def test_a_turn_of_all_moments_costs_nothing(monkeypatch, on_processor, splittings):
    """With all bands, which one wave vector can have. At others J(q) is Hermitian."""
    ground = _magnet(monkeypatch, on_processor, splittings, counts=(1, 1, 1))
    found = _pairs(ground, counts=(1, 1, 1), reach=1.0)
    assert found.sum_rule < 1e-7 * np.abs(found.bare).max()
    left = found.bare[0] @ np.sign(splittings)
    assert np.abs(left).max() < 1e-7 * np.abs(found.bare).max()
    ground = _magnet(monkeypatch, on_processor, splittings)
    found = _pairs(ground, (2, 2, 2), reach=1.0)
    size = np.abs(found.bare).max()
    np.testing.assert_allclose(found.held, found.held.conj().transpose(0, 2, 1), atol=1e-9 * size)  # fmt: skip
    np.testing.assert_allclose(np.sign(found.moments), np.sign(splittings))
    # the shares hold the whole magnetization
    density = rpa.densities(ground)[0]
    total = (density[0] - density[1]).mean() * SIDE**3
    assert found.shares.sum() == pytest.approx(total, abs=1e-9)


@pytest.mark.parametrize("orbital", [False, True])
@pytest.mark.parametrize("splittings", [(0.5, 0.5), (0.5, -0.5), (0.6, 0.4)])
def test_the_symmetry_changes_nothing(monkeypatch, on_processor, splittings, orbital):
    ground = _magnet(monkeypatch, on_processor, splittings, orbital=orbital)
    options = {"mesh": (2, 2, 2), "bands": 10**6, "degrees": (0, 1, 2)}
    some = _pairs(ground, **options)
    every = _pairs({**ground, "symmetric": False}, **options)
    assert some.irreducible < every.irreducible
    size = np.abs(every.held).max()
    place = {tuple(np.round(w % 1, 6)): i for i, w in enumerate(every.waves)}
    for i, w in enumerate(some.waves):
        j = place[tuple(np.round(w % 1, 6))]
        # the phases of the wave vectors that differ by a reciprocal one
        g = np.rint(w - every.waves[j])
        phase = np.exp(2j * np.pi * (ground["positions"] @ g))
        for a, b in ((some.held, every.held), (some.bare, every.bare)):
            np.testing.assert_allclose(a[i], b[j] * np.outer(phase.conj(), phase), atol=5e-4 * size)  # fmt: skip


def test_one_atom_as_a_cell_of_two(monkeypatch, on_processor):
    """On the same wave vectors, whose bands the larger cell folds: its J(q) has the
    eigenvalues J(q) and J(q + 1/2) of the smaller."""
    ground = _magnet(monkeypatch, on_processor, cell=1, splittings=(0.5,))
    alone = _pairs(ground, (2, 2, 2), reach=1.0)
    ground = _magnet(monkeypatch, on_processor, cell=2, counts=(2, 2, 1))
    two = _pairs(ground, (2, 2, 1), (2, 2, 1), reach=1.0)
    assert two.moments == pytest.approx(alone.moments[0], rel=1e-9)
    assert two.shares == pytest.approx(alone.shares[0], rel=1e-9)
    place = {tuple(np.round(w % 1, 6)): i for i, w in enumerate(alone.waves)}
    for a, b in ((two.held, alone.held), (two.bare, alone.bare)):
        for i, w in enumerate(two.waves):
            known = [b[place[tuple(np.round([*(w[:2] % 1), z], 6))], 0, 0].real for z in (0, 0.5)]  # fmt: skip
            found = np.linalg.eigvalsh(a[i])
            np.testing.assert_allclose(found, np.sort(known), atol=2e-3 * np.ptp(b.real))  # fmt: skip


def test_two_processes(monkeypatch, on_processor):
    ground = _magnet(monkeypatch, on_processor)
    one = _pairs(ground, bands=12)
    shared = SimpleNamespace(parts=[None, None], barrier=threading.Barrier(2, timeout=60))  # fmt: skip
    with ThreadPoolExecutor(2) as pool:
        for two in pool.map(lambda r: _pairs(ground, bands=12, comm=Process(r, shared)), (0, 1)):  # fmt: skip
            np.testing.assert_allclose(two.held, one.held, atol=1e-10)


def test_atoms_that_follow(monkeypatch, on_processor):
    """The bare field of an atom that follows lowers the energy of the turn of
    the other, which costs nothing when it turns with all."""
    ground = _magnet(monkeypatch, on_processor, (0.6, 0.3), counts=(1, 1, 1))
    both = _pairs(ground, counts=(1, 1, 1), reach=1.0)
    found = _pairs(ground, counts=(1, 1, 1), sites=[0], follow=[1], reach=1.0)
    assert found.held.shape == (1, 1, 1) and found.functions == both.functions
    assert abs(found.bare[0, 0, 0]) < 1e-7 * np.abs(both.bare).max()
    assert found.shares[0] == pytest.approx(both.shares.sum(), abs=1e-9)


def test_what_the_response_refuses(monkeypatch, on_processor):
    ground = _magnet(monkeypatch, on_processor)
    with pytest.raises(ValueError, match="holds electrons: more bands"):
        _pairs(ground, bands=2)
    monkeypatch.setattr(on_processor, "memory", lambda: {"free": 1e8, "reserved": 0.0, "in_use": 0.0})  # fmt: skip
    with pytest.raises(ValueError, match="12 bands of .* wave vectors take about"):
        _pairs(ground, bands=12)


def test_the_slopes_of_the_occupations():
    e = np.linspace(-0.2, 0.2, 9)
    fermi = 1 / (1 + np.exp(e / 0.05))
    step = 1e-5
    for smearing, f in (
        ("gaussian", lambda x: 0.5 * math.erfc(x / 0.05)),
        ("fermi-dirac", lambda x: 1 / (1 + math.exp(x / 0.05))),
    ):
        slopes = [(f(x + step) - f(x - step)) / (2 * step) for x in e]
        found = transverse._slopes(e, fermi, 0.0, smearing, 0.05)
        np.testing.assert_allclose(found, slopes, rtol=1e-5)
    assert not transverse._slopes(e, fermi, 0.0, "fixed", 0.05).any()


def test_the_kernel_of_a_functional(monkeypatch, on_processor):
    """Of the energy per volume a m^2 / 2 + b (grad m)^2 / 2 + c grad N . grad m^2 / 2
    the field of a change u is a u - b Laplacian u - c u Laplacian N."""
    a, b, c = 0.7, 0.3, 0.2
    cell, grid = np.array([[5.0, 0, 0], [1.0, 6.0, 0], [0, 0.5, 5.5]]), (12, 14, 12)

    def functional(name, rho, core, gn, gm):
        gm = gm.reshape(3, 3, -1)
        dm = a * rho[1:] + c * np.einsum("jp,kjp->kp", gn, gm)
        fluxes = b * gm + c * rho[1:, None] * gn[None]
        return None, None, dm, None, fluxes.reshape(9, -1)

    on_processor.noncollinear_gga = functional
    x = np.stack(np.meshgrid(*(np.arange(n) / n for n in grid), indexing="ij"), -1)
    reciprocal = 2 * np.pi * np.linalg.inv(cell).T
    wave = np.array([1, 0, -1])
    n = 1.0 + 0.1 * np.cos(2 * np.pi * (x @ wave))
    m = 0.2 + 0.05 * np.cos(2 * np.pi * (x @ [0, 1, 1]))
    core = 0.5 * n
    density = np.array([n + m, n - m]) / 2
    monkeypatch.setattr(rpa, "densities", lambda ground: (density, core, None))
    ground = {"cell": cell, "density_cutoff": 30.0}
    kernel = transverse.Kernel(ground, "pbe", m)
    q = np.array([0.2, -0.3, 0.4])
    g = np.array([2, -1, 1])
    u = np.exp(2j * np.pi * (x @ g))  # times exp(-i q.r)
    _, found = kernel.fields(u[None], q)
    laplacian = -np.square((g - q) @ reciprocal).sum()
    of_n = -0.15 * np.square(wave @ reciprocal).sum() * np.cos(2 * np.pi * (x @ wave))
    exact = (a - b * laplacian - c * of_n) * u
    np.testing.assert_allclose(np.fft.ifftn(found[0]) * u.size, exact, atol=1e-7)
    # the components of a sphere, with their negatives on the grid
    miller = kernel.sphere(q, 3.0)
    assert (0.5 * np.square((miller + q) @ reciprocal).sum(axis=1) < 3.0).all()
    assert len(np.unique(miller, axis=0)) == len(miller) > 30


def test_the_pairs_of_known_interactions():
    """J(q) of interactions up to second neighbors of two atoms gives them back,
    those on the boundary of the supercell in parts."""
    cell = np.diag([3.0, 3.0, 4.0])
    positions = np.array([[0.1, 0.0, 0.0], [0.6, 0.5, 0.5]])
    counts = np.array([3, 3, 2])
    waves = np.indices(tuple(counts)).reshape(3, -1).T / counts
    terms = [(0, 1, s, 0.5) for s in itertools.product((0, -1), repeat=3)]
    terms += [(1, 0, tuple(-x for x in s), 0.5) for _, _, s, _ in terms]
    terms += [(a, a, s, 0.2 + a) for a in (0, 1) for s in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))]  # fmt: skip
    j = np.zeros((len(waves), 2, 2), dtype=complex)
    for a, b, s, value in terms:
        j[:, a, b] += value * np.exp(2j * np.pi * (waves @ (s + positions[b] - positions[a])))  # fmt: skip
    found = transverse.bonds(np.array([j, 2 * j]), waves, counts, cell, positions)
    got = {(a, b, *n): v for a, b, n, v in zip(found["first"], found["second"], map(tuple, found["cells"].tolist()), found["values"][0])}  # fmt: skip
    for a, b, s, value in terms:
        assert got.pop((a, b, *s)) == pytest.approx(value)
    assert np.abs(list(got.values())).max() < 1e-12
    np.testing.assert_allclose(found["values"][1], 2 * found["values"][0])
    assert not found["inside"].all() and found["inside"].any()
    ops = symmetries.operations(cell, positions, [0, 0], np.array([1.0, 2.0]))
    stars = transverse.stars(found, positions, np.array([0, 1]), ops)
    lengths = np.round(np.linalg.norm(found["vectors"], axis=1), 6)
    for star in np.unique(stars):
        of = stars == star
        assert np.ptp(lengths[of]) < 1e-5 and np.ptp(found["values"][0][of]) < 1e-12
    nearest = (lengths == lengths.min()) & (found["first"] != found["second"])
    assert nearest.sum() == 16 and len(np.unique(stars[nearest])) == 1


def _calculator(monkeypatch, on_processor, ground, **settings):
    """A DFT whose field is the model."""
    on_processor.device_count, on_processor.set_device = lambda: 1, lambda _: None
    field = {**ground, "fermi": 0.0, "energy": 0.0, "bands": 4, "mesh": np.array([2] * 3)}  # fmt: skip
    monkeypatch.setattr(DFT, "_fixed_density", lambda self, system: field)
    given = {"magmoms": np.sign(ground["moments"]).tolist(), "smearing": "fermi-dirac", "sigma": SIGMA * HARTREE,
             "kpoints": (2, 2, 2), "pseudopotentials": {"Fe": "Fe.upf"}, **settings}  # fmt: skip
    dft = DFT(CUTOFF * HARTREE, **given)
    cell = ground["cell"] * BOHR
    system = System(ground["positions"] @ cell, Box(cell), elements=["Fe"] * len(ground["positions"]))  # fmt: skip
    return system, dft


def test_the_function_and_its_hamiltonian(monkeypatch, on_processor, tmp_path):
    """The bonds, and the magnons from them and from J(q)."""
    ground = _magnet(monkeypatch, on_processor, (1.2, 1.2))
    system, dft = _calculator(monkeypatch, on_processor, ground)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = pair_exchange(system, dft, mesh=2, log=str(tmp_path / "log"))
    lines = (tmp_path / "log").read_text().splitlines()
    assert sum(not x.startswith("#") and bool(x.strip()) for x in lines) >= 3
    assert result.bands == 100 or result.bands < 100
    assert result.system["type"].tolist() == [1, 2]
    np.testing.assert_allclose(result.system["magmoms"][:, 2], result.system["magmoms"][0, 2], rtol=1e-6)  # fmt: skip
    table = result.bonds
    back = {(a, b, *n): j for a, b, *n, j in table.select("first", "second", "n1", "n2", "n3", "J").rows()}  # fmt: skip
    size = np.abs(table["J"].to_numpy()).max()
    for (a, b, *n), j in back.items():
        assert back[(b, a, *(-x for x in n))] == pytest.approx(j, abs=1e-6 * size)
    assert result.shells["count"][0] == 8 and result.shells["distance"][0] == pytest.approx(SIDE * BOHR * math.sqrt(0.75))  # fmt: skip
    assert result.shells["pair_energy"][0] == pytest.approx(2 * result.shells["J"][0])
    # the Fourier sum of the bonds is the matrix again
    x = system.box.to_fractional(result.system["positions"])
    total = np.zeros_like(result.matrices)
    for (a, b, *n), j in back.items():
        total[:, a, b] += j * np.exp(2j * np.pi * (result.waves @ (n + x[b] - x[a])))
    np.testing.assert_allclose(total, result.matrices, atol=1e-6 * size)
    # two alike atoms: the eigenvalues of (4 / m) (sum_b J_ab(0) - J(q))
    zero = int(np.flatnonzero(np.abs(result.waves).max(axis=1) < 1e-9)[0])
    own = np.diag(result.matrices[zero].real.sum(axis=1))
    far = table["distance"].max() + 0.1
    waves = spin_waves(result.system, SpinHamiltonian(result, far))
    for q, j in zip(result.waves, result.matrices):
        known = 4 / result.system["magmoms"][0, 2] * np.linalg.eigvalsh(own - j)
        found = np.sort(waves.energies(q[None])[0])
        np.testing.assert_allclose(found, known, atol=1e-3 * size)


def test_the_settings_it_refuses(monkeypatch, on_processor):
    ground = _magnet(monkeypatch, on_processor)
    system, dft = _calculator(monkeypatch, on_processor, ground)
    for wrong, text in (
        ({"mesh": 3}, "a multiple of the mesh"),
        ({"mesh": 1.5}, "positive integers"),
        ({"mesh": 0}, "positive integers"),
        ({"mesh": 1, "bands": 0}, "bands is a positive integer"),
        ({"mesh": 1, "bands": True}, "bands is a positive integer"),
        ({"mesh": 1, "bands": 2}, "pair_exchange: the highest of the 2 bands"),
        ({"mesh": 1, "follow": "Pt"}, "not 'Pt'"),
        ({"mesh": 1, "follow": ("Fe",)}, "leaves no atom"),
    ):
        with pytest.raises(InvalidParameter, match=text):
            pair_exchange(system, dft, **wrong)
    with pytest.raises(InvalidParameter, match="needs the DFT"):
        pair_exchange(system, SpinHamiltonian((1.0, 0.0, 1.0), 3.0), mesh=1)
    with pytest.raises(InvalidParameter, match="periodic"):
        pair_exchange(System(system["positions"], Box(system.box.matrix, pbc=(True, True, False)), elements=["Fe"] * 2), dft, mesh=1)  # fmt: skip
    _, plain = _calculator(monkeypatch, on_processor, ground, magmoms=None)
    with pytest.raises(InvalidParameter, match="needs magmoms"):
        pair_exchange(system, plain, mesh=1)
    for settings, name in (
        ({"functional": "r2scan"}, 'functional="r2scan"'),
        ({"constrain_moments": True}, "constrain_moments"),
        ({"relax_moments": True}, "relax_moments"),
        ({"smearing": "marzari-vanderbilt"}, 'smearing="marzari-vanderbilt"'),
        ({"charge": 1.0}, "charge"),
    ):
        try:
            _, other = _calculator(monkeypatch, on_processor, ground, **settings)
        except InvalidParameter:
            _, other = _calculator(monkeypatch, on_processor, ground)
            for key, value in settings.items():
                setattr(other, key, value)
        with pytest.raises(InvalidParameter, match=f"pair_exchange does not take {name}"):  # fmt: skip
            pair_exchange(system, other, mesh=1)


@pytest.mark.filterwarnings(OLD_ERRORS)
def test_an_order_that_is_not_the_lowest(monkeypatch, on_processor):
    """One of the two orders loses energy in a small turn; moments that hardly
    are there are named."""
    told = []
    for splittings in ((0.5, 0.5), (0.5, -0.5)):
        ground = _magnet(monkeypatch, on_processor, splittings)
        system, dft = _calculator(monkeypatch, on_processor, ground, moment_radius=1.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = pair_exchange(system, dft, mesh=1)
        told.append(any("lowers the energy" in str(w.message) for w in caught))
        assert (result.shells["J"][0] < 0) == (told[-1] == (splittings[1] > 0))
    assert sum(told) == 1
    ground = _magnet(monkeypatch, on_processor)
    system, dft = _calculator(monkeypatch, on_processor, ground, moment_radius=0.4)
    with pytest.warns(UserWarning, match=r"atoms 0 \(Fe\), 1 \(Fe\) are below 0.3"):
        pair_exchange(system, dft, mesh=1)


@pytest.mark.parametrize("paired", [False, True])
def test_the_response_of_the_gpu_is_that_of_numpy(monkeypatch, paired):
    """Of random Hamiltonians: any operators by components, and by pairs of
    projections."""
    gpu.device()
    cutoff = 1.6
    _, a, grid, table, dij, positions, v = hamiltonians.setup(np.zeros(3), cutoff, 0.3)
    operations = symmetries.identity(2)
    mesh = rpa.Mesh.of((3, 1, 2), operations)
    arguments = (
        a, grid, cutoff, [table], [hamiltonians.ANGULAR], [0 * dij], radial.DQ, positions,
        np.zeros(2, dtype=np.int32), np.array([v, 0.7 * v[::-1]]),
    )  # fmt: skip
    random = np.random.default_rng(3)
    width = sum(2 * x + 1 for x in hamiltonians.ANGULAR)
    blocks = 0.1 * random.normal(size=(2, 2, width, width))
    strengths = (blocks + blocks.transpose(0, 1, 3, 2)).reshape(2, -1)
    left = np.array([0, 0, 1, width], dtype=np.int32)
    right = np.array([0, 1, 2, width + 1], dtype=np.int32)
    components = np.array(list(itertools.product((-1, 0, 1), repeat=3)), np.int32)
    parts = random.normal(size=(2, 2, len(components), 7)) * np.arange(1.0, 8)
    operators = np.ascontiguousarray(parts[0] + 1j * parts[1])
    parts = random.normal(size=(2, 4 if paired else 0, 7))
    of_pairs = np.ascontiguousarray(parts[0] + 1j * parts[1])
    points = len(mesh.points)
    energies, found = [], []
    for numpy in (False, True):
        if numpy:
            part = SimpleNamespace(Rpa=reference.Calls, sphere=reference.sphere)
            monkeypatch.setattr(loader, "module", lambda: part)
        response = rpa.Response(arguments, a, tuple(grid), cutoff, mesh, operations, 2)
        if paired:
            response.calls.set_augmentation(np.zeros(0), strengths, left, right)
        e = response.solve(12)[:, :, :12]
        energies.append(e)
        f = 1 / (1 + np.exp(np.clip((e - np.median(e[:, :, 3])) / 0.05, -700, 700)))
        response.occupy(f)
        for s, i in np.ndindex(f.shape[:2]):
            slopes = -f[s, i] * (1 - f[s, i]) / 0.05
            response.calls.set_slopes(s * response.slots + i, slopes)
        for q, rows in zip((0, 4), operators):
            second, shift = mesh.moved(q)
            response.calls.begin_transverse(components, rows, of_pairs)
            response.calls.add_transverse(
                np.arange(points, dtype=np.int32), second, shift, np.linspace(0.5, 1.5, points),
            )  # fmt: skip
            found.append(response.calls.transverse())
    np.testing.assert_allclose(energies[0], energies[1], atol=1e-10)
    for a, b in zip(found[:2], found[2:]):
        np.testing.assert_allclose(a, b, atol=1e-9 * np.abs(b).max())


IRON = {"encut": 700, "kpoints": (4, 4, 4), "sigma": 0.3, "tolerance": 1e-8}


def _iron(**more):
    gpu.device()
    system = System(np.array([[0.0] * 3, [1.42] * 3]), Box(2.84 * np.eye(3)), elements=["Fe"] * 2)  # fmt: skip
    return system, {**IRON, "pseudopotentials": {"Fe": str(espresso.pseudo("Fe_std.upf"))}, **more}  # fmt: skip


@pytest.mark.parametrize(
    "settings", [{}, {"hubbard": {"Fe": ("3d", 2.0)}}], ids=["PBE", "+U"]
)
def test_moments_held_at_a_small_angle(settings):
    """The energy of two moments each turned by 5 degrees to its side, from
    fields of spinors whose density and potential are found anew: J_12(0) of the
    response of the collinear one. The angle costs about 1 % of it."""
    system, given = _iron(**settings)
    found = pair_exchange(system, DFT(**given, magmoms=[2.3, 2.3]), mesh=1, bands=400)
    length, turn = found.moments[0], math.radians(5)
    energies = []
    for t in (0.0, turn):
        held = [(x * length * math.sin(t), 0.0, length * math.cos(t)) for x in (1, -1)]
        field = DFT(**given, magmoms=held, constrain_moments=True, max_iterations=200)
        energies.append(1e3 * field.compute(system).energy)
    known = (energies[1] - energies[0]) / (2 * (1 - math.cos(2 * turn)))
    assert found.matrices[0, 0, 1].real == pytest.approx(known, rel=0.04)


def test_a_wave_of_moments_held():
    """Moments of every second plane turned to and fro in a cell of four atoms: J(q)
    at the wave vector (0 0 1/2) of the cell of two, which needs the odd harmonics."""
    system, given = _iron(functional="lda_pw")
    found = pair_exchange(system, DFT(**given, magmoms=[2.3, 2.3]), mesh=(1, 1, 2), bands=400)  # fmt: skip
    length, turn = found.moments[0], math.radians(6)
    doubled = System(
        np.concatenate([system["positions"], system["positions"] + [0, 0, 2.84]]),
        Box(np.diag([2.84, 2.84, 5.68])), elements=["Fe"] * 4,
    )  # fmt: skip
    energies = []
    for t in (0.0, turn):
        held = [(x * length * math.sin(t), 0.0, length * math.cos(x * t)) for x in (1, 0, -1, 0)]  # fmt: skip
        field = DFT(**{**given, "kpoints": (4, 4, 2)}, magmoms=held, constrain_moments=True, max_iterations=200)  # fmt: skip
        energies.append(1e3 * field.compute(doubled).energy)
    zero = int(np.argmin(np.abs(found.waves).max(axis=1)))
    j = found.matrices.real
    known = 2 * turn**2 * (j[zero, 0].sum() - j[1 - zero, 0, 0])
    assert energies[1] - energies[0] == pytest.approx(known, rel=0.04)


def test_the_bonds_of_iron():
    """The bonds of a star, and the cell of one atom against that of two whose
    bands it folds."""
    system, given = _iron(functional="lda_pw")
    a = 2.84 / 2 * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1.0]])
    tables = []
    for more in (1, 2):
        cell = a * np.array([[1], [1], [more]])
        crystal = System(np.arange(more)[:, None] * a[2], Box(cell), elements=["Fe"] * more)  # fmt: skip
        dft = DFT(**{**given, "kpoints": (4, 4, 4 // more)}, magmoms=[2.3] * more)
        tables.append(pair_exchange(crystal, dft, mesh=(4, 4, 4 // more), bands=80 * more))  # fmt: skip
    one, two = tables
    bonds = one.bonds
    size = bonds["J"].abs().max()
    for _, star in bonds.group_by(bonds["distance"].round(4)):
        if star["distance"][0] < 5.0:  # further ones are more than a star
            assert star["J"].max() - star["J"].min() < 1e-4 * size
    assert one.shells["count"][:2].to_list() == [8, 6]
    for name in ("J", "J_bare"):
        # every bond of the larger cell is one of the smaller
        for r, j in two.bonds.select("distance", name).rows()[:60]:
            near = bonds.filter((bonds["distance"] - r).abs() < 1e-4)
            assert np.abs(near[name].to_numpy() - j).min() < 0.01 * size
    assert two.moments == pytest.approx(one.moments[0], rel=1e-4)


def test_an_order_that_the_interactions_predict():
    """NiO with a U, where other atoms follow: the energy of the ferromagnet from
    the interactions of the antiferromagnet, to 12 %: a whole turn is no small one."""
    gpu.device()
    cell = 4.17 * np.array([[1, 0.5, 0.5], [0.5, 1, 0.5], [0.5, 0.5, 1]])
    crystal = System(np.array([0, 0.5, 0.25, 0.75])[:, None] * np.ones(3) @ cell, Box(cell), elements=["Ni", "Ni", "O", "O"])  # fmt: skip
    files = {x: str(espresso.pseudo(f"{x}_std.upf")) for x in ("Ni", "O")}
    fields = [
        DFT(1000, kpoints=(4, 4, 4), sigma=0.05, tolerance=1e-8, pseudopotentials=files,
            hubbard={"Ni": ("3d", 5.0)}, magmoms=[2, sign, 0, 0])
        for sign in (-2, 2)
    ]  # fmt: skip
    energies = [1e3 * field.compute(crystal).energy for field in fields]
    found = pair_exchange(crystal, fields[0], mesh=1)
    assert len(found.system) == 2
    coupling = found.matrices[0, 0, 1].real
    assert coupling < 0
    assert -4 * coupling == pytest.approx(energies[1] - energies[0], rel=0.15)
