# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The magnons of a SpinHamiltonian: closed forms of linear spin-wave theory; the
motion of classical moments, linearized by finite differences of the fields of
SpinHamiltonian.compute, for a canted cell with every term and for spirals, which no
part of the theory under test enters; a spiral against its supercell; the magnons of
an Exchange; runs of molecular dynamics; sum rules; what is refused; and, where
MDAPY_SUNNY starts Julia with Sunny.jl, its energies and correlations."""

import os
import shlex
import subprocess
from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest

import mdapy
from mdapy import units
from mdapy._magnetic_tables import J0
from mdapy.calculators import SpinHamiltonian
from mdapy.errors import CalculationFailed, InvalidParameter, MissingProperty
from mdapy.properties.magnetism import spin_waves, spiral_supercell
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Hold
from mdapy.transform import replicate
from mdapy.visualization import plot

matplotlib.use("Agg")

KB = 1e3 * units.BOLTZMANN  # meV/K
FAR = 20.0
# H = J sum S.S over pairs counted once, in meV, as in most papers; of MDAPY's sum
# over ordered pairs of unit vectors J is then -J S^2 / 2
J, S, D = 3.0, 1.5, 0.2
MOMENT = 2 * S
HALF = 1e-3 * J * S * S / 2
EASY = 1e-3 * D * S * S
Q = np.random.default_rng(1).random((40, 3))
ANGLE = 2 * np.pi * Q


def magnet(cell, places, moments, types=None, elements="Fe"):
    cell = np.asarray(cell, float)
    system = mdapy.System(
        np.asarray(places, float) @ cell,
        mdapy.Box(cell),
        elements=[elements] * len(places),
    ).with_columns(magmoms=np.asarray(moments, float))
    return system if types is None else system.with_columns(type=np.int32(types))


def shells(distances, couplings, **more):
    return SpinHamiltonian((distances, couplings), max(distances) + 0.1, **more)


CHAIN = magnet(np.diag([3.0, FAR, FAR]), [[0, 0, 0]], [[0, 0, MOMENT]])
PAIR = magnet(
    np.diag([6.0, FAR, FAR]),
    [[0, 0, 0], [0.5, 0, 0]],
    [[0, 0, MOMENT], [0, 0, -MOMENT]],
)
SQUARE = np.diag([3.0, 3.0, FAR])
TRIANGULAR = np.array([[3.0, 0, 0], [-1.5, 1.5 * np.sqrt(3), 0], [0, 0, FAR]])


def flat(cell):
    return magnet(cell, [[0, 0, 0]], [[MOMENT, 0, 0]])


def mnf2(**more):
    """MnF2 with the exchange of arXiv:2412.03545, pairs counted once, S = 5/2."""
    a, c, s = 4.874, 3.31, 2.5
    system = magnet(
        np.diag([a, a, c]),
        [[0, 0, 0], [0.5, 0.5, 0.5]],
        [[0, 0, 5.0], [0, 0, -5.0]],
        elements="Mn",
    )
    couplings = [-x * s * s / 2 for x in (-67.7e-6, 302.2e-6, -4.4e-6)]
    distances = [c, np.sqrt(a * a / 2 + c * c / 4), a]
    return system, SpinHamiltonian(
        (distances, couplings), 5.0, anisotropy=26.7e-6 * s * s, **more
    )


# -- closed forms


def test_chains():
    ferro = 2 * J * S * (1 - np.cos(ANGLE[:, 0]))
    for more, gap in (
        ({}, 0.0),
        ({"anisotropy": EASY}, 2 * D * S),
        ({"field": (0, 0, 30.0)}, 2e3 * units.BOHR_MAGNETON * 30),
    ):
        found = spin_waves(CHAIN, shells([3.0], [HALF], **more)).energies(Q)
        np.testing.assert_allclose(found[:, 0], ferro + gap, atol=1e-11)
    for k, more in ((0.0, {}), (D, {"anisotropy": EASY})):
        found = spin_waves(PAIR, shells([3.0], [-HALF], **more)).energies(Q)
        wanted = 2 * S * np.sqrt((J + k) ** 2 - (J * np.cos(ANGLE[:, 0] / 2)) ** 2)
        np.testing.assert_allclose(found, np.stack([wanted] * 2, 1), atol=1e-10)
    # the same as half turns about z with the easy axis across it
    half = spin_waves(
        flat(np.diag([3.0, FAR, FAR])),
        shells([3.0], [-HALF], anisotropy=EASY, axis=(1, 0, 0)),
        spiral=(0.5, 0, 0),
    )
    wanted = 2 * S * np.sqrt((J + D) ** 2 - (J * np.cos(ANGLE[:, 0])) ** 2)
    np.testing.assert_allclose(half.energies(Q)[:, 0], wanted, atol=1e-10)


def test_planes_and_an_incommensurate_helix():
    g = (np.cos(ANGLE[:, 0]) + np.cos(ANGLE[:, 1])) / 2
    against = shells([3.0], [-HALF])
    found = spin_waves(flat(SQUARE), against, spiral=(0.5, 0.5, 0)).energies(Q)[:, 0]
    np.testing.assert_allclose(found, 4 * J * S * np.sqrt(1 - g * g), atol=1e-10)
    g = np.cos(ANGLE[:, 0]) + np.cos(ANGLE[:, 1]) + np.cos(ANGLE[:, :2].sum(1))
    wanted = 3 * J * S * np.sqrt((1 - g / 3) * (1 + 2 * g / 3))
    third = spin_waves(flat(TRIANGULAR), against, spiral=(1 / 3, 1 / 3, 0))
    np.testing.assert_allclose(third.energies(Q)[:, 0], wanted, atol=1e-10)

    j1, j2 = -3.0, 1.9
    pitch = np.arccos(-j1 / (4 * j2))

    def cost(x):
        return j1 * np.cos(x) + j2 * np.cos(2 * x)

    x = ANGLE[:, 0]
    around = (cost(x + pitch) + cost(x - pitch)) / 2
    wanted = 2 * S * np.sqrt((cost(x) - cost(pitch)) * (around - cost(pitch)))
    helix = spin_waves(
        flat(np.diag([3.0, FAR, FAR])),
        shells([3.0, 6.0], [-1e-3 * S * S / 2 * j for j in (j1, j2)]),
        spiral=(pitch / (2 * np.pi), 0, 0),
    )
    np.testing.assert_allclose(helix.energies(Q)[:, 0], wanted, atol=1e-10)


def test_a_honeycomb_with_dmi():
    """The gap at K that the DMI of second neighbors opens."""
    turn = np.array([[-0.5, -np.sqrt(3) / 2, 0], [np.sqrt(3) / 2, -0.5, 0], [0, 0, 1]])
    near = [np.array([0, 2.0, 0])]
    near += [turn @ near[0], turn @ turn @ near[0]]
    far = [near[1] - near[2], near[2] - near[0], near[0] - near[1]]
    cell = np.array([far[0], far[1], [0, 0, FAR]])
    system = magnet(
        cell,
        np.array([[0, 0, 0], near[0]]) @ np.linalg.inv(cell),
        [[0, 0, MOMENT]] * 2,
        [1, 2],
    )
    d = np.outer([-1, -1, -1, 1, 1, 1], [0, 0, EASY / 2])
    bonds = (np.array(near), np.full(3, HALF), [[1, 2]] * 3)
    model = SpinHamiltonian(
        bonds, 3.6, dmi=(np.array(far * 2), d, [[1, 1]] * 3 + [[2, 2]] * 3)
    )
    q = Q * [1, 1, 0]
    k = q @ (2 * np.pi * np.linalg.inv(cell).T)
    hop = abs(sum(np.exp(1j * k @ v) for v in near))
    mass = 2 * D * sum(np.sin(k @ v) for v in far)
    root = np.sqrt((J * hop) ** 2 + mass**2)
    wanted = S * np.stack([3 * J - root, 3 * J + root], 1)
    found = spin_waves(system, model).energies(q)
    np.testing.assert_allclose(found, wanted, atol=1e-10)


def test_mnf2():
    """The bands of the two-sublattice magnet; 6.9 meV at (3/4, 3/4, 1/2), where the
    paper of the parameters cuts its map."""
    system, model = mnf2()
    waves = spin_waves(system, model)
    x, y, z = ANGLE.T
    s, j1, j2, j3, d = 2.5, -0.0677, 0.3022, -0.0044, 0.0267
    same = j1 * (1 - np.cos(z)) + j3 * (2 - np.cos(x) - np.cos(y))
    a = 2 * s * (4 * j2 + d - same)
    b = 8 * s * j2 * np.cos(x / 2) * np.cos(y / 2) * np.cos(z / 2)
    wanted = np.sqrt(a * a - b * b)
    np.testing.assert_allclose(waves.energies(Q)[:, 1], wanted, atol=1e-10)
    np.testing.assert_allclose(waves.energies([0.75, 0.75, 0.5]), 6.9, atol=0.005)


def test_the_magnons_of_an_exchange():
    """Of eight shells of bcc, two of them with one distance and another J."""
    cell = 1.42 * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1.0]])
    grid = np.stack(np.meshgrid(*[np.arange(-3, 4)] * 3, indexing="ij"), -1)
    grid = grid.reshape(-1, 3)[np.any(grid.reshape(-1, 3) != 0, axis=1)]
    length = np.round(np.linalg.norm(grid @ cell, axis=1), 6)
    reach = np.unique(length)[:8]
    keep = np.isin(length, reach)
    values = np.array([19.5, 11.1, -0.2, -1.7, -2.0, 0.8, 0.5, -0.3])
    from mdapy.properties.magnetism import Exchange

    blank = dict.fromkeys(Exchange.__dataclass_fields__)
    exchange = Exchange(
        **blank
        | {
            "vectors": np.int32(grid[keep]),
            "couplings": values[np.searchsorted(reach, length[keep])],
            "cell": cell,
            "moment": 2.2,
        }
    )
    iron = magnet(cell, [[0, 0, 0]], [2.2 * np.array([0.6, 0, 0.8])])
    waves = spin_waves(iron, SpinHamiltonian(exchange, reach[-1] + 0.1))
    found = waves.energies(Q)[:, 0]
    np.testing.assert_allclose(found, exchange.magnons(Q), atol=1e-9)


# -- zero modes


@pytest.mark.parametrize("sign", [1, -1], ids=["ferromagnet", "antiferromagnet"])
def test_zero_modes(sign):
    """At Γ the energies are zero to the root of the rounding, and the intensity is
    NaN for that magnon alone, which spectra leave out."""
    system = magnet(
        3.0 * np.eye(3),
        [[0, 0, 0], [0.5, 0.5, 0.5]],
        [[0, 0, 3.0], [0, 0, sign * 3.0]],
    )
    waves = spin_waves(system, shells([1.5 * np.sqrt(3)], [sign * 5e-3]))
    top = 106.0 if sign > 0 else 53.0
    at_zero = waves.energies([0, 0, 0])[0]
    # of the two magnons of a ferromagnet one costs energy at Γ, of the other none
    np.testing.assert_allclose(
        at_zero, [0, 320 / 3 if sign > 0 else 0], atol=1e-7 * top
    )
    lines = waves.scattering([[0, 0, 0], [0.2, 0.1, 0]], temperature=50.0)
    zero = np.abs(lines.energies) < 1e-6 * top
    assert zero.sum(axis=1).tolist() == [2 if sign > 0 else 4, 0]
    assert (np.isnan(lines.intensity) == zero).all()
    assert (np.isnan(lines.tensor).any(axis=(2, 3)) == zero).all()
    spectrum = lines.spectrum(np.linspace(-120, 120, 61), 4.0)
    assert np.isfinite(spectrum.intensity).all()
    assert spectrum.intensity[1].max() > 0
    # a powder whose wave vectors meet a magnetic Bragg point
    powder = waves.powder([2 * np.pi / 3.0], [0, 1, 50.0], 4.0, 50.0, directions=1)
    assert np.isfinite(powder.intensity).all()


# -- the linearized motion of classical moments


def turning(system, model, step=1e-4):
    """The frames (N, 2, 3) across the moments and, in them, hbar d(de/dt)/de and
    d2E/de2 in meV, by central differences of the fields of the calculator."""
    moments = np.array(system["magmoms"])
    sizes = np.linalg.norm(moments, axis=1)
    v = moments / sizes[:, None]
    n = len(v)
    a = np.cross(np.eye(3)[np.argmin(np.abs(v), axis=1)], v)
    a /= np.linalg.norm(a, axis=1)[:, None]
    frame = np.stack([a, np.cross(v, a)], 1)

    def rates(e):
        f = model.compute(
            system.with_columns(magmoms=e * sizes[:, None]), ("mforces",)
        ).mforces
        f = f - (f * e).sum(1)[:, None] * e
        return 2e3 * np.cross(f, e), 1e3 * f * sizes[:, None]

    motion, second = np.zeros((2, 2 * n, 2 * n))
    for i in range(n):
        for u in range(2):
            ends = []
            for s in (step, -step):
                e = v.copy()
                e[i] = np.cos(s) * v[i] + np.sin(s) * frame[i, u]
                ends.append(rates(e))
            for out, one, other in zip((motion, second), *ends):
                change = (one - other) / (2 * step)
                out[:, 2 * i + u] = np.einsum("iua,ia->iu", frame, change).reshape(-1)
    return frame, motion, -second


def smooth(energies, weights, grid=np.linspace(-60, 60, 121), width=1.0):
    """The lines as one curve, so that those of equal energy need no matching."""
    shape = np.exp(-0.5 * ((grid[:, None] - energies) / width) ** 2)
    return np.tensordot(shape, weights, 1)


def classical(system, model, k, temperature):
    """The correlation of sum_i m_i exp(-i k.r_i) in time of classical moments at a
    temperature, from their linear motion and equipartition."""
    frame, motion, second = turning(system, model)
    sizes = np.linalg.norm(system["magmoms"], axis=1)
    values, right = np.linalg.eig(motion)
    levels, modes = np.linalg.eigh((second + second.T) / 2)
    stiff = levels > 1e-5  # but for a turn of all moments
    spread = KB * temperature * (modes[:, stiff] / levels[stiff]) @ modes[:, stiff].T
    left = np.linalg.solve(right, spread)
    wave = sizes * np.exp(-1j * np.array(system["positions"]) @ k)
    out = (wave[:, None, None] * frame).reshape(-1, 3)
    weights = np.einsum("na,nb->nab", (out.T @ right).T, left @ out.conj())
    energies = (1j * values).real
    weights[np.abs(energies) < 1e-2] = 0
    return energies, weights / len(system)


def high_temperature(lines, at, temperature):
    """The tensors of lines with kT / |E| quanta in each, as classical moments have."""
    e, tensor = lines.energies[at], lines.tensor[at]
    zero = np.isnan(tensor[:, 0, 0])
    e, tensor = e[~zero], tensor[~zero]
    size = np.abs(e)
    quanta = 1 / np.expm1(size / (KB * temperature)) + (e > 0)
    return e, tensor * (KB * temperature / size / quanta)[:, None, None]


def canted(sizes=(3.0, 2.0)):
    """Two different moments in a cell without symmetry: bonds with tensors and DMI,
    an easy axis and an easy plane tilted against each other, and a field."""
    cell = np.array([[3.0, 0, 0], [0.4, 3.3, 0], [0.2, -0.3, 3.9]])
    places = [[0, 0, 0], [0.45, 0.52, 0.48]]
    system = magnet(cell, places, np.diag(sizes) @ [[0, 0, 1], [0.6, 0, -0.8]], [1, 2])
    d = np.array(places[1]) @ cell
    vectors = np.array([d, *(d - cell), d - cell.sum(0), *cell[[0, 0, 1, 2]]])
    types = [[1, 2]] * 5 + [[1, 1], [2, 2], [1, 1], [2, 2]]
    rng = np.random.default_rng(3)
    j = np.array([-4, -3.5, -4.5, -3.0, -5.0, 1.0, -0.5, 0.3, 0.7])
    tensors = j[:, None, None] * np.eye(3) + 0.0
    extra = 0.3 * rng.normal(size=(3, 3))
    tensors[0] += extra + extra.T
    model = SpinHamiltonian(
        (vectors, 1e-3 * tensors, types),
        6.0,
        dmi=(vectors, 5e-4 * rng.normal(size=(9, 3)), types),
        anisotropy=[1.2e-3, -0.8e-3],
        axis=[(0.2, 0.1, 1), (1, 0.3, 0.2)],
        field=(8.0, 3.0, 12.0),
    )
    return system, model


@pytest.fixture(scope="module")
def motion_of_canted():
    """The waves of the canted cell, and the linear motion of its supercell."""
    system, model = canted()
    waves = spin_waves(system, model, relax=True)
    repeats = np.array([4, 3, 3])
    big = replicate(waves.system, repeats.tolist())
    return SimpleNamespace(
        waves=waves,
        model=model,
        big=big,
        repeats=repeats,
        motion=turning(big, model)[1],
    )


def test_canted_moments_with_dmi_move_as_the_magnons(motion_of_canted):
    """Each wave vector of the supercell by itself, so that w(q) is told from w(-q):
    the DMI sets them apart by far more than the tolerance."""
    c = motion_of_canted
    x = np.array(c.big["positions"])
    cell = np.array(c.waves.system.box.matrix)
    first = np.array(c.waves.system["positions"])
    n = len(x)
    moved = (x[:, None] - first[None]) @ np.linalg.inv(cell)
    kind = (np.abs(moved - np.round(moved)).max(axis=2) < 1e-6).argmax(axis=1)
    rows = [int(np.abs(x - p).sum(1).argmin()) for p in first]
    blocks = c.motion.reshape(n, 2, n, 2)
    apart = 0.0
    for m in np.ndindex(*c.repeats):
        q = np.array(m) / c.repeats
        k = q @ (2 * np.pi * np.linalg.inv(cell).T)
        wave = np.zeros((2, 2, 2, 2), complex)
        for a, i in enumerate(rows):
            for j in range(n):
                wave[a, :, kind[j]] += blocks[i, :, j] * np.exp(1j * (x[j] - x[i]) @ k)
        moving = np.sort((1j * np.linalg.eigvals(wave.reshape(4, 4))).real)
        up, down = c.waves.energies([q, -q])
        np.testing.assert_allclose(moving, [*-down[::-1], *up], atol=1e-5)
        apart = max(apart, np.abs(up - down).max())
    assert apart > 1.0


def test_correlations_of_canted_moments(motion_of_canted):
    """The complex tensor at a high temperature is that of classical moments."""
    c, t = motion_of_canted, 7.0
    q = np.array([[1, 0, 0], [2, 1, -2], [-3, 4, 2]]) / c.repeats
    reciprocal = 2 * np.pi * np.linalg.inv(np.array(c.waves.system.box.matrix)).T
    lines = c.waves.scattering(q, t)
    for at, k in enumerate(q @ reciprocal):
        wanted = smooth(*classical(c.big, c.model, k, t))
        found = smooth(*high_temperature(lines, at, t))
        np.testing.assert_allclose(found, wanted, atol=1e-6 * np.abs(wanted).max())


def spiral(p, of):
    """Two atoms with moments of two sizes in a cone about z, with DMI along z."""
    cell = np.array([[3.0, 0, 0], [0.5, 5.0, 0], [0, 0, 6.0]])
    places = [[0, 0, 0], [0.4, 0.3, 0.2]]
    system = magnet(cell, places, [[2.5, 0, 0.5], [0.5, 1.4, 0.5]], [1, 2])
    d = np.array(places[1]) @ cell
    vectors = np.array([d, d - cell[0], *cell[[0, 0, 1, 1, 2, 2]], 2 * cell[0]])
    types = [[1, 2]] * 2 + [[1, 1], [2, 2]] * 3 + [[1, 1]]
    turn = 2 * np.pi * p / of
    c, s = np.cos(turn), np.sin(turn)
    j = np.array([2.0, -1.0, 3 * c, 2.5 * c, 1.5, 1.2, 1.0, 1.0, -0.4])
    tensors = j[:, None, None] * np.eye(3)
    tensors[4] += np.diag([0.1, 0.1, -0.3])
    dmi = np.zeros((9, 3))
    dmi[[0, 2, 3], 2] = 0.4, 3 * s, 2.5 * s
    half = of == 2  # half turns allow an easy axis in their plane
    model = SpinHamiltonian(
        (vectors, 1e-3 * tensors, types),
        7.0,
        dmi=(vectors, 1e-3 * dmi, types),
        anisotropy=[2e-4 if half else -2e-4, -1e-4],
        axis=[(1, 0, 0) if half else (0, 0, 1), (0, 0, 1)],
        field=(0, 0, 4.0),
    )
    return spin_waves(system, model, spiral=(p / of, 0, 0), relax=True), model


@pytest.mark.parametrize("p, of", [(2, 7), (1, 2), (1, 3)])
def test_a_spiral_is_its_supercell(p, of):
    waves, model = spiral(p, of)
    big = spiral_supercell(waves.system, waves.spiral, supercell=(of, 2, 1))
    _, motion, _ = turning(big, model)
    moving = np.sort((1j * np.linalg.eigvals(motion)).real)
    q = np.array([(m / of, h, 0) for h in (0, 0.5) for m in range(of)])
    e = waves.energies(q)
    # of a turn of all moments the energy is the root of an error of the differences
    np.testing.assert_allclose(moving[4 * of :], np.sort(e, axis=None), atol=2e-4)
    np.testing.assert_allclose(
        moving[4 * of + 1 :], np.sort(e, axis=None)[1:], atol=1e-5
    )

    rng = np.random.default_rng(6)
    q = rng.uniform(-2, 2, (5, 3))
    one = waves.scattering(q, 6.0)
    other = spin_waves(big, model).scattering(q * [of, 2, 1], 6.0)
    for at in range(len(q)):
        wanted = smooth(other.energies[at], other.tensor[at])
        found = smooth(one.energies[at], one.tensor[at])
        np.testing.assert_allclose(found, wanted, atol=1e-8 * np.abs(wanted).max())
    # and classical moments, where all of this can be seen in a box of them
    k = np.array([1 / of, 0.5, 0]) @ (
        2 * np.pi * np.linalg.inv(waves.system.box.matrix).T
    )
    wanted = smooth(*classical(big, model, k, 6.0))
    lines = waves.scattering((1 / of, 0.5, 0), 6.0)
    found = smooth(*high_temperature(lines, 0, 6.0))
    np.testing.assert_allclose(found, wanted, atol=1e-5 * np.abs(wanted).max())


def test_spin_dynamics_shows_the_magnons():
    """A ferrimagnet in a field, its moments tilted at random by a milliradian: what
    its dynamics records turns with the energies, loss and gain on their sides."""
    a = 2.87
    cell = magnet(
        a * np.eye(3), [[0, 0, 0], [0.5, 0.5, 0.5]], [[0, 0, 3.0], [0, 0, -2.0]]
    )
    model = SpinHamiltonian(
        ([a * np.sqrt(3) / 2, a], [-0.002, 0.0008]),
        3.0,
        anisotropy=2e-4,
        field=(0, 0, 30.0),
    )
    waves = spin_waves(cell, model)
    big = replicate(cell, (4, 1, 1))
    tilt = 1e-3 * np.random.default_rng(2).normal(size=(len(big), 3)) * [1, 1, 0]
    big = big.with_columns(
        magmoms=np.array(big["magmoms"]) + tilt * 2.5,
        velocities=np.zeros((len(big), 3)),
    )
    # the box repeats the cell along x alone, so it holds these wave vectors
    hold = Hold(np.ones(len(big), dtype=bool))
    with MolecularDynamics(big, model, timestep=0.002) as md:
        m = np.array(
            [f["magmoms"] for f in md.iterate(4000, save_every=5, controls=[hold])]
        )
    m = m[:800, :, 0] + 1j * m[:800, :, 1]
    window = np.hanning(len(m))
    # exp(-i E t / hbar) has the frequency -E / h
    axis = -np.fft.fftfreq(len(m), 0.01) * 1e3 * units.PLANCK
    for q in (0.25, 0.5):
        phase = np.exp(-2j * np.pi * q * np.array(big["positions"])[:, 0] / a)
        power = np.abs(np.fft.fft(window * (m @ phase))) ** 2
        first, second = waves.energies([q, 0, 0])[0]
        # m_x + i m_y turns one way for one sublattice, the other for the other
        seen = []
        for e in (first, second, -first, -second):
            near = np.abs(axis - e) < 1.5
            seen.append(
                (power[near].sum(), (axis * power)[near].sum() / power[near].sum(), e)
            )
        seen.sort(reverse=True)
        assert seen[1][0] > 1e3 * seen[2][0]
        assert seen[0][2] * seen[1][2] < 0
        for _, found, e in seen[:2]:
            assert found == pytest.approx(e, rel=1e-3)


# -- intensities


def test_intensities_of_a_ferromagnet():
    """At 0 K a moment of 3 along +z has S^xx = S^yy = 3 and S^xy = -3i; the neutron
    sees what lies across q; it gains exp(-E/kT) of what it loses at -q."""
    waves = spin_waves(CHAIN, shells([3.0], [HALF], field=(0, 0, 1.0)))
    lines = waves.scattering([0.3, 0, 0])
    wanted = np.array([[3, -3j, 0], [3j, 3, 0], [0, 0, 0]])
    np.testing.assert_allclose(lines.tensor[0, 0], wanted, atol=1e-12)
    np.testing.assert_allclose(lines.tensor[0, 1], 0, atol=1e-12)
    np.testing.assert_allclose(lines.intensity[0], [3, 0], atol=1e-12)
    # at no wave vector, the mean over its directions
    np.testing.assert_allclose(waves.scattering([0, 0, 0]).intensity[0, 0], 4)

    system, model = canted()
    waves, t = spin_waves(system, model, relax=True), 30.0
    up = waves.scattering(Q[:5] * 3, t)
    down = waves.scattering(-Q[:5] * 3, t)
    n = 2
    np.testing.assert_allclose(down.energies[:, n:], -up.energies[:, :n], atol=1e-10)
    less = np.exp(-up.energies[:, :n] / (KB * t))[..., None, None]
    np.testing.assert_allclose(
        down.tensor[:, n:], less * up.tensor[:, :n].conj(), atol=1e-10
    )


def test_form_factors():
    system, model = mnf2()
    waves = spin_waves(system, model)
    q = [[0, 0, 0.3], [2.2, 1.1, 0.4]]
    bare = waves.scattering(q)
    lines = waves.scattering(q, form_factors={"Mn": "Mn2+"})
    s2 = (lines.lengths / (4 * np.pi)) ** 2
    f = 0.422 * np.exp(-17.684 * s2) + 0.5948 * np.exp(-6.005 * s2)
    f += 0.0043 * np.exp(0.609 * s2) - 0.0219
    np.testing.assert_allclose(lines.intensity, bare.intensity * f[:, None] ** 2)
    given = waves.scattering(q, form_factors={"Mn": J0["Mn2+"]})
    np.testing.assert_array_equal(given.tensor, lines.tensor)
    for ion, c in J0.items():
        assert len(c) == 7, ion
        assert sum(c[::2]) == pytest.approx(1, abs=0.003), ion
    for wrong, match in (
        ({"Fe": "Fe2+"}, "none for Mn"),
        ({"Mn": "Mn9+"}, r"coefficients \(A, a, B, b, C, c, D\), or one of Mn, Mn1"),
        ({"Mn": (1.0, 2.0)}, "coefficients"),
        ({"Mn": "Ni3+"}, "coefficients"),
    ):
        with pytest.raises(InvalidParameter, match=match):
            waves.scattering(q, form_factors=wrong)
    bare = spin_waves(system.drop("element"), model)
    with pytest.raises(MissingProperty, match="element"):
        bare.scattering(q, form_factors={"Mn": "Mn2+"})


def test_powder():
    """Of few directions against many, and of one line its whole weight."""
    system, model = mnf2()
    waves = spin_waves(system, model)
    grid = np.linspace(0, 9, 91)
    options = {"resolution": 0.6, "form_factors": {"Mn": "Mn2+"}}
    fine = waves.powder([0.8, 2.5], grid, directions=8000, **options)
    found = waves.powder([0.8, 2.5], grid, **options)
    np.testing.assert_allclose(
        found.intensity, fine.intensity, atol=0.02 * fine.intensity.max()
    )
    assert found.lengths.tolist() == [0.8, 2.5]
    assert found.labels is None
    # of a magnon without dispersion, whose tensor is that of x and y, 4/3 m
    alone = spin_waves(CHAIN, shells([2.0], [0.0], field=(0, 0, 50.0)))
    one = alone.powder([1.0], np.linspace(0, 12, 1201), 0.5)
    assert np.trapezoid(one.intensity[0], one.energies) == pytest.approx(4, rel=1e-3)


# -- density of states and moments


def test_bands_dos_and_plots():
    system, model = mnf2()
    waves = spin_waves(system, model)
    bands = waves.band_structure([[("Γ", (0, 0, 0)), ("X", (0.5, 0, 0))]], points=11)
    assert bands.energies.shape == (11, 2)
    assert [name for _, name in bands.labels] == ["Γ", "X"]
    np.testing.assert_allclose(bands.energies, waves.energies(bands.q))
    dos = waves.dos(16)
    assert np.trapezoid(dos.dos, dos.energies) == pytest.approx(1, abs=0.01)
    # the mean energy of the mesh itself
    mean = np.trapezoid(dos.dos * dos.energies, dos.energies)
    grid = np.stack(np.meshgrid(*[np.arange(16) / 16] * 3), -1).reshape(-1, 3)
    assert mean == pytest.approx(waves.energies(grid).mean(), rel=0.01)
    at = waves.dos(16, energies=[1.0, 6.9])
    assert at.dos[0] == 0 < at.dos[1]

    ax = plot.band_structure(bands)
    assert ax.get_ylabel() == "energy (meV)"
    assert len(ax.lines) >= 2
    with pytest.raises(InvalidParameter, match="parts"):
        plot.band_structure(bands, color_by="Mn")
    assert plot.phonon_dos(dos).get_xlabel() == "DOS (1/meV)"
    lines = waves.scattering(bands, 5.0)
    spectrum = lines.spectrum(np.linspace(0, 8, 41), 0.5)
    assert spectrum.intensity.shape == (11, 41)
    ax = plot.magnon_spectrum(spectrum)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Γ", "X"]
    powder = waves.powder([0.5, 1.0], np.linspace(0, 8, 9), 0.5, directions=20)
    assert plot.magnon_spectrum(powder, log=True).get_xlabel() == "q (1/Å)"
    loose = waves.scattering([[0.6, 0, 0], [0.1, 0, 0]]).spectrum([1.0, 2.0], 0.5)
    assert plot.magnon_spectrum(loose, vmax=1.0).get_xlabel() == "wave vector"
    matplotlib.pyplot.close("all")


def test_zero_point_motion():
    """The moment 2 S loses twice the known 0.1966 on a square lattice and 0.2613 on
    a triangular one."""
    against = shells([3.0], [-HALF])
    for cell, turn, loss in ((SQUARE, 0.5, 0.1966), (TRIANGULAR, 1 / 3, 0.2613)):
        waves = spin_waves(flat(cell), against, spiral=(turn, turn, 0))
        found = waves.moments(0, mesh=(64, 64, 1))
        assert found.settled.all()
        assert found.moments[0, 0] == pytest.approx(MOMENT - 2 * loss, abs=2e-3)
        assert found.errors[0, 0] < 5e-3


def test_moments_with_temperature():
    """Of a simple cubic ferromagnet the law of Bloch; a plane has no order above 0 K,
    which the meshes show, unless an easy axis or a field holds it."""
    cubic = magnet(3.0 * np.eye(3), [[0, 0, 0]], [[0, 0, MOMENT]])
    waves = spin_waves(cubic, shells([3.0], [HALF]))
    found = waves.moments([0, 6.0], mesh=48)
    assert found.settled.all()
    assert found.moments[0, 0] == MOMENT
    stiffness = J * S * 9.0  # meV Å², E = D q² of small q
    bloch = 2 * 2.6123753 * 27 * (KB * 6.0 / (4 * np.pi * stiffness)) ** 1.5
    assert MOMENT - found.moments[1, 0] == pytest.approx(bloch, rel=0.05)
    assert found.losses.shape == (3, 2, 1)

    plane = magnet(SQUARE, [[0, 0, 0]], [[0, 0, MOMENT]])
    free = spin_waves(plane, shells([3.0], [HALF])).moments([0, 20.0], (64, 64, 1))
    assert free.settled[:, 0].tolist() == [True, False]
    assert np.isnan(free.moments[1, 0])
    steps = np.diff(free.losses[:, 1, 0])
    assert steps[1] == pytest.approx(steps[0], rel=0.05)  # as ln N
    chain = spin_waves(CHAIN, shells([3.0], [HALF])).moments(20.0, (64, 1, 1))
    assert not chain.settled.any()
    held = spin_waves(plane, shells([3.0], [HALF], anisotropy=EASY))
    held = held.moments([20.0], (64, 64, 1))
    assert held.settled.all()
    assert held.errors[0, 0] < 1e-3


def test_atoms_without_a_moment_are_left_out():
    system, model = mnf2()
    more = mdapy.System(
        np.concatenate([[[1.0, 1.0, 0.0]], system["positions"]]),
        system.box,
        elements=["F", "Mn", "Mn"],
    ).with_columns(magmoms=np.concatenate([np.zeros((1, 3)), system["magmoms"]]))
    waves, same = spin_waves(more, model), spin_waves(system, model)
    np.testing.assert_allclose(waves.energies(Q), same.energies(Q), atol=1e-12)
    found = waves.moments(0, 8).moments[0]
    assert found[0] == 0
    np.testing.assert_allclose(found[1:], same.moments(0, 8).moments[0])
    lines = waves.scattering(Q[:3], form_factors={"Mn": "Mn2+"})
    wanted = same.scattering(Q[:3], form_factors={"Mn": "Mn2+"})
    np.testing.assert_allclose(3 * lines.intensity, 2 * wanted.intensity)
    assert repr(waves) == "SpinWaves(2 magnetic atoms)"
    assert waves.system is more


# -- structures that are refused


def test_moments_that_are_not_at_rest():
    """Rounded moments: the error names the torque and relax, which cures it."""
    system, model = canted()
    exact = spin_waves(system, model, relax=True)
    rounded = exact.system.with_columns(magmoms=np.round(exact.system["magmoms"], 3))
    with pytest.raises(InvalidParameter, match=r"meV, .* of the largest.*relax=True"):
        spin_waves(rounded, model)
    again = spin_waves(rounded, model, relax=True)
    np.testing.assert_allclose(again.energies(Q), exact.energies(Q), atol=2e-2)
    assert np.linalg.norm(again.system["magmoms"], axis=1) == pytest.approx(
        np.linalg.norm(rounded["magmoms"], axis=1)
    )


def test_a_field_cants_an_antiferromagnet():
    """cos of the angle to a field across the easy axis, where its energy is least."""
    system, model = mnf2(field=(10.0, 0, 0))
    waves = spin_waves(system, model, relax=True)
    exchange = 8 * 302.2e-6 * 2.5**2  # of one moment with the others, eV
    easy = 2 * 26.7e-6 * 2.5**2
    wanted = units.BOHR_MAGNETON * 5 * 10 / (2 * exchange + easy)
    found = np.array(waves.system["magmoms"])[:, 0] / 5
    np.testing.assert_allclose(found, wanted, rtol=1e-9)


def test_what_is_no_minimum():
    model = shells([3.0], [-HALF])
    with pytest.raises(InvalidParameter, match="not a minimum.*q = .*lower it"):
        spin_waves(CHAIN, model).energies(Q)
    across = magnet(3 * np.eye(3), [[0, 0, 0]], [[MOMENT, 0, 0]])
    easy = shells([3.0], [HALF], anisotropy=EASY)
    with pytest.raises(InvalidParameter, match=r"q = \(0.01, 0.0, 0.0\)"):
        spin_waves(across, easy).energies([0.01, 0, 0])


def test_spirals_that_have_no_cell_of_their_own():
    """D along each bond: a helix along x is its own only without those of y and z."""
    cube, tilt = 3.0 * np.eye(3), np.tan(2 * np.pi / 12)
    system = magnet(cube, [[0, 0, 0]], [[0, MOMENT, 0]])
    options = {"spiral": (1 / 12, 0, 0), "axis": (2, 0, 0)}
    every = SpinHamiltonian(([3.0], [HALF]), 3.1, dmi=(cube, HALF * tilt * np.eye(3)))
    with pytest.raises(InvalidParameter, match="dmi.*spiral_supercell"):
        spin_waves(system, every, **options)
    one = SpinHamiltonian(
        ([3.0], [HALF]), 3.1, dmi=(cube[:1], HALF * tilt * np.eye(3)[:1])
    )
    waves = spin_waves(system, one, **options)
    assert waves.axis.tolist() == [1, 0, 0]
    assert waves.energies([0, 0, 0])[0, 0] == pytest.approx(0, abs=1e-5)
    assert "spiral=[0.083" in repr(waves)
    with pytest.raises(InvalidParameter, match="not a minimum"):
        spin_waves(system, one, spiral=(-1 / 12, 0, 0), axis=(1, 0, 0)).energies(
            0.3 * Q
        )
    line = flat(np.diag([3.0, FAR, FAR]))
    for more, what in (
        ({"anisotropy": EASY, "axis": (1, 0, 0)}, "anisotropy"),
        ({"field": (1.0, 0, 0)}, "field"),
    ):
        with pytest.raises(InvalidParameter, match=what):
            spin_waves(line, shells([3.0], [HALF], **more), spiral=(0.2, 0, 0))
    # no turn at all, which any term allows
    still = spin_waves(CHAIN, shells([3.0], [HALF], anisotropy=EASY), spiral=(1, 0, 0))
    plain = spin_waves(CHAIN, shells([3.0], [HALF], anisotropy=EASY))
    np.testing.assert_allclose(still.energies(Q), plain.energies(Q), atol=1e-10)


def test_errors(monkeypatch):
    model = shells([3.0], [HALF])
    with pytest.raises(InvalidParameter, match="SpinHamiltonian"):
        spin_waves(CHAIN, None)
    with pytest.raises(MissingProperty, match="magmoms"):
        spin_waves(CHAIN.drop("magmoms"), model)
    none = CHAIN.with_columns(magmoms=np.zeros((1, 3)))
    with pytest.raises(InvalidParameter, match="no atom has a moment"):
        spin_waves(none, model)
    with pytest.raises(InvalidParameter, match="nothing acts"):
        spin_waves(CHAIN, shells([3.0], [0.0]))
    for options in ({"spiral": (1, 2)}, {"axis": (0, 0, 0)}, {"axis": 1.0}):
        with pytest.raises(InvalidParameter, match="three finite numbers"):
            spin_waves(CHAIN, model, **options)
    waves = spin_waves(CHAIN, model)
    for call in (
        lambda: waves.energies([1, 2]),
        lambda: waves.energies([np.nan, 0, 0]),
        lambda: waves.moments(-1.0),
        lambda: waves.moments(1.0, 10),
        lambda: waves.moments(1.0, (1, 1, 1)),
        lambda: waves.dos(0),
        lambda: waves.dos(4, energies=[]),
        lambda: waves.scattering([0, 0, 0], [1.0, 2.0]),
        lambda: waves.powder([0.0], [1.0], 1.0),
        lambda: waves.powder([1.0], [1.0], 0.0),
        lambda: waves.powder([1.0], [1.0], 1.0, directions=0),
    ):
        with pytest.raises(InvalidParameter):
            call()
    # a search for rest that stops too early
    from mdapy.properties import _spin_waves

    monkeypatch.setattr(_spin_waves, "_REST", 0.0)
    with pytest.raises(CalculationFailed, match="did not come to rest"):
        system, model = canted()
        spin_waves(system, model, relax=True)


# -- Sunny.jl

SUNNY = """
using Sunny
rows = [parse.(Float64, split(l)) for l in eachline(ARGS[1])]
N, P, Q = Int.(rows[1]); T = rows[3][1]
atoms = rows[4:3+N]
cryst = Crystal(reshape(rows[2], 3, 3), [a[1:3] for a in atoms], 1; types=["A$i" for i in 1:N])
sys = System(cryst, [i => Moment(s=round(2atoms[i][4]) / 2, g=2) for i in 1:N], :dipole_uncorrected)
for b in rows[4+N:3+N+P]
    J = Matrix(transpose(reshape(b[6:14], 3, 3)))
    set_exchange!(sys, J, Bond(Int(b[1]), Int(b[2]), Int.(b[3:5])))
end
for i in 1:N
    K, n, S = atoms[i][8], atoms[i][9:11], atoms[i][4]
    set_onsite_coupling!(sys, O -> -K / S^2 * (n[1]*O[1] + n[2]*O[2] + n[3]*O[3])^2, i)
    set_dipole!(sys, -atoms[i][5:7], (1, 1, 1, i))
end
set_field!(sys, rows[3][2:4])
measure = ssf_custom((q, ssf) -> ssf, sys)
swt = SpinWaveTheory(sys; measure, regularization=1e-12)
res = intensities_bands(swt, [q[1:3] for q in rows[4+N+P:3+N+P+Q]]; kT=T)
open(ARGS[2], "w") do f
    for q in 1:Q, b in axes(res.disp, 1)
        s = res.data[b, q]
        part(g) = [g(s[i, j]) for i in 1:3 for j in 1:3]
        println(f, join([res.disp[b, q]; part(real); part(imag)], " "))
    end
end
"""


@pytest.mark.skipif(
    "MDAPY_SUNNY" not in os.environ,
    reason='needs Sunny.jl: MDAPY_SUNNY="julia --project=folder"',
)
def test_against_sunny(tmp_path):
    """The canted cell, energies and the complex correlations of the lines of loss."""
    system, model = canted()
    waves = spin_waves(system, model, relax=True)
    found = waves.scattering(Q[:8] * 3 - 1.5, 8.0)
    cell, x = np.array(system.box.matrix), np.array(system["positions"])
    terms = model._spin_terms(waves.system, None)
    sizes, back = terms.sizes, np.linalg.inv(cell)
    i = np.repeat([0, 1], np.diff(terms.offsets))
    full = terms.couplings[:, None, None] * np.eye(3) + terms.table[terms.kinds]
    shift = np.rint((terms.vectors - x[terms.j] + x[i]) @ back)
    bonds = []
    for a, b, n, j in zip(i, terms.j, shift, full):
        if (np.abs(j).max() > 0) and ((a, *-n) < (b, *n)):  # each pair once
            bonds.append([a + 1, b + 1, *n, *(-8e3 * j / (sizes[a] * sizes[b])).flat])
    rows = [[2, len(bonds), 8], cell.reshape(-1)]
    rows.append([8 * KB, *(1e3 * units.BOHR_MAGNETON * np.array([8.0, 3.0, 12.0]))])
    for a in range(2):
        k = [1e3 * terms.anisotropy[a], *terms.axis[a]]
        rows.append([*(x[a] @ back), sizes[a] / 2, *terms.directions[a], *k])
    rows += bonds + list(Q[:8] * 3 - 1.5)
    (tmp_path / "in.txt").write_text(
        "\n".join(" ".join(repr(float(v)) for v in row) for row in rows) + "\n"
    )
    (tmp_path / "run.jl").write_text(SUNNY)
    files = [str(tmp_path / name) for name in ("run.jl", "in.txt", "out.txt")]
    subprocess.run(shlex.split(os.environ["MDAPY_SUNNY"]) + files, check=True)
    raw = np.loadtxt(files[2]).reshape(8, 2, 19)
    order = np.argsort(raw[:, :, 0], axis=1)[:, :, None]
    raw = np.take_along_axis(raw, order, axis=1)
    np.testing.assert_allclose(found.energies[:, :2], raw[:, :, 0], atol=1e-9)
    tensor = (raw[:, :, 1:10] + 1j * raw[:, :, 10:]).reshape(8, 2, 3, 3)
    np.testing.assert_allclose(2 * found.tensor[:, :2], tensor, atol=1e-9)
