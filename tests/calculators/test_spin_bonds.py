# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The bonds of a SpinHamiltonian: exchange by vectors, as numbers and as tensors, the
Dzyaloshinskii-Moriya interaction, and an anisotropy by type, against a sum over the
pairs of images written here, also where an atom is its own neighbor; the fields against
finite differences; the closed form of a helix; and what is refused."""

from types import SimpleNamespace

import numpy as np
import pytest

import mdapy
from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import SpinHamiltonian
from mdapy.errors import InvalidParameter, MissingProperty
from mdapy.simulation import MolecularDynamics

LATTICE = 2.9
FIELD = np.array([20.0, -10.0, 50.0])


def turned(n, seed=0, sizes=True):
    rng = np.random.default_rng(seed)
    e = rng.normal(size=(n, 3))
    e /= np.linalg.norm(e, axis=1)[:, None]
    return e * (2.0 * (1.0 + 0.3 * rng.random(n)))[:, None] if sizes else e


def two_kinds(repeat, seed=0):
    """CsCl, types 1 and 2, with moments in random directions."""
    crystal = build_crystal(
        "cscl", LATTICE, elements=["Fe", "Co"], repeat=(repeat,) * 3
    )
    kinds = np.where(crystal["element"] == "Fe", 1, 2).astype(np.int32)
    return crystal.with_columns(type=kinds, magmoms=turned(len(crystal), seed))


def bonds(seed=1):
    """All bonds of the cell up to the second shell, both ends: the vectors, the types,
    random tensors J that transpose with the end, and random D that change sign."""
    rng = np.random.default_rng(seed)
    a = LATTICE
    out = []
    for v in np.stack(np.meshgrid(*[(-0.5, 0.5)] * 3), -1).reshape(-1, 3) * a:
        out.append((v, 1, 2))
    for kind in (1, 2):
        out += [(a * axis, kind, kind) for axis in np.eye(3)]
    vectors, types, tensors, ds = [], [], [], []
    for v, s, t in out:
        j, d = 0.01 * rng.normal(size=(3, 3)), 0.004 * rng.normal(size=3)
        vectors += [v, -v]
        types += [(s, t), (t, s)]
        tensors += [j, j.T]
        ds += [d, -d]
    return np.array(vectors), np.array(types), np.array(tensors), np.array(ds)


def brute(system, vectors, types, tensors, ds, offset, ks, axes):
    """The energy from the formula, pair of images by pair of images."""
    x, m, kind = system["positions"], system["magmoms"], system["type"]
    e = m / np.linalg.norm(m, axis=1)[:, None]
    h = system.box.matrix
    energy = 0.0
    shifts = [np.array(s) - 2 for s in np.ndindex(5, 5, 5)]
    for i in range(len(x)):
        for j in range(len(x)):
            for shift in shifts:
                v = x[j] - x[i] + shift @ h
                for w, t, tensor, d in zip(vectors, types, tensors, ds):
                    if np.abs(v - w).max() < 0.01 and (kind[i], kind[j]) == tuple(t):
                        energy -= e[i] @ tensor @ e[j] - offset * np.trace(tensor) / 3
                        energy -= d @ np.cross(e[i], e[j])
        n = axes[kind[i] - 1] / np.linalg.norm(axes[kind[i] - 1])
        energy -= ks[kind[i] - 1] * (e[i] @ n) ** 2
        energy -= units.BOHR_MAGNETON * m[i] @ FIELD
    return energy


KS, AXES = np.array([2e-3, -1e-3]), np.array([[0.0, 0.0, 2.0], [1.0, 1.0, 0.0]])


def everything(offset=True, **options):
    vectors, types, tensors, ds = bonds()
    return SpinHamiltonian(
        (vectors, tensors, types),
        3.2,
        offset=offset,
        dmi=(vectors, ds, types),
        anisotropy=KS,
        axis=AXES,
        field=FIELD,
        **options,
    )


@pytest.mark.parametrize("offset", [True, False])
@pytest.mark.parametrize("repeat", [1, 2])
def test_energy_is_the_sum_over_the_pairs(repeat, offset):
    # with one cell each atom is its own neighbor, and bound to the other by 8 images
    system = two_kinds(repeat)
    expected = brute(system, *bonds(), float(offset), KS, AXES)
    assert everything(offset).compute(system).energy == pytest.approx(
        expected, rel=1e-12
    )


@pytest.mark.parametrize("repeat", [1, 2])
def test_the_fields_are_derivatives(repeat):
    system = two_kinds(repeat, seed=3)
    spin = everything()
    fields = spin.compute(system, ("mforces",)).mforces
    m = system["magmoms"]
    step = 1e-5
    for i, a in ((0, 0), (1, 1), (1, 2)):
        energies = []
        for sign in (1.0, -1.0):
            moved = m.copy()
            moved[i, a] += sign * step
            energies.append(spin.compute(system.with_columns(magmoms=moved)).energy)
        slope = (energies[0] - energies[1]) / (2 * step)
        assert fields[i, a] == pytest.approx(-slope, abs=1e-8)
    assert not spin.compute(system, ("forces",)).forces.any()


def iron(repeat=3, seed=0):
    crystal = build_crystal("bcc", 2.84, elements="Fe", repeat=(repeat,) * 3)
    return crystal.with_columns(magmoms=turned(len(crystal), seed))


def two_shells():
    """The vectors and J of the first two shells of bcc iron, in meV."""
    a = 2.84
    first = np.stack(np.meshgrid(*[(-0.5, 0.5)] * 3), -1).reshape(-1, 3) * a
    second = a * np.concatenate([np.eye(3), -np.eye(3)])
    return np.concatenate([first, second]), np.repeat([12.0, 6.0], [8, 6])


def test_vectors_shells_and_an_exchange_are_one():
    system = iron()
    vectors, j = two_shells()
    r = np.linalg.norm(vectors, axis=1)
    shells = SpinHamiltonian(([r[0], r[-1]], [0.012, 0.006]), 3.0)
    cell = 1.42 * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])
    result = SimpleNamespace(
        vectors=np.rint(vectors @ np.linalg.inv(cell)).astype(np.int32),
        couplings=j,
        cell=cell,
    )
    want = shells.compute(system, ("energy", "mforces"))
    every = np.arange(len(j))
    once = every[[1, 3, 5, 7, 8, 9, 10]]  # one end of each
    # the same bonds from both ends, from one, as tensors, and as of `exchange`
    for exchange in (
        (vectors, 1e-3 * j),
        (vectors[once], 1e-3 * j[once]),
        (vectors, 1e-3 * j[:, None, None] * np.eye(3)),
        result,
    ):
        spin = SpinHamiltonian(exchange, 3.0)
        got = spin.compute(system, ("energy", "mforces"))
        assert got.energy == pytest.approx(want.energy, rel=1e-13)
        np.testing.assert_allclose(got.mforces, want.mforces, rtol=0, atol=1e-15)
        assert spin.rigid
    # bonds beyond the cutoff take no part
    near = SpinHamiltonian(result, 2.6).compute(system).energy
    assert near == pytest.approx(
        SpinHamiltonian(([r[0]], [0.012]), 2.6).compute(system).energy, rel=1e-13
    )


def test_dmi_is_the_antisymmetric_tensor():
    system = iron(2, seed=5)
    vectors, j = two_shells()
    d = 1e-3 * vectors  # along each bond
    tensors = 1e-3 * j[:, None, None] * np.eye(3)
    for (a, b, c), sign in (((0, 1, 2), 1), ((1, 2, 0), 1), ((2, 0, 1), 1)):
        tensors[:, b, c] += sign * d[:, a]
        tensors[:, c, b] -= sign * d[:, a]
    whole = SpinHamiltonian((vectors, tensors), 3.0).compute(system).energy
    for exchange in ((vectors, 1e-3 * j), ([2.46, 2.84], [0.012, 0.006])):
        apart = SpinHamiltonian(exchange, 3.0, dmi=(vectors, d))
        assert apart.compute(system).energy == pytest.approx(whole, rel=1e-12)
        assert apart.rigid


def helix(spin, a, cells, q, axis):
    """The energy of a moment of a flat helix of wave q, turning counterclockwise about
    the axis along q, in a simple cubic box."""
    crystal = build_crystal("sc", a, elements="Fe", repeat=(cells,) * 3)
    u = np.cross(axis, [0.3, -0.5, 0.8])
    u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    phase = crystal["positions"] @ q
    e = np.cos(phase)[:, None] * u + np.sin(phase)[:, None] * w
    return spin.compute(crystal.with_columns(magmoms=2.0 * e)).energy / len(crystal)


def test_a_helix_of_the_dmi():
    # J and D along every bond: along [111] the lowest turns by u a bond, with
    # tan u = D / (sqrt(3) J), and has -6 sqrt(J^2 + D^2 / 3); right-handed for D > 0
    a, j, cells = 3.0, 0.01, 12
    bond, axis = a * np.eye(3), np.ones(3) / np.sqrt(3)
    turn = 2 * np.pi / cells
    d = np.sqrt(3.0) * j * np.tan(turn)
    spin = SpinHamiltonian(
        (bond, np.full(3, j)), 3.1, offset=False, dmi=(bond, d * np.eye(3))
    )
    q = turn / a * np.ones(3)
    best = -6.0 * np.hypot(j, d / np.sqrt(3.0))
    assert helix(spin, a, cells, q, axis) == pytest.approx(best, rel=1e-12)
    assert helix(spin, a, cells, -q, axis) > best + j
    # small q: D_aj = -sum_R D_a R_j, the tensor of `spiralization`, is the slope
    slope = -2.0 * a * d
    cells = 60
    q = 2 * np.pi / (a * cells) * np.array([1.0, 0, 0])
    crystal = build_crystal("sc", a, elements="Fe", repeat=(cells, 1, 1))
    energies = []
    for sign in (1.0, -1.0):
        phase = sign * crystal["positions"] @ q
        e = np.stack([0 * phase, np.cos(phase), np.sin(phase)], 1)
        whole = spin.compute(crystal.with_columns(magmoms=2.0 * e)).energy
        energies.append(whole / len(crystal))
    got = (energies[0] - energies[1]) / (2 * q[0])
    assert got == pytest.approx(slope, rel=3e-3)


def test_atoms_without_a_moment_and_free_surfaces():
    vectors, j = two_shells()
    spin = SpinHamiltonian((vectors, 1e-3 * j), 3.0, offset=False)
    system = iron()
    m = system["magmoms"].copy()
    m[::3] = 0.0
    bare = system.with_columns(magmoms=m)
    fields = spin.compute(bare, ("mforces",)).mforces
    assert not fields[::3].any() and fields[1].any()
    # a film one cell thick has no bond along its normal
    film = build_crystal("sc", 3.0, elements="Fe", repeat=(3, 3, 1))
    film = film.with_box(mdapy.Box(film.box.matrix, pbc=(True, True, False)))
    film = film.with_columns(magmoms=np.tile([0.0, 0.0, 1.0], (9, 1)))
    cubic = SpinHamiltonian((3.0 * np.eye(3), np.full(3, 0.01)), 3.2, offset=False)
    assert cubic.compute(film).energy == pytest.approx(-9 * 4 * 0.01)
    nothing = system.with_columns(magmoms=np.zeros((len(system), 3)))
    assert spin.compute(nothing).energy == 0.0


def test_what_is_refused():
    vectors, types, tensors, ds = bonds()
    good = (vectors, tensors, types)
    for bad in (
        (vectors, tensors[:-1]),
        (vectors, ds),
        (vectors, tensors, types[:-1]),
        (vectors, tensors, types - 1),
        (vectors, tensors, types + 0.5),
        (vectors, tensors * np.nan),
        (np.zeros((0, 3)), np.zeros(0)),
    ):
        with pytest.raises(InvalidParameter, match="the bonds of exchange"):
            SpinHamiltonian(bad, 3.2)
    for bad in ((vectors, tensors), (vectors,), ("a", "b")):
        with pytest.raises(InvalidParameter, match="the bonds of dmi"):
            SpinHamiltonian(good, 3.2, dmi=bad)
    with pytest.raises(InvalidParameter, match="no length"):
        SpinHamiltonian((np.zeros((1, 3)), [0.1]), 3.2)
    with pytest.raises(InvalidParameter, match="twice"):
        SpinHamiltonian((vectors[[0, 0]], [0.1, 0.1]), 3.2)
    with pytest.raises(InvalidParameter, match="transposed"):
        SpinHamiltonian((vectors[:2], tensors[[0, 0]]), 3.2)
    with pytest.raises(InvalidParameter, match="opposite D"):
        SpinHamiltonian(good, 3.2, dmi=(vectors[:2], ds[[0, 0]]))
    with pytest.raises(InvalidParameter, match="has 2 types and axis 3"):
        SpinHamiltonian(good, 3.2, anisotropy=[0.1, 0.2], axis=np.eye(3))
    system = two_kinds(2)
    with pytest.raises(MissingProperty, match="the type column"):
        everything().compute(iron())
    with pytest.raises(InvalidParameter, match="has 1 types, the system type 2"):
        SpinHamiltonian((2.0, 1.0, 1.0), 3.0, anisotropy=[1e-3]).compute(system)
    # a crystal turned against the bonds, or of another lattice constant
    with pytest.raises(InvalidParameter, match="no pair of atoms has the bond"):
        SpinHamiltonian(([[3.0, 0.0, 0.0]], [0.1]), 3.3).compute(iron())


def test_the_dynamics_refuses_them():
    system = iron()
    vectors, j = two_shells()
    shells = ([2.46, 2.84], [0.012, 0.006])
    for spin in (
        SpinHamiltonian((vectors, 1e-3 * j), 3.0),
        SpinHamiltonian(shells, 3.0, dmi=(vectors, 1e-3 * vectors)),
        SpinHamiltonian(shells, 3.0, anisotropy=[1e-3]),
    ):
        with pytest.raises(InvalidParameter, match="spin_monte_carlo takes them"):
            MolecularDynamics(system, spin, timestep=0.001)


def test_repr():
    text = repr(everything())
    assert "28 bonds" in text and "dmi=28 bonds" in text
    assert "anisotropy=[0.002, -0.001]" in text
