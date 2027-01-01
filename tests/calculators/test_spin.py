# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""SpinHamiltonian: its energy against a sum over the pairs written here, its
forces, virial and fields on the moments against finite differences of the
energy, the exchange of shells, atoms without moments, and its sum with a
potential in an Overlay."""

import numpy as np
import pytest

import mdapy
from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import Morse, Overlay, SpinHamiltonian
from mdapy.errors import InvalidParameter, MissingProperty
from mdapy.neighbor import NeighborList

A, B, D, CUTOFF = 0.01363, 0.2171, 1.841, 3.5
EVERY = ("energy", "forces", "virial", "mforces")


def iron(seed=0, spread=0.05, repeat=3, moment=2.2):
    rng = np.random.default_rng(seed)
    crystal = build_crystal("bcc", 2.8665, elements="Fe", repeat=(repeat,) * 3)
    n = len(crystal)
    e = rng.normal(size=(n, 3))
    e /= np.linalg.norm(e, axis=1)[:, None]
    sizes = moment * (1.0 + 0.2 * rng.random(n))
    return crystal.with_columns(
        positions=crystal["positions"] + spread * rng.normal(size=(n, 3)),
        magmoms=sizes[:, None] * e,
    )


def curve(r):
    ra = (r / D) ** 2
    return 4.0 * A * ra * (1.0 - B * ra) * np.exp(-ra)


def brute(system, offset, anisotropy, axis, field):
    """The energy from every pair of images, written out."""
    x, m = system["positions"], system["magmoms"]
    sizes = np.linalg.norm(m, axis=1)
    e = np.divide(m, sizes[:, None], out=np.zeros_like(m), where=sizes[:, None] > 0)
    h = system.box.matrix
    energy = 0.0
    for shift in np.ndindex(3, 3, 3):
        d = x[None, :, :] - x[:, None, :] + (np.array(shift) - 1) @ h
        r = np.linalg.norm(d, axis=2)
        close = (r > 1e-9) & (r <= CUTOFF)
        close &= (sizes[:, None] > 0) & (sizes[None, :] > 0)
        energy -= (curve(np.where(close, r, 1.0)) * (e @ e.T - offset))[close].sum()
    n = np.asarray(axis) / np.linalg.norm(axis)
    energy -= anisotropy * ((e @ n) ** 2).sum()
    energy -= units.BOHR_MAGNETON * (m @ np.asarray(field)).sum()
    return energy


@pytest.mark.parametrize("offset", [True, False])
def test_energy_is_the_sum_over_the_pairs(offset):
    system = iron()
    axis, field = (1.0, 1.0, 0.0), (20.0, -10.0, 50.0)
    spin = SpinHamiltonian(
        (A, B, D), CUTOFF, offset=offset, anisotropy=3e-3, axis=axis, field=field
    )
    expected = brute(system, float(offset), 3e-3, axis, field)
    assert spin.compute(system).energy == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("offset", [True, False])
def test_forces_fields_and_virial_are_derivatives_of_the_energy(offset):
    system = iron(seed=1)
    spin = SpinHamiltonian(
        (A, B, D),
        CUTOFF,
        offset=offset,
        anisotropy=3e-3,
        axis=(1, 2, 3),
        field=(20, -10, 50),
    )
    result = spin.compute(system, EVERY)
    x, m = system["positions"], system["magmoms"]
    step = 1e-5

    def energy(**columns):
        return spin.compute(system.with_columns(**columns)).energy

    for i, a in ((0, 0), (7, 1), (20, 2)):
        ahead, back = x.copy(), x.copy()
        ahead[i, a] += step
        back[i, a] -= step
        slope = (energy(positions=ahead) - energy(positions=back)) / (2 * step)
        assert result.forces[i, a] == pytest.approx(-slope, abs=1e-8)
        ahead, back = m.copy(), m.copy()
        ahead[i, a] += step
        back[i, a] -= step
        slope = (energy(magmoms=ahead) - energy(magmoms=back)) / (2 * step)
        assert result.mforces[i, a] == pytest.approx(-slope, abs=1e-8)
    # the exchange and the axis turn a moment and do not change its size;
    # the field of the magnet pulls on its size with mu_B B
    along = np.einsum("ij,ij->i", result.mforces, m) / np.linalg.norm(m, axis=1)
    e = m / np.linalg.norm(m, axis=1)[:, None]
    expected = units.BOHR_MAGNETON * (e @ np.array([20.0, -10.0, 50.0]))
    np.testing.assert_allclose(along, expected, rtol=0, atol=1e-14)
    assert np.abs(result.forces.sum(axis=0)).max() < 1e-12
    for a, b in ((0, 0), (1, 2), (2, 1), (2, 2)):
        strained = []
        for sign in (1.0, -1.0):
            strain = np.eye(3)
            strain[a, b] += sign * step
            box = mdapy.Box(system.box.matrix @ strain.T, pbc=system.box.pbc)
            moved = system.with_box(box).with_columns(positions=x @ strain.T)
            strained.append(spin.compute(moved).energy)
        slope = (strained[0] - strained[1]) / (2 * step)
        assert result.virial[a, b] == pytest.approx(-slope, abs=1e-7)
    assert result.stress.shape == (3, 3)


def test_aligned_moments_have_no_exchange_energy_with_the_offset():
    crystal = build_crystal("bcc", 2.8665, elements="Fe", repeat=(3, 3, 3))
    rng = np.random.default_rng(2)
    n = len(crystal)
    system = crystal.with_columns(
        positions=crystal["positions"] + 0.05 * rng.normal(size=(n, 3)),
        magmoms=np.tile([0.0, 2.2, 0.0], (n, 1)),
    )
    result = SpinHamiltonian((A, B, D), CUTOFF).compute(system, EVERY)
    assert result.energy == pytest.approx(0.0, abs=1e-14)
    assert np.abs(result.forces).max() < 1e-14
    assert np.abs(result.virial).max() < 1e-14
    assert np.abs(result.mforces).max() < 1e-14
    # without it the aligned moments pull the atoms together
    plain = SpinHamiltonian((A, B, D), CUTOFF, offset=False).compute(system, EVERY)
    assert plain.energy < -1.0 and np.abs(plain.forces).max() > 1e-3


def test_exchange_of_shells():
    crystal = build_crystal("bcc", 2.8665, elements="Fe", repeat=(3, 3, 3))
    rng = np.random.default_rng(3)
    n = len(crystal)
    e = rng.normal(size=(n, 3))
    e /= np.linalg.norm(e, axis=1)[:, None]
    system = crystal.with_columns(magmoms=2.0 * e)
    first, second = 2.8665 * np.sqrt(3) / 2, 2.8665
    # in any order
    spin = SpinHamiltonian(([second, first], [0.004, 0.011]), 3.0, offset=False)
    assert spin.rigid and not SpinHamiltonian((A, B, D), CUTOFF).rigid
    result = spin.compute(system, EVERY)
    pairs = NeighborList.build(system, 3.0)
    i = pairs.i
    j = np.where(pairs.distances < 2.6, 0.011, 0.004)
    expected = -(j * np.einsum("ij,ij->i", e[i], e[pairs.j])).sum()
    assert result.energy == pytest.approx(expected, rel=1e-12)
    assert np.abs(result.forces).max() == 0.0 and np.abs(result.virial).max() == 0.0
    one = SpinHamiltonian(([first], [0.011]), 2.6, offset=False).compute(system)
    near = pairs.distances < 2.6
    expected = -(0.011 * np.einsum("ij,ij->i", e[i], e[pairs.j]))[near].sum()
    assert one.energy == pytest.approx(expected, rel=1e-12)


def test_atoms_without_moments_take_no_part():
    system = iron(seed=4)
    m = system["magmoms"].copy()
    m[::3] = 0.0
    with_holes = system.with_columns(magmoms=m)
    spin = SpinHamiltonian((A, B, D), CUTOFF, anisotropy=2e-3, field=(0, 0, 30))
    result = spin.compute(with_holes, EVERY)
    assert np.abs(result.mforces[::3]).max() == 0.0
    assert result.energy == pytest.approx(
        brute(with_holes, 1.0, 2e-3, (0, 0, 1), (0, 0, 30)), rel=1e-12
    )
    # as if they were not there
    keep = np.linalg.norm(m, axis=1) > 0
    alone = spin.compute(with_holes.filter(keep), EVERY)
    assert alone.energy == pytest.approx(result.energy, rel=1e-12)
    np.testing.assert_allclose(alone.forces, result.forces[keep], atol=1e-13)


def test_a_given_neighbor_list_gives_the_same():
    system = iron(seed=5)
    spin = SpinHamiltonian((A, B, D), CUTOFF)
    built = spin.compute(system, EVERY)
    wider = spin.compute(system, EVERY, neighbors=NeighborList.build(system, 4.5))
    assert wider.energy == pytest.approx(built.energy, rel=1e-13)
    np.testing.assert_allclose(wider.forces, built.forces, atol=1e-13)
    np.testing.assert_allclose(wider.mforces, built.mforces, atol=1e-13)
    with pytest.raises(InvalidParameter, match="cutoff"):
        spin.compute(system, neighbors=NeighborList.build(system, 3.0))


def test_overlay_adds_the_potential_of_the_atoms():
    system = iron(seed=6)
    spin = SpinHamiltonian((A, B, D), CUTOFF, field=(0, 0, 10))
    morse = Morse({"Fe": (0.4174, 1.3885, 2.845)}, 4.5)
    both = Overlay([morse, spin])
    assert "mforces" in both.implemented and "mforces" not in morse.implemented
    total = both.compute(system, EVERY)
    a, b = morse.compute(system, EVERY[:3]), spin.compute(system, EVERY)
    assert total.energy == pytest.approx(a.energy + b.energy, rel=1e-13)
    np.testing.assert_allclose(total.forces, a.forces + b.forces, atol=1e-12)
    np.testing.assert_allclose(total.virial, a.virial + b.virial, atol=1e-11)
    np.testing.assert_allclose(total.mforces, b.mforces, rtol=0, atol=1e-14)
    assert both.compute(system).mforces is None
    with pytest.raises(InvalidParameter, match="does not compute"):
        morse.compute(system, ("mforces",))
    # the field as a column, with the others
    attached = total.attach(system)
    np.testing.assert_array_equal(attached["mforces"], total.mforces)


def test_what_is_refused():
    crystal = build_crystal("bcc", 2.8665, elements="Fe", repeat=(2, 2, 2))
    spin = SpinHamiltonian((A, B, D), CUTOFF)
    with pytest.raises(MissingProperty, match="magmoms"):
        spin.compute(crystal)
    with pytest.raises(InvalidParameter, match="atomic_energies"):
        spin.compute(
            crystal.with_columns(magmoms=np.ones((16, 3))), ("atomic_energies",)
        )
    for bad in (0.0, -1.0, np.inf, [3.0, 3.0]):
        with pytest.raises(InvalidParameter, match="cutoff"):
            SpinHamiltonian((A, B, D), bad)
    for bad in (
        None,
        3.0,
        (A, B),
        (A, B, D, 1.0),
        ([1.0, 2.0], [0.1]),
        ("a", "b", "c"),
        ([[1.0, 2.0]], [[0.1, 0.2]]),
    ):
        with pytest.raises(InvalidParameter, match="exchange is"):
            SpinHamiltonian(bad, CUTOFF)
    for bad in ((A, B, 0.0), (np.nan, B, D), (A, np.inf, D)):
        with pytest.raises(InvalidParameter, match="positive d"):
            SpinHamiltonian(bad, CUTOFF)
    for bad in (
        ([], []),
        ([0.0, 2.0], [0.1, 0.1]),
        ([2.0, 2.0], [0.1, 0.2]),
        ([2.0, 3.0], [0.1, np.nan]),
    ):
        with pytest.raises(InvalidParameter, match="shells"):
            SpinHamiltonian(bad, CUTOFF)
    with pytest.raises(InvalidParameter, match="offset"):
        SpinHamiltonian((A, B, D), CUTOFF, offset=1)
    for bad in (np.nan, [[1.0, 2.0]], [], [1.0, np.inf]):
        with pytest.raises(InvalidParameter, match="anisotropy"):
            SpinHamiltonian((A, B, D), CUTOFF, anisotropy=bad)
    for bad in ((0, 0, 0), (1, 0), (1, np.nan, 0), ((1, 0, 0), (0, 0, 0))):
        with pytest.raises(InvalidParameter, match="axis"):
            SpinHamiltonian((A, B, D), CUTOFF, axis=bad)
    for bad in ((1, 0), (1, np.inf, 0), 5.0):
        with pytest.raises(InvalidParameter, match="field"):
            SpinHamiltonian((A, B, D), CUTOFF, field=bad)


def test_repr():
    assert repr(SpinHamiltonian((A, B, D), CUTOFF)) == (
        "SpinHamiltonian(a=0.01363, b=0.2171, d=1.841, cutoff=3.5, offset=True, "
        "anisotropy=0.0, axis=[0.0, 0.0, 1.0], field=[0.0, 0.0, 0.0])"
    )
    shells = SpinHamiltonian(([2.5, 2.9], [0.01, 0.005]), 3.0, offset=False)
    assert repr(shells).startswith("SpinHamiltonian(2 shells, cutoff=3.0, offset=False")


@pytest.mark.parametrize("landau", [(-0.075, 0.00775), (0.02, -0.004, 0.0006)])
def test_the_energy_of_the_sizes(landau):
    system = iron(seed=4)
    rng = np.random.default_rng(4)
    m = system["magmoms"] * (1.0 + 0.2 * rng.normal(size=(len(system), 1)))
    m[5] = 0.0  # an atom without a moment
    system = system.with_columns(magmoms=m)
    terms = {"anisotropy": 2e-3, "axis": (1, 2, 0), "field": (3.0, 0.0, 10.0)}
    spin = SpinHamiltonian((A, B, D), CUTOFF, landau=landau, **terms)
    plain = SpinHamiltonian((A, B, D), CUTOFF, **terms)
    out, without = spin.compute(system, EVERY), plain.compute(system, EVERY)
    sizes = np.linalg.norm(m, axis=1)
    c = (*landau, 0.0)[:3]
    well = c[0] * sizes**2 + c[1] * sizes**4 + c[2] * sizes**6
    assert out.energy - without.energy == pytest.approx(well.sum(), rel=1e-13)
    # it pulls on the sizes alone: no force on the atoms, no virial
    np.testing.assert_array_equal(out.forces, without.forces)
    np.testing.assert_array_equal(out.virial, without.virial)
    assert not out.mforces[5].any()
    # the fields are the derivatives of the energy with the moments, the
    # sizes free
    step = 1e-5
    for i, k in ((0, 0), (3, 1), (17, 2), (40, 0)):
        moved = []
        for sign in (1.0, -1.0):
            other = m.copy()
            other[i, k] += sign * step
            moved.append(
                spin.compute(system.with_columns(magmoms=other), ["energy"]).energy
            )
        assert out.mforces[i, k] == pytest.approx(
            -(moved[0] - moved[1]) / (2 * step), rel=1e-6, abs=1e-9
        )
    # in an Overlay too, which asks only the parts that give fields for them
    both = Overlay([Morse({"Fe": (0.4174, 1.3885, 2.845)}, 4.5), spin])
    np.testing.assert_allclose(both.compute(system, EVERY).mforces, out.mforces)
    alone = both.compute(system, ["mforces"])
    np.testing.assert_allclose(alone.mforces, out.mforces)
    assert alone.energy is None and alone.forces is None
    assert "landau=" in repr(spin) and "landau" not in repr(plain)


def test_what_a_well_refuses():
    for bad in ((1.0,), (1.0, 2.0, 3.0, 4.0), (np.nan, 1.0), (-0.1, -0.2),
                (0.1, 0.2, -0.3), (0.1, -0.2, 0.0), -1.0, "deep"):  # fmt: skip
        with pytest.raises(InvalidParameter, match="landau must be"):
            SpinHamiltonian((A, B, D), CUTOFF, landau=bad)
    # no well, and a well that is none
    for none in (None, (0.0, 0.0), (0.0, 0.0, 0.0)):
        assert "landau" not in repr(SpinHamiltonian((A, B, D), CUTOFF, landau=none))
