# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The dynamics of magnetic moments with the terms of a SpinHamiltonian that hold for
each bond or atom: each by itself against the energy and the field of the calculator,
precessions known in closed form, the waves of a canted magnet with a DMI and tensors
against its linear motion, which tells w(k) from w(-k), a calculator that only hands on
the fields, the energy the motion keeps and its order in the time step, the moments of a
bath, and what is refused."""

import math

import numpy as np
import pytest

from mdapy import units
from mdapy.calculators import Calculator, Morse, Overlay, SpinHamiltonian
from mdapy.errors import InvalidParameter, MissingProperty
from mdapy.simulation import MolecularDynamics
from mdapy.simulation._spins import HBAR, G
from mdapy.simulation.controls import Hold, Move, SpinLangevin
from mdapy.transform import replicate
from simulation.spin_terms import (
    CURVE,
    CUTOFF,
    TERMS,
    cell_of,
    hamiltonian,
    held,
    magnet,
)

KB = units.BOLTZMANN


def run(system, spin, steps, dt, thermo=0, **options):
    controls = [held(system), *options.pop("controls", [])]
    with MolecularDynamics(system, spin, timestep=dt) as md:
        md.run(steps, thermo=thermo or steps, controls=controls, **options)
        return md.system, md.thermo


@pytest.mark.parametrize("term", TERMS)
def test_each_term_by_itself(term):
    system = magnet(bare=0.1)
    spin = hamiltonian(term)
    # in a short time each moment turns about the field that the calculator computes
    dt = 1e-6
    field = spin.compute(system, ("mforces",)).mforces
    e = (
        system["magmoms"]
        / np.maximum(np.linalg.norm(system["magmoms"], axis=1), 1e-300)[:, None]
    )
    after = run(system, spin, 1, dt)[0]["magmoms"]
    has = system["magmoms"].any(axis=1)
    assert 0 < (~has).sum() and not after[~has].any()
    expected = G / HBAR * np.cross(field, system["magmoms"])
    assert np.abs(expected[has]).max(axis=1).min() > 1.0
    np.testing.assert_allclose(
        (after - system["magmoms"]) / dt, expected, atol=2e-4 * np.abs(expected).max()
    )
    assert np.linalg.norm(e[has], axis=1) == pytest.approx(1.0)
    # the energy is that of the calculator, and stays
    final, thermo = run(system, spin, 100, 2e-3, 1)
    energy = thermo["potential_energy"].to_numpy()
    assert energy[0] == pytest.approx(spin.compute(system).energy, rel=1e-12)
    assert energy[-1] == pytest.approx(spin.compute(final).energy, rel=1e-12)
    np.testing.assert_allclose(thermo["magnetic_energy"], energy, rtol=1e-13)
    scale = np.abs(field * system["magmoms"]).sum()
    assert np.abs(energy - energy[0]).max() < 1e-13 * scale
    assert np.abs(final["magmoms"] - system["magmoms"]).max() > 0.5
    np.testing.assert_allclose(
        np.linalg.norm(final["magmoms"], axis=1),
        np.linalg.norm(system["magmoms"], axis=1),
        rtol=0,
        atol=1e-12,
    )


def test_the_motion_is_of_second_order_in_the_time_step():
    system, spin = magnet(2), hamiltonian("all")
    ends = [
        run(system, spin, steps, 0.02 / steps)[0]["magmoms"]
        for steps in (20, 40, 80, 1280)
    ]
    errors = [np.abs(end - ends[-1]).max() for end in ends[:-1]]
    assert np.abs(ends[-1] - system["magmoms"]).max() > 0.5
    assert errors[2] < 1e-3
    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.15)
    assert errors[1] / errors[2] == pytest.approx(4.0, rel=0.1)


@pytest.mark.parametrize("term", ["dmi", "tensor"])
def test_two_moments_precess_together(term):
    """Two equal moments at the angle theta from z, the second a quarter of a turn ahead
    of the first with D along z, beside it with a tensor of easy axis z. The fields of D
    lie along their parts across z, those of the tensor are those of an axis: both turn
    about z at -(4 D cos theta) and 4 (Jz - Jx) cos theta over m hbar."""
    theta, moment, value = 0.8, 1.7, 0.015
    v = np.array([2.0, 0.3, -0.4])
    ahead = 0.5 * np.pi if term == "dmi" else 0.0
    e = [[math.sin(theta) * math.cos(a), math.sin(theta) * math.sin(a), math.cos(theta)]
         for a in (0.0, ahead)]  # fmt: skip
    pair = cell_of([[5.0] * 3, v + 5.0], 12.0 * np.eye(3), moment * np.array(e), [1, 1])
    tensor = np.diag([0.004, 0.004, 0.004 + value])
    dmi = None
    if term == "dmi":
        tensor, dmi = np.zeros((3, 3)), ([v], [[0.0, 0.0, value]])
    spin = SpinHamiltonian(([v], [tensor]), 2.5, dmi=dmi)
    sign = 1.0 if term == "tensor" else -1.0
    rate = sign * 2.0 * G * value * math.cos(theta) / (moment * HBAR)
    errors = []
    for steps in (100, 200):
        end = run(pair, spin, steps, 0.1 / steps)[0]["magmoms"] / moment
        turn = np.exp(1j * rate * 0.1)
        expected = np.array(e)
        across = (expected[:, 0] + 1j * expected[:, 1]) * turn
        expected[:, 0], expected[:, 1] = across.real, across.imag
        errors.append(np.abs(end - expected).max())
    assert abs(rate * 0.1) > 1.5
    assert errors[1] < 2e-4
    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.1)


def test_each_type_precesses_about_its_own_axis():
    """A moment at the angle theta from its axis turns about it at 2 K g cos(theta) /
    (m hbar), exactly at any time step; one of a type with K = 0 stays."""
    axes = np.array([[0.0, 0.0, 1.0], [0.6, 0.0, 0.8], [1.0, 0.0, 0.0]])
    ks, theta, moment = np.array([0.02, -0.03, 0.0]), 0.7, 2.2
    kinds = np.array([1, 2, 3, 2, 1])
    n = axes[kinds - 1]
    side = np.cross(n, [0.0, 1.0, 0.0])
    side /= np.linalg.norm(side, axis=1)[:, None]
    e = math.cos(theta) * n + math.sin(theta) * side
    places = 6.0 * np.arange(5)[:, None] * np.array([1.0, 0, 0]) + 1.0
    system = cell_of(places, np.diag([30.0, 8.0, 8.0]), moment * e, kinds)
    spin = SpinHamiltonian((0.0, 0.0, 1.0), 3.0, anisotropy=ks, axis=axes)
    steps, dt = 150, 4e-3
    end = run(system, spin, steps, dt)[0]["magmoms"] / moment
    angle = 2.0 * G * ks[kinds - 1] * math.cos(theta) / (moment * HBAR) * steps * dt
    assert np.abs(angle[[0, 1]]).min() > 3.0
    expected = (
        math.cos(theta) * n
        + math.sin(theta) * np.cos(angle)[:, None] * side
        + math.sin(theta) * np.sin(angle)[:, None] * np.cross(n, side)
    )
    np.testing.assert_allclose(end, expected, rtol=0, atol=1e-11)


def test_an_atom_bound_to_its_own_image():
    """In a box that thin the J and D of an atom with itself are constants: it turns
    about the field alone, and its spin temperature is that of the field."""
    moment, field = 2.0, 100.0
    atom = cell_of([[1.0] * 3], 2.9 * np.eye(3), [[1.0, 0.0, 1.0]], [1])
    atom = atom.with_columns(magmoms=atom["magmoms"] * moment / math.sqrt(2))
    v, d = 2.9 * np.eye(3), 0.01 * np.ones((3, 3))
    options = {"field": (0.0, 0.0, field)}
    alone = SpinHamiltonian((0.0, 0.0, 1.0), 3.0, **options)
    angle = G * units.BOHR_MAGNETON * field / HBAR * 0.5
    (_, free) = run(atom, alone, 100, 5e-3)
    for spin in (
        SpinHamiltonian(([2.9], [0.02]), 3.0, **options),
        SpinHamiltonian((v, [0.02, 0.01, 0.03]), 3.0, dmi=(v, d), **options),
    ):
        end, thermo = run(atom, spin, 100, 5e-3)
        e = end["magmoms"][0] / moment
        np.testing.assert_allclose(
            e * math.sqrt(2), [math.cos(angle), math.sin(angle), 1.0], atol=1e-11
        )
        np.testing.assert_allclose(
            thermo["spin_temperature"], free["spin_temperature"], rtol=1e-9
        )


# a canted magnet, and its linear motion ------------------------------------

CELL = np.array([[3.0, 0.0, 0.0], [0.4, 3.3, 0.0], [0.2, -0.3, 3.9]])
SIZES = np.array([3.0, 2.0])
K = np.array([1.2e-3, -0.8e-3])
N = np.array([[0.2, 0.1, 1.0], [1.0, 0.3, 0.2]])
N /= np.linalg.norm(N, axis=1)[:, None]
B = np.array([8.0, 3.0, 12.0])


def canted():
    """Two moments in a cell without symmetry: the bonds (i, j, vector, tensor with D in
    it), each from one end, the SpinHamiltonian of them, and the two at rest."""
    d = np.array([0.45, 0.52, 0.48]) @ CELL
    vectors = np.array([d, *(d - CELL), d - CELL.sum(axis=0), *CELL[[0, 0, 1, 2]]])
    types = np.array([[1, 2]] * 5 + [[1, 1], [2, 2], [1, 1], [2, 2]])
    rng = np.random.default_rng(3)
    j = 1e-3 * np.array([-4, -3.5, -4.5, -3.0, -5.0, 1.0, -0.5, 0.3, 0.7])
    tensors = j[:, None, None] * np.eye(3)
    extra = 3e-4 * rng.normal(size=(3, 3))
    tensors[0] += extra + extra.T
    ds = 5e-4 * rng.normal(size=(9, 3))
    spin = SpinHamiltonian(
        (vectors, tensors, types), 6.0, dmi=(vectors, ds, types), anisotropy=K, axis=N,
        field=B,
    )  # fmt: skip
    # -D . (a x b) = -a . T b with T b = b x D
    turned = np.stack([np.cross(np.eye(3)[c], ds) for c in range(3)], axis=2)
    ends = []
    for v, (a, b), t in zip(vectors, types - 1, tensors + turned):
        ends += [(a, b, v, t), (b, a, -v, t.T)]
    e = np.array([[0.1, 0.0, 1.0], [0.1, 0.0, -1.0]])
    for _ in range(4000):  # toward the field, shifted so that the energy falls
        h = fields(ends, e) + 0.1 * e
        e = h / np.linalg.norm(h, axis=1)[:, None]
    h = fields(ends, e)
    assert np.abs(np.cross(e, h)).max() < 1e-14
    return ends, spin, e, h


def fields(ends, e):
    h = units.BOHR_MAGNETON * SIZES[:, None] * B
    h = h + 2.0 * (K * np.einsum("ij,ij->i", e, N))[:, None] * N
    for a, b, _, t in ends:
        h[a] += 2.0 * t @ e[b]
    return h


def linear_motion(ends, e, h, k):
    """(6, 6) of d(de)/dt = L de for de exp(ik . r), from de/dt = g/(m hbar) h x e."""
    out = np.zeros((2, 3, 2, 3), dtype=complex)
    pulls = np.zeros_like(out)
    for a, b, v, t in ends:
        pulls[a, :, b] += 2.0 * t * np.exp(1j * v @ k)
    for a in range(2):
        pulls[a, :, a] += 2.0 * K[a] * np.outer(N[a], N[a])
        # h x de - e x dh
        cross = [np.cross(x, np.eye(3)).T for x in (h[a], e[a])]
        out[a, :, a] += cross[0]
        out[a] -= np.einsum("xy,ybz->xbz", cross[1], pulls[a])
        out[a] *= G / (SIZES[a] * HBAR)
    return out.reshape(6, 6)


def test_the_waves_of_a_canted_magnet_with_dmi_and_tensors():
    """Every wave of k turns at its own frequency and in its own sense, against the
    linear motion written here from the bonds: the sign of D tells w(k) from w(-k)."""
    ends, spin, e, h = canted()
    repeat = np.array([4, 3, 3])
    places = np.array([[0.0] * 3, [0.45, 0.52, 0.48]]) @ CELL
    small = cell_of(places, CELL, SIZES[:, None] * e, [1, 2])
    big = replicate(small, repeat.tolist())
    x, kind = np.array(big["positions"]), np.array(big["type"]) - 1
    k = 2.0 * np.pi * np.linalg.inv(CELL) @ np.array([1 / 4, 1 / 3, -1 / 3])
    found = []
    for q in (k, -k):
        values, vectors = np.linalg.eig(linear_motion(ends, e, h, q))
        waves = np.flatnonzero(np.abs(values.imag) > 1.0)
        assert len(waves) == 4 and np.abs(values.real[waves]).max() < 1e-9
        found.append(np.sort(values.imag[waves]))
        if q is k:
            left = np.linalg.inv(vectors)[waves]
            start = vectors[:, waves] @ np.array([1.0, 1.0j, -1.0, 0.7])
            w = values.imag[waves]
    # the sense of the DMI: w(k) is not w(-k)
    assert np.abs(found[0] - found[1]).min() > 0.5
    phase = np.exp(1j * x @ k)
    de = 1e-4 * (start.reshape(2, 3)[kind] * phase[:, None]).real
    moved = e[kind] + de
    moved *= (SIZES[kind] / np.linalg.norm(moved, axis=1))[:, None]
    dt, steps = 2e-4, 600
    with MolecularDynamics(big.with_columns(magmoms=moved), spin, timestep=dt) as md:
        frames = [f["magmoms"] for f in md.iterate(steps, save_every=4,
                                                   controls=[held(big)])]  # fmt: skip
    change = np.array(frames) / SIZES[kind][:, None] - e[kind]
    of_k = np.stack([(change[:, kind == a] * phase[kind == a].conj()[:, None]).sum(axis=1)
                     for a in range(2)], axis=1)  # fmt: skip
    parts = of_k.reshape(len(frames), 6) @ left.T
    turned = np.unwrap(np.angle(parts), axis=0)
    times = 4 * dt * np.arange(len(frames))
    rates = np.polyfit(times, turned, 1)[0]
    assert np.abs(turned[-1] - turned[0]).min() > 1.0
    np.testing.assert_allclose(rates, w, rtol=3e-4)
    np.testing.assert_allclose(np.abs(parts / parts[0]), 1.0, atol=2e-2)


class Fields(Calculator):
    """Only what SpinHamiltonian.compute gives, for the scheme of other calculators."""

    implemented = frozenset({"energy", "forces", "virial", "mforces"})
    elements = None

    def __init__(self, model):
        self.model, self.cutoff = model, model.cutoff

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        return self.model.compute(system, properties)


def test_the_motion_of_a_calculator_that_hands_on_the_fields():
    system, spin = magnet(2, seed=4), hamiltonian("all")
    apart = []
    for steps in (20, 40):
        ends = [run(system, c, steps, 0.005 / steps)[0]["magmoms"]
                for c in (spin, Fields(spin))]  # fmt: skip
        apart.append(np.abs(ends[0] - ends[1]).max())
    assert np.abs(ends[0] - system["magmoms"]).max() > 0.2
    assert apart[1] < 1e-3
    assert apart[0] / apart[1] == pytest.approx(4.0, rel=0.1)


def test_the_moments_of_a_bath():
    """The temperature of a configuration with every term, and of moments apart the mean
    of (e . n)^2 about the axis of their type."""
    temperature = 400.0
    bath = SpinLangevin(temperature, 0.5, seed=3)
    system, spin = magnet(6, seed=2), hamiltonian("all")
    _, thermo = run(system, spin, 900, 2e-3, 10, controls=[bath])
    late = thermo["spin_temperature"].to_numpy()[30:]
    assert late.mean() == pytest.approx(temperature, rel=0.06)

    ks, axes = np.array([0.03, -0.05]), np.array([[0.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    n = axes / np.linalg.norm(axes, axis=1)[:, None]
    places = 5.0 * np.stack(np.indices((10, 10, 8)), -1).reshape(-1, 3) + 1.0
    kinds = np.arange(800) % 2 + 1
    box = np.diag([50.0, 50.0, 40.0])
    apart = cell_of(places, box, np.tile([2.0, 0.0, 0.0], (800, 1)), kinds)
    spin = SpinHamiltonian((0.0, 0.0, 1.0), 3.0, anisotropy=ks, axis=axes)
    with MolecularDynamics(apart, spin, timestep=2e-3) as md:
        md.run(300, controls=[held(apart), bath])
        frames = [f["magmoms"] / 2.0 for f in
                  md.iterate(3000, save_every=20, controls=[held(apart), bath])]  # fmt: skip
    along = np.einsum("tij,ij->ti", np.array(frames), n[kinds - 1]) ** 2
    u = np.linspace(-1.0, 1.0, 4001)
    for k in range(2):
        weight = np.exp(ks[k] * u * u / (KB * temperature))
        expected = (u * u * weight).sum() / weight.sum()
        assert abs(expected - 1 / 3) > 0.05
        assert along[:, kinds == k + 1].mean() == pytest.approx(expected, abs=0.012)


def test_an_anisotropy_by_type_of_atoms_that_move():
    system = magnet(4, seed=5)
    rng = np.random.default_rng(6)
    system = system.with_columns(velocities=1.5 * rng.normal(size=(len(system), 3)))
    spin = SpinHamiltonian(CURVE, 3.4, anisotropy=[0.01, -0.02], axis=np.eye(3)[:2])
    pairs = ["Fe", "Co", ("Fe", "Co")]
    atoms = Overlay([Morse(dict.fromkeys(pairs, (0.3, 1.4, 2.8)), 4.5), spin])
    worst = []
    for dt in (2e-3, 1e-3):
        with MolecularDynamics(system, atoms, timestep=dt) as md:
            md.run(round(0.1 / dt), thermo=1)
            total = md.thermo["total_energy"].to_numpy()
            final, row = md.system, md.thermo[-1]
        worst.append(np.abs(total - total[0]).max())
    assert np.ptp(md.thermo["magnetic_energy"].to_numpy()) > 10 * worst[1]
    assert worst[0] / worst[1] == pytest.approx(4.0, rel=0.25)
    assert row["potential_energy"][0] == pytest.approx(
        atoms.compute(final).energy, rel=1e-10
    )


def test_a_run_finished_from_its_restart_is_the_run(tmp_path):
    system, spin = magnet(2, seed=7), hamiltonian("all")
    options = {"controls": [held(system), SpinLangevin(200.0, 0.1, seed=5)]}
    with MolecularDynamics(system, spin, timestep=1e-3) as md:
        md.run(40, **options)
        whole = md.system["magmoms"]
    path = tmp_path / "md.restart"
    with MolecularDynamics(system, spin, timestep=1e-3) as md:
        frames = md.iterate(
            40, save_every=20, restart=path, restart_every=20, **options
        )
        for frame in frames:
            if frame.info["timestep"] >= 40:
                break
        frames.close()
    again = MolecularDynamics.load(path, spin)
    assert again.step == 20
    again.resume()
    np.testing.assert_allclose(again.system["magmoms"], whole, atol=1e-11)


def test_what_is_refused():
    system = magnet(2)
    where = "hold for the atoms where they are"
    for term in ("bonds", "dmi and a curve"):
        md = MolecularDynamics(system, hamiltonian(term), timestep=1e-3)
        for controls in (
            [],
            [Hold(np.arange(len(system)) > 0)],
            [
                Hold(np.arange(len(system)) > 0),
                Move(np.arange(len(system)) == 0, (1.0, 0, 0)),
            ],
        ):
            with pytest.raises(InvalidParameter, match=where):
                md.run(1, controls=controls)
        with pytest.raises(InvalidParameter, match=where):
            md.run(1, ensemble="nph", pressure=0.0, controls=[held(system)])
    # a tensor of an atom with its own image
    thin = magnet(1)
    with pytest.raises(InvalidParameter, match="its own neighbor by a tensor"):
        run(thin, hamiltonian("tensors"), 1, 1e-3)
    with pytest.raises(MissingProperty, match="the type column"):
        run(system.drop("type"), hamiltonian("types"), 1, 1e-3)
    # the shells of an exchange with an anisotropy by type need atoms at rest too
    with pytest.raises(InvalidParameter, match="shells gives no forces"):
        MolecularDynamics(system, hamiltonian("types"), timestep=1e-3).run(1)
    assert CUTOFF > 2.9
