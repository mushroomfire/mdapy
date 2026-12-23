# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import pytest

import mdapy as mp
from mdapy import units
from mdapy.analysis import AtomicVibrations
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.elements import atomic_masses
from mdapy.errors import InvalidParameter
from mdapy.properties.phonons import phonons
from mdapy.simulation import MolecularDynamics

BOX = [[9.0, 0, 0], [2.0, 8.0, 0], [-1.0, 1.0, 10.0]]


def frames_with(count=40, n=30, seed=0):
    """Frames of atoms that move about their places, and what they give,
    worked out atom by atom with NumPy: the mean positions and the tensors."""
    rng = np.random.default_rng(seed)
    box = mp.Box(BOX)
    sites = box.to_cartesian(rng.random((n, 3)))
    elements = np.array(["Cu", "Zr", "Al"])[rng.integers(0, 3, n)].tolist()
    mass = atomic_masses(elements)
    width = rng.uniform(0.02, 0.3, (n, 1)) * [1.0, 0.5, 2.0]
    x = sites + rng.normal(size=(count, n, 3)) * width
    x[:, :, 1] += 0.4 * (x[:, :, 0] - sites[:, 0])  # x and y move together
    # the center of mass at one place, that of frame 0
    center = np.einsum("tia,i->ta", x, mass) / mass.sum()
    x -= (center - center[0])[:, None]
    tensor = np.array([np.cov(x[:, i].T, bias=True) for i in range(n)])
    return x, box, elements, x.mean(axis=0), tensor


def test_against_numpy():
    x, box, elements, mean, tensor = frames_with()
    result = AtomicVibrations().compute(
        mp.System(frame, box, elements=elements) for frame in x
    )
    np.testing.assert_allclose(result.tensor, tensor, atol=1e-13)
    np.testing.assert_allclose(result.mean_positions, mean, atol=1e-12)
    np.testing.assert_allclose(
        result.amplitude, np.trace(tensor, axis1=1, axis2=2), atol=1e-13
    )
    assert result.num_frames == 40
    system = mp.System(x[0], box, elements=elements).with_columns(result)
    np.testing.assert_array_equal(system["vibration"], result.amplitude)


def test_drift_boundaries_and_order_do_not_matter():
    x, box, elements, mean, tensor = frames_with()
    drift = np.linspace(0, 1, len(x))[:, None, None] * [25.0, -13.0, 8.0]
    rng = np.random.default_rng(5)
    wrapped, shuffled = [], []
    for frame in x + drift:
        inside = box.wrap(frame)[0]
        wrapped.append(mp.System(inside, box, elements=elements))
        order = rng.permutation(len(inside))
        shuffled.append(
            mp.System(
                inside[order], box, elements=np.array(elements)[order].tolist()
            ).with_columns(id=order + 1)
        )
    result = AtomicVibrations().compute(wrapped)
    np.testing.assert_allclose(result.tensor, tensor, atol=1e-12)
    offset = result.mean_positions - mean  # whole images of the box
    np.testing.assert_allclose(
        box.to_fractional(offset + box.origin) % 1 % (1 - 1e-9), 0, atol=1e-9
    )
    plain = AtomicVibrations(unwrap=False).compute(
        mp.System(frame, box, elements=elements) for frame in x + drift
    )
    np.testing.assert_allclose(plain.tensor, tensor, atol=1e-12)

    result = AtomicVibrations().compute(shuffled)
    order = shuffled[0]["id"] - 1
    np.testing.assert_allclose(result.tensor, tensor[order], atol=1e-12)


def compound():
    """A relaxed cell of 32 atoms of CuZr, B2, whose elements have unequal
    masses, and its potential."""
    potential = EAM.zhou(["Cu", "Zr"])
    crystal = build_crystal("cscl", 3.25, elements=["Cu", "Zr"], repeat=(2, 2, 4))
    return crystal, potential


def classical(crystal, potential, temperature):
    """The displacements of the phonons of the box in the classical limit,
    where they are proportional to the temperature: those far above every
    frequency, brought down."""
    high = 1e7
    found = phonons(crystal, potential, supercell=1, symmetry=False)
    values = found.thermal_displacements([high, 2 * high], mesh=1)
    np.testing.assert_allclose(values[1], 2 * values[0], atol=1e-8 * values.max())
    return values[0] * temperature / high


def hessian(crystal, potential, step=1e-3):
    x, n = crystal["positions"], len(crystal)
    out = np.empty((3 * n, 3 * n))
    for k in range(3 * n):
        move = np.zeros(3 * n)
        move[k] = step
        move = move.reshape(n, 3)
        plus, minus = (
            potential.compute(crystal.with_columns(positions=x + s * move)).forces
            for s in (1, -1)
        )
        out[k] = (np.asarray(minus) - np.asarray(plus)).ravel() / (2 * step)
    return (out + out.T) / 2


def test_harmonic_frames_give_the_displacements_of_the_phonons():
    # two frames for each mode of the Hessian, at plus and minus the
    # amplitude that equipartition gives it, and a drift by another vector in
    # each: their mean is the classical one, exactly
    crystal, potential = compound()
    values, vectors = np.linalg.eigh(hessian(crystal, potential))
    assert (np.abs(values[:3]) < 1e-6).all() and values[3] > 0.1
    temperature = 300.0
    scale = np.sqrt(len(values[3:]) * units.BOLTZMANN * temperature / values[3:])
    moves = (vectors[:, 3:] * scale).T.reshape(-1, len(crystal), 3)
    rng = np.random.default_rng(2)
    frames = [
        crystal.with_columns(
            positions=crystal["positions"] + s * u + rng.normal(size=3)
        )
        for u in moves
        for s in (1, -1)
    ]
    result = AtomicVibrations(unwrap=False).compute(frames)
    expected = classical(crystal, potential, temperature)
    np.testing.assert_allclose(result.tensor, expected, atol=1e-4 * expected.max())


@pytest.mark.long_dynamics
def test_dynamics_at_low_temperature():
    # the vibrations of a run are those of the phonons within the error of
    # its blocks, for each element
    crystal, potential = compound()
    temperature = 10.0
    options = dict(ensemble="nvt", temperature=temperature, thermostat="langevin")
    options.update(thermostat_damping=0.2, seed=3)
    blocks = []
    with MolecularDynamics(crystal, potential, timestep=0.004) as md:
        md.velocities(2 * temperature, seed=1)
        md.run(2000, **options)
        for _ in range(12):
            frames = md.iterate(4000, save_every=10, **options)
            blocks.append(AtomicVibrations().compute(frames).amplitude)
    copper = np.asarray(crystal["element"].astype(str)) == "Cu"
    expected = np.trace(classical(crystal, potential, temperature), axis1=1, axis2=2)
    for atoms in (copper, ~copper):
        found = np.array([b[atoms].mean() for b in blocks])
        error = found.std(ddof=1) / np.sqrt(len(found))
        assert error < 0.04 * found.mean()
        assert abs(found.mean() - expected[atoms].mean()) < 4 * error


def test_wrong_input():
    x, box, elements, *_ = frames_with(count=3)
    frames = [mp.System(frame, box, elements=elements) for frame in x]
    with pytest.raises(InvalidParameter, match="no frames"):
        AtomicVibrations().compute([])
    with pytest.raises(InvalidParameter, match="two frames"):
        AtomicVibrations().compute(frames[:1])
    larger = mp.System(x[2], mp.Box(np.array(BOX) * 1.001), elements=elements)
    with pytest.raises(InvalidParameter, match="box of frame 2.*fixed box"):
        AtomicVibrations().compute([*frames[:2], larger])
    empty = mp.System(np.zeros((0, 3)), box, elements=[])
    with pytest.raises(InvalidParameter, match="no atoms"):
        AtomicVibrations().compute([empty, empty])
    assert repr(AtomicVibrations(unwrap=False)) == "AtomicVibrations(unwrap=False)"
