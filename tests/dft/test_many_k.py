# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The k-points of a small cell worked on together, as dense matrices, against
one after the other with the transforms of the bands: the bands, the density,
the energies, the forces, the momentum and the electrons that left, of both
spins, k-points of different plane waves and different numbers of bands, atoms
that move and change their velocities, a vector potential, and groups of any
size. What the energy depends on the velocity of an atom, against differences."""

import math

import numpy as np
import pytest

from mdapy.calculators._dft import scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

SIDE = 7.2
CELL = SIDE * np.array([[1.0, 0, 0], [0.1, 1.0, 0], [0, 0.05, 1.1]])
ATOMS = np.array([[0.0, 0, 0], [0.48, 0.52, 0.5], [0.3, 0.1, 0.2]])
KPOINTS = np.array([[0, 0, 0], [0.5, 0.25, 0], [-0.25, 0.125, 0.375], [0.1, 0.4, -0.3]])
CUTOFF = 8.0
FIELD = [0.21, -0.13, 0.34]
TURNED = [[0.01, 0.02, 0.0], [-0.02, 0.01, 0.03], [0.05, -0.04, 0.02]]


def start(spins, functional, moving, **together):
    """Four k-points with bands of the plane waves of small Miller indices, of
    3 to 6 bands of each, of random occupations."""
    pseudos = [read_upf(espresso.pseudo(f"{e}_std.upf")) for e in ("Al", "H")]
    rng = np.random.default_rng(5)
    grid = [36, 36, 36]
    occupations = np.zeros((spins, 4, 6))
    bands = []
    for s in range(spins):
        for k, point in enumerate(KPOINTS):
            count = 3 + (k + s) % 4
            occupations[s, k, :count] = rng.uniform(0.3, 1.0, count)
            miller = np.array(_dft.sphere(CELL, list(point), CUTOFF, grid)[0])
            c = rng.normal(size=(6, len(miller))) + 1j * rng.normal(size=(6, len(miller)))  # fmt: skip
            q, _ = np.linalg.qr((c * np.exp(-0.5 * (miller**2).sum(axis=1))).T)
            bands.append(np.ascontiguousarray(q.T))
    velocities = np.zeros((3, 3))
    if moving:
        velocities[2] = [0.2, 0.5, -0.3]
    ground = {"grid": grid, "kpoints": KPOINTS, "weights": np.full(4, 0.25),
              "occupations": occupations}  # fmt: skip
    return scf.propagation(
        CELL, ATOMS, [0, 0, 1], pseudos, velocities, ground, CUTOFF, 4 * CUTOFF,
        bands=bands, functional=functional, field=1.0, **together,
    )  # fmt: skip


@pytest.mark.parametrize(
    ("spins", "functional", "moving", "size"),
    [(1, "lda_pw", False, 1 << 30), (2, "pbe_pw", True, 1 << 30), (2, "lda_pw", True, 1)],
)  # fmt: skip
def test_together_and_one_after_the_other(spins, functional, moving, size):
    runs = [
        start(spins, functional, moving, dense_waves=0),
        start(spins, functional, moving, dense_bytes=size),
    ]
    first = [[p.bands(r) for r in range(p.rows)] for p in runs]
    for a, b in zip(*first):
        np.testing.assert_array_equal(a, b)
    assert len({len(a) for a in first[0]}) > 2 and len({a.shape[1] for a in first[0]}) > 2  # fmt: skip
    for step in range(5):
        a = (math.sin(0.4 * (step + 0.5)) * np.array(FIELD)).tolist()
        b = (math.sin(0.4 * (step + 1.0)) * np.array(FIELD)).tolist()
        found = []
        for p in runs:
            if moving and step == 3:
                p.set_velocities(np.array(TURNED))
            p.advance(0.1, middle=a, end=b)
            found.append(p.measure(momentum=True, motion=True))
        for name, value in found[0].items():
            scale = 1.0 if np.ndim(value) == 0 else np.abs(value).max()
            tolerance = 1e-8 if name != "norm_error" else 1e-9
            np.testing.assert_allclose(found[1][name], value, atol=tolerance * max(scale, 1.0), rtol=1e-9, err_msg=name)  # fmt: skip
    for r in range(runs[0].rows):
        np.testing.assert_allclose(runs[1].bands(r), runs[0].bands(r), atol=1e-8)
    np.testing.assert_allclose(runs[1].density, runs[0].density, atol=1e-8)
    assert runs[1].excited(first[1]) == pytest.approx(runs[0].excited(first[0]), abs=1e-8)  # fmt: skip


@pytest.mark.parametrize("waves", [0, 1800])
def test_the_motion_is_the_derivative_by_the_velocity(waves):
    p = start(2, "lda_pw", False, dense_waves=waves)
    p.vector_potential = FIELD
    assert "motion" not in p.measure()
    p.set_velocities(np.array(TURNED))
    slope = p.measure(motion=True)["motion"]
    assert np.abs(slope[:2]).min() > 1e-3  # hydrogen has hardly a projector
    step = 1e-3
    for atom, d in ((0, 1), (1, 0), (1, 2), (2, 1)):
        energies = []
        for s in (1, -1, 2, -2):
            v = np.array(TURNED) @ CELL
            v[atom, d] += s * step
            p.set_velocities(np.ascontiguousarray(v @ np.linalg.inv(CELL)))
            energies.append(p.measure()["energy"])
        found = (8 * (energies[0] - energies[1]) - (energies[2] - energies[3])) / (12 * step)  # fmt: skip
        assert found == pytest.approx(slope[atom, d], abs=1e-7)
    # the projectors that the motion does not reach have none
    q = start(1, "lda_pw", False, carried=False)
    q.set_velocities(np.array(TURNED))
    assert not q.measure(motion=True)["motion"].any()


def test_velocities_that_are_refused():
    p = start(1, "lda_pw", False)
    with pytest.raises(ValueError, match="a velocity of every atom"):
        p.set_velocities(np.zeros((2, 3)))
    p = start(1, "lda_pw", False, frozen=True)
    with pytest.raises(ValueError, match="independent electrons for atoms at rest"):
        p.set_velocities(np.array(TURNED))


def test_the_kernels_of_the_vendor():
    ours = start(1, "lda_pw", False)
    theirs = start(1, "lda_pw", False, kernels="vendor")
    for p in (ours, theirs):
        for _ in range(2):
            p.advance(0.1, middle=FIELD, end=FIELD)
    a, b = (p.measure(momentum=True) for p in (ours, theirs))
    assert a["energy"] == pytest.approx(b["energy"], abs=1e-9)
    np.testing.assert_allclose(a["momentum"], b["momentum"], atol=1e-9)
