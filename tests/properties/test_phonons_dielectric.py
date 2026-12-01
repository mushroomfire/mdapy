# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The non-analytic correction of polar crystals, Phonons.with_dielectric:
against phonopy 4.8.6 run live on the same force constants, Born charges and
dielectric tensor (its default, method "gonze"), a zincblende cell and a
triclinic one of three atoms, at Γ with and without a direction, at the wave
vectors of the supercell and between them, and along a path through Γ; the
group velocities against differences of the frequencies; what it refuses."""

import numpy as np
import pytest

from mdapy import Box, System
from mdapy.errors import InvalidParameter
from mdapy.properties._phonons import _THZ, Phonons, _lattice_points

phonopy = pytest.importorskip("phonopy")


def springs(cell, fractional, matrix, species, seed, cutoff=7.0):
    """(n, n S, 3, 3) force constants of harmonic springs between the atoms of
    the periodic supercell, in eV/Å²: symmetric, the acoustic sum rule exact."""
    rng = np.random.default_rng(seed)
    kinds = len(set(species))
    radial = rng.uniform(1.0, 4.0, (kinds, kinds))
    radial += radial.T
    tangential = rng.uniform(-0.2, 0.4, (kinds, kinds))
    tangential += tangential.T
    n = len(fractional)
    atoms = (_lattice_points(matrix)[:, None, :] + fractional[None]).reshape(-1, 3)
    images = (
        np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij"), -1).reshape(-1, 3)
        @ matrix
    )
    constants = np.zeros((n, len(atoms), 3, 3))
    for i in range(n):
        for j in range(len(atoms)):
            a, b = species[i], species[j % n]
            for image in images:
                r = (atoms[j] + image - fractional[i]) @ cell
                d = np.linalg.norm(r)
                if 1e-8 < d < cutoff:
                    u = r / d
                    constants[i, j] -= np.exp(-d) * (radial[a, b] * np.outer(u, u)
                                                      + tangential[a, b] * (np.eye(3) - np.outer(u, u)))  # fmt: skip
        constants[i, i] -= constants[i].sum(axis=0)
    return constants


def theirs(cell, fractional, masses, matrix, constants, born, epsilon, symbols):
    """phonopy of the same force constants, the cell kept, with its NAC."""
    from phonopy.interface.calculator import get_calculator_physical_units
    from phonopy.structure.atoms import PhonopyAtoms

    unit = PhonopyAtoms(
        cell=cell, scaled_positions=fractional, masses=masses, symbols=symbols
    )
    ph = phonopy.Phonopy(unit, supercell_matrix=matrix.T, primitive_matrix="P")
    mine = (_lattice_points(matrix)[:, None, :] + fractional[None]).reshape(
        -1, 3
    ) @ np.linalg.inv(matrix)
    order = []
    for position in ph.supercell.scaled_positions:
        delta = mine - position
        delta -= np.round(delta)
        order.append(int(np.argmin(np.abs(delta).sum(axis=1))))
    ph.force_constants = np.ascontiguousarray(constants[:, order])
    ph.nac_params = {"born": born, "dielectric": epsilon,
                     "factor": get_calculator_physical_units(None).nac_factor}  # fmt: skip
    return ph


CASES = {
    "zincblende": dict(
        cell=5.65 * 0.5 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float),
        fractional=np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]),
        masses=np.array([69.723, 74.9216]),
        matrix=2 * np.eye(3, dtype=int),
        species=[0, 1],
        born=np.array([2.1 * np.eye(3), -2.1 * np.eye(3)]),
        epsilon=11.0 * np.eye(3),
    ),
    "triclinic": dict(
        cell=np.array([[4.1, 0.0, 0.0], [0.7, 4.4, 0.0], [-0.5, 0.6, 4.9]]),
        fractional=np.array([[0.0, 0.0, 0.0], [0.31, 0.27, 0.46], [0.62, 0.55, 0.12]]),
        masses=np.array([47.867, 15.999, 15.999]),
        matrix=np.array([[2, 0, 0], [0, 2, 0], [1, 0, 2]]),
        species=[0, 1, 1],
        born=np.array(
            [
                [[4.0, 0.3, -0.2], [0.1, 3.6, 0.2], [-0.3, 0.2, 4.4]],
                [[-2.1, -0.2, 0.1], [0.0, -1.7, -0.1], [0.2, -0.1, -2.3]],
                [[-1.9, -0.1, 0.1], [-0.1, -1.9, -0.1], [0.1, -0.1, -2.1]],
            ]
        ),  # fmt: skip
        epsilon=np.array([[6.5, 0.4, -0.2], [0.4, 7.1, 0.3], [-0.2, 0.3, 8.0]]),
    ),
}


def build(name):
    c = CASES[name]
    born = c["born"] - c["born"].mean(axis=0)  # the sum rule
    constants = springs(c["cell"], c["fractional"], c["matrix"], c["species"], seed=7)
    symbols = [
        ["Ga", "As", "Ti", "O"][k + (2 if name == "triclinic" else 0)]
        for k in c["species"]
    ]
    system = System(c["fractional"] @ c["cell"], Box(c["cell"]), elements=symbols)
    plain = Phonons(system, c["matrix"], constants, c["masses"])
    reference = theirs(
        c["cell"],
        c["fractional"],
        c["masses"],
        c["matrix"],
        constants,
        born,
        c["epsilon"],
        symbols,
    )
    return plain.with_dielectric(c["epsilon"], born), reference, c


@pytest.mark.parametrize("name", list(CASES))
def test_against_phonopy(name):
    mine, ph, case = build(name)
    qs = [
        [0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.13, -0.27, 0.41],
        [0.01, 0.0, 0.0],
        [0.6, 0.7, -0.4],
    ]
    for direction in (None, [1.0, 0.0, 0.0], [0.3, -0.2, 0.7]):
        for q in qs:
            ph.dynamical_matrix.run(
                np.array(q),
                q_direction=None if direction is None else np.array(direction),
            )
            values = np.linalg.eigvalsh(ph.dynamical_matrix.dynamical_matrix)
            expected = np.sign(values) * np.sqrt(np.abs(values)) * _THZ
            got = mine.frequencies(q, direction=direction)
            # the units of MDAPY on both; the acoustic modes at Γ are rounding
            np.testing.assert_allclose(got, expected, atol=1e-6, rtol=1e-9)
    # LO-TO: along the direction the highest mode at Γ rises above the TO
    to, lo = (
        mine.frequencies([0, 0, 0]),
        mine.frequencies([0, 0, 0], direction=[1, 0, 0]),
    )
    assert lo.max() > to.max() + 0.1
    assert mine.epsilon.shape == (3, 3) and not mine.born_charges.flags.writeable


def test_a_path_through_gamma():
    """At Γ the path takes the direction of each of its lines, as phonopy's
    band structure does."""
    mine, ph, _ = build("zincblende")
    bands = mine.band_structure(
        [[("X", [0.5, 0.0, 0.5]), ("G", [0.0, 0.0, 0.0]), ("L", [0.5, 0.5, 0.5])]],
        points=11,
    )
    ph.run_band_structure([[np.array([0.5, 0.0, 0.5]) + t * np.array([-0.5, 0.0, -0.5]) for t in np.linspace(0, 1, 11)],
                           [t * np.array([0.5, 0.5, 0.5]) for t in np.linspace(0, 1, 11)]])  # fmt: skip
    expected = np.concatenate(ph.band_structure.frequencies)
    # phonopy's THz of its units, MDAPY's of its own
    np.testing.assert_allclose(
        bands.frequencies, expected * _THZ / 15.633302300230191, atol=1e-6, rtol=1e-9
    )
    # the two ends at Γ: LO along each line, X-Γ and Γ-L alike in a cubic crystal
    np.testing.assert_allclose(bands.frequencies[10], bands.frequencies[11], atol=1e-6)


def test_group_velocities_against_differences():
    mine, _, case = build("triclinic")
    q = np.array([0.13, -0.27, 0.41])
    v = mine.group_velocities(q, symmetry=False)
    reciprocal = 2 * np.pi * np.linalg.inv(case["cell"]).T
    h = 1e-5
    for d in range(3):
        step = h * np.linalg.solve(
            reciprocal.T, np.eye(3)[d]
        )  # a step of the Cartesian k along d
        f = (mine.frequencies(q + step) - mine.frequencies(q - step)) / (2 * h)  # THz Å
        real = mine.frequencies(q) > 1e-3  # imaginary modes have none
        np.testing.assert_allclose(
            v[real, d], 2 * np.pi * f[real], atol=1e-5 * np.abs(v).max()
        )


def test_what_is_refused():
    mine, _, case = build("zincblende")
    with pytest.raises(InvalidParameter, match="born_charges"):
        mine.with_dielectric(np.eye(3), np.zeros((3, 3, 3)))
    with pytest.raises(InvalidParameter, match="epsilon"):
        mine.with_dielectric(np.eye(2), np.zeros((2, 3, 3)))
    plane = np.array(
        [[2.5, 0.0, 0.0], [-1.25, 2.5 * np.sqrt(3) / 2, 0.0], [0.0, 0.0, 10.0]]
    )
    sheet = System(
        [[0.0, 0.0, 5.0]], Box(plane, pbc=(True, True, False)), elements=["B"]
    )
    flat = Phonons(sheet, np.diag([2, 2, 1]), np.zeros((1, 4, 3, 3)), np.array([10.81]))
    with pytest.raises(InvalidParameter, match="of a sheet"):
        flat.with_dielectric(np.eye(3), np.zeros((1, 3, 3)))
