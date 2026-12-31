# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Thermal conductivity against phono3py, with the same second and third
order force constants and mesh: the conductivity and the width of every
mode, with a Gaussian and with phono3py's tetrahedra of every rotation and
weights averaged over modes of one frequency, as MDAPY takes them; with
scattering by masses and boundaries, for a polar crystal, by the solution
with the whole collision matrix, and with the coherences of the Wigner
formulation. Skipped where phono3py is not installed."""

import functools
import warnings

import numpy as np
import pytest

from mdapy.analysis._symmetry import _rotations
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.elements import atomic_masses
from mdapy.properties import _boltzmann
from mdapy.properties._conductivity import _irreducible
from mdapy.properties._force_constants import _phonopy_atoms
from mdapy.properties.phonons import (
    Phonons,
    displaced_supercells,
    force_constants,
    primitive_cell,
)
from mdapy.properties.transport import thermal_conductivity
from mdapy.simulation import minimize

from .test_conductivity_sheets import closed, graphene  # noqa: F401 (a fixture)
from calculators.eam_files import write_setfl

phono3py = pytest.importorskip("phono3py")

CRYSTALS = {
    "fcc primitive cell": ("fcc", 3.29, "Cu", 4, True, (9, 9, 9)),
    "hcp": ("hcp", 2.33, "Cu", (4, 4, 3), False, (6, 6, 4)),
    "L1_2 Cu3Ni": ("l1_2", 3.29, ("Cu", "Ni"), 3, False, (5, 5, 5)),
}
TEMPERATURES = [100.0, 300.0, 600.0]
SIGMA = 0.2
# phono3py's physical constants are older, by a few parts in 10^7
CLOSE = 2e-6


@pytest.fixture(scope="module")
def constants_of(tmp_path_factory):
    """The force constants of each crystal, computed once."""
    potential = EAM(write_setfl(tmp_path_factory.mktemp("eam") / "CuNi.eam.alloy"))

    @functools.cache
    def constants(name):
        structure, a, elements, supercell, primitive, _ = CRYSTALS[name]
        cell = minimize(
            build_crystal(structure, a, elements=elements),
            potential,
            cell="full",
            max_force=1e-10,
            max_stress=1e-8,
            max_steps=10000,
        ).system
        if primitive:
            cell = primitive_cell(cell)
        frames = displaced_supercells(
            cell,
            supercell=supercell,
            method="random",
            displacement=0.01,
            count=3,
            seed=3,
        )
        frames = [
            f.with_columns(forces=potential.compute(f, ("forces",)).forces)
            for f in frames
        ]
        return force_constants(cell, frames, cutoff_third=2.8)

    return constants


def phono3py_of(constants, mesh, sigma, polar=None):
    """phono3py with the same force constants, ready to run."""
    from phono3py import Phono3py
    from phonopy.structure.atoms import PhonopyAtoms

    cell = constants.cell
    order = _phonopy_atoms(constants.supercell, len(cell))
    names = cell.table["element"].cast(str).to_list()
    unit = PhonopyAtoms(
        symbols=names,
        cell=cell.box.matrix,
        scaled_positions=cell.box.to_fractional(cell["positions"]),
        masses=atomic_masses(names),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        theirs = Phono3py(
            unit,
            supercell_matrix=constants.supercell.T,
            primitive_matrix="P",
            log_level=0,
        )
    if polar is not None:
        theirs.nac_params = polar
    theirs.fc2 = np.ascontiguousarray(constants.second[:, order])
    theirs.fc3 = np.ascontiguousarray(constants.third[:, order][:, :, order])
    theirs.mesh_numbers = list(mesh)
    theirs.sigmas = [sigma]
    if sigma is None:
        theirs.init_phph_interaction(
            symmetrize_tetrahedra=True, average_degenerate_weights=True
        )
    else:
        theirs.init_phph_interaction()
    return theirs


def six(kappa):
    """xx, yy, zz, yz, xz, xy of (T, 3, 3), as phono3py orders them."""
    return kappa[:, [0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]


def slots_of(constants, mesh, q):
    """The irreducible wave vector of ours that stands for each of q."""
    cell = constants.cell
    counts = np.array(mesh)
    reciprocal = 2 * np.pi * np.linalg.inv(cell.box.matrix).T
    _, first, *_ = _irreducible(counts, reciprocal, _rotations(cell, True))
    grid = np.round(q * counts).astype(np.int64) % counts
    index = (grid[:, 0] * counts[1] + grid[:, 1]) * counts[2] + grid[:, 2]
    return np.searchsorted(np.unique(first), first[index])


def assert_close(found, expected, part=CLOSE):
    """Within a part of the largest."""
    np.testing.assert_allclose(
        found, expected, rtol=0, atol=part * np.abs(expected).max()
    )


@pytest.mark.parametrize("sigma", [SIGMA, None])
@pytest.mark.parametrize("name", CRYSTALS)
def test_against_phono3py(constants_of, name, sigma):
    """The conductivity, the widths, and the parts of the conductivity up to
    lengths and frequencies."""
    constants = constants_of(name)
    mesh = CRYSTALS[name][-1]
    ours = thermal_conductivity(constants, TEMPERATURES, mesh=mesh, sigma=sigma)
    theirs = phono3py_of(constants, mesh, sigma)
    theirs.run_thermal_conductivity(temperatures=TEMPERATURES)
    result = theirs.thermal_conductivity
    assert_close(six(ours.kappa), result.kappa[0], 1e-5)
    assert len(ours.q) == len(result.qpoints)
    slots = slots_of(constants, mesh, result.qpoints)
    gamma = result.gamma[0]  # (T, Q, 3n)
    assert_close(ours.gamma[:, slots], gamma, 1e-5)
    np.testing.assert_allclose(ours.frequencies[slots], result.frequencies, atol=1e-5)

    # phono3py's conductivity and mean free path of each mode, summed
    modes = result.mode_kappa[0] / np.prod(mesh)  # (T, Q, 3n, 6)
    velocities = np.linalg.norm(result.group_velocities, axis=2)
    paths = np.where(gamma > 0, velocities / (4 * np.pi * np.maximum(gamma, 1e-300)), 0)
    lengths, by_length = ours.by_mean_free_path([5.0, 21.0, 83.0, 411.0, 1e9])
    frequencies, by_frequency = ours.by_frequency([0.0, 2.2, 4.43, 6.21, 99.0])
    for k in range(5):
        shorter = modes * (paths <= lengths[k])[..., None]
        assert_close(six(by_length[:, k]), shorter.sum(axis=(1, 2)), 1e-5)
        lower = modes * (result.frequencies <= frequencies[k])[None, :, :, None]
        np.testing.assert_allclose(
            six(by_frequency[:, k]), lower.sum(axis=(1, 2)), atol=1e-5 * modes.sum()
        )


@pytest.fixture
def beside(monkeypatch):
    """phono3py's weights of the elastic scattering as the mean of those just
    below and just above each level, as MDAPY's. At the level itself, that of
    a corner of the tetrahedra, those of phono3py are 0/0 where two corners
    have it by symmetry, and rounding decides: with this change alone the
    widths go from parts of a hundred apart to the same."""
    from phono3py.other import isotope

    weights = isotope.get_integration_weights

    def mean(levels, *args, **kwargs):
        return 0.5 * sum(
            weights(levels + step, *args, **kwargs) for step in (-1e-6, 1e-6)
        )

    monkeypatch.setattr(isotope, "get_integration_weights", mean)


@pytest.mark.parametrize("sigma", [SIGMA, None])
@pytest.mark.parametrize("name", CRYSTALS)
def test_masses_and_boundaries(constants_of, beside, name, sigma):
    constants = constants_of(name)
    mesh = CRYSTALS[name][-1]
    variances = np.linspace(0.002, 0.01, len(constants.cell))
    names = constants.cell.table["element"].cast(str).to_list()
    variances[np.array(names) == "Cu"] = 0.002  # not less symmetry
    ours = thermal_conductivity(
        constants,
        TEMPERATURES,
        mesh=mesh,
        sigma=sigma,
        mass_variances=variances,
        boundary=5000.0,
    )
    theirs = phono3py_of(constants, mesh, sigma)
    theirs.run_thermal_conductivity(
        temperatures=TEMPERATURES,
        is_isotope=True,
        mass_variances=variances,
        boundary_mfp=0.5,  # μm
    )
    result = theirs.thermal_conductivity
    slots = slots_of(constants, mesh, result.qpoints)
    assert_close(ours.gamma_masses[slots], result.gamma_isotope[0])
    assert_close(six(ours.kappa), result.kappa[0])
    # and they matter here
    assert ours.gamma_masses.max() > 0.01
    without = thermal_conductivity(
        constants, TEMPERATURES, mesh=mesh, sigma=sigma, mass_variances=variances
    )
    assert (ours.kappa[0, 0, 0] < 0.99 * without.kappa[0, 0, 0]).all()


@pytest.mark.parametrize("sigma", [SIGMA, None])
@pytest.mark.parametrize("name", CRYSTALS)
def test_the_direct_solution(constants_of, beside, monkeypatch, name, sigma):
    """phono3py gives modes of one frequency the mean of their velocities
    here, not in its relaxation times. Of the pairs that the screw axis of hcp
    makes at the boundary of the zone, with opposite velocities, nothing is
    left then, and its conductivity falls below that of the relaxation times
    on meshes that hold this boundary: the same change here gives the
    same."""
    constants = constants_of(name)
    mesh = CRYSTALS[name][-1]
    variances = np.full(len(constants.cell), 0.002)
    temperatures = [150.0, 300.0]
    solve = _boltzmann._CollisionMatrix.solve
    add = _boltzmann._CollisionMatrix.add

    def of_means(self, temperatures, widths, heat, velocities):
        means = self._CollisionMatrix__means
        return solve(self, temperatures, widths, heat, means @ velocities)

    if name == "hcp":
        monkeypatch.setattr(_boltzmann._CollisionMatrix, "solve", of_means)

    def three_phonons(self, slot, points, coupling):
        if coupling.shape[1] > 1:
            add(self, slot, points, coupling)

    for masses in (False, True):
        if masses:
            # phono3py takes scattering by masses into the widths alone, not
            # into the rest of the matrix
            monkeypatch.setattr(_boltzmann._CollisionMatrix, "add", three_phonons)
        ours = thermal_conductivity(
            constants,
            temperatures,
            mesh=mesh,
            method="direct",
            sigma=sigma,
            mass_variances=variances if masses else None,
        )
        theirs = phono3py_of(constants, mesh, sigma)
        theirs.run_thermal_conductivity(
            temperatures=temperatures,
            is_LBTE=True,
            is_isotope=masses,
            mass_variances=variances if masses else None,
        )
        result = theirs.thermal_conductivity
        assert_close(six(ours.kappa), result.kappa[0])
        relaxed = result.kappa_RTA[0]
        assert np.abs(six(ours.kappa) - relaxed).max() > 1e-3 * relaxed.max()


@pytest.mark.parametrize("name", ["fcc primitive cell", "L1_2 Cu3Ni"])
def test_the_coherences(constants_of, monkeypatch, name):
    """With two changes, each of which explains one difference: phono3py
    divides the velocity operator by twice the root of the product of two
    frequencies, not by their sum, which the derivative of the root of the
    dynamical matrix has (Simoncelli 2022); and where rotations keep a wave
    vector it leaves the velocities of modes of one frequency that these
    rotations average to zero out of its total."""
    from phono3py.phonon.velocity_matrix import VelocityMatrix

    constants = constants_of(name)
    mesh = CRYSTALS[name][-1]

    def total(changed):
        with pytest.MonkeyPatch.context() as patch:
            if changed:
                patch.setattr(VelocityMatrix, "_get_projector", lambda *_: np.eye(3))
            theirs = phono3py_of(constants, mesh, SIGMA)
            theirs.run_thermal_conductivity(
                temperatures=[300.0], transport_type="SMM19"
            )
        result = theirs.thermal_conductivity
        return (result.kappa_intra + result.kappa_inter)[0]

    def ours():
        result = thermal_conductivity(constants, [300.0], mesh=mesh, sigma=SIGMA)
        return six(result.kappa + result.kappa_coherences)

    plain = ours()
    assert_close(plain, total(changed=False), 0.1)
    both = Phonons._velocities

    def divided(self, q, frequencies, *more):
        velocities, operator = both(self, q, frequencies, *more)
        roots = np.sqrt(np.maximum(frequencies, 1e-3))
        sums = frequencies[:, :, None] + frequencies[:, None]
        operator *= (sums / (2 * roots[:, :, None] * roots[:, None]))[:, None]
        return velocities, operator

    monkeypatch.setattr(Phonons, "_velocities", divided)
    expected = total(changed=True)
    assert_close(ours(), expected)
    assert np.abs(plain - expected).max() > 10 * CLOSE * expected.max()


@pytest.mark.parametrize("sigma", [SIGMA, None])
def test_a_polar_crystal(constants_of, sigma):
    """L1_2 Cu3Ni with the charges of a polar crystal, for the test alone."""
    from phonopy.interface.calculator import get_calculator_physical_units

    name = "L1_2 Cu3Ni"
    constants = constants_of(name)
    mesh = CRYSTALS[name][-1]
    names = constants.cell.table["element"].cast(str).to_list()
    charges = np.where(np.array(names) == "Ni", 1.5, -0.5)
    born = charges[:, None, None] * np.eye(3)
    epsilon = 4.0 * np.eye(3)
    ours = thermal_conductivity(
        constants,
        [300.0],
        mesh=mesh,
        sigma=sigma,
        phonons=constants.phonons().with_dielectric(epsilon, born),
    )
    theirs = phono3py_of(
        constants,
        mesh,
        sigma,
        polar={
            "born": born,
            "dielectric": epsilon,
            "factor": get_calculator_physical_units(None).nac_factor,
        },
    )
    theirs.run_thermal_conductivity(temperatures=[300.0])
    result = theirs.thermal_conductivity
    slots = slots_of(constants, mesh, result.qpoints)
    np.testing.assert_allclose(ours.frequencies[slots], result.frequencies, atol=1e-5)
    assert_close(ours.gamma[:, slots], result.gamma[0], 1e-5)
    assert_close(six(ours.kappa), result.kappa[0], 1e-5)
    plain = thermal_conductivity(constants, [300.0], mesh=mesh, sigma=sigma)
    assert np.abs(plain.frequencies - ours.frequencies).max() > 0.1


@pytest.mark.parametrize("sigma", [0.6, None])
@pytest.mark.parametrize("method", ["relaxation", "direct"])
def test_a_sheet(graphene, sigma, method):  # noqa: F811
    """Graphene, which phono3py takes as a crystal of layers in its box, of
    which each conducts as the sheet does."""
    mesh = (8, 8, 1)  # without the corners of the zone, see the direct solution
    ours = thermal_conductivity(
        graphene, [300.0], mesh=8, thickness=3.35, sigma=sigma, method=method
    )
    theirs = phono3py_of(closed(graphene), mesh, sigma)
    theirs.run_thermal_conductivity(temperatures=[300.0], is_LBTE=method == "direct")
    result = theirs.thermal_conductivity
    slots = slots_of(closed(graphene), mesh, result.qpoints)
    assert_close(ours.gamma[:, slots], result.gamma[0], 1e-5)
    height = graphene.cell.box.matrix[2, 2]
    assert_close(3.35 * six(ours.kappa), height * result.kappa[0], 1e-5)
