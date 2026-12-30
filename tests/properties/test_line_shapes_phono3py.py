# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Line shapes of phonons against phono3py, with the same force constants and
mesh: Γ and Δ as functions of the frequency, the spectral function, and the
modes of a polar crystal at Γ. Skipped where phono3py is not installed."""

import numpy as np
import pytest

from mdapy.properties import _line_shapes
from mdapy.properties._line_shapes import _transformed
from mdapy.properties.phonons import line_shapes

# before the import: without phono3py the module below stops half way
pytest.importorskip("phono3py")

from .test_conductivity_phono3py import (  # noqa: E402, F401 (a fixture)
    CRYSTALS,
    assert_close,
    constants_of,
    phono3py_of,
)

TEMPERATURES = [100.0, 300.0]
POINTS = np.array([[1, 2, 0], [0, 0, 0], [2, 1, 1]])  # of the mesh


def grid_points(theirs, points, mesh):
    from phonopy.phonon.grid import get_grid_point_from_address

    return [
        int(theirs.grid.grg2bzg[get_grid_point_from_address(p, mesh)]) for p in points
    ]


def spectral_functions(theirs, points, mesh, frequencies, temperatures=TEMPERATURES):
    """Γ, Δ and the spectral function of phono3py, each (T, Q, 3n, F)."""
    theirs.run_spectral_function(
        grid_points(theirs, points, mesh), temperatures, frequency_points=frequencies
    )
    found = theirs._spectral_function
    return (
        found.half_linewidths[0],
        found.shifts[0],
        found.spectral_functions[0],
    )


@pytest.mark.parametrize("name", CRYSTALS)
def test_with_gaussians(constants_of, name):  # noqa: F811
    """Γ(ω) at every frequency; Δ(ω) of phono3py's sum over the points of its
    grid, which leaves out the point itself and with it the slope of Γ there
    times the step over π: with this the difference goes from some parts of a
    hundred to the square of the step."""
    constants = constants_of(name)
    mesh = CRYSTALS[name][-1]
    sigma = 0.2
    ours = line_shapes(
        constants, TEMPERATURES, mesh=mesh, q=POINTS / np.array(mesh), sigma=sigma
    )
    theirs = phono3py_of(constants, mesh, sigma)
    gamma, delta, spectral = spectral_functions(theirs, POINTS, mesh, ours.grid)
    assert_close(-ours.self_energy.imag, gamma, 1e-5)
    slope = np.gradient(gamma, axis=-1) / np.pi
    off = np.abs(ours.self_energy.real - (delta - slope))[..., :-1].max()
    assert off < 0.004 * np.abs(delta).max()
    # their spectral function is ours times the frequency of the mode over ω
    live = ours.frequencies > 1e-3
    own = np.where(live, ours.frequencies, 0.0)[:, :, None]
    same = ours.spectral()[..., 1:] * own / ours.grid[1:]
    wide = (ours.gamma > 2 * ours.grid[1])[..., None]
    assert wide.any()
    assert_close(same * wide, spectral[..., 1:] * wide, 0.05)


@pytest.mark.parametrize("name", CRYSTALS)
def test_the_real_part_without_a_transform(constants_of, name):  # noqa: F811
    """phono3py's own sum for Δ(ω), with 1/x replaced by x / (x² + ε²), is the
    real part at ω + iε without a width of the deltas: ours with Gaussians of
    two widths, extrapolated to none."""
    constants = constants_of(name)
    mesh = CRYSTALS[name][-1]
    epsilon = 0.3
    frequencies = np.linspace(0.4, 18.0, 45)
    found = []
    for sigma in (0.06, 0.03):
        ours = line_shapes(
            constants, TEMPERATURES, mesh=mesh, q=POINTS / np.array(mesh), sigma=sigma
        )
        found.append(
            _transformed(
                ours.grid, -ours.self_energy.imag, frequencies + 1j * epsilon
            ).real
        )
    found = (4 * found[1] - found[0]) / 3
    theirs = phono3py_of(constants, mesh, sigma)
    _, expected = theirs.run_real_self_energy(
        grid_points(theirs, POINTS, mesh),
        TEMPERATURES,
        frequency_points=frequencies,
        epsilons=[epsilon],
    )
    assert_close(found, expected[0], 5e-4)


def test_with_tetrahedra(constants_of):  # noqa: F811
    """Our Γ at each frequency of the grid is the mean over the triangle
    around it; that of phono3py at 40 frequencies in each step, at frequencies
    of its unit, which is 1.2e-7 smaller than ours. On this mesh Γ has peaks a
    thousandth of a THz wide."""
    name = "hcp"
    constants = constants_of(name)
    mesh, step, parts = CRYSTALS[name][-1], 0.25, 40
    ours = line_shapes(
        constants, [300.0], mesh=mesh, q=POINTS[:1] / np.array(mesh), step=step
    )
    theirs = phono3py_of(constants, mesh, None)
    fine = np.arange((len(ours.grid) - 1) * parts + 1) * step / parts
    gamma, *_ = spectral_functions(theirs, POINTS[:1], mesh, fine, [300.0])
    triangle = 1 - np.abs(np.arange(-parts, parts + 1)) / parts
    odd = np.concatenate([-gamma[..., parts:0:-1], gamma], axis=-1)
    means = np.apply_along_axis(np.convolve, -1, odd, triangle / parts, "valid")
    means = means[..., ::parts]
    assert_close(-ours.self_energy.imag[..., : means.shape[-1]], means, 2e-3)


@pytest.fixture
def directed(monkeypatch):
    """The modes at Γ along the direction for q' = 0 and q'' = 0 too, as
    phono3py takes them, where MDAPY takes those without a direction, as in
    ``thermal_conductivity``. They are corners of the tetrahedra around: with
    this change alone the widths go from parts of a thousand apart to the
    same."""
    pairs = _line_shapes._Mesh.pairs

    def changed(self, q, direction):
        if direction is None or np.abs(q).max() > 0:
            return pairs(self, q, direction)
        own, vectors, second, third, times, *_ = pairs(self, q, direction)
        self.frequencies, self.vectors = self.frequencies.copy(), self.vectors.copy()
        self.frequencies[0], self.vectors[0] = own, vectors
        there = self.vectors[third], self.frequencies
        return own, vectors, second, third, times, *there

    monkeypatch.setattr(_line_shapes._Mesh, "pairs", changed)


@pytest.mark.parametrize("sigma", [0.2, None])
def test_a_polar_crystal_at_the_zone_centre(
    constants_of,  # noqa: F811
    directed,
    sigma,
):
    """The longitudinal mode at Γ along a direction, with its own Γ."""
    from phonopy.interface.calculator import get_calculator_physical_units

    name = "L1_2 Cu3Ni"
    constants = constants_of(name)
    mesh = CRYSTALS[name][-1]
    names = constants.cell.table["element"].cast(str).to_list()
    charges = np.where(np.array(names) == "Ni", 1.5, -0.5)
    born = charges[:, None, None] * np.eye(3)
    epsilon = 4.0 * np.eye(3)
    ours = line_shapes(
        constants,
        [300.0],
        mesh=mesh,
        path=[[("Γ", (0, 0, 0)), ("X", (0.4, 0, 0))]],
        points=2,
        sigma=sigma,
        phonons=constants.phonons().with_dielectric(epsilon, born),
    )
    polar = {
        "born": born,
        "dielectric": epsilon,
        "factor": get_calculator_physical_units(None).nac_factor,
    }
    theirs = phono3py_of(constants, mesh, sigma, polar=polar)
    options = {"nac_q_direction": [1.0, 0.0, 0.0]}
    if sigma is None:
        options.update(symmetrize_tetrahedra=True, average_degenerate_weights=True)
    theirs.init_phph_interaction(**options)
    found = theirs.run_imag_self_energy(
        grid_points(theirs, [[0, 0, 0]], mesh), [300.0], frequency_points_at_bands=True
    )
    assert_close(ours.gamma[0, 0], np.reshape(found.gammas, -1), 1e-5)
    plain = line_shapes(constants, [300.0], mesh=mesh, q=[0, 0, 0], sigma=sigma)
    assert np.abs(plain.frequencies[0] - ours.frequencies[0]).max() > 0.1
