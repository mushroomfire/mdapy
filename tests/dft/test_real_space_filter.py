# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The projectors of norm-conserving pseudopotentials filtered for real space
(realspace.py), on the processor: the shortest alias of a grid against a
search over more vectors; the transforms of the filtered functions, taken
anew by quadrature of their values as the GPU evaluates them, against those
of the projectors on the pass band and small on the stop band; their parity
at the origin and their end at the radius; the table kept; the errors."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from mdapy.calculators._dft import radial, realspace
from mdapy.calculators._dft.upf import read_upf

from dft import upf_files


def test_the_shortest_alias_of_a_grid():
    cubic = 9.0 * np.eye(3)
    assert realspace.alias_reach(cubic, (40, 36, 48)) == pytest.approx(
        2 * math.pi * 36 / 9.0, rel=1e-14
    )
    cell = 7.6 * np.array([[1.0, 0.0, 0.0], [0.31, 0.95, 0.0], [0.22, 0.18, 1.05]])
    grid = (30, 28, 33)
    lattice = np.array(grid, dtype=float)[:, None] * (
        2 * math.pi * np.linalg.inv(cell).T
    )
    m = np.stack(np.meshgrid(*[np.arange(-5, 6)] * 3, indexing="ij"), -1).reshape(-1, 3)
    m = m[np.any(m != 0, axis=1)]
    shortest = np.linalg.norm(m @ lattice, axis=1).min()
    assert realspace.alias_reach(cell, grid) == pytest.approx(shortest, rel=1e-14)


@pytest.fixture(scope="module")
def pseudo(tmp_path_factory):
    return read_upf(upf_files.write(tmp_path_factory.mktemp("upf") / "X.upf", "NC"))


def transforms_of_values(coefficients, radius, ells, q):
    """int_0^R r^2 b(r) j_l(q r) dr of the evaluated functions, by Simpson on
    a uniform mesh much finer than the knots."""
    r = np.linspace(0.0, radius, 40001)
    values = realspace.evaluate(coefficients, radius, r)
    w = np.full(len(r), 2.0)
    w[1:-1:2] = 4.0
    w[0] = w[-1] = 1.0
    w *= (r[1] - r[0]) / 3.0
    return np.array(
        [
            (w * r * r * values[p] * radial.bessel(ell, np.multiply.outer(q, r))).sum(
                axis=1
            )
            for p, ell in enumerate(ells)
        ]
    )


def test_the_filtered_projectors_keep_the_pass_band_and_drop_the_stop_band(pseudo):
    cutoff = 20.0  # hartree
    q_pass = 1.02 * math.sqrt(2 * cutoff)
    q_stop = 2.6 * q_pass
    coefficients, radius, pass_error, stop_error = realspace.filtered(
        pseudo, q_pass, q_stop
    )
    ells = [p.angular for p in pseudo.projectors]
    edge = max(pseudo.r[p.cutoff_index - 1] for p in pseudo.projectors)
    assert coefficients.shape[0] == len(ells)
    assert radius == pytest.approx(
        math.ceil(realspace.REACH * edge / realspace.DELTA) * realspace.DELTA
    )
    assert pass_error < 1e-9 and stop_error < 1e-9
    # the transforms of the values, against the projectors' own
    n = pseudo.kkbeta
    rows = np.array([p.r_beta[:n] * pseudo.r[:n] for p in pseudo.projectors])
    weights = radial.simpson_weights(pseudo.rab[:n])
    q = np.linspace(0.05, q_pass, 60)
    target = radial.transforms(rows, ells, pseudo.r[:n], weights, q)
    scale = np.abs(target).max(axis=1)[:, None]
    ours = transforms_of_values(coefficients, radius, ells, q)
    assert np.abs(ours - target).max() / scale.min() < 1e-8
    stop = np.linspace(q_stop, 4 * q_stop, 80)
    assert (
        np.abs(transforms_of_values(coefficients, radius, ells, stop)).max()
        / scale.min()
        < 1e-9
    )
    # odd functions vanish at the origin; all of them from the radius on,
    # where their value, slope and curvature vanish
    at = realspace.evaluate(
        coefficients, radius, np.array([0.0, radius - 1e-4, radius, radius + 1.0])
    )
    odd = [p for p, ell in enumerate(ells) if ell % 2]
    np.testing.assert_allclose(at[odd, 0], 0.0, atol=1e-14)
    peak = np.abs(
        realspace.evaluate(coefficients, radius, np.linspace(0, radius, 2001))
    ).max(axis=1)
    assert (np.abs(at[:, 1]) < 1e-14 * peak).all()
    np.testing.assert_array_equal(at[:, 2:], 0.0)
    # the table is kept for the pseudopotential, read only
    again = realspace.filtered(pseudo, q_pass, q_stop)
    np.testing.assert_array_equal(again[0], coefficients)
    assert again[1:] == (radius, pass_error, stop_error)


def test_what_it_refuses(pseudo):
    with pytest.raises(ValueError, match="stop band starts beyond"):
        realspace.filtered(pseudo, 5.0, 4.0)
    with pytest.raises(ValueError, match="stop band starts beyond"):
        realspace.filtered(pseudo, 0.0, 4.0)
    # a species without projectors has nothing to filter
    coefficients, radius, pass_error, stop_error = realspace.filtered(
        SimpleNamespace(projectors=[]), 5.0, 15.0
    )
    assert coefficients.shape == (0, 3) and radius == pass_error == stop_error == 0.0
