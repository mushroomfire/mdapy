# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Electric field gradients from given fields, without a GPU: the point charges
against a direct sum, supercells and cubic lattices; neutral atoms, whose fields
end at their border; second differences of the potential; the spheres of PAW
datasets against a sum over a mesh of the density written out; the two spins,
spinors and the occupations behind DFT+U; the couplings against the levels of the
Hamiltonian of a nuclear spin; isotopes and refusals. Fields of the DFT in
tests/dft/test_field_gradients.py."""

import dataclasses
import math

import numpy as np
import pytest

import mdapy.properties._field_gradients as gradients
from mdapy.calculators._dft import ewald, paw
from mdapy.calculators._dft.upf import read_upf
from mdapy.errors import InvalidParameter
from mdapy.properties import _hyperfine

from dft import public, upf_files

BOHR, HARTREE = 0.529177210903, 27.211386245988
UNIT = HARTREE / BOHR**2  # V/Å^2
# e / h in units that turn V/Å^2 times barn into MHz
MHZ = 1.602176634e-19 / 6.62607015e-34 * 1e-28 * 1e20 / 1e6
CELL = np.array([[11.0, 0.0, 0.0], [1.5, 12.0, 0.0], [-0.9, 1.2, 10.0]])  # bohr
GRID = (60, 64, 54)
SITES = np.array([[0.1, 0.2, 0.3], [0.45, 0.6, 0.2], [0.8, 0.15, 0.75]])
N_FILE, FE_FILE = "N.pbe-n-kjpaw_psl.1.0.0.UPF", "Fe.pbe-spn-kjpaw_psl.1.0.0.UPF"


def waves(cell=CELL, grid=GRID):
    """(*grid, 3) the wave vectors of a grid."""
    m = np.meshgrid(*[np.fft.fftfreq(n, 1 / n) for n in grid], indexing="ij")
    return np.stack(m, -1) @ (2 * math.pi * np.linalg.inv(cell).T)


def atoms(charges, widths, sites=SITES):
    """Gaussians of electrons of the charges around the sites."""
    g = waves()
    total = sum(
        z * np.exp(-0.5 * (g**2).sum(-1) * w * w - 1j * g @ (x @ CELL))
        for z, w, x in zip(charges, widths, sites)
    )
    return np.fft.ifftn(total).real * np.prod(GRID) / abs(np.linalg.det(CELL))


def state(pp, density, sites, spins=1, seed=None):
    """A field of a density with random occupations of the projectors, or none."""
    size = sum(2 * p.angular + 1 for p in pp.projectors)
    shape = ({1: 1, 2: 2, 4: 4}[spins], len(sites) * size * (size + 1) // 2)
    becsum = np.zeros(shape)
    if seed is not None:
        becsum = np.random.default_rng(seed).normal(size=shape)
    return {
        "spins": spins, "density": density, "cell": CELL, "positions": np.asarray(sites),
        "kinds": [0] * len(sites), "pseudos": [pp], "becsum": becsum, "hubbard": {},
    }  # fmt: skip


@pytest.fixture(scope="module")
def nitrogen():
    return read_upf(public.path(N_FILE))


def test_point_charges_against_a_direct_sum():
    # with each charge its mirror image: the cells have no dipole, and the sum over
    # those in a growing sphere converges
    rng = np.random.default_rng(1)
    sites = rng.random((4, 3))
    sites = np.vstack([sites, -sites]) % 1
    charges = np.array([3.0, 1.0, -2.0, -2.0] * 2)
    cell = CELL / 2
    found = ewald.field_gradients(cell, sites @ cell, charges)
    m = np.arange(-24, 25)
    images = np.stack(np.meshgrid(m, m, m, indexing="ij"), -1).reshape(-1, 3) @ cell
    images = images[(images**2).sum(1) < (24 * 4.5) ** 2]
    expected = np.zeros((3, 3))
    for site, z in zip(sites, charges):
        d = images + (site - sites[0]) @ cell
        r2 = (d**2).sum(1)
        d, r2 = d[r2 > 1e-9], r2[r2 > 1e-9]
        expected += z * (3 * (d.T * r2**-2.5) @ d - np.eye(3) * (r2**-1.5).sum())
    np.testing.assert_allclose(found[0], expected, atol=2e-6 * np.abs(expected).max())
    # the mirror images feel the same
    np.testing.assert_allclose(found[:4], found[4:], atol=1e-12)
    np.testing.assert_allclose(np.trace(found, axis1=1, axis2=2), 0, atol=1e-13)


def test_point_charges_of_lattices():
    charges = np.array([2.0, 5.0, 1.0])
    one = ewald.field_gradients(CELL, SITES @ CELL, charges)
    repeat = np.array([2, 1, 3])
    shifts = np.stack(np.meshgrid(*[range(n) for n in repeat], indexing="ij"), -1)
    sites = (shifts.reshape(-1, 1, 3) + SITES).reshape(-1, 3) @ CELL
    large = ewald.field_gradients(CELL * repeat[:, None], sites, np.tile(charges, 6))
    np.testing.assert_allclose(large, np.tile(one, (6, 1, 1)), atol=1e-12)
    # by symmetry nothing in fcc; in hcp V_xx = V_yy, zero near the ideal ratio
    fcc = 4.0 * np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    assert np.abs(ewald.field_gradients(np.eye(3) * 4, fcc, np.ones(4))).max() < 1e-14
    along = []
    for ratio in (1.586, math.sqrt(8 / 3), 1.856):
        hcp = np.array([[1, 0, 0], [-0.5, math.sqrt(0.75), 0], [0, 0, ratio]])
        sites = np.array([[1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75]]) @ hcp
        v = ewald.field_gradients(hcp, sites, np.ones(2))
        np.testing.assert_allclose(v[0], np.diag(np.diag(v[0])), atol=1e-13)
        assert v[0, 0, 0] == pytest.approx(v[0, 1, 1], abs=1e-13)
        along.append(v[0, 2, 2])
    assert along[0] > 0.2 and abs(along[1]) < 0.01 and along[2] < -0.9


def test_neutral_atoms_feel_nothing_of_each_other(nitrogen):
    # electrons as far as 4.5 widths from the nucleus: nothing beyond
    density = atoms([5.0] * 3, (0.55, 0.6, 0.65))
    fixed = state(nitrogen, density[None], SITES)
    found = gradients._gradients(fixed)
    ions = ewald.field_gradients(CELL, SITES @ CELL, np.full(3, 5.0))
    assert np.abs(ions).max() > 0.02
    np.testing.assert_allclose(found, 0, atol=1e-10)


def test_second_differences_of_the_potential(nitrogen):
    # without the point charges: minus the second differences of the potential
    # of a random density, summed from its waves, less a third of their trace
    rng = np.random.default_rng(5)
    g = waves()
    square = (g**2).sum(-1)
    wave = (square < 20) * np.exp(-square / 4) * rng.normal(size=(2, *GRID))
    density = np.fft.ifftn(wave[0] + 1j * wave[1]).real * np.prod(GRID)
    wave = np.fft.fftn(density) / np.prod(GRID)
    keep = (square > 0) & (square < 20)
    potential, g = -4 * math.pi * wave[keep] / square[keep], g[keep]
    found = gradients._gradients(state(nitrogen, density[None], SITES))
    found -= ewald.field_gradients(CELL, SITES @ CELL, np.full(3, 5.0))
    step = 0.02
    stencil = ((-2, 1 / 12), (-1, -2 / 3), (1, 2 / 3), (2, -1 / 12))
    for site, tensor in zip(SITES @ CELL, found):
        expected = np.zeros((3, 3))
        for a in range(3):
            for b in range(3):
                for p, cp in stencil:
                    for q, cq in stencil:
                        x = site + step * (p * np.eye(3)[a] + q * np.eye(3)[b])
                        value = (potential * np.exp(1j * g @ x)).sum().real
                        expected[a, b] += cp * cq * value / step**2
        expected -= np.eye(3) * np.trace(expected) / 3
        np.testing.assert_allclose(tensor, expected, atol=1e-6 * np.abs(expected).max())


def harmonics(ell, x, y, z):
    """The real harmonics of the library's order m = -l ... l, written out."""
    if ell == 0:
        return [np.full_like(x, math.sqrt(1 / (4 * math.pi)))]
    if ell == 1:
        return [math.sqrt(3 / (4 * math.pi)) * c for c in (y, z, x)]
    c = math.sqrt(15 / (4 * math.pi))
    return [c * x * y, c * y * z, math.sqrt(5 / (16 * math.pi)) * (3 * z * z - 1),
            c * x * z, c / 2 * (x * x - y * y)]  # fmt: skip


@pytest.mark.parametrize("file", [N_FILE, FE_FILE])
def test_spheres_against_a_mesh(file):
    pp = read_upf(public.path(file))
    r = paw.onecenter(pp, False)["r"]
    nodes, weights = np.polynomial.legendre.leggauss(12)
    phi = 2 * math.pi * np.arange(20) / 20 + 0.1
    sine = np.sqrt(1 - nodes**2)
    n = np.stack([np.outer(sine, np.cos(phi)).ravel(), np.outer(sine, np.sin(phi)).ravel(),
                  np.repeat(nodes, 20)], 1)  # fmt: skip
    weights = np.repeat(weights, 20) * 2 * math.pi / 20
    functions = [(p, y) for p, b in enumerate(pp.projectors)
                 for y in harmonics(b.angular, *n.T)]  # fmt: skip
    occupations = np.random.default_rng(2).normal(size=(len(functions),) * 2)
    occupations = occupations + occupations.T
    # the part L = 2 of a function of the direction, by Legendre's P_2
    second = 5 / (4 * math.pi) * (1.5 * (n @ n.T) ** 2 - 0.5) * weights
    density = np.zeros((len(r), len(n)))
    for i, (p, yp) in enumerate(functions):
        for j, (q, yq) in enumerate(functions):
            angle = occupations[i, j] * yp * yq
            radial = pp.paw.ae_waves[p] * pp.paw.ae_waves[q]
            radial = radial - pp.paw.ps_waves[p] * pp.paw.ps_waves[q]
            density += np.outer(radial, angle)
            charge = pp.augmentation.get((min(p, q), max(p, q), 2))
            if charge is not None:
                density -= np.outer(charge, second @ angle)
    kernel = (3 * n[:, :, None] * n[:, None] - np.eye(3)) * weights[:, None, None]
    shell = np.einsum("rn,nab->rab", density, kernel) / r[:, None, None] ** 2
    expected = -np.trapezoid(shell, np.log(r), axis=0)
    rows, columns = np.triu_indices(len(functions))
    becsum = occupations[rows, columns] * np.where(rows == columns, 1, 2)
    # a density of nothing, and no ions around: one atom at a cubic site
    fixed = state(pp, np.zeros((1, 8, 8, 8)), [[0, 0, 0]])
    fixed.update(cell=np.eye(3) * 20, becsum=becsum[None])
    found = gradients._gradients(fixed)[0]
    np.testing.assert_allclose(found, expected, atol=1e-6 * np.abs(expected).max())


def test_spins_and_spinors(nitrogen):
    # the sum of the two spins, and the first of the four parts of spinors
    density = atoms([4.0, 5.0, 7.0], (0.7, 0.8, 0.9))
    one = state(nitrogen, density[None], SITES, seed=3)
    expected = gradients._gradients(one)
    share = np.array([0.7, 0.3])
    two = state(nitrogen, share[:, None, None, None] * density, SITES, spins=2)
    two["becsum"] = share[:, None] * one["becsum"]
    np.testing.assert_allclose(gradients._gradients(two), expected, atol=1e-10)
    rest = np.random.default_rng(1).normal(size=(3, *GRID))
    four = state(
        nitrogen, np.concatenate([density[None], rest]), SITES, spins=4, seed=8
    )
    four["becsum"][0] = one["becsum"]
    np.testing.assert_array_equal(gradients._gradients(four), expected)
    # with DFT+U the occupations of the orbital stand before those of the projectors
    width = sum(2 * p.angular + 1 for p in nitrogen.projectors)
    rows = 3 * (width + 3) - 3
    pairs = one["becsum"].reshape(3, -1)
    filled = np.hstack([np.full((3, rows), 9.9), pairs]).reshape(1, -1)
    held = dict(one, becsum=filled, hubbard={0: ("2P", 0.1)})
    np.testing.assert_array_equal(gradients._gradients(held), expected)


def operators(spin):
    """I_x, I_y, I_z of a spin."""
    m = np.arange(spin, -spin - 1, -1)
    up = np.diag(np.sqrt(spin * (spin + 1) - m[1:] * (m[1:] + 1)), 1)
    return [(up + up.T) / 2, (up - up.T) / 2j, np.diag(m)]


def levels(tensor, moment, spin):
    """The energies in MHz of e Q / (2 I (2 I - 1)) I . V . I (V in V/Å^2)."""
    i = operators(spin)
    h = sum(tensor[a, b] * i[a] @ i[b] for a in range(3) for b in range(3))
    return np.linalg.eigvalsh(h * MHZ * moment / (2 * spin * (2 * spin - 1)))


@pytest.mark.parametrize("element", ["N", "Fe"])
def test_couplings_are_the_levels_of_the_nucleus(nitrogen, element):
    density = atoms([4.0, 5.0, 7.0], (0.7, 0.8, 0.9))
    fixed = state(nitrogen, density[None], SITES, seed=3)
    found = gradients._field_gradients(fixed, [element] * 3)
    np.testing.assert_allclose(found.tensor, gradients._gradients(fixed) * UNIT)
    np.testing.assert_array_equal(found.tensor, np.swapaxes(found.tensor, 1, 2))
    for i in range(3):
        x, y, z = found.principal[i]
        assert abs(x) <= abs(y) <= abs(z) and 0 <= found.asymmetry[i] <= 1
        axes = found.axes[i]
        np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(axes) == pytest.approx(1)
        np.testing.assert_allclose(
            axes.T @ np.diag([x, y, z]) @ axes, found.tensor[i], atol=1e-9 * abs(z)
        )
        moment, eta = found.quadrupole_moments[i], found.asymmetry[i]
        if element == "N":  # a spin of 1: lines at C_Q (3 -+ eta) / 4
            e = levels(found.tensor[i], moment, 1)
            size = abs(found.coupling[i])
            lone = e[2] if found.coupling[i] < 0 else e[0]  # m = 0, at -C_Q / 2
            lines = np.sort(np.abs(e - lone))[1:]
            np.testing.assert_allclose(
                lines, [size * (3 - eta) / 4, size * (3 + eta) / 4], rtol=1e-9
            )
            assert math.isnan(found.splitting[i])
        else:  # 3/2: two pairs; the shift of 14.4 keV as a speed
            e = levels(found.tensor[i], moment, 1.5)
            gap = e[3] - e[0]
            speed = 299792458e3 * gap * 1e6 * 6.62607015e-34 / 1.602176634e-19 / 14412.9
            assert abs(found.splitting[i]) == pytest.approx(speed, rel=1e-9)
            assert np.sign(found.splitting[i]) == np.sign(found.coupling[i])
    columns = found.columns()
    np.testing.assert_array_equal(columns["field_gradient"], found.principal[:, 2])
    np.testing.assert_array_equal(columns["asymmetry"], found.asymmetry)
    np.testing.assert_array_equal(columns["quadrupole_coupling"], found.coupling)


def test_numbers_of_the_units():
    # 1 barn in 1e21 V/m^2: 24.180 MHz; 57Fe: 0.1664 mm/s
    assert gradients._COUPLING * 10 == pytest.approx(24.1799, abs=1e-4)
    names, moments = gradients._nuclei(["Fe"], None)
    assert names == ("57Fe",)
    speed = (
        24.1799 * moments[0] / 2 / (14412.9 * 1.602176634e-19 / 6.62607015e-34 / 1e6)
    )
    assert speed * 299792458e3 == pytest.approx(0.1664, abs=1e-4)


def test_nothing_at_a_cubic_site(nitrogen):
    density = np.full((1, 10, 10, 10), 5.0 / 8**3)
    fixed = dict(state(nitrogen, density, [[0.1, 0.1, 0.1]]), cell=np.eye(3) * 8)
    found = gradients._field_gradients(fixed, ["N"])
    assert np.abs(found.tensor).max() < 1e-9
    assert found.asymmetry[0] == 0 and abs(found.coupling[0]) < 1e-9


def test_isotopes():
    names, q = gradients._nuclei(["Cu", "O", "C", "Cu"], {"Cu": "65Cu"})
    assert names == ("65Cu", "17O", "C", "65Cu") and math.isnan(q[2])
    assert q[1] < 0 and q[0] == q[3] < 0
    names, q = gradients._nuclei(["C", "O"], {"C": 0.03, "O": -0.02})
    assert names == ("C", "O")
    np.testing.assert_array_equal(q, [0.03, -0.02])
    for isotopes, message in (
        ({"X": 1.0}, "no such atoms"),
        ({"O": "16O"}, "must be one of 17O or a quadrupole moment in barn"),
        ({"C": "13C"}, None),
        ({"O": math.inf}, "must be finite"),
    ):
        elements = ["C"] if message is None else ["O"]
        with pytest.raises(InvalidParameter, match=message or "must be one of none"):
            gradients._nuclei(elements, isotopes)


def test_table():
    # the spins are those of the table of the magnetic moments, but for the excited
    # states of iron and tin
    for element, rows in gradients._MOMENTS.items():
        spins = {a: spin for a, spin, _ in _hyperfine._MOMENTS[element]}
        order = [a for a in spins if a in {row[0] for row in rows}]
        assert [row[0] for row in rows] == order
        for a, spin, q in rows:
            assert spin >= 1 and 1e-4 < abs(q) < 5
            assert spin == (1.5 if element in gradients._LINES else spins[a])
    assert set(gradients._LINES) <= set(gradients._MOMENTS)


def test_refusals(nitrogen, tmp_path):
    fixed = state(nitrogen, np.zeros((1, 8, 8, 8)), [[0, 0, 0]])
    norm = read_upf(upf_files.write(tmp_path / "N.upf", "NC"))
    norm = dataclasses.replace(norm, element="N")
    with pytest.raises(InvalidParameter, match="of N is none. Use PAW files"):
        gradients._field_gradients(dict(fixed, pseudos=[norm]), ["N"])
