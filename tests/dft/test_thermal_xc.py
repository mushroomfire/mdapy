# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The free energies of exchange and correlation, functionals of the electron
temperature. At points: the formulas of Groth et al. (2017) written again in
NumPy, libxc where it takes the same, central differences, the limit of the
ground state and that of hot electrons. In the field: minus T S, that of
exchange and correlation with that of the occupations, against the derivative
of the free energy by the temperature; the forces and the pressure against
its differences by the atoms and the cell; spinors along any axis against
collinear spins; mixed precision; and what the functionals do not take."""

import os
import warnings

import numpy as np
import pytest

import mdapy
from mdapy import units
from mdapy.calculators import DFT
from mdapy.errors import InvalidParameter
from mdapy.properties.electronic import hot_electrons

from dft import espresso, gpu, public

KB = units.BOLTZMANN
EV = 1.0 / KB  # K
HARTREE = 27.211386245988
LAMBDA = (4 / (9 * np.pi)) ** (1 / 3)

# b1 to b4, c1, c2, d1 to d5 and e1 to e5 of the gas without polarization and
# of the full one, of the authors (github.com/agbonitz/xc_functional)
GROTH = (
    ((0.3436902, 7.82159531356, 0.300483986662, 15.8443467125),
     (0.8759442, -0.230130843551),
     (0.72700876, 2.38264734144, 0.30221237251, 4.39347718395, 0.729951339845),
     (0.25388214, 0.815795138599, 0.0646844410481, 15.0984620477, 0.230761357474)),
    ((0.84987704, 3.04033012073, 0.0775730131248, 7.57703592489),
     (0.91126873, -0.0307957123308),
     (1.48658718, 4.92684905511, 0.0849387225179, 8.3269821188, 0.218864952126),
     (0.27454097, 0.400994856555, 2.88773194962, 6.33499237092, 24.823008753)),
)  # fmt: skip


def gas(rs, t, spin):
    b, c, d, e = GROTH[spin]
    omega = 2 ** (spin / 3)

    def pade(p):
        return (p[0] + p[1] * t**2 + p[2] * t**4) / (1 + p[3] * t**2 + p[4] * t**4)

    a = (
        0.610887
        * np.tanh(1 / t)
        * (0.75 + 3.04363 * t**2 - 0.09227 * t**3 + 1.7035 * t**4)
    )
    a = a / (1 + 8.31051 * t**2 + 5.1105 * t**4)
    b = np.tanh(t**-0.5) * pade((*b, np.sqrt(1.5) * omega / LAMBDA * b[2]))
    d = np.tanh(t**-0.5) * pade(d)
    e = np.tanh(1 / t) * pade(e)
    c = (c[0] + c[1] * np.exp(-1 / t)) * e
    root = np.sqrt(rs)
    return -(omega * a + b * root + c * rs) / (rs * (1 + d * root + e * rs))


def groth(rho, kt):
    """The free energy per volume of the spin densities (n, 2) at kt."""
    n = rho.sum(axis=1)
    zeta = np.abs(rho[:, 0] - rho[:, 1]) / n
    rs = np.cbrt(3 / (4 * np.pi * n))
    t = 2 * kt / (3 * np.pi**2 * n) ** (2 / 3)
    alpha = 2 - (2 / 3 + 3.18747258 * rs) / (1 + 7.74662802 * rs) * np.exp(
        -1.85909536 * t
    )
    phi = ((1 + zeta) ** alpha + (1 - zeta) ** alpha - 2) / (2**alpha - 2)
    f0 = gas(rs, t, 0)
    return n * (f0 + (gas(rs, t * 2 ** (-2 / 3), 1) - f0) * phi)


def points(count, seed=0, zeta=None):
    """Densities of r_s from 0.05 to 50, any polarization and temperatures of
    1e-3 to 100 of the Fermi temperature: groups of one kt each."""
    rng = np.random.default_rng(seed)
    for kt in 10 ** rng.uniform(-3, 1, 12):
        t = 10 ** rng.uniform(-3, 2, count)
        n = (2 * kt / t) ** 1.5 / (3 * np.pi**2)
        rs = np.cbrt(3 / (4 * np.pi * n))
        n = n[(rs > 0.05) & (rs < 50)]
        z = rng.uniform(-1, 1, len(n)) if zeta is None else np.full(len(n), zeta)
        yield np.stack([n * (1 + z) / 2, n * (1 - z) / 2], axis=1), kt


def test_the_free_energy_is_that_of_the_paper():
    _dft = gpu.device()
    for rho, kt in points(400):
        f, _, _ = _dft.xc_thermal("lda_gdsmfb", rho, kt, 0.0)
        np.testing.assert_allclose(f, groth(rho, kt), rtol=1e-13)


@pytest.mark.parametrize("zeta", [0.0, 1.0, -1.0])
def test_against_libxc_at_no_and_full_polarization(zeta):
    """Between them libxc takes the spin interpolation of another paper."""
    pylibxc = pytest.importorskip("pylibxc")
    _dft = gpu.device()
    func = pylibxc.LibXCFunctional("lda_xc_gdsmfb", "polarized")
    for rho, kt in points(300, 1, zeta):
        func.set_ext_params([kt])
        out = func.compute({"rho": rho.ravel()})
        f, v, _ = _dft.xc_thermal("lda_gdsmfb", rho, kt, 0.0)
        # libxc's constants of the exchange have other digits: 1e-7
        np.testing.assert_allclose(f, out["zk"].ravel() * rho.sum(axis=1), rtol=2e-7)
        filled = 0 if zeta >= 0 else 1
        expected = out["vrho"].reshape(-1, 2)
        np.testing.assert_allclose(v[:, filled], expected[:, filled], rtol=2e-7)
        if zeta == 0.0:
            np.testing.assert_allclose(v[:, 1], v[:, 0], rtol=1e-13)


def test_the_derivatives_at_points():
    """By each density and by the temperature against differences of the
    formulas, across full polarization, where a density of one spin turns
    negative, and odd in the density."""
    _dft = gpu.device()

    def f(rho, kt):
        return _dft.xc_thermal("lda_gdsmfb", rho, kt, 0.0)[0]

    h = 1e-5
    for rho, kt in points(300, 2):
        for beyond in (False, True):
            if beyond:
                rho = np.stack([rho.sum(axis=1), -0.02 * rho.sum(axis=1)], axis=1)
            value, v, tf = _dft.xc_thermal("lda_gdsmfb", rho, kt, 0.0)
            scale = np.abs(value) / np.abs(rho).sum(axis=1)
            for s in range(2):
                step = np.zeros_like(rho)
                step[:, s] = h * np.minimum(np.abs(rho).min(axis=1), rho.sum(axis=1))
                numeric = (f(rho + step, kt) - f(rho - step, kt)) / (2 * step[:, s])
                room = 1e-13 * np.abs(value) / step[:, s]  # rounding of the difference
                assert (np.abs(numeric - v[:, s]) < 1e-6 * scale + room).all()
            numeric = (f(rho, kt * (1 + h)) - f(rho, kt * (1 - h))) / (2 * h)
            assert np.abs((numeric - tf) / value).max() < 1e-7
        opposite = _dft.xc_thermal("lda_gdsmfb", -rho, kt, 0.0)
        np.testing.assert_array_equal(opposite[0], -value)
        np.testing.assert_array_equal(opposite[1], v)
        np.testing.assert_array_equal(opposite[2], -tf)
    # nothing at densities not above the threshold
    small = _dft.xc_thermal("lda_gdsmfb", np.array([[4e-11, 5e-11]]), 0.1)
    assert all((x == 0).all() for x in small)


def test_cold_and_hot_limits_at_points():
    _dft = gpu.device()
    rs = np.array([2.0, 3.0, 5.0, 10.0, 20.0])
    n = 3 / (4 * np.pi * rs**3)
    for zeta in (0.0, 0.5, 1.0):
        rho = np.stack([n * (1 + zeta) / 2, n * (1 - zeta) / 2], axis=1)
        cold, _, tf = _dft.xc_thermal("lda_gdsmfb", rho, 1e-7)
        ground, _, _ = _dft.xc("lda_pw_mod", rho, np.zeros((len(n), 3)))
        # both fitted to quantum Monte Carlo of the ground state
        assert np.abs((cold - ground) / n).max() < 4.5e-4
        assert np.abs(tf / n).max() < 1e-7
        # Debye and Hueckel: -(1/sqrt(3)) rs^(-3/2) T^(-1/2) an electron
        kt = 1e4
        hot = _dft.xc_thermal("lda_gdsmfb", rho, kt)[0] / n
        assert hot == pytest.approx(-((3 * rs**3 * kt) ** -0.5), rel=0.05)


def test_the_kernel_refuses():
    _dft = gpu.device()
    rho = np.ones((1, 2))
    with pytest.raises(ValueError, match="ground state"):
        _dft.xc_thermal("pbe", rho, 0.1)
    with pytest.raises(ValueError, match="takes a temperature"):
        _dft.xc_thermal("lda_gdsmfb", rho, 0.0)
    with pytest.raises(ValueError, match="takes a temperature"):
        _dft.potentials(np.eye(3) * 5, 5.0, "lda_gdsmfb", np.ones((1, 12, 12, 12)))
    with pytest.raises(ValueError, match="response"):
        grid = np.ones((1, 12, 12, 12))
        _dft.potential_response(np.eye(3) * 5, 5.0, "lda_gdsmfb", grid, grid)


@pytest.fixture(scope="module")
def folder():
    gpu.device()
    espresso.pseudo("Al_std.upf")
    return os.environ["MDAPY_PSEUDO_DIR"]


def pair(element, a, c, shift):
    positions = np.array(
        [[0.0, 0.0, 0.0], [0.5 * a, 0.5 * a, 0.5 * c] + np.asarray(shift)]
    )
    return mdapy.System(positions, mdapy.Box([a, a, c]), elements=[element] * 2)


def quiet(dft, system, properties=("energy",)):
    """compute, with the bands given and a little short of the default ones."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dft.compute(system, properties)


SHIFT = np.array([0.11, -0.07, 0.05])


@pytest.mark.parametrize("kt", [0.5, 4.0])
def test_the_entropy_the_forces_and_the_pressure_of_the_field(folder, kt):
    system = pair("Al", 2.86, 4.04, SHIFT)
    options = dict(pseudopotentials=folder, kpoints=(3, 3, 3), symmetry=False,
                   functional="lda_gdsmfb", tolerance=1e-10)  # fmt: skip
    dft = DFT(350.0, electron_temperature=kt * EV, **options)
    result = dft.compute(system, ("energy", "forces", "virial"))
    last = dft.last
    options["bands"] = last["bands"]

    def free_energy(other=system, warmer=1.0, encut=350.0):
        same = DFT(encut, electron_temperature=kt * EV * warmer, **options)
        return quiet(same, other).energy

    # -T S = T dF/dT, with and without the share of exchange and correlation
    h = 0.01
    slope = (free_energy(warmer=1 + h) - free_energy(warmer=1 - h)) / (2 * h)
    print(f"\n{kt} eV: -TS {result.entropy_term:.6f}, of XC {last['xc_entropy']:.6f}, "
          f"T dF/dT {slope:.6f} eV")  # fmt: skip
    assert result.entropy_term == last["entropy"]
    assert result.entropy_term == pytest.approx(slope, rel=5e-4)
    assert abs(last["xc_entropy"]) > 20 * abs(result.entropy_term - slope)
    # the force on the second atom
    numeric = []
    for move in 0.01 * np.eye(3):
        ends = [free_energy(pair("Al", 2.86, 4.04, SHIFT + s * move)) for s in (1, -1)]
        numeric.append(-(ends[0] - ends[1]) / 0.02)
    off = np.abs(result.forces[1] - numeric).max()
    print(f"force {result.forces[1]}, off {off:.1e}")
    assert off < min(2e-4, 0.01 * np.abs(result.forces[1]).max())
    # the pressure, the plane waves those of the cell
    ends = []
    for s in (1.002, 0.998):
        box = mdapy.Box(np.asarray(system.box.matrix) * s)
        strained = mdapy.System(system["positions"] * s, box, elements=["Al"] * 2)
        ends.append(free_energy(strained, encut=350.0 / s**2))
    slope = (ends[0] - ends[1]) / (2 * 0.002)
    trace = float(np.trace(result.virial))
    print(f"virial {trace:.5f}, -dF/dln a {-slope:.5f} eV")
    assert trace == pytest.approx(-slope, abs=max(2e-3 * abs(slope), 5e-3))


def test_spins_spinors_and_mixed_precision(folder):
    """Ferromagnetic iron at 3000 K: the entropy with spin, spinors along an
    axis against collinear spins, and steps in single precision."""
    espresso.pseudo("Fe_std.upf")
    h = 2.87 / 2
    cell = mdapy.Box(np.array([[-h, h, h], [h, -h, h], [h, h, -h]]))
    iron = mdapy.System(np.zeros((1, 3)), cell, elements=["Fe"])
    options = dict(pseudopotentials=folder, kpoints=(4, 4, 4), functional="lda_gdsmfb",
                   tolerance=1e-9, symmetry=False)  # fmt: skip
    dft = DFT(500.0, electron_temperature=3000.0, magmoms=[2.0], **options)
    energy = dft.compute(iron, ("energy",)).energy
    last = dict(dft.last)
    assert last["magnetization"] > 1.0
    options["bands"] = last["bands"]
    ends = [
        quiet(DFT(500.0, electron_temperature=t, magmoms=[2.0], **options), iron).energy
        for t in (3030.0, 2970.0)
    ]
    slope = (ends[0] - ends[1]) / 0.02
    print(f"\nFe: {last['magnetization']:.3f} mu_B, -TS {last['entropy']:.6f}, of XC "
          f"{last['xc_entropy']:.6f}, T dF/dT {slope:.6f} eV")  # fmt: skip
    assert last["entropy"] == pytest.approx(slope, rel=2e-3)
    axis = np.array([[4.0, -2.0, 4.0]]) / 3
    spinors = DFT(500.0, electron_temperature=3000.0, magmoms=axis,
                  **{**options, "bands": 2 * last["bands"]})  # fmt: skip
    assert quiet(spinors, iron).energy == pytest.approx(energy, abs=2e-6)
    assert spinors.last["xc_entropy"] == pytest.approx(last["xc_entropy"], abs=2e-5)
    mixed = DFT(500.0, electron_temperature=3000.0, magmoms=[2.0], precision="mixed",
                **options)  # fmt: skip
    assert quiet(mixed, iron).energy == pytest.approx(energy, abs=1e-6)


def test_ultrasoft_pseudopotentials_take_it():
    gpu.device()
    files = {"Al": public.path("al_pbe_v1.uspp.F.UPF")}
    options = dict(pseudopotentials=files, kpoints=(2, 2, 2), symmetry=False,
                   functional="lda_gdsmfb", tolerance=1e-10, electron_temperature=2 * EV,
                   ecutrho=1600.0)  # fmt: skip
    dft = DFT(300.0, **options)
    result = dft.compute(pair("Al", 2.86, 4.04, SHIFT), ("energy", "forces"))
    options["bands"] = dft.last["bands"]
    ends = [
        quiet(DFT(300.0, **options), pair("Al", 2.86, 4.04, SHIFT + [x, 0, 0])).energy
        for x in (0.01, -0.01)
    ]
    assert result.forces[1][0] == pytest.approx(-(ends[0] - ends[1]) / 0.02, abs=3e-4)


def test_what_it_does_not_take(tmp_path):
    gpu.module()
    with pytest.raises(InvalidParameter, match="give electron_temperature"):
        DFT(300.0, pseudopotentials=tmp_path, functional="lda_gdsmfb")
    options = dict(pseudopotentials=tmp_path, functional="lda_gdsmfb")
    with pytest.raises(InvalidParameter, match="cores of the pseudopotentials do not"):
        DFT(300.0, electron_temperature=2e5, **options)
    with pytest.warns(UserWarning, match="pseudopotentials and their projectors are"):
        hot = DFT(300.0, electron_temperature=7e4, **options)
    system = pair("Al", 2.86, 4.04, SHIFT)
    with pytest.raises(InvalidParameter, match="without electron_temperature"):
        hot_electrons(system, hot, [2000.0, 3000.0])
    for call in (
        lambda: hot._dielectric({}, np.ones(3, dtype=np.int32)),
        lambda: hot._mesh_error({}, 2),
        lambda: hot._dynamical({}, np.ones(3, dtype=np.int32), np.zeros(3)),
    ):
        with pytest.raises(InvalidParameter, match="takes no lda_gdsmfb yet"):
            call()


def test_the_field_refuses(folder):
    from mdapy.calculators._dft import scf, upf

    paw = [upf.read_upf(public.path("C.pbe-n-kjpaw_psl.1.0.0.UPF"))]
    soft = [upf.read_upf(espresso.pseudo("Al_std.upf"))]
    call = dict(cutoff=5.0, functional="lda_gdsmfb", smearing="fermi-dirac", sigma=0.1)
    where = (np.eye(3) * 8, np.zeros((1, 3)), [0])
    with pytest.raises(ValueError, match="none of PAW datasets yet"):
        scf.run(*where, paw, **call)
    with pytest.raises(ValueError, match="none of dielectric yet"):
        scf.run(*where, soft, dielectric=True, **call)
    with pytest.raises(ValueError, match="depends on the temperature"):
        scf.run(*where, soft, **{**call, "smearing": "gaussian"})
