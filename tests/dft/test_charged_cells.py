# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Charged cells, the electrons of the atoms less a charge in a uniform
background: against pw.x 7.6 run live with tot_charge (a vacancy in diamond
and in silicon with one electron more and one less, with spin,
norm-conserving, PAW and ultrasoft, and HSE06); the forces and the strain
derivative against differences of the energy; the energy of a closed-shell
ion in growing cubes against the Madelung energy of a point charge in its
background, -alpha q^2 / (2 L), and the next term, 2 pi q Q / (3 L^3) of the
second moment Q of its charge (Makov and Payne); the derivative of the energy
by the charge against the Fermi level, -mu, for every kind of field; a
neutral cell bit for bit; the cell shifted; the calculator, its records, its
refusals, and a relaxation, a band and a dimer in a charged cell, the
inversion of H3O+."""

import warnings

import numpy as np
import pytest

import mdapy
from mdapy.calculators import DFT
from mdapy.calculators._dft import ground, paw, scf
from mdapy.calculators._dft.calculator import BOHR, HARTREE
from mdapy.calculators._dft.upf import read_upf
from mdapy.errors import InvalidParameter
from mdapy.properties.electronic import electronic_structure
from mdapy.simulation import dimer, minimize, neb

from dft import espresso, gpu, paw_reference
from dft.test_charge import MADELUNG

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

KBAR = 294210.1  # hartree / bohr^3 in kbar
TIGHT = dict(density_tolerance=1e-13, energy_tolerance=1e-11, functional="pbe_pw")
# the sites of the cubic cell of diamond; the first is the vacancy, the last
# four its neighbours
SITES = np.array([[0, 0, 0], [0, 2, 2], [2, 0, 2], [2, 2, 0], [1, 1, 1], [1, 3, 3],
                  [3, 1, 3], [3, 3, 1]]) / 4  # fmt: skip
MOMENTS = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
# element, file, lattice constant (Å), cutoff (hartree), density cutoff over it
KINDS = {
    "norm-conserving": ("C", "C_std.upf", 3.567, 20.0, 4.0),
    "PAW": ("C", "sssp/C.pbe-n-kjpaw_psl.1.0.0.UPF", 3.567, 20.0, 8.0),
    "ultrasoft": ("Si", "pslibrary/Si.pbe-n-rrkjus_psl.1.0.0.UPF", 5.431, 12.0, 8.0),
}


def vacancy(a):
    """The cell (bohr) and the seven atoms (fractions) of the cubic cell of
    the diamond structure without its first atom, the others off their
    sites."""
    positions = SITES[1:] + np.random.default_rng(1).normal(scale=0.01, size=(7, 3))
    return np.eye(3) * a / BOHR, positions


def field(kind, charge, **options):
    """The field of the vacancy of a kind at Gamma with spin, its electrons
    spread by 0.005 hartree; options are those of scf.run, with another cell
    or other positions."""
    element, name, a, cutoff, dual = KINDS[kind]
    cell, positions = vacancy(a)
    pp = read_upf(espresso.pseudo(name))
    settings = dict(smearing="gaussian", sigma=0.005, magmoms=MOMENTS, charge=charge,
                    density_cutoff=dual * cutoff, max_iterations=200, symmetry=False,
                    bands=24, **TIGHT)  # fmt: skip
    settings.update(options)
    cell, positions = settings.pop("cell", cell), settings.pop("positions", positions)
    return scf.run(cell, positions, [0] * 7, [pp], cutoff, **settings), pp


@pytest.mark.parametrize("charge", [-1.0, 1.0])
@pytest.mark.parametrize("kind", list(KINDS))
def test_against_pw(kind, charge):
    """tot_charge of pw.x: the energy and its terms, the levels that hold
    electrons, the magnetization, the forces and the stress. The Ewald
    energy is that of the neutral cell, the ions in the background of their
    own charge. V- of diamond is the quartet, 3 Bohr magnetons, V+ the
    doublet."""
    element, name, a, cutoff, dual = KINDS[kind]
    cell, positions = vacancy(a)
    file = espresso.pseudo(name)
    qe = espresso.run(
        cell, positions, [element] * 7, {element: file}, cutoff, [[0.0, 0.0, 0.0]], [1.0],
        "gaussian", 0.005, conv_thr=1e-13, magmoms=MOMENTS, beta=0.3, maxstep=300, threads=8,
        extra=f", ecutrho = {2 * dual * cutoff:.10f}, tot_charge = {charge:.10f}, nbnd = 24",
    )  # fmt: skip
    r, pp = field(kind, charge, grid=qe["grid"], smooth_grid=qe["smooth_grid"])
    assert r["converged"] and r["electrons"] == 7 * pp.valence - charge
    # QE's spin-polarized PBE rounds gamma (espresso.rounded_gamma)
    energy = r["energy"] + espresso.rounded_gamma(
        r, cell, positions, [0] * 7, [pp], dual * cutoff
    )
    if pp.paw is not None:  # in the spheres of each atom too
        data, each = paw.onecenter(pp, True), np.asarray(r["becsum"])
        width = each.shape[1] // 7
        energy += sum(
            paw_reference.rounded_gamma(data, each[:, i * width : (i + 1) * width])
            for i in range(7)
        )
    print(f"\n{kind} {charge:+.0f}: energy minus pw.x {energy - qe['energy']:.3e}, "
          f"Ewald {r['ewald'] - qe['ewald']:.3e}")  # fmt: skip
    assert energy == pytest.approx(qe["energy"], abs=3e-7)
    for key in ("hartree", "xc", "ewald", "entropy"):
        assert r[key] == pytest.approx(qe[key] or 0.0, abs=3e-6), key
    neutral = _dft.ewald(cell, positions @ cell, np.full(7, pp.valence))[0]
    assert r["ewald"] == neutral
    assert r["magnetization"] == pytest.approx(qe["magnetization"], abs=1e-6)
    assert r["absolute_magnetization"] == pytest.approx(
        qe["absolute_magnetization"], abs=1e-4
    )
    if kind != "ultrasoft":
        assert round(r["magnetization"]) == (3 if charge < 0 else 1)
    count = qe["eigenvalues"].shape[-1]
    held = np.asarray(r["occupations"])[..., :count] > 1e-3
    gap = np.asarray(r["eigenvalues"])[..., :count] - qe["eigenvalues"]
    assert np.abs(gap[held]).max() < 2e-7
    np.testing.assert_allclose(r["forces"], qe["forces"], atol=5e-7)
    volume = abs(np.linalg.det(cell))
    np.testing.assert_allclose(
        -r["strain_derivative"] / volume * KBAR, qe["stress"] * KBAR, atol=0.05
    )


def test_hse_against_pw():
    """HSE06 of the quartet of the vacancy with one electron more, at Gamma:
    what the exact exchange adds to PBE, the levels, the magnetization and
    the forces; both take pi / omega^2 at q + G = 0, where the screened
    exchange has no divergence and so nothing that depends on the charge."""
    element, name, a, cutoff, _ = KINDS["norm-conserving"]
    cell, positions = vacancy(a)
    file = espresso.pseudo(name)
    pp = read_upf(file)
    options = dict(smearing="gaussian", sigma=0.005, magmoms=MOMENTS, charge=-1.0, gamma=True,
                   stress=False, symmetry=False, bands=24, energy_tolerance=1e-10,
                   density_tolerance=1e-13)  # fmt: skip
    hse = scf.run(cell, positions, [0] * 7, [pp], cutoff, functional="hse", **options)
    pbe = scf.run(
        cell, positions, [0] * 7, [pp], cutoff, functional="pbe_pw", **options
    )
    assert hse["converged"] and pbe["converged"]
    args = (cell, positions, [element] * 7, {element: file}, cutoff, [[0.0, 0.0, 0.0]], [1.0],
            "gaussian", 0.005)  # fmt: skip
    words = "tot_charge = -1.0, nbnd = 24"
    exact = ("input_dft = 'hse', nqx1 = 1, nqx2 = 1, nqx3 = 1, "
             "x_gamma_extrapolation = .false., exxdiv_treatment = 'none', ")  # fmt: skip
    run = dict(conv_thr=1e-12, threads=8, magmoms=MOMENTS, beta=0.3, maxstep=300)
    qe_hse = espresso.run(*args, extra=exact + words, **run)
    qe_pbe = espresso.run(*args, extra=words, **run)
    assert hse["grid"] == qe_hse["grid"]

    def rounded(r):  # QE's spin-polarized PBE rounds gamma
        return r["energy"] + espresso.rounded_gamma(
            r, cell, positions, [0] * 7, [pp], 4 * cutoff
        )

    assert rounded(pbe) == pytest.approx(qe_pbe["energy"], abs=1e-6)
    assert rounded(hse) - rounded(pbe) == pytest.approx(
        qe_hse["energy"] - qe_pbe["energy"], abs=1e-6
    )
    assert hse["magnetization"] == pytest.approx(qe_hse["magnetization"], abs=1e-6)
    assert round(hse["magnetization"]) == 3
    count = qe_hse["eigenvalues"].shape[-1]
    held = np.asarray(hse["occupations"])[..., :count] > 1e-3
    gap = np.asarray(hse["eigenvalues"])[..., :count] - qe_hse["eigenvalues"]
    assert np.abs(gap[held]).max() < 1e-6
    np.testing.assert_allclose(hse["forces"], qe_hse["forces"], atol=2e-6)


@pytest.mark.parametrize("kind", ["norm-conserving", "PAW"])
def test_forces_and_strain_against_differences(kind):
    """Of the quartet of the vacancy with one electron more: the forces on
    two atoms and the strain derivative, each a derivative of the energy at
    the charge of the cell, the density of its background following the
    volume."""
    element, name, a, cutoff, dual = KINDS[kind]
    cell, positions = vacancy(a)
    r, pp = field(kind, -1.0, density_tolerance=1e-15, energy_tolerance=1e-13)
    assert round(r["magnetization"]) == 3

    def energy(positions=positions, strain=None):
        strained = cell if strain is None else cell @ (np.eye(3) + strain)
        return field(kind, -1.0, grid=r["grid"], smooth_grid=r["smooth_grid"],
                     density_tolerance=1e-15, energy_tolerance=1e-13, stress=False,
                     basis_cell=cell, cell=strained, positions=positions)[0]["energy"]  # fmt: skip

    step = 2e-3
    for atom, axis in ((3, 0), (5, 2)):
        moved = positions.copy()
        shift = np.zeros(3)
        shift[axis] = step
        up = energy(moved + (np.arange(7) == atom)[:, None] * shift @ np.linalg.inv(cell))  # fmt: skip
        down = energy(moved - (np.arange(7) == atom)[:, None] * shift @ np.linalg.inv(cell))  # fmt: skip
        # with the mean force, which the grid leaves and the result takes out
        force = r["forces"][atom, axis] + r["net_force"][axis]
        assert -(up - down) / (2 * step) == pytest.approx(force, abs=2e-6)
    step = 1e-4
    for a_, b_ in ((0, 0), (2, 2), (0, 1)):
        e = np.zeros((3, 3))
        e[a_, b_] += 0.5 * step
        e[b_, a_] += 0.5 * step
        slope = (energy(strain=e) - energy(strain=-e)) / (2 * step)
        assert slope == pytest.approx(r["strain_derivative"][a_, b_], abs=2e-6)


@pytest.mark.parametrize(
    ("name", "charge", "cutoff"),
    [("sssp/Be_ONCV_PBE-1.0.oncvpsp.upf", 2.0, 30.0), ("sssp/li_pbe_v1.4.uspp.F.UPF", 1.0, 20.0)],
)  # fmt: skip
def test_the_madelung_energy_of_an_ion(name, charge, cutoff):
    """Be2+ and Li+, the 1s shell alone, in cubes of 10 to 24 bohr: E(L) =
    E + a / L + c / L^3 with a = -alpha q^2 / 2 of the point charge in its
    background and c = 2 pi q Q / 3, Q the second moment of the charge of
    the electrons (Makov and Payne); and the pressure, to the first order
    that of the Madelung energy."""
    pp = read_upf(espresso.pseudo(name))
    lengths = np.array([10.0, 12.0, 14.0, 16.0, 20.0, 24.0])
    energies = []
    for length in lengths:
        r = scf.run(np.eye(3) * length, [[0.5, 0.5, 0.5]], [0], [pp], cutoff,
                    charge=charge, symmetry=False, **TIGHT)  # fmt: skip
        assert r["converged"] and r["electrons"] == 2.0
        energies.append(r["energy"])
    terms = np.stack([np.ones(6), 1 / lengths, 1 / lengths**3], axis=1)
    _, first, third = np.linalg.lstsq(terms, np.array(energies), rcond=None)[0]
    assert first == pytest.approx(-MADELUNG * charge**2 / 2, rel=1e-4)
    # of the last field, the largest cube
    density = np.asarray(r["density"])
    x = (np.arange(density.shape[0]) / density.shape[0] - 0.5) * lengths[-1]
    r2 = x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2
    volume = lengths[-1] ** 3
    assert density.mean() * volume == pytest.approx(2.0, abs=1e-10)
    second = -float((density * r2).mean()) * volume
    assert third == pytest.approx(2 * np.pi * charge * second / 3, rel=0.01)
    pressure = -np.trace(r["strain_derivative"]) / 3 / volume
    assert pressure == pytest.approx(
        -MADELUNG * charge**2 / (6 * lengths[-1] ** 4), rel=0.02
    )


def cells():
    """Small cells for the fields of every kind, each with the settings of
    scf.run."""
    h, b, f = 5.431 / 2 / BOHR, 2.87 / 2 / BOHR, 4.05 / 2 / BOHR
    fcc = np.array([[0.0, 1, 1], [1, 0, 1], [1, 1, 0]])
    bcc = np.array([[-1.0, 1, 1], [1, -1, 1], [1, 1, -1]])
    pair = [[0.0, 0.0, 0.0], [0.26, 0.25, 0.24]]
    smeared = dict(smearing="gaussian", sigma=0.01, symmetry=False)
    silicon = dict(cell=h * fcc, positions=pair, kinds=[0, 0], cutoff=12.0, kgrid=(2, 2, 2), **smeared)  # fmt: skip
    iron = dict(cell=b * bcc, positions=[[0.0, 0.0, 0.0]], kinds=[0], cutoff=16.0, kgrid=(2, 2, 2),
                **dict(smeared, sigma=0.02))  # fmt: skip
    paw_iron = dict(iron, cutoff=15.0, density_cutoff=120.0)
    return {
        "norm-conserving": ("Si_std.upf", silicon),
        "symmetry": ("Si_std.upf", dict(silicon, symmetry=True, positions=[[0, 0, 0], [0.25, 0.25, 0.25]])),
        "ultrasoft": ("pslibrary/Si.pbe-n-rrkjus_psl.1.0.0.UPF", dict(silicon, density_cutoff=96.0)),
        "PAW": ("pslibrary/Al.pbe-n-kjpaw_psl.1.0.0.UPF",
                dict(cell=f * fcc, positions=[[0.0, 0.0, 0.0]], kinds=[0], cutoff=15.0, density_cutoff=120.0,
                     kgrid=(3, 3, 3), **smeared)),
        "collinear spin": ("Fe_std.upf", dict(iron, magmoms=[2.5])),
        "PAW with spin": ("pslibrary/Fe.pbe-spn-kjpaw_psl.1.0.0.UPF", dict(paw_iron, magmoms=[2.5])),
        "noncollinear spin": ("Fe_std.upf", dict(iron, magmoms=[[1.5, 0.0, 2.0]])),
        "spin-orbit coupling": ("pd-fr/Si_r.upf", dict(silicon, spin_orbit=True)),
        "a spin spiral": ("Fe_std.upf", dict(iron, magmoms=[[2.5, 0.0, 0.0]], spin_spiral=[0.0, 0.0, 0.25])),
        "DFT+U": ("pslibrary/Fe.pbe-spn-kjpaw_psl.1.0.0.UPF",
                  dict(paw_iron, magmoms=[2.5], hubbard={0: ("3D", 2.0 / HARTREE)})),
        "a fixed total moment": ("Fe_std.upf", dict(iron, magmoms=[2.5], total_magnetization=2.0)),
        "held moments": ("Fe_std.upf", dict(iron, magmoms=[2.5],
                                            constraint={"targets": [2.0], "strength": 0.05})),
        "an electron temperature": ("Si_std.upf", dict(silicon, smearing="fermi-dirac", sigma=0.03, bands=12)),
        "r2SCAN": ("Si_std.upf", dict(silicon, functional="r2scan")),
        "HSE06": ("Si_std.upf", dict(silicon, kgrid=(2, 2, 1), cutoff=8.0, functional="hse", stress=False)),
        "mixed precision": ("Si_std.upf", dict(silicon, precision="mixed")),
    }  # fmt: skip


@pytest.mark.parametrize("name", list(cells()))
@pytest.mark.parametrize("charge", [0.3, -0.2])
def test_the_energy_follows_the_charge(name, charge):
    """dE/dq = -mu, the Fermi level, of the free energy of every kind of
    field at a charge that is not a whole number (Janak): each term that
    holds the electrons follows their count, and the zero of the potential
    is that of the levels. The occupations hold the electrons of the cell."""
    file, settings = cells()[name]
    pp = read_upf(espresso.pseudo(file))
    settings = dict(TIGHT, stress=False, max_iterations=200) | settings
    cell, positions, kinds, cutoff = (settings.pop(k) for k in ("cell", "positions", "kinds", "cutoff"))  # fmt: skip

    def run(q):
        r = scf.run(cell, positions, kinds, [pp], cutoff, charge=q, **settings)
        assert r["converged"], q
        return r

    step = 0.02
    r = run(charge)
    electrons = len(kinds) * pp.valence - charge
    assert r["electrons"] == electrons
    occupations = np.asarray(r["occupations"])
    full = 2.0 if r["spins"] == 1 else 1.0
    held = full * float((occupations * np.asarray(r["weights"])[:, None]).sum())
    assert held == pytest.approx(electrons, abs=1e-9)
    density = np.asarray(r["density"])
    total = density if r["spins"] == 1 else density[0]
    if r["spins"] == 2:
        total = density[0] + density[1]
    assert total.mean() * abs(np.linalg.det(cell)) == pytest.approx(electrons, abs=1e-8)
    slope = (run(charge + step)["energy"] - run(charge - step)["energy"]) / (2 * step)
    assert slope == pytest.approx(-r["fermi"], abs=2e-5)


def spin_electrons(r):
    """The electrons of spin up and of spin down in the bands of a result."""
    weights = np.asarray(r["weights"])[:, None]
    return [float((np.asarray(r["occupations"])[s] * weights).sum()) for s in (0, 1)]


@pytest.mark.parametrize("charge, moment", [(-1.0, 3.0), (1.0, 3.0)])
def test_a_charge_and_a_fixed_total_moment_against_pw(charge, moment):
    """total_magnetization M in a cell of the charge q: (N - q + M) / 2
    electrons of spin up and (N - q - M) / 2 of spin down, N the valence of
    the atoms, as tot_charge with tot_magnetization of pw.x: the quartets of
    V-, which the free field takes, and of V+, which it does not. (At the
    doublet of V- the field has several states, from other first moments, and
    the two programs need not find the same one.)"""
    element, name, a, cutoff, dual = KINDS["norm-conserving"]
    cell, positions = vacancy(a)
    qe = espresso.run(
        cell, positions, [element] * 7, {element: espresso.pseudo(name)}, cutoff,
        [[0.0, 0.0, 0.0]], [1.0], "gaussian", 0.005, conv_thr=1e-13, magmoms=MOMENTS,
        beta=0.3, maxstep=300, threads=8,
        extra=f", ecutrho = {2 * dual * cutoff:.10f}, tot_charge = {charge:.10f}, "
        f"tot_magnetization = {moment:.10f}, nbnd = 24",
    )  # fmt: skip
    r, pp = field("norm-conserving", charge, total_magnetization=moment,
                  grid=qe["grid"], smooth_grid=qe["smooth_grid"])  # fmt: skip
    electrons = 7 * pp.valence - charge
    assert r["converged"] and r["electrons"] == electrons
    assert spin_electrons(r) == pytest.approx(
        [0.5 * (electrons + moment), 0.5 * (electrons - moment)], abs=1e-10
    )
    assert r["magnetization"] == pytest.approx(moment, abs=1e-8)
    assert qe["magnetization"] == pytest.approx(moment, abs=1e-6)
    energy = r["energy"] + espresso.rounded_gamma(
        r, cell, positions, [0] * 7, [pp], dual * cutoff
    )
    assert energy == pytest.approx(qe["energy"], abs=5e-6)
    count = qe["eigenvalues"].shape[-1]
    held = np.asarray(r["occupations"])[..., :count] > 1e-3
    gap = np.asarray(r["eigenvalues"])[..., :count] - qe["eigenvalues"]
    assert np.abs(gap[held]).max() < 2e-6
    np.testing.assert_allclose(r["forces"], qe["forces"], atol=2e-6)


def test_a_charge_and_a_fixed_total_moment(tmp_path):
    """The moment of the free field of a charged cell, held, gives that
    field; fixed occupations fill whole bands of each spin of the electrons
    of the cell, and refuse a moment that leaves half an electron."""
    free, pp = field("norm-conserving", -1.0)
    held, _ = field("norm-conserving", -1.0, total_magnetization=free["magnetization"])
    assert held["energy"] == pytest.approx(free["energy"], abs=1e-8)
    assert spin_electrons(held) == pytest.approx(spin_electrons(free), abs=1e-8)
    assert sum(spin_electrons(held)) == pytest.approx(29.0, abs=1e-10)
    whole, _ = field("norm-conserving", 1.0, smearing="fixed", total_magnetization=1.0)
    assert whole["electrons"] == 27.0
    filled = np.asarray(whole["occupations"])[:, 0]
    assert np.array_equal(filled[0], [1.0] * 14 + [0.0] * 10)
    assert np.array_equal(filled[1], [1.0] * 13 + [0.0] * 11)
    with pytest.raises(ValueError, match="29 electrons with total_magnetization 2 are 15.5"):  # fmt: skip
        field("norm-conserving", -1.0, smearing="fixed", total_magnetization=2.0)
    with pytest.raises(ValueError, match="more than the 27 electrons hold"):
        field("norm-conserving", 1.0, total_magnetization=27.5)
    # in the calculator
    dft = calculator(charge=1, total_magnetization=3.0)
    labelled = dft.compute(system()).attach(system())
    last = dft.last
    assert last["electrons"] == 27.0 and last["total_magnetization"] == 3.0
    mdapy.io.write(tmp_path / "label.xyz", labelled)
    assert mdapy.io.read(tmp_path / "label.xyz").info["charge"] == 1.0
    assert last["magnetization"] == pytest.approx(3.0, abs=1e-8)
    with pytest.raises(InvalidParameter, match="more than the 27 electrons hold"):
        calculator(charge=1, total_magnetization=27.5).compute(system())


def test_a_neutral_cell_bit_for_bit():
    """charge = 0 is the field without it: every number the same."""
    cell, positions = vacancy(3.567)
    pp = read_upf(espresso.pseudo("C_std.upf"))
    options = dict(smearing="gaussian", sigma=0.005, magmoms=MOMENTS, symmetry=False, **TIGHT)  # fmt: skip
    plain = scf.run(cell, positions, [0] * 7, [pp], 20.0, **options)
    zero = scf.run(cell, positions, [0] * 7, [pp], 20.0, charge=0.0, **options)
    for key in ("energy", "forces", "strain_derivative", "eigenvalues", "occupations",
                "density", "fermi", "magnetization", "hartree", "xc", "ewald", "electrons"):  # fmt: skip
        assert np.array_equal(plain[key], zero[key]), key
    assert plain["iterations"] == zero["iterations"]


def test_a_shifted_cell():
    """Every atom of a charged cell moved by the same vector, a step of the
    grid and any other: the same energy and forces, the second within what
    the grid of the density leaves of a neutral cell too."""
    r, _ = field("norm-conserving", -1.0)
    element, name, a, cutoff, dual = KINDS["norm-conserving"]
    _, positions = vacancy(a)
    grid = np.array(r["grid"])
    on_grid, _ = field("norm-conserving", -1.0, positions=positions + [3, -2, 5] / grid)
    assert on_grid["energy"] == pytest.approx(r["energy"], abs=1e-10)
    np.testing.assert_allclose(on_grid["forces"], r["forces"], atol=1e-8)
    off_grid, _ = field("norm-conserving", -1.0, positions=positions + [0.013, 0.211, -0.107])  # fmt: skip
    assert off_grid["energy"] == pytest.approx(r["energy"], abs=2e-5)
    np.testing.assert_allclose(off_grid["forces"], r["forces"], atol=2e-4)


def test_what_scf_refuses():
    cell, positions = vacancy(3.567)
    pp = read_upf(espresso.pseudo("C_std.upf"))
    with pytest.raises(ValueError, match="the charge leaves no electrons"):
        scf.run(cell, positions, [0] * 7, [pp], 20.0, charge=28.0)
    with pytest.raises(ValueError, match="dipole takes no charge"):
        scf.run(cell, positions, [0] * 7, [pp], 20.0, charge=1.0, dipole=(2, 0.4, 0.1))


def system(positions=None):
    cell, fractions = vacancy(3.567)
    fractions = fractions if positions is None else positions
    return mdapy.System(
        fractions @ cell * BOHR, mdapy.Box(cell * BOHR), elements=["C"] * 7
    )


def calculator(**options):
    settings = dict(encut=20 * HARTREE, kpoints=(1, 1, 1), smearing="gaussian",
                    sigma=0.005 * HARTREE, functional="pbe_pw", tolerance=1e-9,
                    magmoms=MOMENTS, pseudopotentials={"C": espresso.pseudo("C_std.upf")})  # fmt: skip
    settings.update(options)
    return DFT(**settings)


def test_the_calculator_and_its_records(tmp_path):
    """The energy, the forces and the virial of the field of the charge in
    eV and Å; the charge and the electrons in last, in the log and in the
    file of the ground state, from which only a computation of the same
    charge starts."""
    dft = calculator(charge=-1, log=tmp_path / "dft.log")
    result = dft.compute(system(), ("energy", "forces", "virial"))
    r, _ = field("norm-conserving", -1.0, bands=None, energy_tolerance=1e-9 / HARTREE,
                 density_tolerance=1e-9 / HARTREE)  # fmt: skip
    assert result.energy == pytest.approx(r["energy"] * HARTREE, abs=1e-6)
    np.testing.assert_allclose(result.forces, r["forces"] * HARTREE / BOHR, atol=1e-5)
    np.testing.assert_allclose(
        result.virial, -r["strain_derivative"] * HARTREE, atol=1e-4
    )
    assert dft.last["charge"] == -1.0 and dft.last["electrons"] == 29.0
    assert dft.last["magnetization"] == pytest.approx(3.0, abs=1e-6)
    assert '"charge": -1.0' in (tmp_path / "dft.log").read_text()
    dft.save(tmp_path / "v.npz")
    assert ground.read(tmp_path / "v.npz")["parameters"]["arguments"]["charge"] == -1.0
    again = calculator(charge=-1, start=tmp_path / "v.npz")
    assert again.compute(system()).energy == pytest.approx(result.energy, abs=1e-6)
    assert again.last["iterations"] < dft.last["iterations"]
    for charge in (0, 1):
        other = calculator(charge=charge, start=tmp_path / "v.npz")
        with pytest.raises(
            InvalidParameter, match=f"is of the charge -1, this computation of {charge}"
        ):
            other.compute(system())
    with pytest.raises(InvalidParameter, match="charge = 28 leaves no electrons"):
        calculator(charge=28).compute(system())


def test_the_calculator_bit_for_bit():
    plain = calculator().compute(system(), ("energy", "forces", "virial"))
    zero = calculator(charge=0.0).compute(system(), ("energy", "forces", "virial"))
    assert plain.energy == zero.energy
    assert np.array_equal(plain.forces, zero.forces)
    assert np.array_equal(plain.virial, zero.virial)


def test_a_state_is_of_its_charge():
    """With restart the next computation goes on from the last, of the same
    charge alone: after another charge it starts anew, and gives what a new
    calculator gives."""
    _, fractions = vacancy(3.567)
    moved = fractions + np.random.default_rng(2).normal(scale=0.002, size=(7, 3))
    dft = calculator(charge=-1, restart=True)
    dft.compute(system())
    assert not dft.last["restarted"]
    dft.compute(system(moved))
    assert dft.last["restarted"]
    dft.charge = 1.0
    other = dft.compute(system(moved))
    assert not dft.last["restarted"] and dft.last["electrons"] == 27.0
    new = calculator(charge=1).compute(system(moved))
    assert other.energy == pytest.approx(new.energy, abs=1e-6)
    dft.compute(system())
    assert dft.last["restarted"]


def test_the_first_step_of_a_restart(monkeypatch):
    """The bands of the last ground state with their occupations: the empty
    ones as loose in the first step as in every other. Without the occupations
    all were converged as tightly as the occupied ones, in five times the
    iterations of the first step of a cold start; now in twice."""
    plain, runs = scf.run, []

    def run(*arguments, **options):
        result = plain(*arguments, **options)
        steps = np.asarray(result["davidson"]).reshape(int(result["iterations"]), -1)
        runs.append(steps.sum(axis=1))
        return result

    moved = SITES[1:] + np.random.default_rng(3).normal(scale=0.005, size=(7, 3))
    tight = calculator(charge=-1, tolerance=1e-10).compute(system(moved))
    monkeypatch.setattr(scf, "run", run)
    cold = calculator(charge=-1).compute(system(moved))
    dft = calculator(charge=-1, restart=True)
    dft.compute(system(SITES[1:]))
    warm = dft.compute(system(moved))
    assert dft.last["restarted"]
    print(f"\niterations of the steps, cold {runs[0]}, restarted {runs[2]}")
    assert runs[2][0] < 3 * runs[0][0]
    assert dft.last["magnetization"] == pytest.approx(3.0, abs=1e-6)
    for result in (cold, warm):
        assert result.energy == pytest.approx(tight.energy, abs=1e-6)
        np.testing.assert_allclose(result.forces, tight.forces, atol=2e-3)


def test_restart_after_a_hop():
    """The neighbour of the vacancy moved into it, 1.5 Å away, the vacancy now
    where it was: the same cell, inverted. A restart from the density and the
    bands of the other vacancy gave the moments reversed; with an atom this
    far away the field starts cold. An atom moved by whole vectors of
    the cell is where it was."""
    hopped = SITES[1:].copy()
    hopped[3] = SITES[0]
    dft = calculator(charge=-1, tolerance=1e-7, restart=True)
    first = dft.compute(system(SITES[1:]))
    assert dft.last["magnetization"] == pytest.approx(3.0, abs=1e-6)
    second = dft.compute(system(hopped))
    assert not dft.last["restarted"]
    assert dft.last["magnetization"] == pytest.approx(3.0, abs=1e-6)
    assert second.energy == pytest.approx(first.energy, abs=1e-4)
    hopped[3] += [1.0, 0.0, -1.0]
    dft.compute(system(hopped))
    assert dft.last["restarted"]
    # just within 0.25 Å and just beyond
    for step, restarted in ((0.24, True), (0.26, False)):
        moved = SITES[1:].copy()
        dft.compute(system(moved))
        moved[2, 1] += step / 3.567
        dft.compute(system(moved))
        assert dft.last["restarted"] == restarted, step


# atoms of the vacancy with one electron more off their sites (fractions), at
# three steps of a relaxation past the crossing of the quartet and the doublet
CROSSING = np.array([
    [[0.0277, -0.0050, 0.0001], [-0.0254, -0.0127, 0.0033], [-0.0047, -0.0037, 0.0017],
     [0.0403, 0.0240, 0.0455], [0.0318, -0.0502, -0.0224], [0.0090, 0.0685, -0.0322],
     [-0.0999, -0.0012, 0.0132]],
    [[0.0325, -0.0103, 0.0061], [-0.0330, -0.0164, -0.0003], [-0.0019, -0.0043, 0.0008],
     [0.0418, 0.0239, 0.0464], [0.0353, -0.0532, -0.0219], [0.0090, 0.0762, -0.0310],
     [-0.1050, 0.0037, 0.0091]],
    [[0.0363, -0.0175, 0.0150], [-0.0423, -0.0214, -0.0055], [0.0026, -0.0049, -0.0002],
     [0.0429, 0.0236, 0.0475], [0.0398, -0.0556, -0.0225], [0.0078, 0.0854, -0.0281],
     [-0.1083, 0.0100, 0.0030]],
])  # fmt: skip


def test_restart_past_a_crossing_of_spin_states(tmp_path):
    """Where the relaxation leaves the quartet of V- the fields of both spin
    states are solutions at the same atoms. A restart follows the quartet, its
    moment falling below 3, until it is a solution no more. With 19 bands it
    then swings between the two without converging: the field starts again from
    the free atoms and gives the doublet, that of a cold start. With other
    numbers of bands it may converge by itself, to that doublet or, as with
    the 21 by default, to another, 26 meV higher. Neither a restart nor one
    cold start promises the lowest state past a crossing, and a warning tells
    of both ways, once. With the moment held there is no crossing, and every
    restart converges."""
    dft = calculator(charge=-1, restart=True, bands=19, log=tmp_path / "dft.log")
    moments = []
    for shift in CROSSING[:2]:
        dft.compute(system(SITES[1:] + shift))
        moments.append(dft.last["magnetization"])
    with pytest.warns(UserWarning, match="only from the free atoms again.*total_magn"):
        # pytest.warns gives back the warnings it does not match, past the filters
        warnings.filterwarnings("ignore", "Set OLD_ERROR_HANDLING", DeprecationWarning)
        last = dft.compute(system(SITES[1:] + CROSSING[2]))
    moments.append(dft.last["magnetization"])
    print(f"\nmoments along the crossing {moments}, restarted {dft.last['restarted']}")
    assert 2.9 < moments[0] < 3.0 and 2.7 < moments[1] < 2.9
    assert moments[2] == pytest.approx(1.0, abs=1e-3)
    cold = calculator(charge=-1)
    reference = cold.compute(system(SITES[1:] + CROSSING[2]))
    assert cold.last["bands"] == 21
    assert last.energy == pytest.approx(reference.energy, abs=1e-6)
    np.testing.assert_allclose(last.forces, reference.forces, atol=1e-4)
    assert not dft.last["restarted"]

    def told():
        lines = (tmp_path / "dft.log").read_text().splitlines()
        return [line for line in lines if "spin state" in line]

    assert len(told()) == 1 and "only from the free atoms again" in told()[0]
    # the same atoms shifted by 1 Å start cold and cross again, by a retry or by
    # themselves: now the log alone tells
    for shift in CROSSING + 1.0 / 3.567:
        dft.compute(system(SITES[1:] + shift))
    print(told())
    assert len(told()) == 2
    default = calculator(charge=-1, restart=True)
    for shift in CROSSING[:2]:
        default.compute(system(SITES[1:] + shift))
    with pytest.warns(
        UserWarning, match="total moment went from 2[.][78]. to 1.00 Bohr"
    ):
        warnings.filterwarnings("ignore", "Set OLD_ERROR_HANDLING", DeprecationWarning)
        last = default.compute(system(SITES[1:] + CROSSING[2]))
    above = last.energy - reference.energy
    print(f"a restart with the default bands ends {above:.6f} eV above a cold start")
    assert default.last["magnetization"] == pytest.approx(1.0, abs=1e-3)
    assert -1e-6 < above < 0.05
    held = calculator(charge=-1, restart=True, total_magnetization=3.0)
    energies = [held.compute(system(SITES[1:] + shift)).energy for shift in CROSSING]
    assert held.last["restarted"]
    assert energies[2] > reference.energy + 0.1


def test_restart_does_not_warn_where_the_moment_may_change():
    """Moments that change by more than a Bohr magneton with another
    total_magnetization, charge, electron temperature or start, and those of
    iron along a change of its volume and as its atoms move, are no other
    state found by a restart: no warning, which would fail this test."""
    dft = calculator(charge=-1, restart=True, bands=40, total_magnetization=3.0)
    here = system(SITES[1:] + CROSSING[0])
    dft.compute(here)
    dft.total_magnetization = 1.0
    dft.compute(here)
    assert dft.last["restarted"] and dft.last["magnetization"] == pytest.approx(1.0)
    dft.total_magnetization = None
    dft.charge = 1.0
    dft.compute(here)
    assert not dft.last["restarted"]
    dft = calculator(charge=-1, restart=True, bands=40)
    dft.compute(here)
    assert dft.last["magnetization"] > 2.9
    dft._reheat(12000.0, bands=40)
    # no moment is left so hot, of which another warning tells
    with pytest.warns(UserWarning, match="moments are gone") as told:
        warnings.filterwarnings("ignore", "Set OLD_ERROR_HANDLING", DeprecationWarning)
        dft.compute(here)
    assert dft.last["restarted"] and abs(dft.last["magnetization"]) < 0.1
    assert not any("spin state" in str(w.message) for w in told)
    iron = DFT(encut=20 * HARTREE, kpoints=(4, 4, 4), smearing="gaussian", sigma=0.15,
               magmoms={"Fe": 2.5}, restart=True,
               pseudopotentials={"Fe": espresso.pseudo("Fe_std.upf")})  # fmt: skip
    moments = []
    # off its site from the start: another symmetry has other k-points and starts cold
    path = ((2.70, 0.02), (2.78, 0.02), (2.86, 0.02), (2.94, 0.02), (2.94, 0.1), (2.94, 0.2))  # fmt: skip
    for a, off in path:
        places = np.array([[0.0] * 3, [a / 2 + off, a / 2, a / 2]])
        iron.compute(
            mdapy.System(places, mdapy.Box(a * np.eye(3)), elements=["Fe"] * 2)
        )
        moments.append(iron.last["magnetization"])
        assert iron.last["restarted"] == (len(moments) > 1)
    print("moments of iron", moments)
    assert max(moments) - min(moments) > 0.3


def test_an_electron_temperature():
    """The bands of an electron temperature are those of the electrons of
    the cell."""
    dft = calculator(charge=1, electron_temperature=30000.0, smearing="gaussian", sigma=0.1,
                     magmoms=None)  # fmt: skip
    dft.compute(system())
    assert dft.last["electrons"] == 27.0 and dft.last["charge"] == 1.0
    assert dft.last["top_occupation"] < 1e-3


def test_the_electronic_structure():
    """Of a charged cell the bands, the density and the potential; no
    response to a field or to displacements, and no work function."""
    dft = calculator(charge=-1)
    structure = electronic_structure(system(), dft)
    density = structure.density()
    volume = (3.567) ** 3
    assert density.values.mean() * volume == pytest.approx(29.0, abs=1e-6)
    energies = structure.energies([[0.0, 0.0, 0.0]])
    assert np.isfinite(energies).all()
    assert np.isfinite(structure.electrostatic_potential().values).all()
    with pytest.raises(InvalidParameter, match="dielectric does not take charge"):
        structure.dielectric()
    with pytest.raises(
        InvalidParameter,
        match="phonons does not take charge",
    ):
        structure.phonons(1)
    with pytest.raises(InvalidParameter, match="no work function of a charged cell"):
        structure.work_function()


def hydronium(height, side=7.5):
    """H3O+ in a cube (Å): the three H on a circle around the axis z through
    the O, which is above their plane by height."""
    centre = np.full(3, side / 2)
    angles = np.radians([90.0, 210.0, 330.0])
    ring = 0.93 * np.stack([np.cos(angles), np.sin(angles), np.zeros(3)], axis=1)
    return mdapy.System(
        np.vstack([centre + [0.0, 0.0, height], centre + ring]),
        mdapy.Box(np.eye(3) * side),
        elements=["O", "H", "H", "H"],
    )


def test_a_relaxation_a_band_and_a_dimer():
    """The inversion of H3O+, a cell of the charge +1: the pyramid relaxed;
    the planar ion, relaxed in its plane, the saddle point between the
    pyramid and its mirror image; the nudged elastic band between the two,
    whose barrier is the energy of the planar ion above the pyramid; and the
    dimer from beside the saddle point back to it."""
    files = {"O": espresso.pseudo("O_std.upf"), "H": espresso.pseudo("H_std.upf")}
    dft = DFT(30 * HARTREE, kpoints=(1, 1, 1), smearing="fixed", functional="pbe_pw",
              tolerance=1e-8, charge=1, pseudopotentials=files)  # fmt: skip
    up = minimize(hydronium(0.3), dft, max_force=0.005)
    assert up.converged and dft.last["charge"] == 1.0 and dft.last["electrons"] == 8.0
    x = up.system["positions"]
    plane = x[1:, 2].mean()
    assert 0.2 < x[0, 2] - plane < 0.4
    flat = minimize(hydronium(0.0), dft, max_force=0.005)
    assert flat.converged
    height = flat.energy - up.energy
    assert 0.03 < height < 0.15
    mirrored = x.copy()
    mirrored[:, 2] = 2 * plane - x[:, 2]
    down = up.system.with_columns(positions=mirrored)
    band = neb(up.system, down, dft, images=3, max_force=0.01)
    assert band.converged and band.highest == 2
    assert band.barrier == pytest.approx(height, abs=2e-4)
    assert band.energies[-1] == pytest.approx(band.energies[0], abs=2e-4)
    assert np.all(np.diff(band.energies[:3]) > 0) and np.all(np.diff(band.energies[2:]) < 0)  # fmt: skip
    beside = flat.system["positions"].copy()
    beside[0, 2] += 0.03
    found = dimer(flat.system.with_columns(positions=beside), dft, mode=mirrored - x,
                  max_force=0.01)  # fmt: skip
    assert found.converged and found.curvature < 0
    assert found.energy - up.energy == pytest.approx(height, abs=1e-3)
