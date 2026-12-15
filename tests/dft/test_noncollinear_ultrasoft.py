# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Noncollinear spin with ultrasoft and PAW pseudopotentials on the GPU: the
occupations of the projectors in four sets (n and the three components of the
magnetization), the strengths of each spinor block from the potential and the
field over the augmentation charges, and with PAW the one-center terms of the
four sets. Without spin-orbit, moments tilted together give the collinear
energy, forces, stress, levels and magnetization, from the collinear field
turned onto their axis (ultrasoft and PAW iron of pslibrary, two atoms, one
moved, PBE). Against Quantum ESPRESSO run live with
noncolin: three atoms on a triangular lattice with moments at 120 degrees,
breathing (forces), ultrasoft chromium of GBRV and PAW iron, with LDA. The
symmetry of the magnetic group gives what the whole mesh gives; the strain
derivative agrees with differences of the energy."""

import numpy as np
import pytest

from mdapy.calculators._dft import scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
TIGHT = dict(energy_tolerance=1e-11, density_tolerance=1e-12, functional="pbe_pw")
THETA, PHI = np.radians(40.0), np.radians(30.0)
AXIS = np.array(
    [np.sin(THETA) * np.cos(PHI), np.sin(THETA) * np.sin(PHI), np.cos(THETA)]
)
IRON = {
    "ultrasoft": "pslibrary/Fe.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "paw": "pslibrary/Fe.pbe-spn-kjpaw_psl.1.0.0.UPF",
}


def iron_pair():
    """Two atoms of bcc iron in the cubic cell, one moved off its site."""
    a = 2.87 / BOHR
    return np.eye(3) * a, np.array([[0.0, 0.0, 0.0], [0.51, 0.5, 0.5]])


def kmesh(n):
    k = np.stack(np.meshgrid(*[np.arange(n) / n] * 3, indexing="ij"), -1).reshape(-1, 3)
    return k, np.full(len(k), 1.0 / len(k))


@pytest.mark.parametrize("kind", ["ultrasoft", "paw"])
def test_tilted_moments_are_collinear(kind):
    pp = read_upf(espresso.pseudo(IRON[kind]))
    cell, x = iron_pair()
    k, w = kmesh(3)
    # without symmetry, as the tilted moments break it; the random part of the
    # first collinear bands breaks the symmetry of the first density, which
    # this cell then loses slowly (about 120 steps instead of 30)
    o = dict(kinds=[0, 0], pseudos=[pp], cutoff=15.0, kpoints=k, weights=w, smearing="gaussian", sigma=0.01,
             density_cutoff=120.0, symmetry=False, max_iterations=250, **TIGHT)  # fmt: skip
    col = scf.run(cell, x, magmoms=[2.5, 2.5], **o)
    # the tilted field from the collinear one turned onto the axis (n, m) and,
    # with PAW, its occupations likewise: from the free atoms the tilted cell,
    # which loses the symmetry of its first density as slowly, stays at a
    # residual of some 1e-12 to 1e-11 for a hundred steps and more, about the
    # density tolerance here (the starts of noncollinear fields from the free
    # atoms are those against QE below)
    up, down = col["density"]
    start = dict(
        start_density=np.concatenate(
            [[up + down], (up - down)[None] * AXIS[:, None, None, None]]
        )
    )
    if kind == "paw":
        b_up, b_down = col["becsum"]
        start["start_becsum"] = np.concatenate(
            [[b_up + b_down], (b_up - b_down)[None] * AXIS[:, None]]
        )
    tilted = scf.run(cell, x, magmoms=[2.5 * AXIS, 2.5 * AXIS], **start, **o)
    assert col["converged"] and tilted["converged"]
    m = tilted["magnetization"]
    print(f"\nFe {kind}: E {tilted['energy'] - col['energy']:.1e} Ha, |M| {np.linalg.norm(m) - col['magnetization']:.1e}, "
          f"forces {np.abs(tilted['forces'] - col['forces']).max():.1e} of {np.abs(col['forces']).max():.1e}, "
          f"strain {np.abs(tilted['strain_derivative'] - col['strain_derivative']).max():.1e}, "
          f"steps {len(col['energies'])} and {len(tilted['energies'])}")  # fmt: skip
    assert np.abs(col["forces"]).max() > 1e-3
    assert tilted["energy"] == pytest.approx(col["energy"], abs=1e-9)
    assert np.linalg.norm(m) == pytest.approx(col["magnetization"], abs=1e-5)
    assert np.cross(m, AXIS) == pytest.approx(np.zeros(3), abs=1e-5)
    assert tilted["absolute_magnetization"] == pytest.approx(
        col["absolute_magnetization"], abs=1e-5
    )
    np.testing.assert_allclose(tilted["forces"], col["forces"], atol=5e-7)
    # the strain derivative of 9.5 hartree to its convergence at these
    # tolerances: on a GH200 the collinear field stops 3.8e-7 or 1.7e-6 from
    # its value at a density tolerance of 1e-16 with the rounding of the
    # random part of its first bands on the host or on the device, the
    # tilted one 5.7e-7 from it; tilted against collinear 1.0e-6 and 2.3e-6
    np.testing.assert_allclose(
        tilted["strain_derivative"], col["strain_derivative"], atol=5e-6
    )
    up_down = np.sort(
        np.concatenate([col["eigenvalues"][0], col["eigenvalues"][1]], axis=1), axis=1
    )
    occupied = int(
        np.sum(col["occupations"][0, 0] > 1e-6)
        + np.sum(col["occupations"][1, 0] > 1e-6)
    )
    np.testing.assert_allclose(
        tilted["eigenvalues"][:, :occupied], up_down[:, :occupied], atol=1e-7
    )


@pytest.mark.parametrize("kind", ["ultrasoft", "paw"])
def test_mixed_precision(kind):
    """The first steps in single precision, D on spinors rounded too: the
    energy and strain derivative of double precision. One atom: the rounding
    of single precision turns two moments a little apart, an angle the field
    relaxes only slowly without spin-orbit (as one started 1e-4 rad apart)."""
    pp = read_upf(espresso.pseudo(IRON[kind]))
    b = 2.87 / 2 / BOHR
    cell = np.array([[-b, b, b], [b, -b, b], [b, b, -b]])
    k, w = kmesh(3)
    o = dict(kinds=[0], pseudos=[pp], cutoff=15.0, kpoints=k, weights=w, smearing="gaussian", sigma=0.01,
             density_cutoff=120.0, symmetry=False, magmoms=[2.5 * AXIS], functional="pbe_pw",
             energy_tolerance=1e-13, density_tolerance=1e-15)  # fmt: skip
    # converged tightly: the strain derivative is first order in the residual
    double = scf.run(cell, np.zeros((1, 3)), **o)
    mixed = scf.run(cell, np.zeros((1, 3)), precision="mixed", **o)
    print(f"\nmixed {kind}: E {mixed['energy'] - double['energy']:.1e} Ha, strain derivative "
          f"{np.abs(mixed['strain_derivative'] - double['strain_derivative']).max():.1e}, steps "
          f"{len(double['energies'])} and {len(mixed['energies'])}, single {sum(mixed['single'])}")  # fmt: skip
    assert double["converged"] and mixed["converged"]
    assert 0 < sum(mixed["single"]) and mixed["single"][-1] == 0
    assert mixed["energy"] == pytest.approx(double["energy"], abs=1e-10)
    np.testing.assert_allclose(
        mixed["strain_derivative"], double["strain_derivative"], atol=1e-8
    )


def triangle():
    """Three Cr on a triangular lattice 3.2 A apart, a sqrt(3) x sqrt(3) cell,
    moments of 3 Bohr magnetons at 0, 120 and 240 degrees in the plane, the
    triangle breathing along its C3 axes (forces)."""
    d, c = 3.2 / BOHR, 3.0 / BOHR
    s3 = np.sqrt(3.0)
    cell = np.array([[s3 * d, 0, 0], [s3 * d / 2, 1.5 * d, 0], [0, 0, c]])
    x = np.array([[0, 0, 0], [1 / 3, 1 / 3, 0], [2 / 3, 2 / 3, 0]])
    a, b, e = (
        np.array(p) @ cell for p in ([0, 0, 0], [1 / 3, 1 / 3, 0], [-1 / 3, 2 / 3, 0])
    )
    u = (a + b + e) / 3 - np.array([a, b, e])
    x = x + 0.05 * (u / np.linalg.norm(u, axis=1)[:, None]) @ np.linalg.inv(cell)
    m = 3.0 * np.array([[np.cos(t), np.sin(t), 0.0] for t in np.radians([0, 120, 240])])
    return cell, x, m


CHROMIUM = "sssp/cr_pbe_v1.5.uspp.F.UPF"


@pytest.mark.parametrize("kind", ["ultrasoft", "paw"])
def test_the_triangle_against_pw(kind):
    """Ultrasoft chromium of GBRV, PAW iron of pslibrary (3.1 Bohr magnetons
    each), LDA."""
    element, name = ("Cr", CHROMIUM) if kind == "ultrasoft" else ("Fe", IRON["paw"])
    file = espresso.pseudo(name)
    pp = read_upf(file)
    cell, x, m = triangle()
    # 2 x 2 x 1 k-points at 15 hartree: pw.x takes minutes, not hours
    k = np.array([[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0.5, 0.5, 0]], dtype=float)
    w = np.full(4, 0.25)
    cutoff, dual = 15.0, 8.0
    qe = espresso.run(cell, x, [element] * 3, {element: file}, cutoff, k, w, "gaussian", 0.02, conv_thr=1e-11,
                      magmoms=m, beta=0.3, maxstep=200, threads=12,
                      extra=f", input_dft = 'sla+pw', ecutrho = {2 * dual * cutoff:.10f}")  # fmt: skip
    r = scf.run(cell, x, [0, 0, 0], [pp], cutoff, kpoints=k, weights=w, smearing="gaussian", sigma=0.02,
                magmoms=m, functional="lda_pw", grid=qe["grid"], smooth_grid=qe["smooth_grid"],
                density_cutoff=dual * cutoff, beta=0.3, max_iterations=200, symmetry=False,
                energy_tolerance=1e-13, density_tolerance=1e-14)  # fmt: skip
    assert r["converged"]
    stress = -r["strain_derivative"] / abs(np.linalg.det(cell))
    width = qe["eigenvalues"].shape[-1]
    held = r["occupations"][:, :width] > 1e-3
    levels = np.abs(r["eigenvalues"][:, :width] - np.sort(qe["eigenvalues"], axis=1))[
        held
    ].max()
    print(f"\n{element}3 {kind} at 120: E - QE {r['energy'] - qe['energy']:.1e} Ha, forces "
          f"{np.abs(r['forces'] - qe['forces']).max():.1e} of {np.abs(qe['forces']).max():.1e}, stress "
          f"{np.abs(stress - qe['stress']).max():.1e}, abs {r['absolute_magnetization']:.6f} "
          f"QE {qe['absolute_magnetization']:.6f}, M {np.linalg.norm(r['magnetization']):.1e}, "
          f"occupied levels {levels:.1e}, E1 {r.get('onecenter', 0.0) - (qe.get('onecenter') or 0.0):.1e}")  # fmt: skip
    assert r["energy"] == pytest.approx(qe["energy"], abs=1e-7)
    # pw.x lets the angles drift a little (its net magnetization 6e-4 of iron,
    # 2e-3 of chromium), by a different amount from run to run: the forces, the
    # stress and the levels by that much more. The net magnetization is a soft
    # mode the steps relax last, so ours is held to tighter tolerances (iron
    # 1.3e-4 at a density tolerance of 1e-12, 1.4e-5 at 1e-14). The levels of
    # chromium against three runs of pw.x on an RTX A2000: 5.6e-6, 7.2e-6, and
    # 1.07e-5 with the other tests running beside it
    np.testing.assert_allclose(r["forces"], qe["forces"], atol=1e-6)
    np.testing.assert_allclose(stress, qe["stress"], atol=1e-7)
    assert r["absolute_magnetization"] == pytest.approx(
        qe["absolute_magnetization"], abs=1e-4
    )
    assert levels < 2e-5
    assert np.linalg.norm(r["magnetization"]) < 1e-4
    if kind == "paw":  # E^1 of the input occupations, first order in their residual
        assert r["onecenter"] == pytest.approx(qe["onecenter"], abs=1e-5)


@pytest.mark.parametrize("kind", ["ultrasoft", "paw"])
def test_the_triangle_converges_in_pbe(kind):
    """The triangle of test_the_triangle_against_pw with PBE: the gradient
    correction of the multi-collinear approach, on the grid and in the
    one-center terms of PAW, is smooth where m vanishes between the atoms,
    and the field converges; with the gradients of (n +- |m|) / 2 it
    converged neither in pw.x nor in MDAPY."""
    from dft.test_noncollinear import _moments

    element, name = ("Cr", CHROMIUM) if kind == "ultrasoft" else ("Fe", IRON["paw"])
    pp = read_upf(espresso.pseudo(name))
    cell, x, m = triangle()
    k = np.array([[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0.5, 0.5, 0]], dtype=float)
    r = scf.run(cell, x, [0, 0, 0], [pp], 15.0, kpoints=k, weights=np.full(4, 0.25), smearing="gaussian",
                sigma=0.02, magmoms=m, functional="pbe_pw", density_cutoff=120.0, beta=0.3, max_iterations=200,
                symmetry=False, energy_tolerance=1e-12, density_tolerance=1e-13)  # fmt: skip
    moments = _moments(r, cell, x)
    print(f"\n{element}3 {kind} at 120 in PBE: {len(r['energies'])} steps, angles {angles(moments)}, "
          f"|M| {np.linalg.norm(moments, axis=1)}")  # fmt: skip
    assert r["converged"]
    np.testing.assert_allclose(angles(moments), 120.0, atol=0.1)


def angles(moments):
    """The angles between the moments of the three atoms, degrees."""
    unit = moments / np.linalg.norm(moments, axis=1)[:, None]
    return np.degrees(np.arccos([unit[i] @ unit[(i + 1) % 3] for i in range(3)]))


def test_the_triangle_with_symmetry():
    """The operations of the magnetic group turn the occupations of the
    projectors of each atom, their magnetization an axial vector, into those
    of the atom they move it to: the irreducible k-points give the whole
    mesh's field."""
    from dft.test_noncollinear import _moments

    pp = read_upf(espresso.pseudo(CHROMIUM))
    cell, x, m = triangle()
    o = dict(kinds=[0, 0, 0], pseudos=[pp], cutoff=15.0, kgrid=(3, 3, 2), smearing="gaussian", sigma=0.02,
             magmoms=m, functional="lda_pw", density_cutoff=120.0, beta=0.3, max_iterations=300,
             energy_tolerance=1e-12, density_tolerance=1e-13)  # fmt: skip
    a, b = (scf.run(cell, x, symmetry=s, **o) for s in (True, False))
    assert a["converged"] and b["converged"]
    assert a["operations"] > 1 and b["operations"] == 1
    ma, mb = _moments(a, cell, x), _moments(b, cell, x)
    print(f"\nCr3 US: {a['operations']} operations, {len(a['kpoints'])} of {len(b['kpoints'])} k-points, "
          f"E {a['energy'] - b['energy']:.1e} Ha, forces {np.abs(a['forces'] - b['forces']).max():.1e} "
          f"of {np.abs(b['forces']).max():.1e}, strain derivative "
          f"{np.abs(a['strain_derivative'] - b['strain_derivative']).max():.1e}, moments "
          f"{np.abs(ma - mb).max():.1e}, angles off 120 {np.abs(angles(ma) - 120.0).max():.1e} and "
          f"{np.abs(angles(mb) - 120.0).max():.1e}")  # fmt: skip
    assert len(a["kpoints"]) < len(b["kpoints"])
    np.testing.assert_allclose(angles(ma), 120.0, atol=1e-9)
    np.testing.assert_allclose(ma[:, 2], 0.0, atol=1e-12)
    assert a["energy"] == pytest.approx(b["energy"], abs=1e-9)
    np.testing.assert_allclose(a["forces"], b["forces"], atol=1e-7)
    # the field without symmetry stops a little off 120 degrees along the soft
    # modes of the angles (test_magnetic_symmetry)
    np.testing.assert_allclose(
        a["strain_derivative"], b["strain_derivative"], atol=3e-6
    )
    np.testing.assert_allclose(ma, mb, atol=1e-5)


def test_stress_against_differences():
    pp = read_upf(espresso.pseudo(CHROMIUM))
    cell, x, m = triangle()
    k, w = kmesh(2)
    options = dict(kinds=[0, 0, 0], pseudos=[pp], cutoff=15.0, kpoints=k, weights=w, smearing="gaussian",
                   sigma=0.02, magmoms=m, functional="lda_pw", density_cutoff=120.0, beta=0.3,
                   max_iterations=200, energy_tolerance=1e-12, density_tolerance=1e-13)  # fmt: skip
    # the strain derivative is of first order in the residual of the field:
    # at a density tolerance of 1e-13 it is 3e-6 off, at 1e-16 2e-7
    r = scf.run(
        cell, x, **dict(options, energy_tolerance=1e-14, density_tolerance=1e-16)
    )
    assert r["converged"]
    for e in (np.diag([1.0, 1.0, 0.0]), np.diag([0.0, 0.0, 1.0])):
        energies = []
        for s in (1, -1):
            q = scf.run(cell @ (np.eye(3) + s * 0.5e-4 * e), x, **options, grid=r["grid"],
                        smooth_grid=r["smooth_grid"], stress=False, basis_cell=cell)  # fmt: skip
            assert q["converged"]
            energies.append(q["energy"])
        fd = (energies[0] - energies[1]) / 1e-4
        exact = float(np.sum(r["strain_derivative"] * e))
        print(f"dE/de {np.diag(e)}: {exact:.8f}, differences {fd:.8f}")
        assert exact == pytest.approx(fd, abs=5e-7)
