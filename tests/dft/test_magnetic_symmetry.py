# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Noncollinear spin and spin-orbit coupling with the symmetry of the magnetic
group on the GPU: runs on the irreducible k-points of the operations that
keep the moments (some joined with time reversal), the magnetization made
symmetric as an axial vector, against runs on the whole mesh without
symmetry: tetragonal iron with spin-orbit magnetized along z, x and [110],
gold without magnetism (time reversal as well), the triangle of chromium at
120 degrees breathing (forces) without spin-orbit; the energy, forces, strain
derivative, magnetization and moments. Through the calculator, the density
of states and the populations of the electronic structure of iron."""

import numpy as np
import pytest

from mdapy.calculators._dft import scf
from mdapy.calculators._dft.upf import read_upf

from dft import espresso, gpu
from dft.test_noncollinear import _moments, breathing, triangle

_dft = gpu.module()
if _dft.device_count() == 0:
    pytest.skip("no GPU", allow_module_level=True)

BOHR = 0.529177210903
HARTREE = 27.211386245988
TIGHT = dict(
    energy_tolerance=1e-12, density_tolerance=1e-13, beta=0.3, max_iterations=300
)


def tetragonal():
    """Body-centred tetragonal iron, c/a 1.1, its primitive cell (bohr)."""
    a = 2.83 / BOHR
    bcc = 0.5 * a * np.array([[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]])
    return bcc @ np.diag([1.0, 1.0, 1.1])


def with_and_without(*args, **options):
    """The run with symmetry and the run on the whole mesh without."""
    a, b = (scf.run(*args, symmetry=s, **options) for s in (True, False))
    assert a["converged"] and b["converged"]
    assert a["operations"] > 1 and b["operations"] == 1
    assert len(a["kpoints"]) < len(b["kpoints"])
    return a, b


@pytest.mark.parametrize("axis", [(0, 0, 1), (1, 0, 0), (1, 1, 0)])
def test_iron_with_spin_orbit(axis):
    gpu.device()
    pp = read_upf(espresso.pseudo("pd-fr/Fe-sp_r.upf"))
    m = 2.5 * np.array([axis], dtype=float) / np.linalg.norm(axis)
    a, b = with_and_without(tetragonal(), np.zeros((1, 3)), [0], [pp], 18.0, kgrid=(4, 4, 4),
                            smearing="gaussian", sigma=0.01, spin_orbit=True, functional="lda_pw",
                            magmoms=m, stress=True, **TIGHT)  # fmt: skip
    print(f"\nFe along {axis}: {a['operations']} operations, {len(a['kpoints'])} of "
          f"{len(b['kpoints'])} k-points, E {a['energy'] - b['energy']:.1e} Ha, M "
          f"{np.abs(a['magnetization'] - b['magnetization']).max():.1e}, strain derivative "
          f"{np.abs(a['strain_derivative'] - b['strain_derivative']).max():.1e}")  # fmt: skip
    assert a["energy"] == pytest.approx(b["energy"], abs=1e-9)
    np.testing.assert_allclose(a["magnetization"], b["magnetization"], atol=1e-6)
    np.testing.assert_allclose(
        a["strain_derivative"], b["strain_derivative"], atol=1e-7
    )
    # the magnetization of the cell keeps its direction
    unit = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    assert np.linalg.norm(np.cross(a["magnetization"], unit)) < 1e-10


def test_gold_without_magnetism():
    """Spin-orbit without magnetization: every operation of the crystal and
    time reversal reduce the k-points."""
    gpu.device()
    pp = read_upf(espresso.pseudo("pd-fr/Au-sp_r.upf"))
    a0 = 4.08 / BOHR
    cell = 0.5 * a0 * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    a, b = with_and_without(cell, np.zeros((1, 3)), [0], [pp], 15.0, kgrid=(4, 4, 4),
                            smearing="gaussian", sigma=0.01, spin_orbit=True, stress=True,
                            **TIGHT)  # fmt: skip
    print(f"\nAu: {a['operations']} operations, {len(a['kpoints'])} of {len(b['kpoints'])} "
          f"k-points, E {a['energy'] - b['energy']:.1e} Ha")  # fmt: skip
    assert a["operations"] == 48 and len(a["kpoints"]) == 8
    assert a["energy"] == pytest.approx(b["energy"], abs=1e-10)
    np.testing.assert_allclose(
        a["strain_derivative"], b["strain_derivative"], atol=1e-8
    )
    np.testing.assert_allclose(a["magnetization"], 0.0, atol=1e-12)


def angles(moments):
    """The angles between the moments of the three atoms, degrees."""
    unit = moments / np.linalg.norm(moments, axis=1)[:, None]
    return np.degrees(np.arccos([unit[i] @ unit[(i + 1) % 3] for i in range(3)]))


def test_the_breathing_triangle():
    """Moments at 120 degrees without spin-orbit, the triangle breathing: the
    operations turn the moments together with the atoms, the forces stay.
    The field with symmetry holds the moments at 120 degrees and in the plane;
    the field without stops with them a little off that state, along the soft
    modes of their angles, where the energy moves by the square of the offset
    and the forces and the strain derivative by the offset itself."""
    gpu.device()
    pp = read_upf(espresso.pseudo("Cr_std.upf"))
    cell, x, m = triangle()
    x = x + 0.05 * breathing(cell) @ np.linalg.inv(cell)
    a, b = with_and_without(cell, x, [0, 0, 0], [pp], 25.0, kgrid=(3, 3, 2), smearing="gaussian",
                            sigma=0.02, magmoms=m, functional="lda_pw", stress=True,
                            **TIGHT)  # fmt: skip
    ma, mb = _moments(a, cell, x), _moments(b, cell, x)
    off = np.abs(angles(mb) - 120.0).max()
    print(f"\nCr3: {a['operations']} operations, {len(a['kpoints'])} of {len(b['kpoints'])} "
          f"k-points, E {a['energy'] - b['energy']:.1e} Ha, forces "
          f"{np.abs(a['forces'] - b['forces']).max():.1e} of {np.abs(b['forces']).max():.1e}, "
          f"moments {np.abs(ma - mb).max():.1e}, strain derivative "
          f"{np.abs(a['strain_derivative'] - b['strain_derivative']).max():.1e}; angles off 120: "
          f"{np.abs(angles(ma) - 120.0).max():.1e} and {off:.1e} degrees, out of the plane "
          f"{np.abs(ma[:, 2]).max():.1e} and {np.abs(mb[:, 2]).max():.1e}")  # fmt: skip
    np.testing.assert_allclose(angles(ma), 120.0, atol=1e-9)
    np.testing.assert_allclose(ma[:, 2], 0.0, atol=1e-12)
    assert np.abs(b["forces"]).max() > 1e-4
    assert a["energy"] == pytest.approx(b["energy"], abs=1e-9)
    np.testing.assert_allclose(a["forces"], b["forces"], atol=1e-7)
    np.testing.assert_allclose(
        a["strain_derivative"], b["strain_derivative"], atol=3e-6
    )
    np.testing.assert_allclose(ma, mb, atol=1e-5)


THETA, PHI = np.radians(40.0), np.radians(30.0)
TILTED = 2.5 * np.array(
    [np.sin(THETA) * np.cos(PHI), np.sin(THETA) * np.sin(PHI), np.cos(THETA)]
)


@pytest.mark.parametrize(
    "case",
    [
        ("spin-orbit along x", "pd-fr/Fe-sp_r.upf", True, (2.5, 0.0, 0.0)),
        # a number with spin-orbit coupling stands along z
        ("spin-orbit along z as a number", "pd-fr/Fe-sp_r.upf", True, 2.5),
        ("noncollinear tilted", "Fe_std.upf", False, tuple(TILTED)),
    ],
    ids=lambda c: c[0],
)
def test_the_electronic_structure_of_iron(case):
    """The calculator with symmetry and without: the density of states of
    the magnetic group's stars and the populations of the whole mesh (with
    vector moments of scalar-relativistic spinors)."""
    import mdapy
    from mdapy.calculators import DFT
    from mdapy.properties.electronic import electronic_structure

    gpu.device()
    _, file, spin_orbit, moment = case
    cell = tetragonal() * BOHR
    system = mdapy.System(np.zeros((1, 3)), mdapy.Box(cell), elements=["Fe"])
    options = dict(kpoints=(4, 4, 4), smearing="gaussian", sigma=0.01 * HARTREE,
                   functional="lda_pw", tolerance=1e-11, mixing=0.3, spin_orbit=spin_orbit,
                   magmoms={"Fe": moment}, pseudopotentials={"Fe": espresso.pseudo(file)})  # fmt: skip
    fields = [DFT(18 * HARTREE, symmetry=s, **options) for s in (True, False)]
    a, b = (electronic_structure(system, dft) for dft in fields)
    da, db = a.dos(mesh=6), b.dos(mesh=6)
    print(f"\n{case[0]}: dos {np.abs(da.dos - db.dos).max():.1e} of {db.dos.max():.1f}")
    np.testing.assert_allclose(da.dos, db.dos, atol=1e-5 * db.dos.max())
    pa, pb = a.populations(), b.populations()
    np.testing.assert_allclose(pa.populations, pb.populations, atol=1e-6)
    if spin_orbit:
        assert pa.moments is None and pb.moments is None
    else:
        np.testing.assert_allclose(pa.moments, pb.moments, atol=1e-6)
        total = pa.moments.sum(axis=0)
        assert np.linalg.norm(np.cross(total, TILTED)) < 1e-4 * np.linalg.norm(total)
