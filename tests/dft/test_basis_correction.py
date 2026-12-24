# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The Pulay stress of the plane waves: silicon at a low cutoff, its energies
at a fixed cutoff over nine volumes equal to those of pw.x 7.6 run live, whose
fit gives the pressure -dE/dV of energies at a fixed cutoff; the virial of a
fixed basis misses it by the Pulay stress, which the correction takes away;
the derivative given as a number does what its estimate does; nothing more
without the virial (its refused values in test_calculator_parameters.py). The
same of copper, norm-conserving and PAW, against its own energies, where the
energy curves with the cutoff; and on the processor the difference against
a known energy and a density taken to another grid against plane waves."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

import mdapy
from mdapy.calculators._dft import scf
from mdapy.calculators._dft.calculator import DFT as Calculator
from mdapy.errors import CalculationFailed

from dft import espresso, gpu

BOHR = 0.529177210903
HARTREE = 27.211386245988
GPA = 160.21766208
ENCUT = 250.0  # eV, well below what PseudoDojo's silicon wants: a large Pulay stress
SCALES = 1 + np.linspace(-0.02, 0.02, 9)
FRACTIONS = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])


def cell(scale):
    h = 5.431 / 2 * scale
    return np.array([[0, h, h], [h, 0, h], [h, h, 0]])


def silicon(scale):
    c = cell(scale)
    return mdapy.System(FRACTIONS @ c, mdapy.Box(c), elements=["Si", "Si"])


def dft(**options):
    from mdapy.calculators import DFT

    return DFT(ENCUT, kpoints=(6, 6, 6), smearing="fixed", functional="pbe_pw",
               tolerance=1e-9, symmetry=False,
               pseudopotentials={"Si": espresso.pseudo("Si_std.upf")}, **options)  # fmt: skip


def test_the_correction_gives_the_pressure_of_a_fixed_cutoff():
    _dft = gpu.device()
    file = espresso.pseudo("Si_std.upf")
    kpoints, weights = _dft.monkhorst_pack([6, 6, 6], [0.0, 0.0, 0.0], True)
    ours, theirs, volumes = [], [], []
    for scale in SCALES:
        system = silicon(scale)
        ours.append(dft().compute(system, ("energy", "forces")).energy)
        qe = espresso.run(cell(scale) / BOHR, FRACTIONS, ["Si", "Si"], {"Si": file},
                          ENCUT / HARTREE, kpoints, weights, conv_thr=1e-12)  # fmt: skip
        theirs.append(qe["energy"] * HARTREE)
        volumes.append(system.box.volume)
    ours, theirs, volumes = np.array(ours), np.array(theirs), np.array(volumes)
    print(
        f"\nmax |E - E_QE| = {np.abs(ours - theirs).max():.1e} eV over {len(SCALES)} volumes"
    )
    assert np.abs(ours - theirs).max() < 1e-5
    # -dE/dV at the middle volume, of a cubic through QE's energies
    fit = np.polyfit(volumes - volumes[4], theirs, 3)
    reference = -fit[2] * GPA
    plain = dft().compute(silicon(1.0), ("energy", "forces", "virial"))
    p_fixed = np.trace(plain.virial)
    corrected = dft(basis_correction=True)
    result = corrected.compute(silicon(1.0), ("energy", "forces", "virial"))
    p_corrected = np.trace(result.virial)
    p_fixed, p_corrected = (p / (3 * volumes[4]) * GPA for p in (p_fixed, p_corrected))
    derivative = corrected.last["basis_derivative"]
    print(f"P: -dE/dV {reference:.4f}, fixed basis {p_fixed:.4f}, corrected {p_corrected:.4f} GPa; "
          f"dE/dln(encut) {derivative:.4f} eV/atom")  # fmt: skip
    # the fixed basis misses a third of the pressure of a fixed cutoff, the
    # correction leaves a twentieth of that
    assert abs(p_fixed - reference) > 0.3
    assert abs(p_corrected - reference) < 0.08 * abs(p_fixed - reference)
    assert derivative < 0
    np.testing.assert_allclose(
        corrected.last["basis_correction"],
        -2 / 3 * derivative * 2 * np.eye(3),
        rtol=1e-12,
    )
    assert corrected.last["parameters"]["arguments"]["basis_correction"] is True
    # the derivative given as a number: the same virial, no more fields
    given = dft(basis_correction=derivative)
    again = given.compute(silicon(1.0), ("energy", "forces", "virial"))
    np.testing.assert_allclose(again.virial, result.virial, rtol=0, atol=1e-8)
    assert given.last["basis_derivative"] == derivative
    # without the virial nothing is added
    given.compute(silicon(1.0), ("energy", "forces"))
    assert "basis_derivative" not in given.last


@pytest.mark.parametrize(
    "file, encut, kpoints, sigma, bound",
    [
        ("Cu_std.upf", 1200.0, 4, 0.3, 0.05),
        ("sssp/Cu.paw.z_11.ld1.psl.v1.0.0-low.upf", 500.0, 10, 0.2, 0.1),
    ],
    ids=["norm-conserving", "paw"],
)
def test_copper(file, encut, kpoints, sigma, bound, monkeypatch):
    """The pressure of the field's own energies at a fixed cutoff, in GPa, where
    the energy curves with the cutoff: a one-sided difference of lower cutoffs
    is off by 0.8 and 0.55 GPa."""
    gpu.device()
    path = espresso.pseudo(file)

    def compute(scale, properties, **options):
        c = 3.63 / 2 * scale * (np.ones((3, 3)) - np.eye(3))
        system = mdapy.System(np.zeros((1, 3)), mdapy.Box(c), elements=["Cu"])
        calculator = Calculator(encut, kpoints=(kpoints,) * 3, smearing="gaussian",
                                sigma=sigma, functional="pbe_pw",
                                pseudopotentials={"Cu": path}, **options)  # fmt: skip
        return system.box.volume, calculator.compute(system, properties)

    energies = [compute(scale, ("energy",), tolerance=1e-9) for scale in SCALES]
    volumes = np.array([v for v, _ in energies])
    fit = np.polyfit(volumes - volumes[4], [r.energy for _, r in energies], 3)
    runs, run = [], scf.run

    def spied(*args, **kwargs):
        runs.append(run(*args, **kwargs))
        return runs[-1]

    monkeypatch.setattr(scf, "run", spied)
    # at the default tolerance
    volume, result = compute(1.0, ("energy", "forces", "virial"), basis_correction=True)
    pressure = np.trace(result.virial) / (3 * volume)
    field, upper, lower = runs
    steps = [len(r["energies"]) for r in runs]
    print(f"\nP {pressure * GPA:.3f}, -dE/dV {-fit[2] * GPA:.3f} GPa; steps {steps}; "
          f"grids {field['grid']} {upper['grid']}")  # fmt: skip
    assert abs(pressure + fit[2]) * GPA < bound
    # both on the grid of the higher cutoff, from the density of the field
    assert tuple(upper["grid"]) == tuple(lower["grid"])
    assert max(steps[1:]) < steps[0]


def test_the_difference_of_a_known_energy(monkeypatch):
    """Exact for an energy quadratic in ln(encut), off by h^2/6 of the third
    derivative otherwise; one grid, chosen by the higher cutoff."""
    third, calls = 0.0, []

    def run(cell, fractional, kinds, pseudos, cutoff, **options):
        x = math.log(cutoff * HARTREE / 300.0)
        assert options["density_cutoff"] == pytest.approx(44.0 * math.exp(x))
        calls.append((x, options["grid"], options["smooth_grid"]))
        # a density on the grid where one is given
        if options["grid"] is not None:
            assert options["start_density"].shape == options["grid"]
        energy = 5.0 - 0.3 * x + 0.8 * x**2 + third / 6 * x**3
        return dict(converged=converged, energy=energy, grid=[24, 24, 27],
                    smooth_grid=[20, 20, 24])  # fmt: skip

    monkeypatch.setattr(scf, "run", run)
    options = dict(density_cutoff=44.0, grid=None, smooth_grid=None, stress=True)

    def derivative():
        field = dict(density=np.ones((20, 20, 24)))
        return Calculator._DFT__basis_derivative(
            SimpleNamespace(encut=300.0), field, np.eye(3), None, None, None, options
        )

    converged = True
    assert derivative() == pytest.approx(-0.3 * HARTREE, rel=1e-10)
    (up, *first), (down, *second) = calls
    assert up == pytest.approx(-down) and up > 0
    assert first == [None, None] and second == [(24, 24, 27), (20, 20, 24)]
    third = -2.0
    assert derivative() == pytest.approx(
        (-0.3 + third * up**2 / 6) * HARTREE, rel=1e-10
    )
    assert options == dict(
        density_cutoff=44.0, grid=None, smooth_grid=None, stress=True
    )
    converged = False
    with pytest.raises(CalculationFailed, match="another cutoff"):
        derivative()


def test_a_density_on_another_grid():
    """Plane waves that both grids hold keep their values, those that only the
    finer holds go, the mean stays; with a leading axis for the spins."""

    def waves(grid, fine):
        x, y, z = np.meshgrid(*(np.arange(n) / n for n in grid), indexing="ij")
        t = 2 * np.pi
        out = 0.7 + np.cos(t * (2 * x - y + 3 * z)) - 0.4 * np.sin(t * (3 * x + 2 * y))
        return out + fine * np.cos(t * (5 * x + z))

    small, large = (8, 9, 10), (12, 10, 15)
    up = scf.resampled(np.stack([waves(small, 0), 2 * waves(small, 0)]), large)
    np.testing.assert_allclose(up[0], waves(large, 0), atol=1e-13)
    np.testing.assert_allclose(up[1], 2 * up[0], atol=1e-13)
    np.testing.assert_allclose(
        scf.resampled(waves(large, 0.5), small), waves(small, 0), atol=1e-13
    )
