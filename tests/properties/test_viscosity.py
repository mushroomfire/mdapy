# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The Green-Kubo viscosity: stresses of known correlation, whose integral and
its scatter over many runs are known; stresses that do not relax; rotations of
the stress; the same samples correlated by LAMMPS, skipped where it is not
installed; and short runs of a liquid and of a crystal."""

import dataclasses
import math
import warnings

import numpy as np
import pytest

from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import LennardJones
from mdapy.errors import Cancelled, InvalidParameter
from mdapy.properties.transport import viscosity, viscosity_from_stress

STATE = dict(interval=0.02, volume=2000.0, temperature=500.0)
# mPa s of 1 GPa² ps in that volume at that temperature
SCALE = 2000e-30 * 1e18 * 1e-12 / (units.BOLTZMANN_SI * 500.0) * 1e3


def relaxing(rng, shape, count, parts, interval=0.02):
    """(*shape, count) Gaussian processes whose correlation is the sum of
    variance exp(-t / time) over the parts (variance, time)."""
    out = np.zeros((count, *shape))
    for variance, time in parts:
        decay = math.exp(-interval / time)
        value = math.sqrt(variance) * rng.normal(size=shape)
        noise = rng.normal(0, math.sqrt(variance * (1 - decay**2)), (count, *shape))
        for k in range(count):
            out[k] += value
            value = decay * value + noise[k]
    return np.moveaxis(out, 0, -1)


def liquid(rng, runs, count, shear, pressure=((0.01, 0.1),)):
    """(runs, count, 6) stresses of an isotropic liquid: five components of
    one correlation and a pressure about 2 GPa."""
    q = relaxing(rng, (runs, 5), count, shear)
    p = 2.0 + relaxing(rng, (runs,), count, pressure)
    xx = q[:, 3] - q[:, 4] / math.sqrt(3)
    yy = -q[:, 3] - q[:, 4] / math.sqrt(3)
    zz = 2 * q[:, 4] / math.sqrt(3)
    return np.stack([xx - p, yy - p, zz - p, q[:, 0], q[:, 1], q[:, 2]], axis=-1)


def test_a_liquid_of_known_viscosity():
    """Fast and slow relaxation as in a simple liquid. Over 60 runs, the mean
    is the integral, the deviations over the stated errors scatter as normal
    numbers do, and the integral at each lag and its error too."""
    fast, slow = (0.09, 0.05), (0.01, 0.5)
    shear = SCALE * (fast[0] * fast[1] + slow[0] * slow[1])
    bulk = SCALE * 0.01 * 0.1
    rng = np.random.default_rng(3)
    stresses = liquid(rng, 60, 20000, (fast, slow))
    results = [
        viscosity_from_stress(s, **STATE, constant_energy=True) for s in stresses
    ]
    for name, expected, bias in (("shear", shear, 0.02), ("bulk", bulk, 0.05)):
        values = np.array([getattr(r, name) for r in results])
        errors = np.array([getattr(r, f"{name}_error") for r in results])
        assert np.isfinite(values).all()
        assert values.mean() == pytest.approx(expected, rel=bias)
        ratio = values.std(ddof=1) / np.sqrt(np.mean(errors**2))
        assert 0.75 < ratio < 1.3
        assert np.mean(np.abs(values - expected) < 2 * errors) > 0.85
    first = results[0]
    # the time covers the slow part, and the value is the mean from it on
    assert 0.6 < first.shear_time < 5
    m = round(first.shear_time / 0.02)
    assert first.shear == pytest.approx(first.shear_running[m : 2 * m + 1].mean())
    # the integral at 0.4 ps, of the correlation itself, within its error
    at = np.array([(r.shear_running[20], r.shear_running_error[20]) for r in results])
    exact = SCALE * sum(v * t * (1 - math.exp(-0.4 / t)) for v, t in (fast, slow))
    # the trapezoid rule adds (interval / time)² / 12 of the fast part
    assert at[:, 0].mean() == pytest.approx(exact, rel=0.02)
    assert at[:, 0].std() == pytest.approx(np.sqrt(np.mean(at[:, 1] ** 2)), rel=0.35)
    # the 60 runs together
    whole = viscosity_from_stress(stresses, **STATE, constant_energy=True)
    assert whole.stress.shape == (60, 20000, 6)
    assert whole.shear_error < 0.02 * shear
    assert abs(whole.shear - shear) < 3 * whole.shear_error
    assert abs(whole.bulk - bulk) < 3 * whole.bulk_error
    assert whole.shear_correlation[0] == pytest.approx(0.1, rel=0.01)
    assert whole.bulk_correlation[0] == pytest.approx(0.01, rel=0.01)
    assert whole.times[-1] == pytest.approx(20000 / 5 / 2 * 0.02)
    assert "±" in repr(whole) and "bulk" in repr(whole)
    with pytest.raises(dataclasses.FrozenInstanceError):
        whole.shear = 0.0
    with pytest.raises(ValueError, match="read-only"):
        whole.shear_running[0] = 1.0


def test_the_components_do_not_depend_on_the_axes():
    """The stress seen from rotated axes has the same correlation, whatever
    the liquid is: the sum over the five components is an invariant."""
    rng = np.random.default_rng(0)
    # not isotropic: only one component fluctuates strongly
    stress = relaxing(rng, (6,), 4000, ((0.02, 0.1),)).T
    stress[:, 0] *= 5
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    pairs = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
    tensor = np.empty((len(stress), 3, 3))
    for k, (a, b) in enumerate(pairs):
        tensor[:, a, b] = tensor[:, b, a] = stress[:, k]
    turned = rotation @ tensor @ rotation.T
    turned = np.stack([turned[:, a, b] for a, b in pairs], axis=-1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = viscosity_from_stress(stress, **STATE, constant_energy=True)
        b = viscosity_from_stress(turned, **STATE, constant_energy=True)
    for name in ("shear_running", "shear_correlation", "bulk_running"):
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), rtol=1e-9)
    # by its definition: V / (10 kT) of the ten products of the traceless part
    traceless = tensor - np.trace(tensor, axis1=1, axis2=2)[:, None, None] / 3 * np.eye(
        3
    )
    lag = 7
    product = np.einsum("tab,tab->t", traceless[:-lag], traceless[lag:]).mean() / 10
    assert a.shear_correlation[lag] == pytest.approx(product, rel=1e-10)


@pytest.mark.parametrize(
    "shear",
    [((0.07, 0.05), (0.03, 2000.0)), ((0.09, 0.05), (0.01, 1e9))],
    ids=["supercooled", "glass"],
)
def test_a_stress_that_does_not_relax(shear):
    """A slow part that lasts longer than the runs: no number is given."""
    for seed in range(5):
        stress = liquid(np.random.default_rng(seed), 1, 10000, shear)[0]
        with pytest.warns(UserWarning, match="no shear viscosity"):
            result = viscosity_from_stress(stress, **STATE)
        assert math.isnan(result.shear) and math.isnan(result.shear_error)
        assert math.isnan(result.shear_time) and result.bulk is None
        assert "not converged" in repr(result) and "bulk" not in repr(result)
        assert math.isnan(result.diffusion_correction(20.0))
        assert np.isfinite(result.shear_running).all()


def test_a_motion_slower_than_half_a_block():
    """A slow part so weak that the integral seems flat: the means of the
    blocks tell of it."""
    rng = np.random.default_rng(5)
    stress = liquid(rng, 4, 5000, ((0.1, 0.05), (0.0004, 1e9)))
    with pytest.warns(UserWarning, match="whole blocks or runs"):
        result = viscosity_from_stress(stress, **STATE)
    assert math.isnan(result.shear)


def test_samples_too_far_apart():
    stress = liquid(np.random.default_rng(1), 1, 20000, ((0.1, 0.02),))
    with pytest.warns(UserWarning, match="more often"):
        result = viscosity_from_stress(stress, **STATE)
    assert result.shear > 0


def test_the_correction_of_the_diffusion():
    """Yeh and Hummer (2004) in SI units: 2.837297 kT / (6 pi eta L)."""
    stress = liquid(np.random.default_rng(1), 1, 20000, ((0.1, 0.1),))
    result = viscosity_from_stress(stress, **STATE)
    meters = (
        2.837297 * 1.380649e-23 * 500 / (6 * math.pi * result.shear * 1e-3 * 25e-10)
    )
    assert result.diffusion_correction(25.0) == pytest.approx(meters * 1e20 / 1e12)
    with pytest.raises(InvalidParameter, match="length"):
        result.diffusion_correction(0.0)


def test_errors():
    stress = np.random.default_rng(0).normal(size=(200, 6))
    for bad in (stress[:, :5], stress[:0], np.full((200, 6), np.nan), stress[0]):
        with pytest.raises(InvalidParameter, match="stress"):
            viscosity_from_stress(bad, **STATE)
    for name in STATE:
        with pytest.raises(InvalidParameter, match=name):
            viscosity_from_stress(stress, **{**STATE, name: 0.0})
    for blocks in (1, 2.5, True):
        with pytest.raises(InvalidParameter, match="blocks"):
            viscosity_from_stress(stress, **STATE, blocks=blocks)
    with pytest.raises(InvalidParameter, match="fewer than 10"):
        viscosity_from_stress(stress, **STATE, blocks=21)


EPSILON, SIGMA, MASS = 0.0104, 3.405, 39.948
TIME = SIGMA * math.sqrt(MASS * units.AMU_A2_PER_PS2_TO_EV / EPSILON)
# mPa s of one reduced unit of viscosity, and K of one of temperature
ETA = math.sqrt(MASS * units.AMU_A2_PER_PS2_TO_EV * EPSILON) / SIGMA**2
ETA *= units.EV_PER_A3_TO_GPA
KELVIN = EPSILON / units.BOLTZMANN


def argon(density, repeat=3):
    a = (4 / density) ** (1 / 3) * SIGMA
    crystal = build_crystal("fcc", a, elements="Ar", repeat=repeat)
    return crystal.with_columns(mass=np.full(len(crystal), MASS))


def molten(temperature, density):
    from mdapy.simulation import MolecularDynamics

    potential = LennardJones({"Ar": (EPSILON, SIGMA)}, 2.5 * SIGMA)
    with MolecularDynamics(argon(density), potential, timestep=0.002 * TIME) as md:
        md.velocities(8 * KELVIN, seed=1)
        md.run(1500, ensemble="nvt", temperature=4 * KELVIN)
        md.run(1500, ensemble="nvt", temperature=temperature * KELVIN)
        return md.system, potential


def quietly(*args, **options):
    """The viscosity of a run so short that it may have no plateau."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return viscosity(*args, **options)


def early(result):
    """The integral in the units of Lennard-Jones up to 0.3 of theirs, where 24
    runs of 108 atoms scatter by 0.13 around 1.84: the trajectories of so few
    atoms differ from one machine to the next."""
    return result.shear_running[np.searchsorted(result.times, 0.3 * TIME)] / ETA


def test_a_hot_dense_liquid():
    """The whole calculation on 108 atoms of a Lennard-Jones liquid at
    T* = 2 and density 0.8, where LAMMPS under slow shear (fix nvt/sllod, 864
    atoms, by hand) finds 1.87 ± 0.02, with the progress and the seed of each run."""
    system, potential = molten(2.0, 0.8)
    calls = []
    result = quietly(
        system,
        potential,
        2.0 * KELVIN,
        timestep=0.003 * TIME,
        equilibration=2000,
        production=6000,
        every=4,
        runs=2,
        seed=5,
        progress=lambda done, total: calls.append((done, total)),
    )
    assert calls[-1] == (16000, 16000)
    assert [c[0] for c in calls] == sorted(c[0] for c in calls)
    assert result.stress.shape == (2, 1501, 6)
    assert result.temperature == pytest.approx(2.0 * KELVIN, rel=0.1)
    assert result.volume == pytest.approx(system.box.volume)
    assert result.times[1] == pytest.approx(4 * 0.003 * TIME)
    assert abs(early(result) - 1.84) < 0.65
    assert result.bulk is not None
    # each run has velocities of its own
    assert np.abs(result.stress[0, 0] - result.stress[1, 0]).max() > 1e-3


def test_a_crystal_has_no_viscosity():
    potential = LennardJones({"Ar": (EPSILON, SIGMA)}, 2.5 * SIGMA)
    with pytest.warns(UserWarning, match="the atoms moved by only"):
        result = viscosity(
            argon(1.0),
            potential,
            0.4 * KELVIN,
            timestep=0.004 * TIME,
            equilibration=500,
            production=1000,
        )
    assert math.isnan(result.shear) and math.isnan(result.bulk)


def test_a_liquid_out_of_equilibrium():
    """A crystal that melts while the stress is recorded cools."""
    potential = LennardJones({"Ar": (EPSILON, SIGMA)}, 2.5 * SIGMA)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        viscosity(
            argon(0.8),
            potential,
            2.0 * KELVIN,
            timestep=0.002 * TIME,
            equilibration=20,
            production=500,
        )
    assert any("constant energy" in str(w.message) for w in caught)


def test_errors_of_the_run():
    from mdapy import CancelToken
    from mdapy.calculators import Calculator

    potential = LennardJones({"Ar": (EPSILON, SIGMA)}, 2.5 * SIGMA)
    system = argon(0.8)

    class NoVirial(Calculator):
        implemented = frozenset({"energy", "forces"})

        def compute(self, system, properties=()):
            raise AssertionError

    with pytest.raises(InvalidParameter, match="calculator"):
        viscosity(system, "lj", 100.0)
    with pytest.raises(InvalidParameter, match="virial"):
        viscosity(system, NoVirial(), 100.0)
    with pytest.raises(InvalidParameter, match="temperature"):
        viscosity(system, potential, 0.0)
    for name in ("equilibration", "production", "every", "runs", "blocks"):
        with pytest.raises(InvalidParameter, match=name):
            viscosity(system, potential, 100.0, **{name: 0})
    with pytest.raises(InvalidParameter, match="fewer than 10"):
        viscosity(system, potential, 100.0, production=100)
    slab = system.with_box(type(system.box)(system.box.matrix, pbc=(1, 1, 0)))
    with pytest.raises(InvalidParameter, match="periodic"):
        viscosity(slab, potential, 100.0)
    token = CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        viscosity(system, potential, 100.0, cancel=token)


def test_against_fix_ave_correlate_of_lammps(tmp_path):
    """The pressure tensor of a run in LAMMPS, correlated and integrated by
    LAMMPS as its examples of the viscosity do, at each lag; and the whole
    calculation in LAMMPS."""
    pytest.importorskip("lammps")
    from mdapy.calculators import LAMMPS
    from mdapy.simulation import MolecularDynamics

    system, _ = molten(2.0, 0.8)
    potential = LAMMPS(
        f"pair_style lj/cut {2.5 * SIGMA}\npair_coeff * * {EPSILON} {SIGMA}",
        elements=["Ar"],
    )
    every, lags, count = 4, 51, 500
    timestep = 0.003 * TIME
    samples, table = tmp_path / "samples.txt", tmp_path / "table.txt"
    with MolecularDynamics(system, potential, timestep=timestep) as md:
        md.command(
            "reset_timestep 0\n"
            "variable a equal pxy\nvariable b equal pxz\nvariable c equal pyz\n"
            "variable d equal (pxx-pyy)/2\n"
            "variable e equal (2*pzz-pxx-pyy)/sqrt(12)\n"
            "variable xx equal pxx\nvariable yy equal pyy\nvariable zz equal pzz\n"
            f"fix samples all ave/time {every} 1 {every} v_xx v_yy v_zz v_c v_b v_a "
            f'file {samples} format " %.17g"\n'
            f"fix ss all ave/correlate {every} {lags} {every * (count - 1)} "
            "v_a v_b v_c v_d v_e type auto ave running "
            f"file {table}"
        )
        md.run(every * (count - 1), ensemble="nve", thermo=every * (count - 1))
        integral = [
            float(md.lammps.numpy.extract_fix("ss", 0, 2, k, 2 + c))
            for c in range(5)
            for k in range(lags)
        ]
    pressure = np.loadtxt(samples)[:, 1:] * units.BAR_TO_GPA
    assert len(pressure) == count
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = viscosity_from_stress(
            pressure,
            interval=every * timestep,
            volume=system.box.volume,
            temperature=2.0 * KELVIN,
            blocks=4,
        )
    theirs = np.array(integral).reshape(5, lags).mean(axis=0) * units.BAR_TO_GPA**2
    np.testing.assert_allclose(found.shear_correlation[:lags], theirs, rtol=1e-9)
    factor = system.box.volume * 1e-30 * 1e18 * every * timestep * 1e-12 * 1e3
    factor /= units.BOLTZMANN_SI * 2.0 * KELVIN
    np.testing.assert_allclose(
        found.shear_running[lags - 1], np.trapezoid(theirs) * factor, rtol=1e-9
    )
    ours = quietly(
        system,
        potential,
        2.0 * KELVIN,
        timestep=timestep,
        equilibration=2000,
        production=6000,
        every=every,
    )
    assert abs(early(ours) - 1.84) < 0.9
