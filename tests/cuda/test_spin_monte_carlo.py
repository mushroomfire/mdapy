# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The Monte Carlo of magnetic moments on the GPU: move by move the moments of the
processor, whose rules its tests show to be right, as long as rounding stays small; then
the averages. Skipped without the GPU part of MDAPY or a device."""

import numpy as np
import pytest

from mdapy import _core
from mdapy.build import build_crystal
from mdapy.calculators import SpinHamiltonian, _gpu
from mdapy.simulation.monte_carlo import _spins, spin_monte_carlo
from mdapy.units import BOLTZMANN

cuda = _gpu.module()
if cuda is None:
    pytest.skip("no GPU part of MDAPY", allow_module_level=True)
try:
    cuda.device_name()
except RuntimeError:
    pytest.skip("no CUDA device", allow_module_level=True)

from simulation import test_spin_monte_carlo as host  # noqa: E402

from calculators.test_spin_bonds import bonds, everything, two_kinds  # noqa: E402


def both(system, hamiltonian, groups=None):
    """The chains of the processor and of the GPU for the same moments."""
    terms = hamiltonian._spin_terms(system, None)
    parts = _spins._colored(system, terms, terms.sizes > 0)
    atoms = parts.pop("atoms")
    groups = np.zeros(len(system), dtype=np.int32) if groups is None else groups
    options = parts | {
        "groups": groups[atoms].astype(np.int32),
        "group_count": int(groups.max()) + 1,
        "seed": 11,
    }
    return _core.calculators.SpinChain(**options), cuda.SpinChain(**options)


def rows(seed=0):
    """A bcc crystal with a surface, so that the moments differ in their neighbors, some
    atoms without a moment."""
    crystal = build_crystal("bcc", 3.0, elements="Fe", repeat=(7, 6, 5))
    box = type(crystal.box)(crystal.box.matrix, pbc=(True, False, True))
    system = host.random_moments(crystal.with_box(box), seed)
    m = system["magmoms"].copy()
    m[::9] = 0.0
    return system.with_columns(magmoms=m)


CASES = {
    "exchange": lambda: (rows(), SpinHamiltonian((0.01, 0.1, 2.5), 3.2)),
    "axis": lambda: (
        rows(),
        SpinHamiltonian(
            (0.01, 0.1, 2.5), 3.2, anisotropy=0.01, axis=(1, 2, 0), field=(0, 0, 90)
        ),
    ),
    "tensors": lambda: (two_kinds(4), everything()),
    "dmi": lambda: (
        two_kinds(3),
        SpinHamiltonian(
            ([2.6, 2.9], [0.01, 0.02]), 3.2, dmi=(bonds()[0], bonds()[3], bonds()[1])
        ),
    ),
}


@pytest.mark.parametrize("name", CASES)
def test_the_moments_of_the_processor(name):
    system, hamiltonian = CASES[name]()
    groups = np.arange(len(system)) % 3
    cpu, gpu = both(system, hamiltonian, groups)
    beta = 1 / (BOLTZMANN * 400.0)
    np.testing.assert_allclose(gpu.measure(), cpu.measure(), rtol=1e-11, atol=1e-11)
    first = 0
    for sweeps, turns, width in ((1, 0, 1.0), (1, 2, 0.5), (4, 1, 2.0)):
        a = cpu.run(sweeps, first, beta, turns, width)
        b = gpu.run(sweeps, first, beta, turns, width)
        np.testing.assert_array_equal(a, b)
        first += sweeps
        np.testing.assert_allclose(gpu.spins, cpu.spins, rtol=0, atol=1e-9)
        np.testing.assert_allclose(gpu.measure(), cpu.measure(), rtol=1e-8, atol=1e-8)
    assert a[1].all() and a[0].all()


@pytest.mark.parametrize("name", CASES)
def test_the_held_moments_of_the_processor(name):
    system, hamiltonian = CASES[name]()
    cpu, gpu = both(system, hamiltonian)
    beta = 1 / (BOLTZMANN * 400.0)
    across = (system["magmoms"].sum(axis=0))[:2]
    first = 0
    for sweeps, width, rounds in ((1, 1.0, 1), (4, 0.3, 2)):
        a = cpu.hold(sweeps, first, beta, width, rounds)
        b = gpu.hold(sweeps, first, beta, width, rounds)
        np.testing.assert_array_equal(a, b)
        first += sweeps
        np.testing.assert_allclose(gpu.spins, cpu.spins, rtol=0, atol=1e-8)
        np.testing.assert_allclose(gpu.measure()[4:6], across, atol=1e-9)
    assert 0 < a[1] < a[0]


@pytest.mark.filterwarnings("ignore:at .* K the samples")
@pytest.mark.parametrize("direction", [None, (1, 0, 2)])
def test_a_run_repeats_and_its_energy_is_that_of_the_moments(direction):
    system = two_kinds(5)
    runs = [
        spin_monte_carlo(
            system,
            everything(device="cuda"),
            temperatures=[500.0, 100.0],
            sweeps=60,
            direction=direction,
        )
        for _ in range(2)
    ]
    assert runs[0].records.equals(runs[1].records)
    for end in runs[0].systems:
        energy = everything().compute(end).energy
        assert end.info["energy"] == pytest.approx(energy, rel=1e-11)


@pytest.mark.parametrize("h, k", host.CASES)
def test_a_moment_in_a_field_and_an_axis(h, k, monkeypatch):
    plain = host.alone

    def on_gpu(h, k):
        spins = plain(h, k)
        spins.device = "cuda"
        return spins

    monkeypatch.setattr(host, "alone", on_gpu)
    host.test_a_moment_in_a_field_and_an_axis(h, k)


def test_the_averages_of_the_processor():
    # near the critical point, with an axis and a DMI
    options = {"anisotropy": 0.002, "dmi": (3.0 * np.eye(3), 0.003 * np.eye(3))}
    system = host.cubic(10)
    found = []
    for device, seed in (("cpu", 1), ("cuda", 2)):
        spins = SpinHamiltonian(host.SHELL, 3.1, device=device, **options)
        run = spin_monte_carlo(
            system, spins, temperatures=340.0, sweeps=6000, blocks=12, seed=seed
        )
        found.append(run.averages.row(0, named=True))
    a, b = found
    for name in ("energy", "magnetization", "binder", "susceptibility"):
        host.near(a[name], np.hypot(a[f"{name}_error"], b[f"{name}_error"]), b[name])


def test_a_held_magnet_on_the_gpu():
    temperature, j = 300.0, 0.5 * BOLTZMANN * 300.0
    spins = SpinHamiltonian(([host.A], [j]), 3.1, device="cuda")
    options = {"temperatures": temperature, "sweeps": 20_000, "blocks": 20}
    free = spin_monte_carlo(host.cubic(4), spins, **options).averages
    held = spin_monte_carlo(host.cubic(4), spins, direction=(1, 1, 1), **options)
    a, b = free.row(0, named=True), held.averages.row(0, named=True)
    for name in ("energy", "magnetization"):
        host.near(b[name], np.hypot(a[f"{name}_error"], b[f"{name}_error"]), a[name])
