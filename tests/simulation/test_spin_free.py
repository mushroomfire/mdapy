# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The magnetic moments moved all together, and their sizes changed by a
bath, against what is known of them: the distribution of the size of a moment
in a well, m² exp(-E / k T), alone and in a lattice that moves; the limit of
a stiff well, the moments of fixed sizes; the sizes and the energy that the
turn keeps without a bath; the turn of the sweeps, which it nears as the
square of the time step; a calculator that gives only the fields of its
moments; the pressure of a barostat; and what is recorded and refused."""

import math
import warnings

import numpy as np
import pytest

import mdapy.simulation._spins as spins_module
from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import LAMMPS, Morse, Overlay, SpinHamiltonian
from mdapy.calculators._base import MFORCES, PROPERTIES, Calculator
from mdapy.errors import InvalidParameter, MissingProperty
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Hold, Langevin, SpinLangevin

A, B, D, CUTOFF = 0.01363, 0.2171, 1.841, 3.5
MORSE = Morse({"Fe": (0.4174, 1.3885, 2.845)}, 4.5)
HBAR = units.PLANCK / (2.0 * math.pi)
KB = units.BOLTZMANN
MU_B = units.BOHR_MAGNETON
# a well of the size of a moment with its minimum at 2.2 Bohr magnetons and
# the curvature 0.3 eV there
WELL = (-0.075, 0.075 / (2 * 2.2**2))


def iron(seed=0, repeat=4, moment=2.2, tilt=0.6, spread=0.0, speed=0.0, sizes=0.0):
    rng = np.random.default_rng(seed)
    crystal = build_crystal("bcc", 2.8665, elements="Fe", repeat=(repeat,) * 3)
    n = len(crystal)
    e = np.tile([0.0, 0.0, 1.0], (n, 1)) + tilt * rng.normal(size=(n, 3))
    e /= np.linalg.norm(e, axis=1)[:, None]
    columns = {"magmoms": moment * e * (1.0 + sizes * rng.normal(size=(n, 1)))}
    if spread:
        columns["positions"] = crystal["positions"] + spread * rng.normal(size=(n, 3))
    if speed:
        columns["velocities"] = speed * rng.normal(size=(n, 3))
    return crystal.with_columns(**columns)


def apart(side, moment=2.2):
    """Atoms too far from each other to interact, with the same moment."""
    crystal = build_crystal("sc", 6.0, elements="Fe", repeat=(side,) * 3)
    return crystal.with_columns(magmoms=np.tile([0.0, 0.0, moment], (len(crystal), 1)))


def held(system):
    return Hold(np.ones(len(system), dtype=bool))


def well_averages(well, field, temperature):
    """<m>, <m cos> and the distribution of the size of a moment in a well
    and a field (eV per Bohr magneton) along z, m² exp(-E / k T), by sums."""
    r = np.linspace(1e-6, 6.0, 3001)[:, None]
    c = np.linspace(-1.0, 1.0, 1001)[None, :]
    energy = well[0] * r**2 + well[1] * r**4 - field * r * c
    p = r**2 * np.exp(-(energy - energy.min()) / (KB * temperature))
    p /= p.sum()
    return (r * p).sum(), (r * c * p).sum(), r[:, 0], np.cumsum(p.sum(axis=1))


class Hidden(Calculator):
    """A calculator that gives the fields of its moments and nothing of how
    it computes them: the SpinHamiltonian inside it."""

    implemented = PROPERTIES | {MFORCES}
    _takes_wider_lists = True

    def __init__(self, inner):
        self.inner = inner
        self.cutoff = inner.cutoff
        self.calls = 0

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        self.calls += 1
        wanted = [p for p in properties if p in self.inner.implemented]
        return self.inner.compute(system, wanted, neighbors=neighbors)


@pytest.mark.parametrize(
    "damping, precession", [(0.0, True), (0.1, True), (0.0, False)]
)
def test_the_sizes_of_moments_in_a_well_and_a_field(damping, precession):
    # m² exp(-E / k T): the weight of the volume d³m, with no term for it;
    # with the precession of the moments and with the bath alone
    temperature, field = 1000.0, 0.02
    system = apart(10)
    spin = SpinHamiltonian(
        (0.0, 0.0, 1.0), 3.0, landau=WELL, field=(0.0, 0.0, field / MU_B)
    )
    md = MolecularDynamics(system, spin, timestep=2e-3)
    bath = SpinLangevin(
        temperature, damping, longitudinal=600.0, precession=precession, seed=3
    )
    md.run(300, controls=[held(system), bath])
    sizes = []
    for part in range(6):
        md.run(250, thermo=5, controls=[held(system), bath])
        sizes.append(np.linalg.norm(md.system["magmoms"], axis=1))
    rows = md.thermo.filter(md.thermo["step"] > 300)
    mean, along, r, cumulative = well_averages(WELL, field, temperature)
    # 0.11 lower with the weight m, 0.3 with none
    assert rows["mean_moment"].mean() == pytest.approx(mean, abs=0.006)
    m = np.array(rows["magnetization"].to_list())
    assert abs(m[:, :2].mean()) < 0.03
    # 0.37 of the field; the directions turn slowly, and it is known less well
    assert m[:, 2].mean() == pytest.approx(along, abs=0.045)
    # the temperature of the sizes: <m . dE/dm> = 3 k T, which would be k T
    # with the weight exp(-E / k T) alone
    assert rows["spin_temperature"].mean() == pytest.approx(temperature, rel=0.025)
    measured = np.sort(np.concatenate(sizes))
    steps = np.arange(1, len(measured) + 1) / len(measured)
    assert np.abs(steps - np.interp(measured, r, cumulative)).max() < 0.035
    # and not the distribution without the m²
    flat = np.exp(-(WELL[0] * r**2 + WELL[1] * r**4) / (KB * temperature))
    flat = np.cumsum(flat) / flat.sum()
    assert np.abs(steps - np.interp(measured, r, flat)).max() > 0.05


def test_the_sizes_in_a_lattice_that_moves():
    # the exchange is between directions: the size of each moment has the
    # distribution of the well, whatever the atoms and the directions do
    temperature = 800.0
    system = iron(seed=1, repeat=3, tilt=0.3)
    spin = SpinHamiltonian((A, B, D), CUTOFF, landau=WELL)
    md = MolecularDynamics(system, Overlay([MORSE, spin]), timestep=1e-3)
    everyone = np.ones(len(system), dtype=bool)
    controls = [
        SpinLangevin(temperature, 0.0, longitudinal=300.0, seed=3),
        Langevin(everyone, temperature, damping=0.05, seed=4),
    ]
    md.run(300, controls=controls)
    md.run(1500, thermo=5, controls=controls)
    rows = md.thermo.filter(md.thermo["step"] > 300)
    mean = well_averages(WELL, 0.0, temperature)[0]
    # of 54 moments; 0.115 lower with the weight m in place of m², 0.3 with none
    assert rows["mean_moment"].mean() == pytest.approx(mean, abs=0.04)
    # <m . dE/dm> = 3 k T: a third of it with the weight exp(-E / k T) alone
    assert rows["spin_temperature"].mean() == pytest.approx(temperature, rel=0.15)
    assert rows["temperature"].mean() == pytest.approx(temperature, rel=0.1)
    # the directions are hot too: 2.1 at the start, 0.9 of 54 moments here
    m = np.linalg.norm(np.array(rows["magnetization"].to_list()), axis=1)
    assert m.mean() < 1.7
    # the energy of the moments is that of the SpinHamiltonian alone
    final = md.system
    assert rows["magnetic_energy"][-1] == pytest.approx(
        spin.compute(final, ["energy"]).energy, abs=1e-9
    )


def test_a_stiff_well_gives_the_moments_of_fixed_sizes():
    # the Langevin function of a moment in a field, as the sweeps give it
    temperature, field, moment = 300.0, 60.0, 2.2
    x = moment * MU_B * field / (KB * temperature)
    expected = 1.0 / math.tanh(x) - 1.0 / x
    stiff = (-5.0, 5.0 / (2 * moment**2))  # curvature 20 eV
    system = apart(8, moment)
    along = {}
    for name, well, bath in (
        ("free", stiff, SpinLangevin(temperature, 0.3, longitudinal=20.0, seed=2)),
        ("fixed", None, SpinLangevin(temperature, 0.3, seed=2)),
    ):
        spin = SpinHamiltonian(
            (0.0, 0.0, 1.0), 3.0, landau=well, field=(0.0, 0.0, field)
        )
        md = MolecularDynamics(system, spin, timestep=2e-3)
        md.run(500, controls=[held(system), bath])
        md.run(2500, thermo=5, controls=[held(system), bath])
        rows = md.thermo.filter(md.thermo["step"] > 500)
        m = np.array(rows["magnetization"].to_list())[:, 2] / rows["mean_moment"]
        along[name] = m.mean()
        if name == "free":
            sizes = np.linalg.norm(md.system["magmoms"], axis=1)
            # sqrt(k T / 20 eV) = 0.036 about the minimum
            assert sizes.std() > 0.01
            assert sizes.std() < 0.06
            assert abs(sizes.mean() - moment) < 0.02
    # 0.098; half as much again for moments in a plane
    assert along["free"] == pytest.approx(expected, abs=0.025)
    assert along["fixed"] == pytest.approx(expected, abs=0.025)


def test_without_a_bath_the_sizes_and_the_energy_stay(monkeypatch):
    monkeypatch.setattr(spins_module, "TOGETHER", True)
    system = iron(seed=2, repeat=3, spread=0.02, speed=2.0, sizes=0.1)
    spin = SpinHamiltonian((A, B, D), CUTOFF, landau=WELL)
    potential = Overlay([MORSE, spin])
    before = np.linalg.norm(system["magmoms"], axis=1)

    def energies(timestep, most=20):
        monkeypatch.setattr(spins_module, "MOST", most)
        md = MolecularDynamics(system, potential, timestep=timestep)
        md.run(round(0.4 / timestep), thermo=round(0.004 / timestep))
        sizes = np.linalg.norm(md.system["magmoms"], axis=1)
        np.testing.assert_allclose(sizes, before, rtol=1e-12)
        assert "spin_temperature" in md.thermo.columns  # of the directions
        return md.thermo["total_energy"].to_numpy()

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # every turn settles
        coarse, fine = energies(2e-3), energies(1e-3)
    # the turn about the field at its middle keeps the energy to the second
    # order of the time step, without a drift
    assert fine.std() < 3e-3 and coarse.std() / fine.std() > 3.0
    half = len(fine) // 2
    assert abs(fine[half:].mean() - fine[:half].mean()) < 1e-3
    # with one such turn the moments warm: the error is a drift of the
    # third order
    with pytest.warns(UserWarning, match="did not settle in 1 comp"):
        once = [energies(dt, most=1).std() for dt in (1e-3, 5e-4)]
    assert once[0] > 30.0 * fine.std() and 5.0 < once[0] / once[1] < 12.0


def test_the_turn_settles_at_the_implicit_midpoint_rule(monkeypatch):
    """A step is the solution of m' = m + dt w((m + m') / 2) x (m + m') / 2, the
    middle with the size of m, whatever found it; strong fields take a few
    computations of the fields, weak ones fewer."""
    system = iron(seed=6, repeat=3, tilt=0.8, sizes=0.1)
    spin = SpinHamiltonian((A, B, D), CUTOFF, landau=WELL)
    base = np.array(system["magmoms"])
    calls = []

    def fields_at(moments):
        calls.append(moments)
        now = system.with_columns(magmoms=moments)
        return spin.compute(now, ("mforces",)).mforces

    def step(dt):
        calls.clear()
        spins = spins_module.Spins(base)
        spins.set_scheme(True)
        spins.fields = fields_at(base)
        spins.together(dt, 0.0, fields_at)
        new = spins.magmoms
        middle = base + new
        middle *= (np.linalg.norm(base, axis=1) / np.linalg.norm(middle, axis=1))[
            :, None
        ]
        field = fields_at(middle)
        e = middle / np.linalg.norm(middle, axis=1)[:, None]
        w = spins_module.G / spins_module.HBAR * field
        w -= np.einsum("ij,ij->i", w, e)[:, None] * e
        rest = new - base - 0.5 * dt * np.cross(w, base + new)
        return np.abs(rest).max(), len(calls) - 2, np.abs(new - base).max()

    rest, strong, moved = step(1e-3)
    assert moved > 0.3 and rest < 2e-5 and 3 <= strong <= 6
    rest, weak, _ = step(1e-5)
    assert rest < 2e-5 and weak < strong
    # taking the last middle alone takes more
    mixed = step(2e-3)[1]
    monkeypatch.setattr(spins_module, "mixture", lambda products: (1.0, 0.0, 0.0))
    assert step(2e-3)[1] > mixed


def test_the_weights_of_the_middles():
    """The mixture makes the smallest rest of the rests: 0 where it can."""
    rng = np.random.default_rng(3)

    def weights(rests):
        rests = [*rests, *[np.zeros(5)] * (3 - len(rests))]
        return np.array(
            spins_module.mixture(
                [rests[a] @ rests[b] for a in range(3) for b in range(a, 3)]
            )
        )

    r = [rng.normal(size=5) for _ in range(2)]
    assert weights(r[:1]).tolist() == [1.0, 0.0, 0.0]
    assert weights([r[0], r[0]]).tolist() == [1.0, 0.0, 0.0]  # nothing to learn
    np.testing.assert_allclose(weights([r[0], -2 * r[0]]), [2 / 3, 1 / 3, 0])
    w = weights([r[0], r[1], -0.5 * r[0] - 0.25 * r[1]])
    np.testing.assert_allclose(w.sum(), 1.0)
    np.testing.assert_allclose(
        w[0] * r[0] + w[1] * r[1] + w[2] * (-0.5 * r[0] - 0.25 * r[1]), 0, atol=1e-12
    )
    # three in a line: the two newest alone
    line = weights([r[0], r[0] + r[1], r[0] + 2 * r[1]])
    np.testing.assert_allclose(line, weights([r[0], r[0] + r[1]]))


def test_the_turn_nears_that_of_the_sweeps(monkeypatch):
    # the two schemes of the same dynamics differ by the square of the step
    system = iron(seed=3, repeat=3, tilt=0.4)
    spin = SpinHamiltonian((A, B, D), CUTOFF, anisotropy=2e-3, field=(0, 30.0, 0))

    def final(timestep, together):
        monkeypatch.setattr(spins_module, "TOGETHER", together)
        md = MolecularDynamics(system, spin, timestep=timestep)
        md.run(round(0.02 / timestep), controls=[held(system)])
        return md.system["magmoms"]

    exact = final(2.5e-5, False)
    errors = [np.abs(final(dt, True) - exact).max() for dt in (4e-4, 2e-4)]
    assert errors[1] < 4e-3 and 3.0 < errors[0] / errors[1] < 5.0


def test_a_calculator_that_gives_only_fields_moves_its_moments(monkeypatch):
    system = iron(seed=4, repeat=3, spread=0.02, speed=1.0, sizes=0.05)
    spin = SpinHamiltonian((A, B, D), CUTOFF, landau=WELL, field=(5.0, 0.0, 0.0))
    options = {
        "thermo": 10,
        "controls": [SpinLangevin(300.0, 0.05, longitudinal=100.0, seed=5)],
    }
    hidden = Hidden(spin)
    with MolecularDynamics(system, Overlay([MORSE, hidden]), timestep=1e-3) as md:
        md.run(40, **options)
        general = md.system
        columns = md.thermo.columns
    # in a step the forces and the fields alone until the turn settles, and
    # the computation of the start of the run
    assert 40 * 3 + 1 < hidden.calls < 40 * 8 + 1
    assert "mean_moment" in columns and "spin_temperature" in columns
    assert "magnetic_energy" not in columns  # no part of the energy is known
    with MolecularDynamics(system, Overlay([MORSE, spin]), timestep=1e-3) as md:
        md.run(40, **options)
        known = md.system
        assert "magnetic_energy" in md.thermo.columns
    np.testing.assert_allclose(general["magmoms"], known["magmoms"], atol=1e-11)
    np.testing.assert_allclose(general["positions"], known["positions"], atol=1e-11)
    assert np.abs(general["magmoms"] - system["magmoms"]).max() > 0.1
    # sizes that stay with it: the turn alone, and no temperature recorded
    with MolecularDynamics(system, hidden, timestep=1e-3) as md:
        md.run(20, thermo=10, controls=[SpinLangevin(300.0, 0.1, seed=1)])
        np.testing.assert_allclose(
            np.linalg.norm(md.system["magmoms"], axis=1),
            np.linalg.norm(system["magmoms"], axis=1),
            rtol=1e-12,
        )
        assert "spin_temperature" not in md.thermo.columns
        assert md.thermo["mean_moment"][-1] == pytest.approx(
            np.linalg.norm(system["magmoms"], axis=1).mean()
        )
    # with a SpinHamiltonian beside it the fields of the two add
    half = SpinHamiltonian((0.5 * A, B, D), CUTOFF)
    both = Overlay([MORSE, Hidden(half), half])
    whole = Overlay([MORSE, SpinHamiltonian((A, B, D), CUTOFF)])
    monkeypatch.setattr(spins_module, "TOGETHER", True)
    finals = []
    for potential in (both, whole):
        with MolecularDynamics(system, potential, timestep=1e-3) as md:
            md.run(20)
            finals.append(md.system["magmoms"])
    np.testing.assert_allclose(finals[0], finals[1], atol=1e-11)


def test_a_bath_at_zero_kelvin_brings_the_sizes_to_the_minimum():
    system = iron(seed=5, repeat=2, tilt=0.2, sizes=0.2)
    spin = SpinHamiltonian((A, B, D), CUTOFF, landau=WELL)
    md = MolecularDynamics(system, spin, timestep=1e-3)
    md.run(
        600,
        thermo=100,
        controls=[held(system), SpinLangevin(0.0, 0.0, longitudinal=200.0)],
    )
    sizes = np.linalg.norm(md.system["magmoms"], axis=1)
    np.testing.assert_allclose(sizes, 2.2, atol=1e-6)
    energy = md.thermo["magnetic_energy"].to_numpy()
    assert (np.diff(energy) < 1e-12).all()

    # its transverse part damps the directions too
    def order(moments):
        e = moments / np.linalg.norm(moments, axis=1)[:, None]
        return np.linalg.norm(e.mean(axis=0))

    assert order(md.system["magmoms"]) > order(system["magmoms"]) + 0.005


def test_a_barostat_holds_the_pressure_with_moments_of_free_sizes():
    temperature = 300.0
    system = iron(seed=6, repeat=3, tilt=0.2)
    spin = SpinHamiltonian((A, B, D), CUTOFF, offset=False, landau=WELL)
    potential = Overlay([MORSE, spin])

    def bath(seed):
        return SpinLangevin(temperature, 0.0, longitudinal=200.0, seed=seed)

    options = {"temperature": temperature, "thermostat_damping": 0.05, "thermo": 5}
    with MolecularDynamics(system, potential, timestep=1e-3) as md:
        md.velocities(temperature, seed=1)
        md.run(400, ensemble="npt", pressure=0.0, barostat_damping=0.3,
               controls=[bath(2)], **options)  # fmt: skip
        md.run(1600, ensemble="npt", pressure=0.0, barostat_damping=0.3,
               controls=[bath(3)], **options)  # fmt: skip
        rows = md.thermo.filter(md.thermo["step"] > 400)
        volume = rows["volume"].mean()
        assert abs(rows["pressure"].mean()) < 0.3
        assert abs(volume / system.box.volume - 1.0) > 0.01  # the box moved
    # at that volume, held, the pressure is the same
    scale = (volume / system.box.volume) ** (1 / 3)
    grown = system.with_box(system.box.matrix * scale, scale_positions=True)
    with MolecularDynamics(grown, potential, timestep=1e-3) as md:
        md.velocities(temperature, seed=1)
        md.run(300, ensemble="nvt", controls=[bath(2)], **options)
        md.run(1200, ensemble="nvt", controls=[bath(3)], **options)
        rows = md.thermo.filter(md.thermo["step"] > 300)
        assert abs(rows["pressure"].mean()) < 0.4


def test_atoms_without_moments_and_runs_of_the_two_schemes(tmp_path):
    system = iron(seed=7, repeat=3, spread=0.02, speed=1.0)
    m = system["magmoms"].copy()
    m[::3] = 0.0
    system = system.with_columns(magmoms=m)
    spin = SpinHamiltonian((A, B, D), CUTOFF, landau=WELL)
    potential = Overlay([MORSE, spin])
    free = {
        "thermo": 10,
        "controls": [SpinLangevin(300.0, 0.1, longitudinal=100.0, seed=5)],
    }
    fixed = {"thermo": 10, "controls": [SpinLangevin(300.0, 0.1, seed=6)]}
    with MolecularDynamics(system, potential, timestep=1e-3) as md:
        md.run(30, **free)
        middle = np.linalg.norm(md.system["magmoms"], axis=1)
        # then the sweeps, with the sizes as the bath left them, and back
        md.run(30, **fixed)
        np.testing.assert_allclose(
            np.linalg.norm(md.system["magmoms"], axis=1), middle, rtol=1e-12
        )
        md.run(30, **free)
        whole = (md.system, md.thermo)
    after = whole[0]["magmoms"]
    assert not after[::3].any() and (np.abs(after[1::3] - m[1::3]).max() > 0.1)
    assert np.abs(middle[1::3] - 2.2).mean() > 0.02  # the bath changed the sizes
    count = m.any(axis=1).sum()
    np.testing.assert_allclose(
        whole[1]["magnetization"][-1].to_numpy(), after.sum(axis=0) / count
    )
    assert whole[1]["mean_moment"][-1] == pytest.approx(
        np.linalg.norm(after, axis=1).sum() / count
    )
    # a run finished from its restart is the run
    path = tmp_path / "md.restart"
    with MolecularDynamics(system, potential, timestep=1e-3) as md:
        md.run(30, **free)
        md.run(30, **fixed)
        frames = md.iterate(30, save_every=10, restart=path, restart_every=10, **free)
        for frame in frames:
            if frame.info["timestep"] >= 80:
                break
        frames.close()
    again = MolecularDynamics.load(path, potential)
    assert again.step == 70
    again.resume()
    np.testing.assert_allclose(again.system["magmoms"], after, atol=1e-11)
    np.testing.assert_allclose(
        again.system["positions"], whole[0]["positions"], atol=1e-11
    )


def test_a_potential_of_lammps_with_moments_of_mdapy():
    pytest.importorskip("lammps")
    system = iron(seed=8, repeat=3, spread=0.02, speed=1.0)
    spin = SpinHamiltonian((A, B, D), CUTOFF, landau=WELL)
    morse = LAMMPS("pair_style morse 4.5\npair_coeff * * 0.4174 1.3885 2.845", ["Fe"])
    options = {
        "thermo": 10,
        "controls": [SpinLangevin(300.0, 0.05, longitudinal=100.0, seed=5)],
    }
    finals = []
    for potential, engine in (
        (Overlay([morse, spin]), None),
        (Overlay([morse, spin]), "mdapy"),
        (Overlay([MORSE, spin]), None),
    ):
        with MolecularDynamics(system, potential, timestep=1e-3, engine=engine) as md:
            md.run(30, **options)
            finals.append(md.system)
    for final in finals[:2]:
        np.testing.assert_allclose(final["magmoms"], finals[2]["magmoms"], atol=1e-8)
        np.testing.assert_allclose(
            final["positions"], finals[2]["positions"], atol=1e-8
        )
    assert np.abs(finals[0]["magmoms"] - system["magmoms"]).max() > 0.05
    # the engine of LAMMPS has no moments: it says how the run is had
    with MolecularDynamics(system.drop("magmoms"), morse) as md:
        with pytest.raises(InvalidParameter, match=r"Overlay\(\[LAMMPS"):
            md.run(1, controls=options["controls"])


def langevin(x):
    """<cos> of a moment of fixed size in a field: coth x - 1 / x."""
    return 1.0 / math.tanh(x) - 1.0 / x


def without_precession(system, spin, bath, timestep, settle, steps):
    md = MolecularDynamics(system, spin, timestep=timestep)
    md.run(settle, controls=[held(system), bath])
    md.run(steps, thermo=3, controls=[held(system), bath])
    return md, md.thermo.filter(md.thermo["step"] > settle)


def test_moments_of_fixed_sizes_in_a_field_without_precession():
    # the bath alone, on the sphere of each moment: the function of Langevin
    temperature, size, x = 300.0, 2.0, 1.5
    field = x * KB * temperature / size  # eV per Bohr magneton
    system = apart(10, size)
    spin = SpinHamiltonian((0.0, 0.0, 1.0), 3.0, field=(0.0, 0.0, field / MU_B))
    bath = SpinLangevin(temperature, 0.1, precession=False, seed=11)
    md, rows = without_precession(system, spin, bath, 2e-3, 300, 2700)
    m = np.array(rows["magnetization"].to_list())
    # 0.438, with the error of the time step below, 0.003 here
    assert m[:, 2].mean() / size == pytest.approx(langevin(x), abs=0.02)
    assert abs(m[:, :2].mean()) < 0.03
    np.testing.assert_allclose(
        np.linalg.norm(md.system["magmoms"], axis=1), size, rtol=0, atol=1e-12
    )
    assert rows["mean_moment"].to_numpy() == pytest.approx(size, abs=1e-12)
    # the temperature of the directions, of Nurdin and Schotte
    assert rows["spin_temperature"].mean() == pytest.approx(temperature, rel=0.06)
    # the error of a time step is of its first order here: with a damping
    # and a time step five and twice as large the moments are colder, by
    # about 5 % (half the angle of the random turn of a step, squared)
    bath = SpinLangevin(temperature, 0.5, precession=False, seed=11)
    rows = without_precession(system, spin, bath, 4e-3, 100, 2400)[1]
    cold = np.array(rows["magnetization"].to_list())[:, 2].mean() / size
    assert cold - langevin(x) > 0.008
    assert cold - langevin(x) < 0.028
    # at 0 K the bath only damps: the moments settle along the field
    system = iron(repeat=3, moment=size, tilt=2.0)
    bath = SpinLangevin(0.0, 0.5, precession=False, seed=11)
    md = MolecularDynamics(system, spin, timestep=2e-3)
    md.run(3000, thermo=1000, controls=[held(system), bath])
    np.testing.assert_allclose(
        md.system["magmoms"], np.tile([0.0, 0.0, size], (len(system), 1)), atol=1e-6
    )


@pytest.mark.parametrize("timestep", [1e-3, 2e-3])
def test_the_time_step_of_the_bath_alone(timestep):
    # the averages of moments of free sizes are right to the second order of
    # the time step: those of a well of curvature 0.3 eV per squared Bohr
    # magneton stay at 1 and at 2 fs with a constant of 600
    temperature, field = 1000.0, 0.02
    system = apart(10)
    spin = SpinHamiltonian(
        (0.0, 0.0, 1.0), 3.0, landau=WELL, field=(0.0, 0.0, field / MU_B)
    )
    mean, along = well_averages(WELL, field, temperature)[:2]
    bath = SpinLangevin(temperature, 0.0, longitudinal=600.0, precession=False, seed=12)
    rows = without_precession(system, spin, bath, timestep, 300, 6000)[1]
    # an error of the first order would be of gamma K dt / 2 of the spread of
    # the sizes, 9 and 18 %: 0.006 and 0.013 here, 90 and 180 K
    assert rows["mean_moment"].mean() == pytest.approx(mean, abs=0.004)
    m = np.array(rows["magnetization"].to_list())
    # 0.37 of the field; the directions turn slowly, and it is known less well
    assert m[:, 2].mean() == pytest.approx(along, abs=0.03)
    assert rows["spin_temperature"].mean() == pytest.approx(temperature, rel=0.012)


def test_the_same_averages_with_and_without_precession():
    # the precession changes how the moments move, not where they are found:
    # moments that the exchange couples, of free sizes, on atoms at rest, well
    # below their Curie temperature, where the magnetization moves little;
    # the run without precession, a computation in a step, is the longer
    temperature = 300.0
    system = iron(seed=2, repeat=4, tilt=0.3)
    spin = SpinHamiltonian((A, B, D), CUTOFF, landau=WELL)
    found = []
    for precession, steps in ((True, 2400), (False, 9600)):
        bath = SpinLangevin(
            temperature, 0.0, longitudinal=600.0, precession=precession, seed=7
        )
        hidden = Hidden(spin)
        md = MolecularDynamics(system, hidden, timestep=1e-3)
        md.run(400, controls=[held(system), bath])
        before = hidden.calls
        md.run(steps, thermo=4, controls=[held(system), bath])
        # a computation of the potential in a step without, a few more with,
        # and that of the start of a run
        calls = hidden.calls - before - 1
        assert 4 * steps < calls < 9 * steps if precession else calls == steps
        rows = md.thermo.filter(md.thermo["step"] > 400)
        m = np.linalg.norm(np.array(rows["magnetization"].to_list()), axis=1)
        found.append(
            (
                m.mean(),
                rows["mean_moment"].mean(),
                rows["potential_energy"].mean() / len(system),
                rows["spin_temperature"].mean(),
            )
        )
    (m0, s0, e0, t0), (m1, s1, e1, t1) = found
    assert m1 == pytest.approx(m0, abs=0.035)
    assert s1 == pytest.approx(s0, abs=0.012)
    assert e1 == pytest.approx(e0, abs=0.003)
    assert t0 == pytest.approx(temperature, rel=0.1)
    assert t1 == pytest.approx(temperature, rel=0.05)


def test_what_is_refused_and_said():
    system = iron(repeat=2)
    hidden = Hidden(SpinHamiltonian((A, B, D), CUTOFF))
    with pytest.raises(MissingProperty, match="a magnetic potential needs"):
        MolecularDynamics(system.drop("magmoms"), hidden)
    with pytest.raises(InvalidParameter, match="path-integral"):
        MolecularDynamics(system, Overlay([MORSE, hidden]), beads=4)
    for bad in (0.0, -1.0, np.nan, (1.0, 2.0), "fast"):
        with pytest.raises(InvalidParameter, match="longitudinal must be positive"):
            SpinLangevin(100.0, 0.1, longitudinal=bad)
    for bad in (0.0, -0.1):
        with pytest.raises(InvalidParameter, match="or 0 with longitudinal"):
            SpinLangevin(100.0, bad) if bad == 0.0 else SpinLangevin(
                100.0, bad, longitudinal=1.0
            )
    bath = SpinLangevin(100.0, 0.0, longitudinal=50.0, seed=2)
    assert bath.longitudinal == 50.0 and bath.damping == 0.0
    assert repr(bath) == (
        "SpinLangevin(100.0 K, damping=0.0, longitudinal=50.0, seed=2)"
    )
    assert repr(SpinLangevin(100.0, 0.1)) == (
        "SpinLangevin(100.0 K, damping=0.1, seed=None)"
    )
    assert SpinLangevin(100.0, 0.1).longitudinal is None
    assert SpinLangevin(100.0, 0.1).precession
    for bad in (0, "no", None):
        with pytest.raises(InvalidParameter, match="precession must be a bool"):
            SpinLangevin(100.0, 0.1, precession=bad)
    with pytest.raises(InvalidParameter, match="damping must be 0, not 0.1"):
        SpinLangevin(100.0, 0.1, longitudinal=50.0, precession=False)
    still = SpinLangevin(100.0, 0.0, longitudinal=50.0, precession=False, seed=2)
    assert not still.precession
    assert repr(still) == (
        "SpinLangevin(100.0 K, damping=0.0, longitudinal=50.0, precession=False, "
        "seed=2)"
    )
    assert repr(SpinLangevin(100.0, 0.1, precession=False, seed=2)) == (
        "SpinLangevin(100.0 K, damping=0.1, precession=False, seed=2)"
    )
