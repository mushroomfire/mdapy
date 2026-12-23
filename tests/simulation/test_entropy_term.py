# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Calculators whose energy is a free energy of hot electrons: the entropy term
through the results, the records, the Hugoniostat and the refusals, with a
model whose electrons are known in closed form."""

import numpy as np
import pytest

from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import EAM, Calculator, CalculatorResult, Overlay
from mdapy.errors import InvalidParameter
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Switch
from mdapy.transform import affine

K = units.BOLTZMANN
GPA = units.EV_PER_A3_TO_GPA


class HotCopper(Calculator):
    """Copper of an EAM with electrons at a temperature T of heat capacity
    g N T (V / V0)^(2/3): their free energy is -g N T^2 (V / V0)^(2/3) / 2,
    their energy the opposite and -TS twice it."""

    implemented = frozenset({"energy", "forces", "virial"})
    V0 = 3.615**3 / 4

    def __init__(self, temperature, g=2e-8):
        self.eam = EAM.zhou(["Cu"])
        self.cutoff, self.elements = self.eam.cutoff, self.eam.elements
        self.temperature, self.g = temperature, g

    def compute(self, system, properties=("energy", "forces"), *, neighbors=None):
        cold = self.eam.compute(
            system, ("energy", "forces", "virial"), neighbors=neighbors
        )
        n, volume = len(system), system.box.volume
        free = -0.5 * self.g * n * self.temperature**2
        free *= (volume / (n * self.V0)) ** (2 / 3)
        # the virial -dF/dln(L) = -3 V dF/dV = -2 F, a third on each axis
        return CalculatorResult(
            energy=cold.energy + free,
            forces=cold.forces,
            virial=cold.virial - 2.0 / 3.0 * free * np.eye(3),
            volume=volume,
            entropy_term=2.0 * free,
        )


@pytest.fixture(scope="module")
def warm():
    """Copper at about 300 K."""
    crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=3)
    with MolecularDynamics(crystal, EAM.zhou(["Cu"]), timestep=0.002) as md:
        md.velocities(600.0, seed=1)
        md.run(1000, ensemble="nvt", temperature=300.0)
        return md.system


def test_model_is_a_free_energy(warm):
    """-TS is T dF/dT, and the pressure is -dF/dV."""
    t, d = 9000.0, 1.0
    r = HotCopper(t).compute(warm)
    more, less = (HotCopper(t + s).compute(warm).energy for s in (d, -d))
    assert r.entropy_term == pytest.approx(t * (more - less) / (2 * d), rel=1e-6)
    # of the electrons alone, the energy of the atoms taken out
    e, atoms = 1e-4, EAM.zhou(["Cu"])
    strained = [affine(warm, (1.0 + s) * np.eye(3)) for s in (e, -e)]
    up, down = (
        HotCopper(t).compute(s).energy - atoms.compute(s).energy for s in strained
    )
    virial = r.virial - atoms.compute(warm, ("energy", "virial")).virial
    assert np.trace(virial) == pytest.approx(-(up - down) / (2 * e), rel=1e-6)


def test_result_and_overlay(warm):
    """The term goes into info with the energy, sums in an Overlay, and is
    None without electrons at a temperature."""
    hot, cold = HotCopper(5000.0), EAM.zhou(["Cu"])
    one = hot.compute(warm)
    assert one.attach(warm).info["entropy_term"] == one.entropy_term
    assert "entropy_term" not in cold.compute(warm).attach(warm).info
    assert Overlay([hot, cold]).compute(warm).entropy_term == one.entropy_term
    assert Overlay([hot, hot]).compute(warm).entropy_term == 2 * one.entropy_term
    assert Overlay([cold, cold]).compute(warm).entropy_term is None


def test_records(warm):
    """internal_energy is the total energy less the term, there only with it;
    the frames keep no label of another place."""
    with MolecularDynamics(one := HotCopper(5000.0).compute(warm).attach(warm),
                           HotCopper(5000.0), timestep=0.002) as md:  # fmt: skip
        md.run(10, save_every=5, thermo=5)
        thermo, frame = md.thermo, md.frames[-1]
    assert "entropy_term" in one.info and "entropy_term" not in frame.info
    term = HotCopper(5000.0).compute(frame).entropy_term
    assert thermo["internal_energy"][-1] == pytest.approx(
        thermo["total_energy"][-1] - term, abs=1e-9
    )
    with MolecularDynamics(warm, EAM.zhou(["Cu"]), timestep=0.002) as md:
        md.run(1)
        assert "internal_energy" not in md.thermo.columns


def test_beads(warm):
    """Of path integrals the mean of the terms of the beads."""
    with MolecularDynamics(warm, HotCopper(5000.0), timestep=0.001, beads=2) as md:
        md.velocities(300.0, seed=1)
        md.run(2, ensemble="nvt", temperature=300.0, thermostat="langevin", seed=1)
        last = md.thermo[-1]
        terms = [HotCopper(5000.0).compute(s).entropy_term for s in md.beads]
    assert last["internal_energy"][0] == pytest.approx(
        last["total_energy"][0] - np.mean(terms), abs=1e-9
    )


def test_switch_mixes_the_terms(warm):
    """Between a hot and a cold interaction the term has the weight of the
    hot one, and of two hot ones each its own."""
    hot = HotCopper(5000.0)
    term = hot.compute(warm).entropy_term  # of the volume alone: constant
    for target, last in ((EAM.zhou(["Cu"]), 0.0), (HotCopper(2500.0), 0.25), (None, 0.0)):  # fmt: skip
        with MolecularDynamics(warm, hot, timestep=0.001) as md:
            md.run(4, thermo=1, controls=[Switch(target)])
            thermo = md.thermo
        found = (thermo["total_energy"] - thermo["internal_energy"]).to_numpy()
        assert found[0] == pytest.approx(term, rel=1e-9)
        assert found[-1] == pytest.approx(last * term, rel=1e-9, abs=1e-9)


def test_restart_keeps_the_term(warm, tmp_path):
    """A nphug run that goes on from a restart file is the one that did not
    stop, its first record with the term among them. The calculator has no
    repr of its own, as DFT and those of users: the file knows its class."""
    assert HotCopper.__repr__ is object.__repr__
    options = {"ensemble": "nphug", "pressure": 20.0, "thermo": 5}
    with MolecularDynamics(warm, HotCopper(5000.0), timestep=0.002) as md:
        md.run(20, **options)
        whole = md.thermo
    with MolecularDynamics(warm, HotCopper(5000.0), timestep=0.002) as md:
        for frame in md.iterate(20, save_every=5, **options, restart=tmp_path / "r",
                                restart_every=10):  # fmt: skip
            if frame.info["timestep"] == 15:
                break  # the file is that of step 10
    with MolecularDynamics.load(tmp_path / "r", HotCopper(5000.0)) as md:
        md.resume()
        again = md.thermo
    assert whole["internal_energy"].null_count() == 0
    for column in ("internal_energy", "hugoniot", "volume"):
        np.testing.assert_allclose(again[column], whole[column], rtol=1e-9, atol=1e-9)
    with pytest.raises(InvalidParameter, match="HotCopper object at .*, not a EAM"):
        MolecularDynamics.load(tmp_path / "r", EAM.zhou(["Cu"]))


def test_split_among_processes_is_refused():
    """The term is of the whole cell: MPI, which sums the parts of the atoms,
    refuses it."""
    from mdapy.simulation._domain import _no_entropy_term

    _no_entropy_term(CalculatorResult(energy=1.0))
    with pytest.raises(InvalidParameter, match="not split among the processes"):
        _no_entropy_term(CalculatorResult(energy=1.0, entropy_term=-0.1))


def conserved(md, frames):
    """The quantity nphug keeps, at each step: the free energy and the
    kinetic energy, P V of the barostat, the kinetic energies of the box and
    of the chains, and the heat of the chains, the integral of their
    velocities times k_B times the target temperature of each step, whatever
    sets it."""
    engine = md._MolecularDynamics__engine
    out, heat, before = [], 0.0, None
    for _ in frames:
        s = {k[len("_Native__"):]: v for k, v in engine.state()["native"].items()}  # fmt: skip
        eta, etap = s["eta_dot"][:3].copy(), s["etap_dot"][:3].copy()
        if before is not None:
            mean, meanp = 0.5 * (eta + before[0]), 0.5 * (etap + before[1])
            kt = K * s["target"] * s["dt"]
            heat += kt * (s["dof"] * mean[0] + mean[1:].sum() + meanp.sum())
        before = eta, etap
        h = s["h"]
        volume = h[0, 0] * h[1, 1] * h[2, 2]
        row = engine.record()
        out.append(
            row["total_energy"]
            + s["p_hydro"] * volume
            + 0.5 * float(s["omega_mass"] @ s["omega_dot"] ** 2)
            + 0.5 * float(s["eta_mass"] @ eta**2)
            + 0.5 * float(s["etap_mass"] @ etap**2)
            + heat
        )
    return np.array(out)


def test_what_the_hugoniostat_conserves(warm):
    """With the energy of the Hugoniot the internal one and the forces those
    of the free energy, the quantity that nphug conserves is that of a
    Nosé-Hoover chain whose target moves: it drifts little against what the
    chains exchange, and as the square of the time step."""
    drifts = []
    for dt in (0.004, 0.002, 0.001):
        with MolecularDynamics(warm, HotCopper(9000.0), timestep=dt) as md:
            kept = conserved(md, md.iterate(
                round(0.6 / dt), save_every=1, ensemble="nphug", pressure=15.0,
                thermostat_damping=0.1, barostat_damping=0.5, thermo=1,
            ))  # fmt: skip
            thermo = md.thermo
        drifts.append(np.abs(kept - kept[0]).max())
    exchanged = np.ptp(thermo["total_energy"].to_numpy())
    print(f"\ndrift {drifts} eV; exchanged {exchanged:.2f} eV")
    assert drifts[-1] < 1e-3 * exchanged
    assert drifts[-1] < 0.15 * drifts[0]  # 1/16 of a second-order step


def test_hugoniostat_takes_the_internal_energy(warm):
    """At the end the internal energy, not the free energy, meets the
    Hugoniot of a reference state; its reference by default is the internal
    energy at the start."""
    electrons = 3000.0
    with MolecularDynamics(warm, EAM.zhou(["Cu"]), timestep=0.002) as md:
        md.run(0)
        cold = md.thermo[0]
    e0, v0, p0 = (cold[c][0] for c in ("total_energy", "volume", "pressure"))
    with MolecularDynamics(warm, HotCopper(electrons), timestep=0.002) as md:
        md.run(0, ensemble="nphug", pressure=60.0)
        assert md.thermo["hugoniot"][0] == 0.0
        md.run(8000, ensemble="nphug", pressure=60.0, hugoniot=(e0, v0, p0),
               thermostat_damping=0.1, barostat_damping=0.5, thermo=10)  # fmt: skip
        late = md.thermo[-400:]
    dof = 3 * len(warm) - 3
    work = 0.5 * (late["pressure"].mean() + p0) / GPA * (v0 - late["volume"].mean())
    lacks = (work + e0 - late["internal_energy"].mean()) / (dof * K)
    free = (work + e0 - late["total_energy"].mean()) / (dof * K)
    print(
        f"\n{lacks:.2f} K from E, {free:.0f} K from F; T {late['temperature'].mean():.0f}"
    )
    assert abs(late["hugoniot"].mean()) < 15.0
    assert abs(lacks) < 15.0
    assert free > 500.0
