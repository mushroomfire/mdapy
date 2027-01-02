# Potentials, relaxation and dynamics

Read this before choosing a potential, running dynamics or loading a crystal.

## Potentials

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM

potential = EAM.zhou(["Cu"])
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(5, 5, 5))
result = potential.compute(crystal, ("energy", "forces", "virial"))
result.energy  # eV, of all atoms
result.forces  # (N, 3) eV/Å
result.stress  # (3, 3) GPa, positive in tension
labelled = result.attach(crystal)  # forces as a column, energy and virial in info
```

- `EAM.zhou([...])` needs no file: 17 metals (`EAM.zhou(["V"])` says which), and their mixtures by a rule that
  was not fitted to alloys. It serves examples and pure metals. For a published result take a
  potential fitted for the property: a file (`EAM`, `MEAM`, `ADP`, `Tersoff`,
  `StillingerWeber`), or a machine-learned model (`MIRAP`, `NEP`).
- Do not invent the path of a potential file. Ask for it, or say where it comes from.
- `LAMMPS("pair_style ...\npair_coeff ...", elements=[...])` runs any interaction of LAMMPS,
  where its Python module is installed.
- `device="cuda"` puts a potential, and the dynamics with it, on the GPU, NVIDIA or AMD, for large
  systems and machine-learned models.
- Any calculator of ASE: `mdapy.interop.from_ase_calculator(calculator)`. A model of PyTorch:
  `Torch` (`simulation/potentials/torch.md`). Your own: subclass `Calculator`, whose result is
  a `CalculatorResult`, and test it with `mdapy.calculators.testing.check_calculator`
  (`simulation/potentials/writing.md`).
- Pair potentials from numbers: `LennardJones`, `Morse`, `UhlenbeckFord`, `ZBL`
  (`simulation/potentials/pair-potentials.md`). `Overlay([...])` adds calculators, as ZBL for
  cascades or `D3` for dispersion, whose `functional` is that of the model
  (`simulation/potentials/overlay.md`, `simulation/potentials/d3.md`). `Springs` ties atoms to
  sites.

## Relaxation

```python
from mdapy.simulation import minimize

done = minimize(crystal, potential, cell="full", max_force=1e-4, max_stress=1e-4)
if not done.converged:
    raise RuntimeError("raise max_steps, or look at the structure")
lattice = done.system.box.lengths[0] / 5  # Å, that of this potential
```

`cell=None` moves the atoms only (the default), `"isotropic"` changes the size of the box,
`"axes"` its three lengths, `"full"` any shape. `max_stress` is in GPa, 0.01 by default: lower
it for elastic constants and phonons. The energy of `done.energy` is that of all atoms.

## Dynamics

```python
from mdapy.simulation import MolecularDynamics

with MolecularDynamics(done.system, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(1500, ensemble="npt", temperature=300, pressure=0.0, thermo=10)
    begin = md.thermo["step"][-1]  # the end of the equilibration
    md.run(1500, ensemble="npt", temperature=300, pressure=0.0, thermo=10)
    warm = md.system  # with velocities; md.run returns None
    thermo = md.thermo
later = thermo.filter(thermo["step"] > begin)
blocks = later["volume"].to_numpy()[:150].reshape(5, -1).mean(axis=1)
volume, error = blocks.mean(), blocks.std(ddof=1) / np.sqrt(len(blocks))
```

- Columns of `thermo`: `step`, `time`, `temperature`, the energies in eV of all atoms,
  `volume`, `pressure` in GPa and `stress`, six numbers a row:
  `np.stack(thermo["stress"].to_numpy())` is (M, 6).
- `save_every=` keeps frames in memory in `md.frames`. A long run or a large system writes them
  as it goes: `write("run.dump", md.iterate(100000, save_every=1000, ensemble="nvt",
  temperature=300))`.
- The barostat: `"iso"` keeps the shape, for liquids and cubic crystals; `"aniso"` each axis by
  itself; `"tri"` any shape. `pressure` is in GPa: 1 bar is 1e-4, so 0.0 will do.
- `temperature=(300, 1500)` heats from one to the other over the run.
- With velocities already in the system, as `warm` has, do not call `md.velocities` again.
- Nosé–Hoover and Langevin both sample the ensemble; Langevin (`thermostat="langevin"`,
  `seed=`) also equilibrates a small or harmonic crystal, and spoils transport properties.

## Loading

```python
from mdapy.simulation.controls import Deform

rate = 0.01  # 1/ps, that is 1e10 per second
with MolecularDynamics(warm, potential, timestep=0.002) as md:
    md.run(
        1000,  # 2 ps: a strain of 0.02
        ensemble="npt",
        temperature=300,
        pressure=0.0,
        barostat="aniso",  # y and z free of stress; x is taken by Deform
        controls=[Deform(xx=rate)],
        thermo=50,
        save_every=500,
    )
    pulled, frames = md.thermo, md.frames
strain = rate * (pulled["time"].to_numpy() - pulled["time"][0])
stress = np.stack(pulled["stress"].to_numpy())[:, 0]  # xx in GPa, positive in tension
```

- Uniaxial **stress** is this, the tensile test. With `ensemble="nvt"` and the same `Deform`
  the sides are held, uniaxial **strain**, and the stress is higher. Say which one it is.
- `Deform` changes the box. Do not strain the positions by hand in a loop. Atoms of a `Hold`
  go with the box, such as a strained rigid substrate; a `Move` beside a `Deform` is refused.
- Fast loading raises the yield stress and a small cell holds few dislocations: compare two
  rates and two sizes before quoting a strength.
- `Hold`, `Move`, `AddForce`, `Langevin`, `Indenter`, `Wall` take a boolean mask of the atoms
  or a place, in the list `controls=[...]`, and last for that run only: `simulation/controls.md`.

## Barriers

`neb(initial, final, potential)` takes two **relaxed** states with the same atoms in the same
order, and gives `.barrier`. Make the final state from the initial one, moving the atom that
jumps; do not build it separately. See `simulation/neb.md`.

## More in molecular dynamics

Monte Carlo swaps, parallel tempering and saddle points: [monte-carlo.md](monte-carlo.md).
Controls go in `controls=[...]` of `md.run`, from `mdapy.simulation.controls`.

| What | Function | Runs on | Page |
|---|---|---|---|
| quantum nuclei (path integrals) | `MolecularDynamics(..., beads=P)` | processor, processes; forces on GPU | `simulation/pimd.md` |
| time step by the fastest atom | `AdaptiveTimestep` | processor, GPU, LAMMPS | `simulation/adaptive-timestep.md` |
| radiation damage: first atom; friction of electrons | `mdapy.simulation.set_pka`; `ElectronicStopping` | processor, GPU, LAMMPS | `simulation/running.md`, `simulation/electronic-stopping.md` |
| depths of implanted ions, channeling, recoils | `mdapy.simulation.ion_ranges.ion_ranges` | processor, GPU; no calculator | `simulation/ion-ranges.md` |
| two-temperature model (laser, cascades) | `TwoTemperature` | processor, GPU; LAMMPS with limits | `simulation/two-temperature.md` |
| growth of films, sputtering | `Deposit` | processor, GPU; not LAMMPS | `simulation/deposition.md` |
| spins and lattice | `SpinHamiltonian` with `SpinLangevin` | processor, GPU; one process, not LAMMPS | `simulation/spin-lattice.md` |
| switch between two potentials (free energy) | `Switch` | processor, GPU; not LAMMPS | `simulation/switching.md` |
| shocks: piston; Hugoniostat; MSST | `Wall`; `ensemble="nphug"`; `ensemble="msst"` | processor, GPU, LAMMPS | `simulation/shock.md` |

- `ion_ranges(crystal, "B", 15e3, 10_000, stopping={"B": (energies, values)}, displacements={"Si": 0.079},
  direction=(7, 30))` returns `IonRanges` (`mean_depth`, `profile()`, `ions`, `recoils`), from 1 keV on. Ask for a
  stopping table: `"lindhard-scharff"` can be far off. Stacks: `Layer`; amorphous: `shift_images=True`.
  Displacements: `mdapy.simulation.ion_ranges.debye_displacement`.
- Velocities of a temperature as a function: `mdapy.simulation.thermal_velocities`.
- `SpinHamiltonian` with shells, bonds or `dmi`: hold every atom with a `Hold`, without a barostat.
- Results of `minimize`, `neb`, `dimer` are a `MinimizeResult`, `NEBResult`, `DimerResult`.
- Resume a long run: `run(..., restart=, restart_every=)`, then `MolecularDynamics.load`
  (`simulation/restart.md`). Large systems over MPI: `simulation/processes.md`.
- With a `LAMMPS` calculator, several of these need `engine="mdapy"`; the page says so.
