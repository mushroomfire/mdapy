# Switching between potentials

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](gpu.md) · not in LAMMPS</p>

!!! tip "With a LAMMPS potential"
    The LAMMPS engine has no `Switch`. Use `MolecularDynamics(..., engine="mdapy")` with
    your LAMMPS calculator: MDAPY then runs the dynamics and LAMMPS computes the forces of
    each step. See [A LAMMPS potential in MDAPY's
    dynamics](in-lammps.md#a-lammps-potential-in-mdapys-dynamics).

The free energy of a system is not an average over a simulation, but the difference between
the free energies of two potentials can be computed by changing one into the other during a
run. `Switch` does this. It is a [control](controls.md) of [molecular dynamics](running.md)
with which the atoms feel the forces of $(1-\lambda) U + \lambda U_\mathrm{target}$, while
$\lambda$ goes from 0 to 1, or back.

The free energy of the target minus that of the potential is an integral over $\lambda$,

$$
F_\mathrm{target} - F = \int_0^1 \langle U_\mathrm{target} - U \rangle_\lambda \, d\lambda,
$$

where $\langle\dots\rangle_\lambda$ is the average over a simulation with the mixed forces
at this $\lambda$. In a run in which λ changes slowly, the values along the way take the
place of these averages. If the free energy of the target is known, this yields the free
energy of your system. For a solid the target is an Einstein crystal of
[`Springs`](#springs), and for a liquid the [Uhlenbeck–Ford
model](potentials/pair-potentials.md#the-uhlenbeckford-model).
[`free_energy`](../properties/free-energy.md) does the whole calculation for you.

In this example solid argon at 40 K is switched to springs at the sites of its atoms in 20
ps, and then back. The Langevin thermostat keeps the total momentum, so the crystal does not
drift away from its springs:

```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import LennardJones, Springs
from mdapy.simulation import MolecularDynamics, minimize
from mdapy.simulation.controls import Switch

argon = LennardJones({"Ar": (0.0104, 3.4)}, 8.5, shift=True)
crystal = minimize(
    build_crystal("fcc", 5.26, elements="Ar", repeat=3),
    argon,
    cell="full",
    max_stress=1e-4,
).system
springs = Springs(crystal["positions"], 0.2)  # eV/Å², tied to the places of the atoms
langevin = dict(
    ensemble="nvt",
    temperature=40.0,
    thermostat="langevin",
    thermostat_damping=0.1,
    keep_momentum=True,
)
paths = {}
with MolecularDynamics(crystal, argon, timestep=0.002) as md:
    md.velocities(80.0, seed=1)
    md.run(2000, seed=2, **langevin)
    for name, (start, stop), seed in (
        ("there", (0.0, 1.0), 3),
        ("back", (1.0, 0.0), 5),
    ):
        first = len(md.thermo)
        switch = Switch(springs, start=start, stop=stop, name="fl")
        md.run(10000, thermo=10, seed=seed, controls=switch, **langevin)
        rows = md.thermo[first:]
        paths[name] = (rows["fl_lambda"].to_numpy(), rows["fl_difference"].to_numpy())
        md.run(
            2000,
            seed=seed + 1,
            controls=Switch(springs, start=stop, stop=stop),
            **langevin,
        )

n = len(crystal)
there = np.trapezoid(paths["there"][1], paths["there"][0]) / n
back = np.trapezoid(paths["back"][1], paths["back"][0]) / n
0.5 * (there - back), 0.5 * (there + back)  # 0.0760 eV per atom, and 5e-5 eV lost
```

Half the difference of the two integrals is the free energy of the springs minus that of the
crystal. Half their sum is the heat lost on the way, which is small if the switching is slow
enough. Plot both ways to compare them:

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    for name, (lam, difference) in paths.items():
        ax.plot(lam, difference / n * 1000, label=name)
    ax.set(xlabel="λ", ylabel="Energy of the springs minus the crystal (meV/atom)")
    ax.legend()
    plot.save(fig, "images/switching", formats=("png",))
```

![The energy of the springs less that of the crystal along the switching there and back](images/switching.png)

*Energy of the springs minus the energy of the argon crystal at 40 K against λ, on the way
from the crystal to the springs and on the way back. The two curves agree, because the
switching is slow enough for the atoms to follow.*

## Switch

`Switch(target, *, start=0.0, stop=1.0, name=None)` is passed to `run` or `iterate` as
`controls`.

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `target` | `Calculator` or `None` | | the other interaction, such as `Springs` or `UhlenbeckFord`; `None` for no interaction, the ideal gas |
| `start` | float64 | 0.0 | λ at the start of the run, from 0 to 1 |
| `stop` | float64 | 1.0 | λ at the end of the run, from 0 to 1 |
| `name` | str | `None` | with a name, `thermo` records `<name>_lambda` and `<name>_difference` |

- **How λ changes.** When the fraction $t$ of the run is done, λ is `start` + (`stop` −
  `start`) $s(t)$ with $s(t) = t^5 (70 t^4 - 315 t^3 + 540 t^2 - 420 t + 126)$. This is the
  switching function of `fix ti/spring` in LAMMPS with `function 2`, and its slope is zero
  at both ends. If `start` and `stop` are equal, λ stays there. λ is set at the start of
  each step.
- **Energy, forces and virial.** They are $(1-\lambda)$ times those of the potential of the
  run plus λ times those of the target. `potential_energy` in `thermo` is the energy of this
  mixture. A target that computes no virial, such as `Springs`, adds nothing to the virial,
  as in `fix ti/spring`.
- **Recorded columns.** `<name>_lambda` is λ. `<name>_difference` is the energy of the
  target minus the energy of the potential in eV, neither of them scaled by λ. Its integral
  over λ along a slow run from λ = 0 to 1 is the free energy of the target minus that of the
  potential. From 1 to 0 the integral has the opposite sign.
- **On the [GPU](gpu.md).** The target must compute there too, so it is a calculator with
  `device="cuda"`, `Springs` or `None`. One neighbor list with the longer of the two cutoffs
  serves both.
- **Comparison with LAMMPS.** The runs agree step by step with those of LAMMPS: for an
  Uhlenbeck–Ford target with `pair_style hybrid/scaled`, where λ is a variable of the step,
  and for `Springs` with `fix ti/spring` and `function 2`.

## Springs

`mdapy.calculators.Springs(sites, constants)` ties each atom to its own site by a harmonic
spring with the energy $E = k |\mathbf{x} - \mathbf{x}_0|^2 / 2$. Across the periodic
directions the displacement is taken to the nearest image of the site. This is an Einstein
crystal, whose free energy is known.

| Parameter | Type | Unit | Meaning |
|---|---|---|---|
| `sites` | (N, 3) float64 | Å | the site of each atom, in the order of the atoms |
| `constants` | float64 or (N,) float64 | eV/Å² | the spring constant of all atoms or of each atom, positive |

It computes `energy`, `atomic_energies` and `forces`, but no virial.

## Errors

`Switch` raises `InvalidParameter` for a target that is neither a calculator nor `None`, and
for a `start` or `stop` outside 0 to 1.

`run` and `iterate` raise it when

- a run has two `Switch`, or two controls with the same name;
- there is a barostat and the target computes no virial;
- the run is in LAMMPS, has `beads` or uses `"msst"`;
- the potential is on the GPU and the target does not compute there;
- the run also has a [`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics), a
  [`Deposit`](deposition.md), a heat field or moving [magnetic moments](spin-lattice.md).

`Springs` raises it for sites that are not an (N, 3) array of finite numbers, for constants
that are not positive, and for a system with another number of atoms.

!!! quote "Please cite"
    [Frenkel and Ladd (1984)](../reference/references.md#frenkel1984) and
    [Freitas et al. (2016)](../reference/references.md#freitas2016) for switching
    to springs.
