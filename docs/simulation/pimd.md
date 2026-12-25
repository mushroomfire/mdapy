# Path integrals

<p class="runs-on" markdown>**Runs on** the processor, the beads on [many processes](processes.md) · the forces on the [GPU](gpu.md) · not in LAMMPS</p>

!!! tip "With a LAMMPS potential"
    To run path integrals with a LAMMPS potential, use
    `MolecularDynamics(system, LAMMPS(...), beads=P, engine="mdapy")` on one process. MDAPY
    then runs the dynamics and LAMMPS computes the forces on each bead. See
    [A LAMMPS potential in MDAPY's
    dynamics](in-lammps.md#a-lammps-potential-in-mdapys-dynamics).

Classical molecular dynamics is inaccurate for light atoms such as hydrogen, lithium and
helium, and for any atom far below its Debye temperature. Such nuclei keep a zero-point
energy and spread over a larger region than classical atoms. This changes structures, heat
capacities, thermal expansion and the diffusion of hydrogen.

To treat the nuclei as quantum particles, use path-integral molecular dynamics with
`MolecularDynamics(system, potential, beads=P)`. Each atom becomes a ring polymer, a ring of
`P` beads that are joined by springs. Each bead feels the whole potential. As the number of
beads grows, the averages approach those of the quantum nuclei.

In this example, hydrogen atoms are tied to their sites by springs of $\hbar\omega = 0.2$ eV
at 300 K. They are harmonic oscillators, whose quantum energy is known, so the result can be
checked. The simulation runs with 2, 4, 8 and 16 beads:

```python
import math

import numpy as np

import mdapy
from mdapy import units
from mdapy.calculators import Springs
from mdapy.simulation import MolecularDynamics

kb, hbar = units.BOLTZMANN, units.PLANCK / (2 * math.pi)  # eV/K, eV ps
temperature, quantum = 300.0, 0.2  # K, ħω in eV
w = quantum / hbar  # 1/ps
rng = np.random.default_rng(0)
sites = rng.uniform(0, 20, (32, 3))
atoms = mdapy.System(sites, mdapy.Box(20.0), elements="H")
stiffness = 1.008 * w * w * units.AMU_A2_PER_PS2_TO_EV  # eV/Å², m ω²
springs = Springs(sites, np.full(len(atoms), stiffness))

kinetic, spreads = {}, {}
for beads in (2, 4, 8, 16):
    with MolecularDynamics(atoms, springs, timestep=0.0005, beads=beads) as md:
        md.velocities(temperature, seed=1)
        options = {"ensemble": "nvt", "thermostat": "langevin",
                   "temperature": temperature, "thermostat_damping": 0.05}  # fmt: skip
        md.run(1000, **options)  # to equilibrium
        spread = []  # where the beads are along x, every 50 steps
        for frame in md.iterate(4000, thermo=10, save_every=50, **options):
            for bead in md.beads:
                d = bead["positions"][:, 0] - sites[:, 0]
                spread.append(d - 20.0 * np.round(d / 20.0))  # the nearest image
        thermo = md.thermo.filter(md.thermo["step"] > 1000)
        kinetic[beads] = thermo["kinetic_energy"].mean() / len(atoms)  # eV per atom
        spreads[beads] = np.concatenate(spread)
```

Plot the kinetic energy per atom against the number of beads, and the positions of the beads
for the run with 16:

```python
from mdapy.visualization import plot

beta = 1 / (kb * temperature)


def ring_polymer(beads):  # the kinetic energy per atom of the finite ring polymer
    wk = 2 * beads / (beta * hbar) * np.sin(np.pi * np.arange(beads) / beads)
    return 1.5 / beta * np.sum(w**2 / (w**2 + wk**2))


with plot.style():
    fig, (a, b) = plot.figure("double", 60, nrows=1, ncols=2)
    p = np.arange(1, 33)
    a.plot(p, [ring_polymer(k) for k in p], label="Ring polymer, exact")
    a.plot(list(kinetic), list(kinetic.values()), "o", label="MDAPY")
    a.axhline(0.75 * quantum / math.tanh(beta * quantum / 2), ls="--", c="0.4",
              label="Quantum")  # fmt: skip
    a.axhline(1.5 * kb * temperature, ls=":", c="0.4", label="Classical")
    a.set(xlabel="Beads", ylabel="Kinetic energy (eV per atom)", xscale="log")
    a.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
    a.legend()
    x = np.linspace(-0.35, 0.35, 200)
    for variance, label in (
        # ħ / (2 m ω) coth(βħω / 2), in Å²
        (hbar / (2 * 1.008 * w * units.AMU_A2_PER_PS2_TO_EV)
         / math.tanh(beta * quantum / 2), "Quantum"),
        (kb * temperature / stiffness, "Classical"),
    ):  # fmt: skip
        b.plot(x, np.exp(-x * x / (2 * variance)) / np.sqrt(2 * np.pi * variance),
               label=label)  # fmt: skip
    b.hist(spreads[16], bins=60, range=(-0.35, 0.35), density=True, color="0.8",
           label="Beads of 16")  # fmt: skip
    b.set(
        xlabel="Distance from the site along x (Å)", ylabel="Probability density (1/Å)"
    )
    b.legend()
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/pimd", formats=("png",))
```

![The kinetic energy of hydrogen on springs against the number of beads, and the distribution of the beads about the sites](images/pimd.png)

*a: Kinetic energy per atom, computed with the centroid virial, against the number of beads.
The solid line is the exact result for a ring polymer with that many beads. b: Distribution
of the 16 beads about the sites, compared with a quantum and a classical oscillator.*

**Kinetic energy (a).** The simulated energies lie on the exact line. With more beads they
approach the quantum value of 0.150 eV, which is
$\frac{3}{4}\hbar\omega \coth(\beta\hbar\omega/2)$. This is nearly four times the classical
value $\frac{3}{2} k_B T$ of 0.039 eV.

**Spread (b).** The beads follow the quantum distribution, which is twice as wide as the
classical one at 300 K. This is the zero-point motion.

## Parameters

`beads` of `MolecularDynamics` is an int32 of 1 or more. The default 1 is classical
dynamics. `run` and `iterate` accept the parameters of [Running](running.md). With beads,
some of them have a special meaning:

| Option | Meaning with beads |
|---|---|
| `ensemble` | `"nvt"` samples the quantum canonical ensemble and `"npt"` the quantum isothermal-isobaric ensemble. `"nve"` is ring-polymer molecular dynamics (RPMD) |
| `temperature` | one temperature. `"nve"` needs it too, because it sets the springs of the ring polymers |
| `thermostat` | for `"nvt"` and `"npt"` you must set `"langevin"`, which is the path-integral Langevin thermostat PILE_L here |
| `thermostat_damping` | the damping time of the centroids in ps. The other modes are damped critically. With `math.inf` the centroids are not damped, see [Dynamics of the centroids](#dynamics-of-the-centroids) |
| `pressure` | for `"npt"`, one pressure in GPa |
| `barostat` | for `"npt"`, `"iso"`: the box keeps its shape and all its lengths scale together |
| `barostat_damping` | the time of the barostat in ps, which sets its mass. The default is 1000 time steps |
| `seed` | seed of the random forces of the thermostat and the barostat. Several runs with the same seed continue [one sequence](ensembles.md#seeds-over-several-runs) |

**How many beads?** The number needed grows as $\hbar \omega_\text{max} / k_B T$, where
$\omega_\text{max}$ is the highest frequency of the vibrations. Water at 300 K needs about 32.
Quantum effects matter when the temperature is well below $\hbar\omega / k_B$.

**Which atoms do you get?** `md.beads` is a tuple of `P` systems, one for each bead, with
the number of the bead in `info["bead"]`. `md.system`, the frames of `iterate` and
`save_every`, and the system of a restart contain the centroids, which are the mean position
and velocity of the beads of each atom.

## At a pressure

With `ensemble="npt"` the box adjusts to the pressure of the quantum nuclei, which is higher
than the classical one because of the zero-point motion. The example is neon at 20 K and
zero pressure, with 8 beads and a crystal that starts at 4.46 Å:

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import LennardJones

neon = build_crystal("fcc", 4.46, elements="Ne", repeat=(4, 4, 4))
lj = LennardJones({"Ne": (0.0031, 2.74)}, 8.0)
with MolecularDynamics(neon, lj, timestep=0.002, beads=8) as md:
    md.velocities(20.0, seed=4711)
    md.run(12000, ensemble="npt", thermostat="langevin", temperature=20.0,
           thermostat_damping=0.1, pressure=0.0, barostat="iso",
           barostat_damping=1.0, seed=4711, thermo=10)  # fmt: skip
    thermo = md.thermo.filter(md.thermo["step"] > 2000)
```

This table compares the run with `fix pimd/langevin` of LAMMPS, with the settings
`ensemble npt barostat BZP iso 0.0 taup 1.0`:

| Mean over the last 10 000 steps | MDAPY | LAMMPS |
|---|---:|---:|
| volume (Å³) | 5763 ± 7 | 5759 ± 7 |
| potential energy (eV) | −5.199 ± 0.009 | −5.204 ± 0.008 |
| kinetic energy, centroid virial (eV) | 0.9913 ± 0.0010 | 0.9929 ± 0.0009 |
| pressure, centroid virial (GPa) | −0.0002 ± 0.0003 | 0.0001 ± 0.0003 |

*Neon with 256 atoms. The standard errors come from 20 blocks.*

The volume of the crystal ends 1.5 % above that of the starting box. The kinetic energy is
1.5 times the classical 0.66 eV because of the zero-point motion.

For a larger example see [Isotopes of lithium hydride](../examples/lih-isotopes.md). It runs
five isotopic compositions of LiH with 40 beads and reproduces how the measured lattice
parameter depends on the masses.

## On many processes

Under `mpirun` the processes share the beads, and each computes the forces on its own beads.
You can use up to `P` processes for `P` beads. The atoms of one bead are not split further.
Every process takes the same steps, and the run is the same as on one process:

```bash
MDAPY_NUM_THREADS=1 mpirun -np 8 python pimd.py  # 8 beads, one each
```

## Results

`thermo` records the quantum estimators:

| Column | Unit | Meaning |
|---|---|---|
| `potential_energy` | eV | the potential energy, averaged over the beads |
| `kinetic_energy` | eV | the kinetic energy of the nuclei from the centroid-virial estimator |
| `total_energy` | eV | the sum of the two |
| `primitive_kinetic_energy` | eV | the kinetic energy from the primitive estimator, which has the same average but more noise |
| `pressure`, `stress` | GPa | from the centroid virial |
| `temperature` | K | from the velocities of the beads. The thermostat keeps it at the `temperature` of the run |
| `spring_energy` | eV | the energy of the springs of all ring polymers |
| `ring_polymer_energy` | eV | the kinetic energy of the beads plus their potential energy and the energy of the springs, which `"nve"` conserves |

## Definition

The ring polymers sample the Hamiltonian

$$
H_P = \sum_{k=1}^{P} \left[ \sum_i \frac{|\mathbf{p}_i^{(k)}|^2}{2 m_i} + V(\mathbf{q}^{(k)}) \right]
+ \sum_{k=1}^{P} \sum_i \frac{1}{2} m_i \omega_P^2 \left| \mathbf{q}_i^{(k)} - \mathbf{q}_i^{(k+1)} \right|^2,
\qquad \omega_P = \frac{P k_B T}{\hbar},
$$

at the temperature $P T$ ([Ceriotti et al.
(2010)](../reference/references.md#ceriotti2010)). The beads of an atom form a ring, so bead
$P + 1$ is the first bead again.

**The kinetic energy** of the centroid virial is

$$
K = \frac{3 N k_B T}{2} - \frac{1}{2P} \sum_{k, i} \left( \mathbf{q}_i^{(k)} - \mathbf{q}_i^{c} \right) \cdot \mathbf{F}_i^{(k)},
$$

where $\mathbf{q}^c$ is the centroid of each atom and $\mathbf{F}^{(k)}$ are the forces on
bead $k$.

**One step** follows the BAOAB scheme in the normal modes of the free ring polymer:

1. half a kick with the forces of the potential;
2. half a step of the free ring polymer, which is solved exactly;
3. the thermostat;
4. the other half step of the free ring polymer;
5. the new forces, and the other half kick.

**The thermostat** PILE_L damps the centroid of each atom with the time
`thermostat_damping`. Every other mode has the frequency
$\omega_k = 2 \omega_P \sin(\pi k / P)$ and is damped critically, with the time
$1 / 2\omega_k$.

### Dynamics of the centroids

To study dynamics, such as diffusion and vibrational spectra, the thermostat should not
disturb the motion of the atoms. With a damping of `math.inf` the centroids feel neither
friction nor noise. They move by the forces alone, as in RPMD, while the other modes stay at
their temperature. This method is called thermostatted RPMD (TRPMD). Its thermostat damps
the artificial vibrations of the ring polymers, but not the motion of the atoms themselves:

<!-- skip-test -->
```python
import math

md.run(10_000, ensemble="nvt", thermostat="langevin", temperature=300,
       thermostat_damping=math.inf)  # fmt: skip
```

### The barostat

The isotropic barostat of Bussi, Zykova-Timan and Parrinello
([2009](../reference/references.md#bussi2009)) acts on the centroids, as in i-PI and in
`fix pimd/langevin` of LAMMPS with `barostat BZP`. The box grows at the rate $\dot\epsilon$,
which has the mass $W = 3 N \tau^2 P k_B T$, where $\tau$ is the `barostat_damping`:

- In the half steps of the forces, $\dot\epsilon$ changes at the rate
  $3 [P V (p_\text{cv} - p) + P k_B T] / W$. Here $p_\text{cv}$ is the pressure of the
  centroid virial and $p$ the pressure you set.
- In the step of the thermostat, $\dot\epsilon$ is damped with noise in the same way as the
  centroids.
- In the half steps $h$ of the free ring polymer, the centroids and the box grow by
  $e^{\dot\epsilon h}$ about the middle of the box. The velocities of the centroids shrink
  by $e^{-\dot\epsilon h}$. Both are solved exactly. The other modes do not feel the
  barostat.

## Errors

`MolecularDynamics` raises `InvalidParameter` when `beads` is not a positive integer. With
more than one bead it also raises it for a system with a `movable` column that holds atoms,
for a potential with magnetic moments, and for a `LAMMPS` calculator without
`engine="mdapy"`.

With beads, `run` and `iterate` raise `InvalidParameter` when

- the ensemble is not `"nvt"`, `"npt"` or `"nve"`, or `"nvt"` or `"npt"` has a thermostat
  other than `"langevin"`;
- no temperature is given, or two different ones;
- there are any `controls`;
- `"npt"` has a barostat other than `"iso"`, two different pressures, a box that is not
  periodic in every direction, or a calculator that does not compute the virial.

`thermostat_damping` must be positive in every run, and `math.inf` is allowed only with
beads.

!!! quote "Please cite"
    [Ceriotti et al. (2010)](../reference/references.md#ceriotti2010); at a
    pressure also [Bussi et al. (2009)](../reference/references.md#bussi2009).
