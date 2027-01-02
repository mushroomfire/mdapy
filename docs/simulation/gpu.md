<!-- needs: gpu -->

# On the GPU

<p class="runs-on" markdown>**Runs on** an NVIDIA or AMD GPU, with the [GPU part of MDAPY](../getting-started/installation.md#on-a-gpu)</p>

A GPU makes molecular dynamics fast enough for systems of hundreds of thousands to millions
of atoms. To use it, create the potential with `device="cuda"` and leave the rest of the
script as it is. `MolecularDynamics` sees where the potential is and runs the whole
simulation there. The name is `"cuda"` on AMD GPUs too.

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics

potential = EAM.zhou(["Cu"], device="cuda")  # mixed precision
crystal = build_crystal(
    "fcc", 3.615, elements="Cu", repeat=(40, 40, 40)
)  # 256 000 atoms

with MolecularDynamics(crystal, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(5000, ensemble="npt", temperature=300, pressure=0.0, thermo=100)
    hot = md.system
```

You read the results from `thermo`, `frames`, `iterate` and `system`, as in a [run on the
processor](running.md#results). The atoms stay on the card during the run and are copied
back only when a frame is saved or you ask for the system.

By default the GPU computes in mixed precision, which is faster than double precision. To
see whether this harms a simulation, run copper at constant energy in both and compare how
well the total energy is conserved:

```python
import numpy as np
from mdapy.visualization import plot

energies = {}
for precision in ("mixed", "double"):
    copper = EAM.zhou(["Cu"], device="cuda", precision=precision)
    with MolecularDynamics(crystal, copper, timestep=0.002) as md:
        md.velocities(600, seed=1)
        md.run(5000, thermo=50)
        thermo = md.thermo
    energies[precision] = (thermo["time"], thermo["total_energy"] / len(crystal))

with plot.style():
    fig, ax = plot.figure("single")
    for precision, (time, energy) in energies.items():
        ax.plot(time, 1e6 * (energy - energy[1]), label=precision)
    ax.set(xlabel="Time (ps)", ylabel="Total energy − at 0.1 ps (µeV/atom)")
    ax.legend()
    plot.save(fig, "images/gpu-energy", formats=("png",))
```

![Total energy at constant energy in mixed and double precision](images/gpu-energy.png)

*The change of the total energy of 256 000 copper atoms since 0.1 ps, in a simulation at
constant energy started at 600 K. The change in the first picosecond is the same in both
precisions: it is the error of the 2 fs time step while the atoms leave their perfect
lattice sites. After that, the energy stays within 0.2 µeV per atom in double precision and
drifts by less than 0.1 µeV per atom per ps in mixed precision.*

## Installing the GPU part

The code for the GPU is a separate package that you install once, with the command for your
card in [Installation](../getting-started/installation.md#on-a-gpu). To check that it
works, call `mdapy.show_versions()`: the row `GPU part` names the package and the GPU it
found.

## Potentials

These calculators have a version for the GPU:

| Calculator | What the GPU version covers |
|---|---|
| [`EAM`](potentials/eam.md), `EAM.zhou` and their average atoms | files of `eam/alloy` and `eam/fs`, and funcfl files of `eam` |
| [`LennardJones`, `Morse`, `UhlenbeckFord`](potentials/pair-potentials.md) | everything, including `shift` and, where the potential has them, the mixing rules |
| [`ZBL`](potentials/pair-potentials.md) | everything |
| [`ADP`](potentials/adp.md) | everything |
| [`Tersoff`](potentials/tersoff.md), [`StillingerWeber`](potentials/stillinger-weber.md) | everything; energies and virials of single atoms are divided as on the processor |
| [`MEAM`](potentials/meam.md) | every reference structure and option, including screening beyond rc. The densities of the atoms are in double precision also in mixed precision |
| [`NEP`](potentials/nep.md) | NEP4 with and without ZBL, harmonics up to l = 8, and the four- and five-body terms, with at most 20 functions of each kind. `descriptors` is computed on the processor |
| [`MIRAP`](potentials/mirap.md) | every model file of mirap; for [magnetic models](potentials/mirap.md#magnetic-models) up to a certain size. [MIRAP-X](potentials/mirap.md#mirap-x) models run on the GPU only. `descriptors` is computed on the processor |
| [`D3`](potentials/d3.md) | everything; it finds its own pairs and needs no neighbor list |
| [`MeasuredScattering`](structure-refinement.md) | everything, in one process; it finds its own pairs too |
| [`SpinHamiltonian`](spin-lattice.md) | the magnetic moments and their dynamics, in double precision |
| [`Overlay`](potentials/overlay.md) | sums of the potentials above, except MIRAP. All parts need `device="cuda"` and the same elements in the same order |

They all take two parameters:

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `device` | str | `"cpu"` | `"cpu"` for the processor or `"cuda"` for the GPU |
| `precision` | str | `"mixed"` on the GPU | `"mixed"` computes the distance and the terms of each pair, and the network of NEP and MIRAP, in single precision, but keeps positions, velocities and all sums in double, like the mixed precision of the GPU package of LAMMPS. `"double"` uses double precision throughout, as the processor always does |

The other calculators decide for themselves where they compute: [`DFT`](../dft/dft.md)
always on the GPU, a [PyTorch model](potentials/torch.md) on its own `device`, and `VASP`,
`LAMMPS` and ASE calculators according to their own settings.

You can also call `compute` of a potential on the GPU without a simulation. It copies the
atoms to the card, builds its own [neighbor list](../structures/neighbor.md) and copies the
results back; a list that you pass as `neighbors` is ignored. The list includes a skin of
1 Å beyond the cutoff, so that the next system with the same number of atoms can use it
again if the atoms have moved little.

Here the box may be small, even a cell of one atom. If it is thinner than the cutoff plus
the skin along a periodic direction, MDAPY computes the smallest supercell that is thick
enough and returns the results for one copy: the mean over the copies for each atom, and
the energy and the virial divided by the number of copies.

## Precision

The table compares both precisions with the results of the processor:

| | Mixed | Double |
|---|---|---|
| Force on each atom | within about 1e-6 of the largest force, up to 6e-6 for Tersoff and MEAM | equal to rounding, 1e-14 |
| Energy | each atom within about 2e-6 of the largest atomic energy, the total within 1e-6 | equal to rounding |
| Total virial | within about 1e-5 of its largest component; the relative error is larger near zero pressure, where its terms cancel | equal to rounding |
| Molecular dynamics | the same trajectory until rounding errors grow | the same trajectory step by step, in every ensemble |

These errors do not grow with the box, because MDAPY stores each position in single
precision relative to a cell of the neighbor list, only a few Å away.

There are two cases to know about:

- **A potential that jumps at its cutoff**, such as `LennardJones` and `Morse` without
  `shift`. A pair whose distance is within rounding of the cutoff, some 1e-6 Å, may be
  counted on the GPU and not on the processor, or the other way round.
- **Double precision on a consumer GPU.** Such cards are much slower in double than in
  single precision, so prefer mixed precision there.

Random forces do not change this comparison. For the same `seed`, Langevin dynamics draws the
same random numbers on the GPU as on the processor.

Some calculations need more digits than mixed precision has. The [elastic
constants](../properties/elastic-constants.md), also [under
pressure](../properties/elastic-pressure.md) and [at a
temperature](../properties/thermal-elastic.md), and the [quasi-harmonic
approximation](../properties/quasi-harmonic.md) relax atoms very tightly and compare cells that
differ little. For these MDAPY computes with your potential in double precision on the same GPU,
whatever its `precision`; molecular dynamics keeps the one you chose. In your own calls of
[`minimize`](minimize.md), use `precision="double"` for a `max_force` below about 1e-5 eV/Å, which
mixed precision may not reach.

## Molecular dynamics

With a potential of the table above, both the forces and the time steps are computed on the
GPU. Everything that [MDAPY's own dynamics](ensembles.md#how-mdapy-integrates) can do on the
processor works there too: every ensemble (`"nve"`, `"nvt"`, `"npt"`, `"nph"`, `"nphug"` and
`"msst"`), every barostat, both thermostats, a `movable` column and the
[controls](controls.md). Only [path integrals](pimd.md) differ: the GPU computes their forces,
and the processor moves the beads.

Other calculators that use a GPU, such as the [plane-wave DFT](../dft/dft.md) and PyTorch
models, compute only the forces there. The processor then moves the atoms, which takes
almost no time compared with such forces.

The box may have any size, down to a cell of one atom, and gives the same results as on the
processor. While it is thinner than the cutoff plus the skin along a periodic direction, the
GPU computes the forces in the supercell described above. A barostat may take the box across
that limit in the middle of a simulation. Such a box takes about as long as its supercell, so
with only a few atoms the processor can be faster. In [spin-lattice MD](spin-lattice.md) with
a `SpinHamiltonian`, the processor turns the moments while the box is that thin.
[Several GPUs](processes.md#with-a-gpu-each) cannot share such a box.

## Phonons

The [thermal conductivity from phonons](../properties/thermal-conductivity.md#on-a-gpu) needs
no simulation and no potential, only force constants. It also runs on a GPU, with its own
`device` argument, in double precision by default.

## Errors

Creating a potential with `device="cuda"` raises `InvalidParameter` when MDAPY has no GPU
part, when it finds no GPU, or when `device` or `precision` has a value that is not in the
table above. Asking for `"mixed"` on the processor raises it too.

`MolecularDynamics` raises `CalculationFailed` when the positions, the energy or the forces
are no longer finite.

When the GPU runs out of memory you get a `MemoryError` that says how much was asked for and
how much is free. Use a smaller system, [several GPUs](processes.md#with-a-gpu-each) or, if
you were using double precision, mixed precision.

See also: [Molecular dynamics on the GPU](../performance/gpu.md) shows how fast it is.
