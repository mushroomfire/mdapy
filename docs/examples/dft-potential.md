# A potential from MDAPY's DFT

A machine-learned potential can only be as good as its labels, the energies, forces and
virials it is trained on. This page goes through the whole chain in MDAPY for aluminum:

1. Generate structures as in [Generated training sets for
   aluminum](aluminium-training.md).
2. Label them with MDAPY's [plane-wave DFT](../dft/dft.md) on the GPU.
3. Train a [MIRAP](../simulation/potentials/mirap.md) model on them with
   [mirap](https://github.com/mushroomfire/mirap).
4. Compare the properties of the model with those of the DFT itself.

The comparison covers properties near the perfect crystal (the equation of state, the
elastic constants, the vacancy, a surface and the phonons) and states far from it (the
stacking fault and the compression to 70 % of the volume). The Hugoniot is compared with
experiment. The elastic constants of aluminum need far more k-points than the labels do,
and the last section shows how many.

<!-- needs: mirap -->

## The labels

The training set has two parts. The first is the "generated + crystals" set of the page on
[generated training sets](aluminium-training.md). Two thirds of its atoms come from
`generate_structures`, and one third are perturbed fcc, bcc and hcp crystals. It has 520
cells of 2 to 54 atoms, with 4820 atoms in all.

The generated cells lie far from the crystal, and the perturbed crystals cover volumes
from 85 to 115 % with strains of 5 %. The equation of state, the vacancy and the phonons,
however, probe the crystal at equilibrium. The second part therefore adds 72 cells near
equilibrium, with volumes from 90 to 110 %, strains up to 2 % and atoms displaced by 0.03
Å:

- 48 fcc cells, alternately of 4 and 32 atoms, with 864 atoms in all;
- 24 hcp cells, alternately of 2 and 16 atoms, with 216 atoms in all. They teach the model
  the energy difference between the two packings, which determines the stacking fault.

The test set has 91 cells with 1201 atoms, made from another generation and other
crystals:

<!-- skip-test -->
```python
from mdapy.io import write
from mdapy.mlip import generate_structures

# crystals and mixed: as on the page of generated training sets; near: below
generated = generate_structures("Al", volume=(8.3, 33.2), seed=0).structures
write("train.xyz", mixed([generated, crystals(50, 4800)], [2, 1], 4800))
write("near.xyz", near(51, 48))
write("near-hcp.xyz", near(52, 24, "hcp"))
other = generate_structures("Al", volume=(8.3, 33.2), seed=7).structures
write("test.xyz", mixed([other, crystals(57, 1200)], [2, 1], 1200))
```

`crystals`, `mixed` and `scaled` are the functions of the page on [generated training
sets](aluminium-training.md), here with the number of atoms as an argument. `near` is

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.mlip import perturb
from mdapy.transform import replicate

# scaled: as on the page of generated training sets


def near(seed, cells, kind="fcc"):
    rng = np.random.default_rng(seed)
    unit = (
        build_crystal("fcc", 4.04, elements="Al")
        if kind == "fcc"
        else build_crystal("hcp", 4.04 / np.sqrt(2), elements="Al")
    )
    frames = []
    for k in range(cells):
        crystal = unit if k % 2 == 0 else replicate(unit, (2, 2, 2))
        volume = rng.uniform(0.90, 1.10)
        frames += perturb(
            scaled(crystal, volume), 1, displacement=0.03, strain=0.02, seed=rng
        )
    return frames
```

The whole script is [`dft_training.py`](dft-potential/dft_training.py).

The DFT uses the PBE pseudopotential of aluminum from
[PseudoDojo](http://www.pseudo-dojo.org) 0.4 ([van Setten et al.
2018](../reference/references.md#vansetten2018)) and a cutoff of 600 eV. The spacing of
the k-points is at most 0.15 1/Å, and the smearing is that of Marzari and Vanderbilt with
0.25 eV:

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.io import read_trajectory, write

dft = DFT(600.0, pseudopotentials={"Al": "Al.upf"}, kspacing=0.15,
          smearing="marzari-vanderbilt", sigma=0.25)  # fmt: skip
for name in ("train", "near", "near-hcp", "test"):
    frames = [dft.compute(f, ("energy", "forces", "virial")).attach(f)
              for f in read_trajectory(f"{name}.xyz")]  # fmt: skip
    write(f"{name}-dft.xyz", frames)
```

Each calculation starts from scratch, without the density of another cell. The 520 cells
of the first part and the 91 test cells took 6.3 GPU-hours on two A100 and two H100 GPUs,
37 s per cell on average. A small cell costs more per atom than a large one, because it
needs more k-points. Every calculation converged, in 5 to 35 steps of the self-consistent
iteration, with a median of 7.

The cells near equilibrium needed 5 to 8 steps. On a V100, an fcc cell of 4 atoms took
about 22 s and one of 32 atoms about 80 s. The 24 hcp cells took 1.8 hours on an RTX
A2000.

## The model

A plane-wave DFT counts the energy of the valence electrons relative to the ionic cores of
the pseudopotential. Here the crystal has −63.06 eV per atom, a number that depends on the
pseudopotential and says nothing about aluminum itself. The model therefore learns
energies relative to one isolated atom. The same DFT computes this atom with spin, in a
box of 12 Å and with the Γ point only:

<!-- skip-test -->
```python
import numpy as np

from mdapy import System

atom = System([[6.0, 6.0, 6.0]], np.eye(3) * 12.0, elements="Al")
e_atom = DFT(600.0, pseudopotentials={"Al": "Al.upf"}, kpoints=(1, 1, 1),
             smearing="marzari-vanderbilt", sigma=0.25, magmoms={"Al": 1.0}).compute(atom).energy  # fmt: skip
```

The atom has −59.64 eV. Relative to it, the crystal has −3.43 eV per atom, which is its
binding energy (the cohesive energy from experiment is 3.39 eV). The training cells lie
between −3.43 and 7.08 eV per atom, and a network can easily start from numbers of this
size. The choice does not affect energy differences, so every property below is the same
either way.

Of the 592 training cells, 196 lie within 2 eV per atom of the lowest energy. These are
the crystals and the generated cells close to them. The others are of two kinds:

- dimers and small clusters in vacuum, whose energies are near that of the free atom, 3 to
  5 eV per atom above the crystal;
- cells compressed to as little as half the volume, 5 to 10 eV per atom above the crystal.

In MD, the solid stays far below these energies. Even on the Hugoniot at 50 GPa, it is
only 0.7 eV per atom above its minimum. The cells within 2 eV per atom therefore get a
larger weight in the training, and the others stay in the set. The table compares models
of seed 0, trained with weights from 1 to 50, with the DFT for some of the properties
below:

| Weight | B0 (GPa) | (100) surface (J/m²) | Intrinsic fault (mJ/m²) | Maximum of the slip (mJ/m²) |
|---|---:|---:|---:|---:|
| 1 | 82.5 | 0.947 | 140 | 496 |
| 5 | 80.1 | 0.959 | 146 | 555 |
| 20 | 78.7 | 0.997 | 145 | 583 |
| 50 | 78.4 | 1.054 | 145 | 579 |
| DFT | 78.4 | 1.006 | 143 | 502 |

Even without a weight, the model reproduces the intrinsic stacking fault, because this
depends on the energy of hcp relative to fcc. A larger weight brings the bulk modulus and
the surface energy closer to the DFT, up to a weight of about 20. It also raises the
maximum of the slip by about a sixth, away from the DFT. The cell at this maximum is the
least like the crystal. The models on this page use a weight of 20.

`valid_ratio = 0.1` asks mirap to hold out a tenth of the cells, whose errors show the
progress of the training. mirap keeps all cells of up to 4 atoms in the training, so it
holds out 31 of the 592 cells here. The test cells are not used in the training at all:

<!-- skip-test -->
```python
import math
import subprocess
from pathlib import Path

INPUT = """[model]
preset = "M"
type_names = ["Al"]
cutoff_radial = 6.0
cutoff_angular = 5.0
mole_experts = false

[train]
train_xyz = "train.xyz"
valid_ratio = 0.1
batch_size = 16
epochs = {epochs}
lr = 1e-3
lr_min = 1e-6
stage2_start = 0.67
predict = true
seed = 0
"""
frames = [f.with_info(energy=f.info["energy"] - len(f) * e_atom)
          for name in ("train", "near", "near-hcp")
          for f in read_trajectory(f"{name}-dft.xyz")]  # fmt: skip
lowest = min(f.info["energy"] / len(f) for f in frames)
frames = [f.with_info(weight=20.0) if f.info["energy"] / len(f) < lowest + 2.0 else f
          for f in frames]  # fmt: skip
Path("mirap").mkdir(exist_ok=True)
write("mirap/train.xyz", frames)
epochs = math.ceil(6000 * 16 / (0.9 * len(frames)))  # 6516 steps of 16 cells, see below
Path("mirap/input.toml").write_text(INPUT.format(epochs=epochs))
subprocess.run(["mirap", "train", "input.toml"], cwd="mirap", check=True)
```

Two models, with the seeds 0 and 1, were trained in 275 and 280 s on an RTX A2000. Each
training had 181 epochs of 36 steps, 6516 steps in all. The table lists their root mean
square errors on the 91 test cells, and on the 25 of them that lie within 2 eV per atom of
the lowest energy:

| Model | Energy (meV/atom) | Forces (eV/Å) | Virial (meV/atom) | Energy, the 25 | Forces, the 25 |
|---|---:|---:|---:|---:|---:|
| seed 0 | 56 | 0.173 | 99 | 12.5 | 0.027 |
| seed 1 | 65 | 0.205 | 116 | 10.2 | 0.031 |

Like the training cells, the test cells are generated structures and perturbed crystals,
with two atoms of the first kind for each atom of the second. Their energies are high: 3.4
eV per atom above the lowest in the median, and up to 7.2. Their forces reach 24 eV/Å.

mirap draws the progress and the result of the training from the files it writes:

<!-- skip-test -->
```python
from mirap import plot

plot.curves("mirap/loss.out").savefig("training.png")
predicted = ["mirap/predict/train.npz", "mirap/predict/valid.npz"]
plot.parity(predicted).savefig("parity.png")
```

![The training of the model of seed 0: its loss and its errors against the epoch](images/dft-potential-training.png)

*The training of the model of seed 0. The panels show the loss and the mean absolute
errors of the energy, the forces and the stress against the epoch, for the training cells
and for the cells held out. The second stage of the training starts at epoch 121, where
the loss jumps.*

![The energies, forces and stresses of the model of seed 0 against the DFT](images/dft-potential-parity.png)

*The energies, forces and stresses of the model of seed 0 against those of the DFT, for
the training cells and for the cells held out.*

## Properties

The functions of `mdapy.properties` for [defect
energies](../properties/defect-energies.md) and [phonons](../properties/phonons.md) accept
the DFT and the model in the same way:

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import MIRAP
from mdapy.properties.defects import surface_energy, vacancy_formation_energy
from mdapy.properties.phonons import phonons, primitive_cell
from mdapy.transform import replicate

for calculator in (dft, MIRAP("mirap/mirap.txt")):
    # a0: the lattice parameter of the Birch-Murnaghan fit of seven volumes from
    # 94 to 106 %; then at a0:
    crystal = build_crystal("fcc", a0, elements="Al")
    vacancy = vacancy_formation_energy(
        replicate(crystal, (3, 3, 3)), calculator, max_force=0.01
    )
    surface = surface_energy(crystal, calculator, axis=2, max_force=0.01)
    bands = phonons(primitive_cell(crystal), calculator, supercell=4).band_structure(
        "fcc"
    )
```

| | DFT | DFT, k-points twice as dense | MIRAP, seed 0 | MIRAP, seed 1 |
|---|---:|---:|---:|---:|
| a0 (Å) | 4.038 | 4.036 | 4.038 | 4.037 |
| B0 (GPa) | 78.4 | 77.5 | 78.7 | 78.2 |
| vacancy (eV) | 0.669 | 0.656 | 0.668 | 0.556 |
| (100) surface (J/m²) | 1.006 | 1.008 | 0.997 | 0.916 |
| X, TA and LA (THz) | 5.81, 9.61 | 5.84, 9.66 | 5.92, 9.57 | 5.88, 9.55 |
| L, TA and LA (THz) | 4.16, 9.61 | 4.18, 9.65 | 4.25, 9.53 | 4.29, 9.62 |

[`dft_training.py`](dft-potential/dft_training.py) stores the results of these functions
in `properties-WHO.json`, where `WHO` is the DFT or a model. The following code draws
them:

<!-- skip-test -->
```python
import json

import matplotlib.pyplot as plt
import numpy as np

who = {
    "dft": "DFT",
    "dft-fine": "DFT, k-points twice as dense",
    "mirap_0": "MIRAP, seed 0",
    "mirap_1": "MIRAP, seed 1",
}
style = {
    "dft": ("k", "-"),
    "dft-fine": ("0.55", ":"),
    "mirap_0": ("C0", "--"),
    "mirap_1": ("C1", "--"),
}
props = {k: json.loads(open(f"properties-{k}.json").read()) for k in who}  # fmt: skip
fig, (eos, bands) = plt.subplots(1, 2, figsize=(7, 2.6))
for k, p in props.items():
    color, line = style[k]
    v, e = np.asarray(p["volumes"]), np.asarray(p["energies"])  # Å³ and eV per atom
    eos.plot(v, 1e3 * (e - e.min()), line, marker="o", ms=3, c=color, label=who[k])
    x, y = np.asarray(p["phonon_distances"]), np.asarray(p["phonon_frequencies_THz"])
    for branch in range(y.shape[1]):
        bands.plot(
            x, y[:, branch], line, c=color, label=who[k] if branch == 0 else None
        )
eos.set(xlabel="volume per atom (Å³)", ylabel="energy above the minimum (meV/atom)")
eos.legend()
ticks = props["dft"]["phonon_labels"]  # (distance, name) of the high-symmetry points
bands.set_xticks([d for d, _ in ticks], [name for _, name in ticks])
for d, _ in ticks:
    bands.axvline(d, c="0.85", lw=0.5, zorder=0)
bands.set(xlim=(0, ticks[-1][0]), ylim=(0, None), ylabel="frequency (THz)")
fig.savefig("properties.png", dpi=300)
```

![The equations of state and the phonons of the DFT and of the two models](images/dft-potential.png)

*a: the equation of state, as the energy per atom against the volume per atom, from 94 to
106 % of the volume. b: the phonons along the high-symmetry path of fcc.*

- **The equation of state.** The models agree with the DFT within 0.001 Å in a0 and within
  0.3 GPa in B0. With k-points twice as dense, the DFT itself changes by 0.002 Å and 0.9
  GPa, so the labels are converged well enough for this property.
- **The vacancy and the (100) surface.** For the vacancy, the model of seed 0 agrees
  within 0.002 eV, and that of seed 1 is 0.11 eV too low. For the surface, they are 0.01
  and 0.09 J/m² too low. The two seeds differ from each other about as much as the second
  differs from the DFT. The spread of models trained on the same cells is therefore a
  measure of their uncertainty.
- **The phonons.** Along the path, the root mean square difference between the models and
  the DFT is about 0.10 THz. With k-points twice as dense, the DFT itself changes by 0.06
  THz. The largest differences are about 0.4 THz, in two places where both models are too
  low. One is the longitudinal branch, a third of the way from Γ to X. Most of this
  difference is the k-point error of the DFT: with k-points twice as dense, its frequency
  falls by 0.3 THz as well. The other is the lowest branch between K and Γ, where the
  denser mesh lowers the DFT by only 0.1 THz. Along the whole path, the models are closer
  to the DFT with the denser mesh, within 0.09 THz in the root mean square, than to the
  DFT of their labels.

## Far from the crystal

The next three tests go far from the perfect crystal:

- the generalized stacking fault, for which (111) planes slip along [11̄2] in a slab of 12
  layers, with each point relaxed normal to the planes;
- the cold crystal compressed to 70 % of its volume;
- the Hugoniot, which consists of the states that a shock can reach from the crystal at
  300 K.

The Hugoniot comes from MD of 2048 atoms with the
[Hugoniostat](../simulation/hugoniostat.md) ([Ravelo et al.
2004](../reference/references.md#ravelo2004)) and the same barostat along every axis. Each
pressure runs for 20 ps, and the averages are taken over the last 10 ps:

<!-- skip-test -->
```python
from mdapy.properties.defects import stacking_fault_energy
from mdapy.simulation import MolecularDynamics

# a0: the lattice parameter of the equation of state above

layers = build_crystal("fcc", a0, elements="Al",
                       orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)], repeat=(1, 1, 4))  # fmt: skip
curve = stacking_fault_energy(
    layers, calculator, [a0 * np.sqrt(6) / 2, 0, 0], points=13, max_force=0.01
)
gpu = MIRAP("mirap/mirap.txt", device="cuda")
crystal = build_crystal("fcc", a0, elements="Al", repeat=8)
with MolecularDynamics(crystal, gpu, timestep=0.001) as md:
    md.velocities(600, seed=1)
    md.run(10000, ensemble="npt", temperature=300, pressure=0.0, barostat="iso")
    warm = md.system
    md.run(0)
    ambient = md.thermo[-1]
reference = (ambient["total_energy"][0], ambient["volume"][0], 0.0)
for pressure in (10.0, 20.0, 30.0, 40.0, 50.0):
    with MolecularDynamics(warm, gpu, timestep=0.001) as md:
        md.run(20000, ensemble="nphug", pressure=pressure, barostat="iso",
               hugoniot=reference, thermostat_damping=0.1, barostat_damping=1.0)  # fmt: skip
        late = md.thermo.filter(md.thermo["time"] >= 10.0)
```

![The stacking fault, the compression and the Hugoniot of the DFT, of the two models and of experiment](images/dft-potential-far.png)

*a: the generalized stacking fault on (111) along [11̄2]. b: the pressure against the
volume, for the cold crystal and on the Hugoniot, with the measured Hugoniot of aluminum
1100 ([Marsh 1980](../reference/references.md#marsh1980)). c: the shock velocity against
the particle velocity, with the measured points and the linear fit from the same table.*

- **The stacking fault.** In the DFT, the unstable stacking fault energy, the first
  maximum of the slip, is 175 mJ/m², and the intrinsic fault is 143 mJ/m². The models give
  172 and 169 mJ/m² for the first, and 145 and 146 mJ/m² for the second. No training cell
  contains a fault. An intrinsic fault consists of two planes stacked as in hcp, so its
  energy follows from the energy of hcp relative to fcc. This is 29.6 meV per atom in the
  DFT, and the model learns it from the hcp cells near equilibrium. At the highest maximum
  of the slip, the DFT gives 502 mJ/m², and the models are 16 and 19 % too high, with 583
  and 598 mJ/m².
- **The cold compression.** At 70 % of the volume, the pressure is 60.7 GPa in the DFT,
  and 63.3 and 61.7 GPa in the models. At 80 %, it is 28.5 GPa in the DFT, and 29.1 and
  28.5 GPa in the models.
- **The Hugoniot.** The models follow the measured Hugoniot of aluminum 1100. From 10 to
  50 GPa, their shock velocities lie between 1.7 % below and 0.8 % above the linear fit of
  the measurements. At 50 GPa, the shocked crystal reaches 1300 K. The measurements end at
  a particle velocity of 1.8 km/s, about 38 GPa, so at 40 and 50 GPa the models are
  compared with the extrapolated fit. At 300 K, the crystal of the models is 1.6 % less
  dense than the alloy (2.671 and 2.669 g/cm³ against 2.713).

## Elastic constants and k-points

The elastic constants are the curvature of the energy under small strains. In a metal, a
strain changes the Fermi surface, so the elastic constants need a much denser mesh of
k-points than the energies and forces of the labels.

On the mesh of the labels, 11 × 11 × 11 for the cubic cell, the DFT gives 79, 78 and 28
GPa for C11, C12 and C44. With a mesh twice as dense, it gives 103, 66 and 31 GPa. The
figure shows meshes with 8 to 32 k-points along each axis of the cubic cell of four atoms
([`kconv.py`](dft-potential/kconv.py)):

![C11, C12 and C44 of the DFT against the mesh of k-points, with two smearings](images/dft-potential-kpoints.png){ width="60%" }

*The elastic constants of the DFT against the number of k-points along each axis, with two
smearings. Stars mark the DFT on the mesh of the labels, 11 k-points along each axis, and
on the mesh twice as dense. Diamonds at the right mark the two models.*

Up to about 20 k-points along each axis, the constants jump from mesh to mesh. With the
smearing of the labels, they change little from 24 on, and reach 114, 58 and 33 GPa with
32. With the Gaussian smearing of 0.1 eV, C11 and C44 still vary by about 12 GPa between
24 and 32 k-points. With 32, the two smearings agree within 2 GPa.

| | C11 (GPa) | C12 (GPa) | C44 (GPa) |
|---|---:|---:|---:|
| DFT, the labels' mesh (11³ on the cubic cell) | 79 | 78 | 28 |
| DFT, k-points twice as dense (22³) | 103 | 66 | 31 |
| DFT, 24³ | 117 | 57 | 32 |
| DFT, 32³ | 114 | 58 | 33 |
| MIRAP, seed 0 | 118 | 60 | 35 |
| MIRAP, seed 1 | 117 | 59 | 35 |

*The elastic constants of the DFT and of the models. The DFT uses the smearing of the
labels, Marzari and Vanderbilt with 0.25 eV.*

### Why the phonons need fewer k-points

The phonons depend far less on the mesh. With k-points twice as dense, their frequencies
at X and L change by 0.5 % (see the table under [Properties](#properties)). The largest
change along the path is 0.3 THz, or 6 %, in the longitudinal branch between Γ and X. C11
changes by 30 %. A strain of 1 % changes the energy of the cell by only a few meV. It also
moves bands across the Fermi level, and on a coarse mesh each crossing changes the energy
by a step of about the same size.

A phonon comes from the forces on atoms displaced by 0.01 Å in a supercell of 4 × 4 × 4
primitive cells. These forces vary smoothly, and the supercell makes the mesh denser. The
exception is a Kohn anomaly, a fine feature in the dispersion of a metal where a phonon
spans the Fermi surface. Such features do need dense meshes.

### Smearing

Smearing reduces the number of k-points at the cost of a bias in the energy. A width σ
spreads the occupations of the bands over about σ around the Fermi level. Fewer k-points
then sample the Fermi surface smoothly, and the self-consistent iteration converges more
easily. The computed energy becomes the free energy E − TS at an electronic temperature.
How large σ may be depends on the kind of smearing:

- With the smearing of Marzari and Vanderbilt ("cold") or of Methfessel and Paxton, the
  bias is of high order in σ. Metals use 0.2 to 0.3 eV. VASP, for example, recommends
  ISMEAR = 1 and SIGMA = 0.2 for metals.
- With a Gaussian, the bias is of second order, and 0.05 to 0.1 eV is usual.
- Fermi–Dirac smearing corresponds to a physical electronic temperature.

For labels, it matters most that σ is the same in the whole set. Converge σ and the mesh
together. With a Gaussian or Fermi–Dirac smearing, choose σ so that −TS is about 1 meV per
atom or less, or extrapolate to σ → 0. With cold smearing, the bias is small even where
−TS is not. Here, cold smearing with 0.25 eV and a Gaussian with 0.1 eV give the same
elastic constants on the densest mesh, within 2 GPa.

### Why the models are better than their labels

The models reproduce the elastic constants of the converged DFT, although the DFT on the
mesh of their labels gives other values. On that mesh, the energy of each cell has an
error that jumps from cell to cell, because bands cross the Fermi level. These jumps are
as large as the elastic energy of a strain of 1 %.

The model does not learn the finite differences of the DFT. It is a smooth function of the
atomic positions, fitted to hundreds of cells with strains of up to 5 %. It cannot follow
the jumps, so it averages them out and keeps the smooth curvature below them. This works
only for errors that scatter from cell to cell. If an error is the same in every cell, for
example that of the pseudopotential, the functional or the smearing, the model learns it
as it is.

The jumps are a property of aluminum and not of the code. With the same cell,
pseudopotential, mesh and Gaussian smearing, Quantum ESPRESSO gives 156.8 and 123.4 GPa
for C11 with 16 and 24 k-points along each axis, and MDAPY gives 157.0 and 123.7 GPa.

## Running it

<!-- skip-test -->
```bash
python dft_training.py sets
python dft_training.py atom
python dft_training.py label train 0 4  # and 1 4, 2 4, 3 4: on four GPUs; then near, near-hcp and test
python dft_training.py train 0        # and 1
python dft_training.py errors
python dft_training.py properties dft  # and dft-fine, mirap_0, mirap_1
python dft_training.py hugoniot 0     # and 1
python kconv.py 8 12 16 20 24 28 32  # Gaussian 0.1 eV
SMEARING=marzari-vanderbilt SIGMA=0.25 python kconv.py 8 10 12 14 16 20 24 32
python figures.py . images
```

The scripts are [`dft_training.py`](dft-potential/dft_training.py),
[`kconv.py`](dft-potential/kconv.py) and [`figures.py`](dft-potential/figures.py).

With the DFT, the properties took 34 minutes on an H100 with the mesh of the labels, and
two hours on an A100 with the mesh twice as dense. Most of this time goes into the vacancy
with its 107 atoms. The stacking fault took another 4.4 hours on a V100, or 2 hours on a
GH200. With a model, the properties take a second and the Hugoniot of five points takes 4
to 6 minutes on an RTX A2000.

## See also

- [The DFT calculator](../dft/dft.md), its [verification](../dft/verification.md) and its
  [speed](../performance/dft.md).
- [Generated training sets for aluminum](aluminium-training.md), with the same structures
  labeled by a universal MIRAP model.
- [MIRAP](../simulation/potentials/mirap.md).

!!! quote "Please cite"
    For the pseudopotentials, cite [van Setten et al.
    (2018)](../reference/references.md#vansetten2018). For the model, cite MIRAP, as
    [mirap's README](https://github.com/mushroomfire/mirap#citation) asks.

Next, in Many calculations: [Screening alloys in many processes](high-throughput.md).
