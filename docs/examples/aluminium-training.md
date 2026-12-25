# Generated training sets for aluminum

[Generated structures](../mlip/generation.md) are an alternative to the usual training
sets of perturbed crystals and molecular dynamics. How well does a machine-learned
potential learn from them, and how many structures are enough?

This page answers both questions for aluminum with a teacher and its students. The teacher
is the universal [MIRAP](../simulation/potentials/mirap.md) model of tier L, which labels
every structure in place of DFT. The students are MIRAP models of tier M, trained with
[mirap](https://github.com/mushroomfire/mirap) on five kinds of training sets. The page
compares them with the teacher on structures that none of them was trained on: crystals,
defects, compressed and expanded solids, liquids, surfaces, grain boundaries and a
cluster. It also lets each student run its own MD.

You need one GPU and mirap. The page took 6.4 hours on an NVIDIA V100 with 16 cores: 1.7
hours for the training sets, with the teacher on the CPU, 4.5 hours for the 120 trainings,
and 10 minutes for the rest.

<!-- needs: mirap -->
<!-- needs: gpu -->

## The teacher

The teacher is a [MIRAP](../simulation/potentials/mirap.md) calculator on the CPU. It
labels frames with their energy, forces and virial, and it also runs MD:

```python
import numpy as np
from mdapy.calculators import MIRAP

# https://github.com/mushroomfire/MIRAP_models/releases/download/v1.0/mirap-l-omat.txt.xz
teacher = MIRAP("mirap-l-omat.txt.xz")


def labelled(frames):
    """The frames with the energy, forces and virial of the teacher."""
    out = []
    for frame in frames:
        found = teacher.compute(frame, ("energy", "forces", "virial"))
        out.append(
            frame.with_columns(forces=found.forces).with_info(
                energy=found.energy, virial=found.virial
            )
        )
    return out
```

[MD](../simulation/running.md) runs in MDAPY, with the teacher or with a student:

```python
from mdapy.errors import CalculationFailed
from mdapy.neighbor import NeighborList
from mdapy.simulation import MolecularDynamics


def md(system, calculator, temperature, steps, every, start=0, seed=1):
    """Langevin dynamics of 2 fs steps: a snapshot every `every` steps after
    the first `start`, up to one with two atoms closer than 1.5 Å."""
    with MolecularDynamics(system, calculator, timestep=0.002) as run:
        run.velocities(temperature, seed=seed)
        try:
            run.run(
                steps,
                ensemble="nvt",
                temperature=temperature,
                thermostat="langevin",
                seed=seed,
                thermo=steps,
                save_every=every,
            )
        except CalculationFailed:  # a model that fails: its snapshots so far
            pass
        frames = [f for f in run.frames if f.info["timestep"] > start]
    out = []
    for frame in frames:
        if len(NeighborList.build(frame, 1.5).j):
            break
        kept = frame.select("element", "positions")
        out.append(kept.with_info(timestep=None, time=None))
    return out
```

## Training sets

There are five kinds of training sets, each with about 4800 atoms. Each is made three
times with different seeds:

- **crystals**: fcc, bcc and hcp cells of 32 to 54 atoms at 0.85 to 1.15 times the volume
  of the crystal. [`perturb`](../mlip/perturbation.md) displaces their atoms and strains
  their boxes.
- **MD**: snapshots from MD of 32 atoms with the teacher, from 300 K in the crystal to
  2500 K in the liquid.
- **generated, no vacuum**: periodic cells from `generate_structures`, without slabs or
  clusters.
- **generated**: `generate_structures` with its defaults, where a fifth of the cells are
  slabs or clusters.
- **generated + crystals**: two thirds of the atoms are from generated structures and one
  third from crystals. Frames within 0.5 eV/atom of the lowest energy per atom have three
  times the weight in the training.

The generated structures cover half to twice the volume per atom of the crystal, which is
16.6 Å³. By default, one generation makes 1000 structures with some 7000 atoms, and the
sets use the first of them.

```python
from mdapy.build import build_crystal
from mdapy.mlip import generate_structures, perturb

VOLUME = (8.3, 33.2)
BUDGET = 4800
SEEDS = (0, 1, 2)
fcc = build_crystal("fcc", 4.05, elements="Al", repeat=(2, 2, 2))
bcc = build_crystal("bcc", 3.24, elements="Al", repeat=(3, 3, 3))
hcp = build_crystal("hcp", 2.86, elements="Al", repeat=(3, 2, 2))


def first(frames, atoms=BUDGET):
    """The first frames, up to the number of atoms."""
    out, count = [], 0
    for frame in frames:
        if count >= atoms:
            break
        out.append(frame)
        count += len(frame)
    return out


def scaled(system, factor):
    """The system with its volume times factor."""
    matrix = system.box.matrix * factor ** (1 / 3)
    return system.with_box(matrix, scale_positions=True)


def crystals(seed):
    rng = np.random.default_rng(seed)
    kinds = [(fcc, 0.1), (fcc, 0.25), (bcc, 0.15), (hcp, 0.15)]
    frames = []
    for k in range(160):
        crystal, displacement = kinds[k % 4]
        volume = np.exp(rng.uniform(np.log(0.85), np.log(1.15)))
        frames += perturb(
            scaled(crystal, volume), 1, displacement=displacement, strain=0.05, seed=rng
        )
    return first(frames)


def sampled_by_md(seed):
    """Snapshots every 60 fs of seven runs, taken from each in turn."""
    conditions = [(300, 1.0), (600, 1.0), (900, 0.95), (900, 1.05), (1200, 1.0)]
    conditions += [(1500, 1.1), (2500, 1.15)]
    runs = [
        md(scaled(fcc, v), teacher, t, 1060, 30, start=400, seed=100 * seed + k + 1)
        for k, (t, v) in enumerate(conditions)
    ]
    return first([run[i] for i in range(22) for run in runs])


def mixed(parts, shares):
    """The frames of the parts in turn, so that the atoms of each part keep
    its share in every first part of the set, until one runs out."""
    taken, atoms, out = [0] * len(parts), [0] * len(parts), []
    while sum(atoms) < BUDGET:
        k = min(range(len(parts)), key=lambda k: atoms[k] / shares[k])
        if taken[k] == len(parts[k]):
            break
        out.append(parts[k][taken[k]])
        taken[k] += 1
        atoms[k] += len(out[-1])
    return out


def training_sets(seed):
    generated = generate_structures("Al", volume=VOLUME, seed=seed).structures
    periodic = generate_structures("Al", volume=VOLUME, vacuum=0.0, seed=seed)
    periodic = periodic.structures
    return {
        "crystals": crystals(seed),
        "MD": sampled_by_md(seed),
        "generated, no vacuum": first(periodic),
        "generated": first(generated),
        "generated + crystals": mixed([generated, crystals(seed + 50)], [2, 1]),
    }
```

The next block labels each set and writes it as an extended XYZ file. The frames keep
their order, so the smaller sets are the first frames of these files:

```python
from pathlib import Path
from mdapy.io import write

Path("train").mkdir(exist_ok=True)
for seed in SEEDS:
    for name, frames in training_sets(seed).items():
        frames = labelled(frames)
        if name == "generated + crystals":
            energies = [f.info["energy"] / len(f) for f in frames]
            low = min(energies) + 0.5
            frames = [
                f.with_info(weight=3.0) if e < low else f
                for f, e in zip(frames, energies, strict=True)
            ]
        write(f"train/{name}_{seed}.xyz", frames)
        atoms = sum(len(f) for f in frames)
        print(f"{name:21s} seed {seed}: {len(frames):3d} frames, {atoms} atoms")
```

```text
crystals              seed 0: 135 frames, 4804 atoms
MD                    seed 0: 150 frames, 4800 atoms
generated, no vacuum  seed 0: 631 frames, 4800 atoms
generated             seed 0: 730 frames, 4809 atoms
generated + crystals  seed 0: 520 frames, 4820 atoms
crystals              seed 1: 135 frames, 4804 atoms
MD                    seed 1: 150 frames, 4800 atoms
generated, no vacuum  seed 1: 689 frames, 4804 atoms
generated             seed 1: 686 frames, 4800 atoms
generated + crystals  seed 1: 478 frames, 4807 atoms
crystals              seed 2: 135 frames, 4804 atoms
MD                    seed 2: 150 frames, 4800 atoms
generated, no vacuum  seed 2: 624 frames, 4814 atoms
generated             seed 2: 713 frames, 4800 atoms
generated + crystals  seed 2: 497 frames, 4822 atoms
```

Every set has about 4800 atoms, but they are divided differently. The crystals are 135
frames and MD is 150. The two purely generated sets are 624 to 730 small cells with about
7 atoms on average.

## Test structures

The tests are fifteen sets of structures in five groups, labeled by the teacher. None of
them occurs in a training set:

```python
from mdapy import Box
from mdapy.build import add_interstitials, add_vacuum, build_polycrystal


def crystal(structure, a, repeat):
    return build_crystal(structure, a, elements="Al", repeat=repeat)


def shaken(system, count, displacement, seed):
    return perturb(system, count, displacement=displacement, strain=0.0, seed=seed)


fcc3 = crystal("fcc", 4.05, (3, 3, 3))
vacancy = fcc3.filter(np.arange(len(fcc3)) != 0)
interstitial = add_interstitials(fcc3, "Al", 1, min_distance=1.9, seed=2)
s100 = add_vacuum(crystal("fcc", 4.05, (3, 3, 4)), 12.0)
ORIENTATION_111 = [[1, -1, 0], [1, 1, -2], [1, 1, 1]]
s111 = build_crystal(
    "fcc", 4.05, elements="Al", orientation=ORIENTATION_111, repeat=(2, 1, 2)
)
s111 = add_vacuum(s111, 12.0)
grains = build_polycrystal(fcc, Box(np.eye(3) * 18.0), 3, min_distance=2.2, seed=1)
cluster = fcc
for axis in range(3):
    cluster = add_vacuum(cluster, 10.0, axis=axis)
# a solid-liquid interface: the upper half melted with the lower one held
# by the movable column, then all of it at 900 K
slab = scaled(crystal("fcc", 4.05, (3, 3, 8)), 1.06)
lower = slab["positions"][:, 2] < slab.box.matrix[2, 2] / 2
held = slab.with_columns(movable=np.repeat(~lower[:, None], 3, axis=1))
melted = md(held, teacher, 2200, 400, 400, seed=1003)[-1]

tests = {
    "MD 300 K": md(fcc3, teacher, 300, 800, 100, start=500, seed=1000),
    "bcc": shaken(crystal("bcc", 3.24, (3, 3, 3)), 4, 0.1, 4),
    "hcp": shaken(crystal("hcp", 2.86, (3, 2, 2)), 4, 0.1, 5),
    "vacancy": shaken(vacancy, 4, 0.08, 12),
    "fcc 0.8 V0": shaken(scaled(fcc3, 0.8), 4, 0.08, 7),
    "interstitial": shaken(interstitial, 4, 0.08, 13),
    "fcc 0.6 V0": shaken(scaled(fcc3, 0.6), 4, 0.07, 6),
    "fcc 1.3 V0": shaken(scaled(fcc3, 1.3), 4, 0.12, 8),
    "MD 900 K": md(scaled(fcc3, 1.03), teacher, 900, 800, 100, start=500, seed=1001),
    "liquid 1600 K": md(
        scaled(fcc3, 1.12), teacher, 1600, 1100, 100, start=800, seed=1002
    ),
    "surface (100)": shaken(s100, 3, 0.08, 9),
    "surface (111)": shaken(s111, 3, 0.08, 10),
    "grain boundaries": shaken(grains, 2, 0.05, 11),
    "solid-liquid": md(melted, teacher, 900, 120, 40, seed=1004),
    "cluster": shaken(cluster, 4, 0.1, 14),
}
tests = {name: labelled(frames) for name, frames in tests.items()}
write("tests.xyz", [frame for frames in tests.values() for frame in frames])
GROUPS = {
    "equilibrium": ["MD 300 K", "bcc", "hcp", "vacancy", "fcc 0.8 V0"],
    "interstitial": ["interstitial"],
    "extreme": ["fcc 0.6 V0", "fcc 1.3 V0", "MD 900 K", "liquid 1600 K"],
    "interfaces": [
        "surface (100)",
        "surface (111)",
        "grain boundaries",
        "solid-liquid",
    ],
    "cluster": ["cluster"],
}
```

## Training

Each set, and its first 600, 1200 and 2400 atoms, train two MIRAP models with different
random seeds. The model and the schedule are always the same: 16 frames in each step, 6000
steps whatever the size of the set, and a learning rate of 3e-3. These values were chosen
by the errors on structures of the third seed that were held out from the training, in
comparison with 2000 steps, with 4, 8 and 32 frames in each step and with learning rates
of 3e-4 and 1e-3. The test structures were never used for this choice.

All the frames of a set are used for the training, and none are held out, because the test
structures judge the models. mirap reads the test structures as its validation set but
only reports their errors at the end. Six trainings share the GPU at a time:

```python
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from mdapy.io import read_trajectory

INPUT = """[model]
preset = "M"
type_names = ["Al"]
cutoff_radial = 6.0
cutoff_angular = 5.0
mole_experts = false

[train]
train_xyz = "train.xyz"
valid_xyz = "../../tests.xyz"
batch_size = {batch}
epochs = {epochs}
lr = 3e-3
lr_min = 1e-6
stage2_start = 0.67
eval_every = {epochs}
checkpoint_every = 0
seed = {run}
"""
BATCH = 16  # frames in each step
STEPS = 6000  # steps of each training, whatever the size of its set
NAMES = ["crystals", "MD", "generated, no vacuum", "generated", "generated + crystals"]


def train(name, seed, budget, run):
    """A MIRAP model of the first frames of a training set up to the budget of
    atoms: its file, and the atoms it was trained on."""
    folder = Path("runs") / f"{name}_{seed}_{budget}_{run}"
    folder.mkdir(parents=True, exist_ok=True)
    frames = first(read_trajectory(f"train/{name}_{seed}.xyz"), budget)
    atoms = sum(len(f) for f in frames)
    write(folder / "train.xyz", frames)
    epochs = math.ceil(STEPS * BATCH / len(frames))
    text = INPUT.format(batch=BATCH, epochs=epochs, run=run)
    (folder / "input.toml").write_text(text)
    command = ["mirap", "train", "input.toml"]
    subprocess.run(command, cwd=folder, check=True, capture_output=True)
    return folder / "mirap.txt", atoms


jobs = [
    (name, seed, budget, run)
    for name in NAMES
    for seed in SEEDS
    for budget in (600, 1200, 2400, BUDGET)
    for run in (0, 1)
]
with ThreadPoolExecutor(6) as pool:
    models = dict(zip(jobs, pool.map(lambda job: train(*job), jobs), strict=True))
```

## Errors on the test structures

The next block computes the root mean square errors of the forces and energies for the
models of the largest sets. Each number is the mean over the six models of a kind and over
the test sets of a group:

```python
import polars as pl
from mdapy.mlip import predict

rows = []
for (name, seed, budget, run), (path, atoms) in models.items():
    student = MIRAP(path)
    row = {"set": name, "budget": budget, "atoms": atoms}
    for test, frames in tests.items():
        rmse = predict(frames, student).rmse()
        row[f"F {test}"] = 1000 * rmse["forces"]
        row[f"E {test}"] = 1000 * rmse["energy"]
    rows.append(row)
errors = pl.DataFrame(rows)

largest = errors.filter(pl.col("budget") == BUDGET)
print("forces (meV/Å) | energies (meV/atom)")
print(" " * 21 + "".join(f"{group:>14s}" for group in GROUPS))
for name in NAMES:
    part = largest.filter(pl.col("set") == name)
    cells = [
        f"{np.mean([part['F ' + t].mean() for t in members]):5.0f} |"
        f"{np.mean([part['E ' + t].mean() for t in members]):5.0f}"
        for members in GROUPS.values()
    ]
    print(f"{name:21s}" + "".join(f"{c:>14s}" for c in cells))
```

```text
forces (meV/Å) | energies (meV/atom)
                        equilibrium  interstitial       extreme    interfaces       cluster
crystals                   5 |    0    347 |    6     62 |   11     92 |   13    649 |  326
MD                        12 |    8    485 |   22     71 |  138     45 |   13    360 |  354
generated, no vacuum      15 |    4     31 |    3     29 |    5     35 |    5    109 |   64
generated                 16 |    4     46 |    5     31 |    5     44 |    5    155 |   13
generated + crystals       6 |    1     40 |    1     20 |    5     38 |    4    188 |   23
```

Near equilibrium, the models trained on perturbed crystals are the best, with 5 meV/Å. Far
from their training structures, the models of crystals and of MD fail. For an interstitial
atom, the force errors are 0.35 and 0.49 eV/Å. Both also fail for the cluster, and MD has
an energy error of 138 meV/atom in the extreme group.

The generated sets cover all of these cases. The default, which includes slabs and
clusters, reduces the energy error of the cluster to a fifth. The force errors, however,
become larger, 155 against 109 meV/Å for the cluster and 44 against 35 meV/Å for the
interfaces.

Generated structures with a third of crystals come close to the pure crystals at
equilibrium, with 6 meV/Å and 1 meV/atom. In every group except the cluster, their energy
errors are the lowest or close to the lowest.

The next figure shows the mean over the fifteen test sets against the number of atoms in
the training set:

```python
from mdapy.visualization import plot

curves = (
    errors.with_columns(
        F=pl.mean_horizontal(pl.col("^F .*$")),
        E=pl.mean_horizontal(pl.col("^E .*$")),
    )
    .group_by("set", "budget")
    .agg(pl.col("atoms", "F", "E").mean())
    .sort("budget")
)
with plot.style():
    fig, axes = plot.figure("double", ncols=2)
    for name in NAMES:
        part = curves.filter(pl.col("set") == name)
        axes[0].plot(part["atoms"], part["F"], marker="o", label=name)
        axes[1].plot(part["atoms"], part["E"], marker="o", label=name)
    axes[0].set_ylabel("Force RMSE (meV/Å)")
    axes[1].set_ylabel("Energy RMSE (meV/atom)")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks([600, 1200, 2400, 4800], ["600", "1200", "2400", "4800"])
        ax.set_xlabel("Atoms in the training set")
        ax.set_ylim(bottom=0)
    axes[1].legend()
    plot.save(fig, "images/aluminium-learning", formats=("png",))
```

![Learning curves of the five training sets](images/aluminium-learning.png)

*The mean errors of the forces and energies over the fifteen test sets, against the number
of atoms in the training set.*

The force errors of crystals and MD hardly fall after 1200 atoms and stay near 100 meV/Å,
because more structures of the same kind add little. The force errors of the generated
sets fall steadily and reach 31 and 39 meV/Å at 4800 atoms.

Generated structures with crystals have the lowest energy errors at every size. They are
below 10 meV/atom from 600 atoms on and 4 meV/atom at 4800. Their force errors are the
lowest up to 1200 atoms and within 2 meV/Å of the lowest beyond that, and they are still
falling at 4800 atoms.

The next figure compares one model with the teacher on every test structure. It is the
first model of the largest set of generated structures with crystals:

```python
path, _ = models[("generated + crystals", 0, BUDGET, 0)]
student = MIRAP(path)
with plot.style():
    fig, (left, right) = plot.figure("double", ncols=2)
    for group, members in GROUPS.items():
        p = predict([frame for test in members for frame in tests[test]], student)
        for ax, values, unit in (
            (left, p.energy, "meV/atom"),
            (right, p.forces, "meV/Å"),
        ):
            plot.parity(
                values[:, 0], values[:, 1], ax=ax, label=group, unit=unit, scale=1000
            )
    left.set_xlabel("Teacher energy (eV/atom)")
    left.set_ylabel("Student energy (eV/atom)")
    right.set_xlabel("Teacher force (eV/Å)")
    right.set_ylabel("Student force (eV/Å)")
    plot.save(fig, "images/aluminium-parity", formats=("png",))
```

![Energies and forces of a model of generated structures and crystals against the teacher](images/aluminium-parity.png)

*The energies and forces of the student against those of the teacher, colored by group.
The errors are 0.6 to 13 meV/atom and 7 to 33 meV/Å in every group except the cluster,
which has 26 meV/atom and 148 meV/Å. The forces range from below 1 eV/Å in the cluster to
16 eV/Å around the interstitial atom, the largest in the tests.*

## Properties

Small errors on test structures do not guarantee good properties, so the next block
computes the properties directly. They are the lattice constant, the elastic constants,
the vacancy formation energy, two surface energies, and the energies of bcc and of
compressed fcc relative to the crystal. The table lists the values of the teacher and, for
each kind of set, the mean absolute difference between the models of the largest sets and
the teacher:

```python
from mdapy.properties.elastic import elastic_constants
from mdapy.simulation import minimize
from mdapy.properties.defects import surface_energy, vacancy_formation_energy


def attempt(compute):
    """The value, or NaN where the calculation fails, as it may with a poor
    model."""
    try:
        return float(compute())
    except Exception:
        return np.nan


def properties(calculator):
    def energy(system):
        return calculator.compute(system, ("energy",)).energy / len(system)

    def relaxed(structure, a):
        start = build_crystal(structure, a, elements="Al")
        return minimize(start, calculator, cell="full", max_force=1e-3).system

    def fcc_cell(a, **options):
        return build_crystal("fcc", a, elements="Al", **options)

    def elastic(i, j):
        cell = fcc_cell(a, repeat=(2, 2, 2))
        return elastic_constants(cell, calculator, relax=False).constants[i, j]

    def vacancy():
        cell = fcc_cell(a, repeat=(3, 3, 3))
        return vacancy_formation_energy(cell, calculator, max_force=1e-3).energy

    def surface(**options):
        cell = fcc_cell(a, **options)
        return surface_energy(cell, calculator, max_force=1e-3).energy

    def lattice_constant():
        cell = relaxed("fcc", 4.05)
        return (4 * cell.box.volume / len(cell)) ** (1 / 3)

    a = attempt(lattice_constant)
    return {
        "a (Å)": a,
        "C11 (GPa)": attempt(lambda: elastic(0, 0)),
        "C12 (GPa)": attempt(lambda: elastic(0, 1)),
        "C44 (GPa)": attempt(lambda: elastic(3, 3)),
        "E_vac (eV)": attempt(vacancy),
        "γ100 (J/m²)": attempt(lambda: surface(repeat=(2, 2, 4))),
        "γ111 (J/m²)": attempt(
            lambda: surface(orientation=ORIENTATION_111, repeat=(2, 1, 3))
        ),
        "bcc (meV)": attempt(
            lambda: 1000 * (energy(relaxed("bcc", 3.24)) - energy(relaxed("fcc", 4.05)))
        ),
        "0.6 V0 (meV)": attempt(
            lambda: 1000 * (energy(scaled(fcc_cell(a), 0.6)) - energy(fcc_cell(a)))
        ),
    }


reference = properties(teacher)
found = pl.DataFrame(
    [
        {"set": name} | properties(MIRAP(path))
        for (name, seed, budget, run), (path, atoms) in models.items()
        if budget == BUDGET
    ]
)
print(f"{'':21s}" + "".join(f"{key:>13s}" for key in reference))
print(f"{'teacher':21s}" + "".join(f"{v:13.3f}" for v in reference.values()))
for name in NAMES:
    part = found.filter(pl.col("set") == name)
    cells = [
        np.nanmean(np.abs(part[key].to_numpy() - value))
        for key, value in reference.items()
    ]
    print(f"{name:21s}" + "".join(f"{c:13.3f}" for c in cells))
```

```text
                             a (Å)    C11 (GPa)    C12 (GPa)    C44 (GPa)   E_vac (eV)  γ100 (J/m²)  γ111 (J/m²)    bcc (meV) 0.6 V0 (meV)
teacher                      4.033      116.438       56.834       33.757        0.722        0.927        0.767       84.356     1672.797
crystals                     0.000        0.443        0.240        0.138        0.060        0.130        0.179        0.040       34.308
MD                           0.001        2.333        1.076        1.102        0.055        0.175        0.133       16.065      576.770
generated, no vacuum         0.003        3.067        1.217        1.998        0.036        0.023        0.035        3.934       12.770
generated                    0.006        6.372        1.577        1.882        0.073        0.052        0.054        6.266       25.157
generated + crystals         0.002        1.586        0.679        0.741        0.047        0.047        0.054        0.700        9.907
```

Near equilibrium, the models of crystals are almost exact. The lattice constant agrees
within 0.0005 Å, the elastic constants within 0.5 GPa, and the energy of bcc relative to
fcc within 0.04 meV/atom. The models of MD deviate by up to 2.3 GPa and 16 meV/atom. Those
of generated structures alone deviate by up to 0.006 Å, 6.4 GPa and 6 meV/atom.

For the surfaces, the order is reversed. The models of crystals and MD are wrong by 0.13
to 0.18 J/m², those of the generated sets by 0.02 to 0.05 J/m².

Generated structures with a third of crystals agree within 0.002 Å, 1.6 GPa and 0.7
meV/atom near equilibrium. Their energy of fcc at 0.6 V0 is within 10 meV/atom, where
crystals and MD deviate by 34 and 577 meV/atom.

## On their own

In the end, a model has to run its own MD. Each model of the largest sets runs 108 atoms
for 1000 steps of 2 fs under three conditions: a liquid at 3000 K, a solid at half the
volume of the crystal and 1500 K, and one at 1.6 times the volume and 600 K. The teacher
then computes the forces in the five snapshots of each run. A run counts as failed when
two atoms come closer than 1.5 Å.

```python
RUNS = {"liquid 3000 K": (1.15, 3000), "0.5 V0 1500 K": (0.5, 1500)}
RUNS["1.6 V0 600 K"] = (1.6, 600)

rows = []
for (name, seed, budget, run), (path, atoms) in models.items():
    if budget != BUDGET:
        continue
    student = MIRAP(path)
    row = {"set": name}
    for label, (volume, temperature) in RUNS.items():
        start = scaled(fcc3, volume)
        frames = md(start, student, temperature, 1000, 200)
        row[f"failed {label}"] = len(frames) < 5
        row[f"F {label}"] = np.nan
        if frames:
            rmse = predict(labelled(frames), student).rmse()
            row[f"F {label}"] = 1000 * rmse["forces"]
    rows.append(row)
own = pl.DataFrame(rows)

print("forces (meV/Å) and the runs that failed")
print(" " * 21 + "".join(f"{label:>17s}" for label in RUNS))
for name in NAMES:
    part = own.filter(pl.col("set") == name)
    cells = [
        f"{np.nanmean(part['F ' + label].to_numpy()):5.0f}"
        f"  {part['failed ' + label].sum()}/{len(part)}"
        for label in RUNS
    ]
    print(f"{name:21s}" + "".join(f"{c:>17s}" for c in cells))
```

```text
forces (meV/Å) and the runs that failed
                         liquid 3000 K    0.5 V0 1500 K     1.6 V0 600 K
crystals                      139  0/6        1260  0/6         232  0/6
MD                             46  0/6        2132  0/6         103  0/6
generated, no vacuum           49  0/6          81  0/6          51  0/6
generated                      57  0/6          84  0/6          58  0/6
generated + crystals           46  0/6         100  0/6          57  0/6
```

No run fails, but some forces are far off. At half the volume, the models of crystals and
of MD have errors of 1.3 and 2.1 eV/Å. At 1.6 times the volume, the models of crystals
have errors of 0.23 eV/Å. The models of the generated sets stay within 0.10 eV/Å in every
run. In the liquid, MD, which was trained on it, and generated structures with crystals
are the best, with 46 meV/Å.

## How many structures

Each generation made its default 1000 structures with some 7000 atoms, and the sets used
4800 atoms of them. In the last doubling to 4800 atoms, the force errors of the generated
sets still fell by about a fifth, and the energy errors by a quarter to two fifths. The
errors of crystals and MD hardly changed. More structures of the same kind add little, but
more generated structures add new environments.

For aluminum, a good set therefore consists of some thousands of atoms of generated
structures, with half as many atoms of perturbed crystals for the details near
equilibrium. Models trained on it work from compressed solids to liquids and clusters. The
cells are small enough to compute many of them with DFT, because at a fixed density of
k-points a calculation costs less per atom when the cell has fewer atoms.

To see how much more structures would add, look at the entropy of a generation. `extend`
continues a generation where it ended. See [Generated
structures](../mlip/generation.md#how-many-structures).

## See also

- [Generated structures](../mlip/generation.md) and [perturbed
  structures](../mlip/perturbation.md), which make the training sets.
- [Coverage of descriptor space](../mlip/coverage.md), to compare sets without labels.
- [Training sets from VASP](../mlip/vasp.md), for labels from DFT.
- [A machine-learned potential for CrCoNi](crconi.md), which checks a model against DFT
  and measurements.

Next: [A potential from MDAPY's DFT](dft-potential.md).
