# 用生成结构构建铝的训练集

机器学习势从[生成结构](../mlip/generation.md)中能学得多好，与常用的扰动晶体和分子动力学训练集相比如何，需要多少结构才够？本页用一个教师模型和它的学生模型为铝回答这个问题。L 档通用 [MIRAP](../simulation/potentials/mirap.md) 模型代替 DFT 标注每个结构；用 [mirap](https://github.com/mushroomfire/mirap) 在每个训练集上训练的 M 档 MIRAP 模型，在它们谁都没有训练过的结构（晶体、缺陷、压缩和膨胀的固体、液体、表面、晶界和一个团簇）上以及在它们自己的分子动力学中与教师模型比较。

本页在一块安装了 mirap 的 GPU 上运行。在一块 NVIDIA V100 和 16 个核心上共用 6.4 小时：训练集（教师模型在 CPU 上）1.7 小时，120 次训练 4.5 小时，其余 10 分钟。

<!-- needs: mirap -->
<!-- needs: gpu -->

## 教师模型 { #the-teacher }

L 档通用模型是一个在 CPU 上的 MDAPY [MIRAP](../simulation/potentials/mirap.md) 计算器，为构型标注能量、力和维里，并运行分子动力学：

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

[分子动力学](../simulation/running.md)在 MDAPY 中运行，用教师模型或学生模型：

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
        except CalculationFailed:  # 失败的模型：保留到此为止的快照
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

## 训练集 { #training-sets }

五个最多 4800 个原子的数据集，每个换用不同的随机种子构建三次：

- **crystals**：32 到 54 个原子的 fcc、bcc 和 hcp 晶胞，体积为晶体的 0.85 到 1.15 倍，原子位移和盒子应变由 [`perturb`](../mlip/perturbation.md) 施加；
- **MD**：用教师模型对 32 个原子做分子动力学的快照，从 300 K 的晶体到 2500 K 的液体；
- **generated, no vacuum**：只含周期性晶胞的 `generate_structures`；
- **generated**：默认设置的 `generate_structures`，五分之一的晶胞是平板或团簇；
- **generated + crystals**：原子数的三分之二是生成结构，三分之一是晶体，并且每原子能量在最低值 0.5 eV/atom 以内的构型在训练中权重为三倍。

生成结构覆盖晶体每原子体积（16.6 Å³）的一半到两倍；每次生成默认产生 1000 个结构，约 7000 个原子，各数据集取其中的前面部分。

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

每个数据集经标注后写为扩展 XYZ 文件。构型保持顺序，因此前面的部分即构成较小的数据集：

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

*每个数据集含 4800 个原子：crystals 为 135 个构型，MD 为 150 个，生成结构数据集为 620 到 730 个平均 7 到 8 个原子的小晶胞，即每次生成的 1000 个结构中的前面部分。*

## 测试结构 { #test-structures }

十五组任何训练集都不包含的结构，分为五类，由教师模型标注：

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
# 固-液界面：下半部分固定（由 movable 列指定）时熔化上半部分，
# 然后整体在 900 K 运行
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

## 训练 { #training }

每个数据集及其前 600、1200 和 2400 个原子各训练两个 MIRAP 模型（随机种子不同），模型和训练计划相同：无论数据集多大，每步 16 个构型、共 6000 步，学习率 3e-3。这些设置是在第三个种子的数据集上、与 2000 步、每步 4、8 和 32 个构型以及 3e-4 和 1e-3 的学习率比较后选定的，从未在测试结构上选择。全部构型都用于训练，没有留出：由下面的测试结构来评判。mirap 把这些测试结构当作验证集读入，但只在训练结束时报告它们上的结果。六个训练同时共享 GPU：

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
BATCH = 16  # 每步的构型数
STEPS = 6000  # 每次训练的步数，与数据集大小无关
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

## 测试结构上的误差 { #errors-on-the-test-structures }

最大数据集训练的模型的力和能量均方根误差，即每个数据集的六个模型在每一类的测试集上的平均值：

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

*扰动晶体训练的模型在平衡附近最好，为 5 meV/Å；远离它们所包含的结构时，crystals 和 MD 训练的模型失效：间隙原子（0.35 和 0.49 eV/Å）、团簇，对 MD 还有极端组的能量（138 meV/atom）。生成结构覆盖了所有这些情形。默认包含的平板和团簇使团簇能量误差降为五分之一，但团簇的力和界面的力反而变差：155 对 109 meV/Å，44 对 35。加入三分之一晶体后，生成结构在平衡处接近晶体模型（6 meV/Å、1 meV/atom），并且除团簇外的每一类中能量误差都最低或接近最低。*

对十五组测试集取平均的误差随训练集原子数的变化：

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

![五个训练集的学习曲线](images/aluminium-learning.png)

*对十五组测试集取平均的误差。crystals 和 MD 的误差超过 1200 个原子后几乎不再下降，因为更多同类结构增益很小，停留在约 100 meV/Å；生成结构数据集的误差持续下降，4800 个原子时为 31 和 39 meV/Å。含晶体的生成结构在每个规模下能量误差都最低，从 600 个原子起低于 10 meV/atom，4800 时为 4；力在 1200 个原子以内最低，超过之后与最低值相差不超过 2 meV/Å，且仍在下降。*

含晶体的生成结构训练的一个模型（最大数据集的第一个）对每个测试结构的预测与教师模型比较：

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

![生成结构和晶体训练的模型与教师模型的能量和力比较](images/aluminium-parity.png)

*第一个种子的一个模型：除团簇（26 meV/atom、148 meV/Å）外，每一类中能量误差在 0.6 到 13 meV/atom 之内，力误差在 7 到 33 meV/Å 之内；力的大小从团簇中的不到 1 eV/Å 到间隙原子周围的 16 eV/Å（测试中最大）。*

## 性质 { #properties }

教师模型的晶格常数、弹性常数、空位形成能、表面能以及 bcc 和压缩 fcc 相对晶体的能量，以及最大数据集训练的模型与之的平均绝对差：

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

*在平衡附近，crystals 训练的模型几乎精确给出晶格常数和弹性常数（0.0005 Å 和 0.5 GPa 以内），bcc 相对 fcc 的能量差在 0.04 meV/atom 以内；MD 训练的模型偏差最大达 2.3 GPa 和 16 meV/atom，只用生成结构训练的模型偏差最大达 0.006 Å、6.4 GPa 和 6 meV/atom。表面则是另一回事：crystals 和 MD 的偏差为 0.13 到 0.18 J/m²，生成结构数据集为 0.02 到 0.05。加入三分之一晶体后，生成结构的偏差在 0.002 Å、1.6 GPa 和 0.7 meV/atom 以内，0.6 V0 处 fcc 的能量偏差在 10 meV/atom 以内，而 crystals 和 MD 的偏差为 34 和 577。*

## 让模型自己运行 { #on-their-own }

对模型真正的检验是它自己运行的分子动力学：108 个原子、1000 步、步长 2 fs，分别为 3000 K 的液体、体积为晶体一半的 1500 K 体系，以及体积为晶体 1.6 倍的 600 K 体系。教师模型计算每次运行的五个快照；两个原子相距小于 1.5 Å 时该运行即为失败。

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

*没有一次运行失败，但在晶体一半体积时，crystals 和 MD 训练的模型的力偏差为 1.3 和 2.1 eV/Å，1.6 倍体积时 crystals 训练的模型偏差 0.23 eV/Å。生成结构数据集训练的模型在每次运行中都在 0.10 eV/Å 以内。在液体上训练过的 MD 和含晶体的生成结构在液体上最好，为 46 meV/Å。*

## 需要多少结构 { #how-many-structures }

每次生成默认产生 1000 个结构，约 7000 个原子，各数据集从中取 4800 个原子。生成结构数据集的误差在 4800 个原子时仍在下降：最后一次翻倍使力的误差下降约五分之一，能量误差下降四分之一到五分之二，而 crystals 和 MD 的误差几乎不变：更多同类结构增益很小，更多生成结构则带来新的环境。对铝，几千个原子的生成结构加上原子数为其一半的扰动晶体（用于描述平衡处的细节），即构成一个从压缩固体到液体和团簇都适用的数据集，其晶胞足够小，DFT 可以计算许多个：在固定密度的 k 点下，原子越少，每原子的计算代价越低。生成的熵告诉我们再多结构能增加多少，`extend` 从上次结束处继续生成；见[生成结构](../mlip/generation.md#how-many-structures)。

## 另见 { #see-also }

- [生成结构](../mlip/generation.md)和[扰动结构](../mlip/perturbation.md)：训练集。
- [描述符空间的覆盖度](../mlip/coverage.md)：不用标签比较数据集。
- [由 VASP 得到训练集](../mlip/vasp.md)：来自 DFT 的标签。
- [CrCoNi 的机器学习势](crconi.md)：对照 DFT 和实验测量检验模型。

下一篇：[用 MDAPY 的 DFT 得到势函数](dft-potential.md)。

<!-- translated from a573e706a96d -->
