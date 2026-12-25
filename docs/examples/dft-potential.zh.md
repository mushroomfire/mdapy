# 用 MDAPY 的 DFT 得到势函数

机器学习势的好坏受限于它的标签，也就是训练所用的能量、力和维里。本页以铝为例，在 MDAPY 中走完整个流程：

1. 像[用生成结构构建铝的训练集](aluminium-training.md)那样生成结构。
2. 用 MDAPY 的[平面波 DFT](../dft/dft.md) 在 GPU 上标注它们。
3. 用 [mirap](https://github.com/mushroomfire/mirap) 在这些数据上训练 [MIRAP](../simulation/potentials/mirap.md) 模型。
4. 把模型的性质与 DFT 自身的性质比较。

比较的内容既有完美晶体附近的性质（状态方程、弹性常数、空位、一个表面和声子），也有远离它的状态（层错和压缩到 70 % 的体积）。Hugoniot 曲线与实验比较。铝的弹性常数所需的 k 点远多于标签所用的，最后一节说明需要多少。

<!-- needs: mirap -->

## 标签 { #the-labels }

训练集有两部分。第一部分是[生成训练集](aluminium-training.md)一页的“generated + crystals”数据集。其中三分之二的原子来自 `generate_structures`，三分之一属于扰动的 fcc、bcc 和 hcp 晶体。它有 520 个晶胞，每个 2 到 54 个原子，共 4820 个原子。

生成的晶胞远离晶体，扰动晶体的体积在 85 到 115 % 之间，应变为 5 %。而状态方程、空位和声子考察的是平衡处的晶体。因此第二部分增加了 72 个平衡附近的晶胞，体积在 90 到 110 % 之间，应变不超过 2 %，原子位移为 0.03 Å：

- 48 个 fcc 晶胞，交替为 4 个和 32 个原子，共 864 个原子；
- 24 个 hcp 晶胞，交替为 2 个和 16 个原子，共 216 个原子。模型从它们学到两种堆垛之间的能量差，而层错由这个能量差决定。

测试集有 91 个晶胞，共 1201 个原子，来自另一次生成和另外的晶体：

<!-- skip-test -->
```python
from mdapy.io import write
from mdapy.mlip import generate_structures

# crystals 和 mixed：同生成训练集那一页；near：见下
generated = generate_structures("Al", volume=(8.3, 33.2), seed=0).structures
write("train.xyz", mixed([generated, crystals(50, 4800)], [2, 1], 4800))
write("near.xyz", near(51, 48))
write("near-hcp.xyz", near(52, 24, "hcp"))
other = generate_structures("Al", volume=(8.3, 33.2), seed=7).structures
write("test.xyz", mixed([other, crystals(57, 1200)], [2, 1], 1200))
```

`crystals`、`mixed` 和 `scaled` 就是[生成训练集](aluminium-training.md)一页的函数，这里原子数作为参数给出。`near` 为

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.mlip import perturb
from mdapy.transform import replicate

# scaled：同生成训练集那一页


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

完整脚本是 [`dft_training.py`](dft-potential/dft_training.py)。

DFT 使用 [PseudoDojo](http://www.pseudo-dojo.org) 0.4 的铝 PBE 赝势（[van Setten 等 2018](../reference/references.md#vansetten2018)），截断能为 600 eV。k 点间距最大为 0.15 1/Å，展宽采用 Marzari 和 Vanderbilt 的方法，宽度为 0.25 eV：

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

每个计算都从头开始，不使用其他晶胞的密度。训练集第一部分的 520 个晶胞和 91 个测试晶胞在两块 A100 和两块 H100 GPU 上共用 6.3 GPU 小时，平均每个晶胞 37 s。小晶胞平均到每个原子的代价比大晶胞高，因为它需要更多 k 点。每个计算都收敛了，自洽迭代需要 5 到 35 步，中位数为 7 步。

平衡附近的晶胞需要 5 到 8 步。在 V100 上，4 个原子的 fcc 晶胞约需 22 s，32 个原子的约需 80 s。24 个 hcp 晶胞在一块 RTX A2000 上用了 1.8 小时。

## 模型 { #the-model }

平面波 DFT 以赝势的离子芯为参考来计算价电子的能量。这里晶体的能量为每个原子 −63.06 eV，这个数值取决于赝势，并不反映铝本身。因此模型学习的是相对于一个孤立原子的能量。这个原子用同样的 DFT 计算，带自旋，盒子为 12 Å，只用 Γ 点：

<!-- skip-test -->
```python
import numpy as np

from mdapy import System

atom = System([[6.0, 6.0, 6.0]], np.eye(3) * 12.0, elements="Al")
e_atom = DFT(600.0, pseudopotentials={"Al": "Al.upf"}, kpoints=(1, 1, 1),
             smearing="marzari-vanderbilt", sigma=0.25, magmoms={"Al": 1.0}).compute(atom).energy  # fmt: skip
```

该原子的能量为 −59.64 eV。相对于它，晶体的能量为每个原子 −3.43 eV，即它的结合能（实验的内聚能为 3.39 eV）。训练晶胞的能量在每个原子 −3.43 到 7.08 eV 之间，网络很容易从这种大小的数值开始训练。这个选择不影响能量差，因此下面的每个性质都不受影响。

592 个训练晶胞中，有 196 个的能量与最低能量之差在每个原子 2 eV 以内。它们是晶体和接近晶体的生成晶胞。其余的有两类：

- 真空中的二聚体和小团簇，能量接近自由原子，比晶体高每个原子 3 到 5 eV；
- 压缩的晶胞，体积最小为原来的一半，能量比晶体高每个原子 5 到 10 eV。

在 MD 中，固体的能量一直远低于这些值。即使在 Hugoniot 曲线上的 50 GPa 处，它也只比自身的最低值高每个原子 0.7 eV。因此，与最低能量相差在每个原子 2 eV 以内的晶胞在训练中权重更大，其余晶胞仍保留在训练集中。下表把以 1 到 50 的权重训练的种子 0 的模型与 DFT 比较，列出后面将介绍的部分性质：

| 权重 | B0 (GPa) | (100) 表面 (J/m²) | 内禀层错 (mJ/m²) | 滑移最大值 (mJ/m²) |
|---|---:|---:|---:|---:|
| 1 | 82.5 | 0.947 | 140 | 496 |
| 5 | 80.1 | 0.959 | 146 | 555 |
| 20 | 78.7 | 0.997 | 145 | 583 |
| 50 | 78.4 | 1.054 | 145 | 579 |
| DFT | 78.4 | 1.006 | 143 | 502 |

即使不加权重，模型也能重现内禀层错，因为它取决于 hcp 相对于 fcc 的能量。增大权重使体积模量和表面能更接近 DFT，直到权重约为 20。它也使滑移的最大值升高约六分之一，偏离 DFT。处于这个最大值的晶胞与晶体的差别最大。本页的模型使用权重 20。

`valid_ratio = 0.1` 要求 mirap 留出十分之一的晶胞，用它们的误差显示训练的进展。mirap 把原子数不超过 4 的晶胞全部留在训练中，因此这里 592 个晶胞中留出 31 个。测试晶胞完全不用于训练：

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
epochs = math.ceil(6000 * 16 / (0.9 * len(frames)))  # 共 6516 步，每步 16 个晶胞，见下文
Path("mirap/input.toml").write_text(INPUT.format(epochs=epochs))
subprocess.run(["mirap", "train", "input.toml"], cwd="mirap", check=True)
```

种子为 0 和 1 的两个模型在一块 RTX A2000 上分别用 275 和 280 s 训练完成。每次训练有 181 个 epoch，每个 epoch 36 步，共 6516 步。下表列出它们在 91 个测试晶胞上，以及在其中 25 个与最低能量之差在每个原子 2 eV 以内的晶胞上的均方根误差：

| 模型 | 能量 (meV/atom) | 力 (eV/Å) | 维里 (meV/atom) | 能量，25 个 | 力，25 个 |
|---|---:|---:|---:|---:|---:|
| 种子 0 | 56 | 0.173 | 99 | 12.5 | 0.027 |
| 种子 1 | 65 | 0.205 | 116 | 10.2 | 0.031 |

与训练晶胞一样，测试晶胞由生成结构和扰动晶体组成，两者的原子数之比为 2 比 1。它们的能量很高，比最低能量高出的中位数为每个原子 3.4 eV，最高为 7.2 eV。它们的力最大达 24 eV/Å。

mirap 用它写出的文件画出训练的进展和结果：

<!-- skip-test -->
```python
from mirap import plot

plot.curves("mirap/loss.out").savefig("training.png")
predicted = ["mirap/predict/train.npz", "mirap/predict/valid.npz"]
plot.parity(predicted).savefig("parity.png")
```

![种子 0 模型的训练：损失和误差随 epoch 的变化](images/dft-potential-training.png)

*种子 0 模型的训练。各子图显示损失以及能量、力和应力的平均绝对误差随 epoch 的变化，包括训练晶胞和留出的晶胞。训练的第二阶段从第 121 个 epoch 开始，损失在那里跳变。*

![种子 0 模型的能量、力和应力与 DFT 的比较](images/dft-potential-parity.png)

*种子 0 模型的能量、力和应力与 DFT 的比较，包括训练晶胞和留出的晶胞。*

## 性质 { #properties }

`mdapy.properties` 中计算[缺陷能](../properties/defect-energies.md)和[声子](../properties/phonons.md)的函数，以同样的方式接受 DFT 和模型：

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import MIRAP
from mdapy.properties.defects import surface_energy, vacancy_formation_energy
from mdapy.properties.phonons import phonons, primitive_cell
from mdapy.transform import replicate

for calculator in (dft, MIRAP("mirap/mirap.txt")):
    # a0：由 94 到 106 % 的七个体积做 Birch-Murnaghan 拟合得到的晶格常数；之后都取 a0：
    crystal = build_crystal("fcc", a0, elements="Al")
    vacancy = vacancy_formation_energy(
        replicate(crystal, (3, 3, 3)), calculator, max_force=0.01
    )
    surface = surface_energy(crystal, calculator, axis=2, max_force=0.01)
    bands = phonons(primitive_cell(crystal), calculator, supercell=4).band_structure(
        "fcc"
    )
```

| | DFT | DFT，k 点加密一倍 | MIRAP，种子 0 | MIRAP，种子 1 |
|---|---:|---:|---:|---:|
| a0 (Å) | 4.038 | 4.036 | 4.038 | 4.037 |
| B0 (GPa) | 78.4 | 77.5 | 78.7 | 78.2 |
| 空位 (eV) | 0.669 | 0.656 | 0.668 | 0.556 |
| (100) 表面 (J/m²) | 1.006 | 1.008 | 0.997 | 0.916 |
| X，TA 和 LA (THz) | 5.81, 9.61 | 5.84, 9.66 | 5.92, 9.57 | 5.88, 9.55 |
| L，TA 和 LA (THz) | 4.16, 9.61 | 4.18, 9.65 | 4.25, 9.53 | 4.29, 9.62 |

[`dft_training.py`](dft-potential/dft_training.py) 把这些函数的结果存入 `properties-WHO.json`，其中 `WHO` 是 DFT 或某个模型。下面的代码把它们画出来：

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
    v, e = np.asarray(p["volumes"]), np.asarray(p["energies"])  # 每原子 Å³ 和 eV
    eos.plot(v, 1e3 * (e - e.min()), line, marker="o", ms=3, c=color, label=who[k])
    x, y = np.asarray(p["phonon_distances"]), np.asarray(p["phonon_frequencies_THz"])
    for branch in range(y.shape[1]):
        bands.plot(
            x, y[:, branch], line, c=color, label=who[k] if branch == 0 else None
        )
eos.set(xlabel="volume per atom (Å³)", ylabel="energy above the minimum (meV/atom)")
eos.legend()
ticks = props["dft"]["phonon_labels"]  # 高对称点的 (距离, 名称)
bands.set_xticks([d for d, _ in ticks], [name for _, name in ticks])
for d, _ in ticks:
    bands.axvline(d, c="0.85", lw=0.5, zorder=0)
bands.set(xlim=(0, ticks[-1][0]), ylim=(0, None), ylabel="frequency (THz)")
fig.savefig("properties.png", dpi=300)
```

![DFT 和两个模型的状态方程与声子](images/dft-potential.png)

*a：状态方程，即每个原子的能量随每个原子的体积的变化，体积为 94 到 106 %。b：沿 fcc 高对称路径的声子。*

- **状态方程。** 模型的 a0 与 DFT 的差别在 0.001 Å 以内，B0 的差别在 0.3 GPa 以内。k 点加密一倍时，DFT 自身的变化为 0.002 Å 和 0.9 GPa，因此对这个性质来说，标签已足够收敛。
- **空位和 (100) 表面。** 对空位，种子 0 的模型差别在 0.002 eV 以内，种子 1 的模型偏低 0.11 eV。对表面，它们分别偏低 0.01 和 0.09 J/m²。两个种子之间的差别，与第二个种子和 DFT 之间的差别大致相同。因此，在相同晶胞上训练的模型之间的离散度可以衡量它们的不确定度。
- **声子。** 沿路径，模型与 DFT 的均方根差约为 0.10 THz。k 点加密一倍时，DFT 自身的变化为 0.06 THz。最大的差别约为 0.4 THz，出现在两处，两个模型在那里都偏低。一处是纵向支上从 Γ 到 X 的三分之一处。这个差别大部分是 DFT 的 k 点误差：k 点加密一倍时，DFT 的频率也降低 0.3 THz。另一处是 K 与 Γ 之间的最低支，在那里加密的网格只使 DFT 降低 0.1 THz。就整条路径而言，模型更接近加密网格的 DFT，均方根差在 0.09 THz 以内，而不是更接近标签所用的 DFT。

## 远离晶体 { #far-from-the-crystal }

下面三项测试远离完美晶体：

- 广义层错：在 12 层的平板模型中，(111) 面沿 [11̄2] 滑移，每个点都沿面的法向弛豫；
- 冷晶体压缩到 70 % 的体积；
- Hugoniot 曲线，由冲击从 300 K 的晶体出发所能达到的状态组成。

Hugoniot 曲线来自 2048 个原子的 MD，使用 [Hugoniostat](../simulation/hugoniostat.md)（[Ravelo 等 2004](../reference/references.md#ravelo2004)），各个轴的恒压器相同。每个压强运行 20 ps，对最后 10 ps 求平均：

<!-- skip-test -->
```python
from mdapy.properties.defects import stacking_fault_energy
from mdapy.simulation import MolecularDynamics

# a0：上面状态方程给出的晶格常数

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

![DFT、两个模型与实验的层错、压缩和 Hugoniot 曲线](images/dft-potential-far.png)

*a：(111) 面上沿 [11̄2] 的广义层错。b：冷晶体的压强和 Hugoniot 曲线上的压强随体积的变化，以及测得的 1100 铝的 Hugoniot 曲线（[Marsh 1980](../reference/references.md#marsh1980)）。c：冲击波速度随粒子速度的变化，以及测量点和同一数据表中的线性拟合。*

- **层错。** 在 DFT 中，不稳定层错能（滑移路径上的第一个极大值）为 175 mJ/m²，内禀层错为 143 mJ/m²。模型对前者给出 172 和 169 mJ/m²，对后者给出 145 和 146 mJ/m²。没有任何训练晶胞含有层错。内禀层错是两个按 hcp 方式堆垛的原子面，因此它的能量由 hcp 相对于 fcc 的能量决定。这个能量在 DFT 中为每个原子 29.6 meV，模型从平衡附近的 hcp 晶胞学到它。在滑移的最高极大值处，DFT 给出 502 mJ/m²，模型给出 583 和 598 mJ/m²，偏高 16 和 19 %。
- **冷压缩。** 体积为 70 % 时，压强在 DFT 中为 60.7 GPa，在模型中为 63.3 和 61.7 GPa。体积为 80 % 时，在 DFT 中为 28.5 GPa，在模型中为 29.1 和 28.5 GPa。
- **Hugoniot 曲线。** 模型与测得的 1100 铝的 Hugoniot 曲线相符。从 10 到 50 GPa，模型的冲击波速度与测量的线性拟合相比，在低 1.7 % 到高 0.8 % 之间。在 50 GPa，受冲击的晶体达到 1300 K。测量止于 1.8 km/s 的粒子速度，约为 38 GPa，因此在 40 和 50 GPa，模型是与外推的拟合比较。在 300 K，模型的晶体的密度比该合金低 1.6 %（2.671 和 2.669 g/cm³，合金为 2.713）。

## 弹性常数与 k 点 { #elastic-constants-and-k-points }

弹性常数是能量在小应变下的曲率。在金属中，应变会改变费米面，因此弹性常数需要的 k 点网格远比标签的能量和力所需的密。

在标签的网格上，即立方晶胞用 11 × 11 × 11，DFT 给出的 C11、C12 和 C44 为 79、78 和 28 GPa。网格加密一倍时，为 103、66 和 31 GPa。下图是四原子立方晶胞每个轴用 8 到 32 个 k 点的结果（[`kconv.py`](dft-potential/kconv.py)）：

![DFT 的 C11、C12 和 C44 随 k 点网格的变化，两种展宽](images/dft-potential-kpoints.png){ width="60%" }

*DFT 的弹性常数随每个轴的 k 点数的变化，两种展宽。星号是标签网格（每个轴 11 个 k 点）和加密一倍的网格上的 DFT。右侧的菱形是两个模型。*

每个轴的 k 点数在约 20 以下时，弹性常数随网格跳动。使用标签的展宽时，从 24 起变化很小，32 个 k 点时达到 114、58 和 33 GPa。使用 0.1 eV 的高斯展宽时，C11 和 C44 在 24 到 32 个 k 点之间仍变化约 12 GPa。32 个 k 点时，两种展宽的差别在 2 GPa 以内。

| | C11 (GPa) | C12 (GPa) | C44 (GPa) |
|---|---:|---:|---:|
| DFT，标签网格（立方晶胞上 11³） | 79 | 78 | 28 |
| DFT，k 点加密一倍（22³） | 103 | 66 | 31 |
| DFT，24³ | 117 | 57 | 32 |
| DFT，32³ | 114 | 58 | 33 |
| MIRAP，种子 0 | 118 | 60 | 35 |
| MIRAP，种子 1 | 117 | 59 | 35 |

*DFT 和模型的弹性常数。DFT 使用标签的展宽，即 Marzari 和 Vanderbilt 的方法，0.25 eV。*

### 为什么声子需要的 k 点较少 { #why-the-phonons-need-fewer-k-points }

声子对网格的依赖小得多。k 点加密一倍时，X 和 L 处的频率变化 0.5 %（见[性质](#properties)一节的表）。沿路径的最大变化为 0.3 THz，即 6 %，出现在 Γ 与 X 之间的纵向支。C11 则变化 30 %。1 % 的应变只使晶胞的能量改变几个 meV。它也使能带越过费米能级，而在稀疏的网格上，每次越过都使能量发生大小相近的跳变。

声子来自 4 × 4 × 4 个原胞的超胞中原子位移 0.01 Å 时的力。这些力平滑变化，超胞也使网格更密。例外是 Kohn 异常，即金属色散中的精细特征，出现在声子波矢跨越费米面的地方。这类特征确实需要密的网格。

### 展宽 { #smearing }

展宽减少所需的 k 点数，代价是能量有偏差。宽度 σ 使能带的占据数在费米能级附近约 σ 的范围内平滑变化。这样，较少的 k 点就能平滑地对费米面采样，自洽迭代也更容易收敛。算得的能量成为某个电子温度下的自由能 E − TS。σ 可以取多大，取决于展宽的种类：

- 使用 Marzari 和 Vanderbilt 的展宽（“冷展宽”）或 Methfessel 和 Paxton 的展宽时，偏差是 σ 的高阶量。金属取 0.2 到 0.3 eV。例如，VASP 对金属推荐 ISMEAR = 1 和 SIGMA = 0.2。
- 使用高斯展宽时，偏差是二阶的，通常取 0.05 到 0.1 eV。
- Fermi–Dirac 展宽对应真实的电子温度。

对标签来说，最重要的是整个数据集使用相同的 σ。σ 和网格要一起做收敛测试。使用高斯或 Fermi–Dirac 展宽时，选取 σ 使 −TS 约为每个原子 1 meV 或更小，或者外推到 σ → 0。使用冷展宽时，即使 −TS 不小，偏差也很小。这里，0.25 eV 的冷展宽和 0.1 eV 的高斯展宽在最密的网格上给出相同的弹性常数，差别在 2 GPa 以内。

### 为什么模型比它的标签更好 { #why-the-models-are-better-than-their-labels }

模型重现了收敛的 DFT 的弹性常数，尽管标签网格上的 DFT 给出别的值。在那个网格上，每个晶胞的能量都有误差，由于能带越过费米能级，这个误差在晶胞之间跳变。这些跳变与 1 % 应变的弹性能一样大。

模型学到的不是 DFT 的有限差分。它是原子位置的光滑函数，由数百个应变最大为 5 % 的晶胞拟合得到。它无法跟随这些跳变，因此把它们平均掉，保留光滑的曲率。这只对在晶胞之间随机起伏的误差有效。如果某个误差在每个晶胞中都相同，例如赝势、泛函或展宽的误差，模型就会照样学到它。

这些跳变是铝的性质，而不是程序造成的。对相同的晶胞、赝势、网格和高斯展宽，每个轴用 16 和 24 个 k 点时，Quantum ESPRESSO 给出的 C11 为 156.8 和 123.4 GPa，MDAPY 给出 157.0 和 123.7 GPa。

## 运行 { #running-it }

<!-- skip-test -->
```bash
python dft_training.py sets
python dft_training.py atom
python dft_training.py label train 0 4  # 以及 1 4、2 4、3 4：在四块 GPU 上；然后是 near、near-hcp 和 test
python dft_training.py train 0        # 以及 1
python dft_training.py errors
python dft_training.py properties dft  # 以及 dft-fine、mirap_0、mirap_1
python dft_training.py hugoniot 0     # 以及 1
python kconv.py 8 12 16 20 24 28 32  # 高斯展宽 0.1 eV
SMEARING=marzari-vanderbilt SIGMA=0.25 python kconv.py 8 10 12 14 16 20 24 32
python figures.py . images
```

所用的脚本是 [`dft_training.py`](dft-potential/dft_training.py)、[`kconv.py`](dft-potential/kconv.py) 和 [`figures.py`](dft-potential/figures.py)。

用 DFT 计算这些性质，在标签的网格上用 H100 需要 34 分钟，在加密一倍的网格上用 A100 需要两小时。大部分时间花在含 107 个原子的空位上。层错在 V100 上另需 4.4 小时，在 GH200 上为 2 小时。用模型计算这些性质需要一秒，五个点的 Hugoniot 曲线在 RTX A2000 上需要 4 到 6 分钟。

## 另见 { #see-also }

- [DFT 计算器](../dft/dft.md)及其[验证](../dft/verification.md)和[速度](../performance/dft.md)。
- [用生成结构构建铝的训练集](aluminium-training.md)，相同的结构由通用 MIRAP 模型标注。
- [MIRAP](../simulation/potentials/mirap.md)。

!!! quote "请引用"
    赝势请引用 [van Setten 等 (2018)](../reference/references.md#vansetten2018)。模型请按 [mirap 的 README](https://github.com/mushroomfire/mirap#citation) 的要求引用 MIRAP。

下一篇（大量计算部分）：[多进程筛选合金](high-throughput.md)。

<!-- translated from 66a3bf421a9b -->
