# 用 MDAPY 的 DFT 得到势函数

机器学习势的质量取决于它的标签。本页在 MDAPY 中走完整个流程：按[用生成结构构建铝的训练集](aluminium-training.md)中的方法生成铝的结构，用 MDAPY 的[平面波 DFT](../dft/dft.md) 在 GPU 上标注，用 [mirap](https://github.com/mushroomfire/mirap) 在其上训练一个 [MIRAP](../simulation/potentials/mirap.md) 模型，再把模型的性质与 DFT 本身的性质比较：在晶体附近比较状态方程、弹性常数、空位、一个表面和声子；在远离晶体处比较层错和压缩到 70 % 体积，并与实验比较 Hugoniot 曲线。铝的弹性常数需要的 k 点远多于标签；最后一节说明需要多少。

<!-- needs: mirap -->

## 标签 { #the-labels }

那一页的“生成结构 + 晶体”数据集：原子数的三分之二来自 `generate_structures`，三分之一来自扰动的 fcc、bcc 和 hcp 晶体，共 520 个晶胞、每个 2 到 54 个原子、总计 4820 个原子。生成的晶胞离晶体很远，扰动晶体覆盖 85 到 115 % 的体积和 5 % 的应变；而平衡结构本身（状态方程、空位和声子就在此测量）另取 48 个靠近它的 fcc 晶胞：4 原子和 32 原子晶胞交替，体积 90 到 110 %，应变最大 2 %，原子位移 0.03 Å，共 864 个原子；以及 24 个同样方式的 hcp 晶胞（2 原子和 16 原子，共 216 个原子），用于得到两种堆积之差，层错正是由这一差别决定的。测试集是另一次生成以及其他晶体中的 91 个晶胞、1201 个原子：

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

`crystals`、`mixed` 和 `scaled` 取自[生成训练集](aluminium-training.md)那一页，这里把要取的原子数作为参数，`near` 为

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

完整脚本是 [`dft_training.py`](dft-potential/dft_training.py)。DFT 使用 [PseudoDojo](http://www.pseudo-dojo.org) 0.4（[van Setten et al. 2018](../reference/references.md#vansetten2018)）的铝 PBE 赝势，600 eV，k 点间距最大 0.15 1/Å 的网格，以及 0.25 eV 的 Marzari–Vanderbilt 展宽：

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

每个晶胞都冷启动（从零开始计算）。611 个晶胞在两块 A100 和两块 H100 GPU 上共用 6.3 个 GPU 小时，平均每个 37 s：k 点多的小晶胞和 k 点少的大晶胞耗时一样长。每个都收敛，自洽场步数为 5 到 35 步，中位数为 7。晶体附近的 48 个 fcc 晶胞在两块 V100 GPU 上用 41 分钟，5 到 8 步；24 个 hcp 晶胞在一块 RTX A2000 上用 1.8 小时，5 到 8 步。

## 模型 { #the-model }

平面波 DFT 的能量是把价电子相对赝势的芯计算的：这里晶体中每原子为 −63.06 eV，这个数属于赝势而不属于铝。模型学习的能量以同一 DFT 计算的孤立原子能量为基准，该原子带自旋、放在 12 Å 的盒子中、只用 Γ 点：

<!-- skip-test -->
```python
import numpy as np

from mdapy import System

atom = System([[6.0, 6.0, 6.0]], np.eye(3) * 12.0, elements="Al")
e_atom = DFT(600.0, pseudopotentials={"Al": "Al.upf"}, kpoints=(1, 1, 1),
             smearing="marzari-vanderbilt", sigma=0.25, magmoms={"Al": 1.0}).compute(atom).energy  # fmt: skip
```

结果为 −59.64 eV。以它为基准，晶体每原子为 −3.43 eV，即其结合能（实验内聚能为 3.39 eV），训练晶胞的能量介于每原子 −3.43 和 7.08 eV 之间，正是网络起步时的量级。能量差以及下面的所有性质，两种基准下都一样。

592 个训练晶胞中，有 196 个在最低能量之上每原子 2 eV 以内：晶体以及靠近它们的生成晶胞。其余是真空中的二聚体和小团簇（接近自由原子，比晶体每原子高 3 到 5 eV），以及压缩到一半体积的结构（高 5 到 10 eV）。分子动力学中的固体远低于这些值：即使在 50 GPa 的 Hugoniot 上，也只比其最小值每原子高 0.7 eV。通过加权，2 eV 以内的晶胞主导拟合，其余晶胞仍保留。用 1 到 50 的权重、种子 0 训练的模型与 DFT 比较（性质见下）：

| 权重 | B0 (GPa) | (100) 表面 (J/m²) | 内禀层错 (mJ/m²) | 滑移最大值 (mJ/m²) |
|---|---:|---:|---:|---:|
| 1 | 82.5 | 0.947 | 140 | 496 |
| 5 | 80.1 | 0.959 | 146 | 555 |
| 20 | 78.7 | 0.997 | 145 | 583 |
| 50 | 78.4 | 1.054 | 145 | 579 |
| DFT | 78.4 | 1.006 | 143 | 502 |

不加权重时，模型已经能得到内禀层错，它由 hcp 相对 fcc 的能量决定。权重把体积模量和表面能拉向 DFT，直到约 20 为止；它也使滑移最大值（与晶体最不相似的晶胞）增大六分之一。这里的模型取 20。训练晶胞的十分之一留出用于跟踪训练过程，测试晶胞不参与训练：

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
epochs = math.ceil(6000 * 16 / (0.9 * len(frames)))  # 16 个晶胞的步共 6000 步
Path("mirap/input.toml").write_text(INPUT.format(epochs=epochs))
subprocess.run(["mirap", "train", "input.toml"], cwd="mirap", check=True)
```

两个模型，种子为 0 和 1，在一块 RTX A2000 上分别训练 275 和 280 s，各 181 轮、每轮 36 步。它们在 91 个测试晶胞以及其中 25 个（距最低能量每原子 2 eV 以内）上的误差：

| 模型 | 能量 (meV/atom) | 力 (eV/Å) | 维里 (meV/atom) | 能量，25 个 | 力，25 个 |
|---|---:|---:|---:|---:|---:|
| 种子 0 | 56 | 0.173 | 99 | 12.5 | 0.027 |
| 种子 1 | 65 | 0.205 | 116 | 10.2 | 0.031 |

测试晶胞和训练晶胞一样，由生成结构和扰动晶体按原子数 2 比 1 混合而成：它们的能量中位数在最低能量之上每原子 3.4 eV，最高 7.2 eV，力达 24 eV/Å。

mirap 根据它写出的文件绘制训练过程：

<!-- skip-test -->
```python
from mirap import plot

plot.curves("mirap/loss.out").savefig("training.png")
predicted = ["mirap/predict/train.npz", "mirap/predict/valid.npz"]
plot.parity(predicted).savefig("parity.png")
```

![种子 0 模型的训练：损失和误差随训练轮数的变化](images/dft-potential-training.png)

*种子 0 的模型：训练晶胞和留出的十分之一的损失以及能量、力和应力的平均绝对误差随训练轮数的变化。训练的第二阶段从第 121 轮开始，损失在此处跳变。*

![种子 0 模型的能量、力和应力与 DFT 的比较](images/dft-potential-parity.png)

*训练晶胞和留出的十分之一的能量、力和应力，种子 0 模型与 DFT 比较。*

## 性质 { #properties }

`mdapy.properties` 中同样的函数（[缺陷能量](../properties/defect-energies.md)和[声子](../properties/phonons.md)）对 DFT 和模型一视同仁：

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

下图由这些函数返回的值绘制（[`dft_training.py`](dft-potential/dft_training.py) 把它们保存在 `properties-WHO.json` 中）：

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

*a：状态方程，94 到 106 % 范围内每原子能量随每原子体积的变化。b：沿 fcc 高对称路径的声子。*

- **状态方程**：模型的 a0 与 DFT 相差不超过 0.001 Å，B0 相差不超过 0.3 GPa；k 点加密一倍的 DFT 使 a0 变化 0.002 Å、B0 变化 0.9 GPa：标签对此已足够收敛。
- **空位**：种子 0 模型的结果与 DFT 相差不超过 0.001 eV，种子 1 的偏低 0.11 eV；**(100) 表面**分别偏低 0.01 和 0.09 J/m²。两个种子在此处的差别与第二个模型偏离 DFT 一样大：同一批晶胞上训练的模型之间的离散度是其不确定度的一种度量。
- **声子**沿路径的均方根偏差在 0.10 THz 以内，而 k 点加密一倍的 DFT 使声子变化 0.06；最大差别约 0.4 THz，出现在 Γ 到 X 中点处的纵向支以及 K 与 Γ 之间的最低支，两个模型在这里都偏低。

## 远离晶体 { #far-from-the-crystal }

广义层错能：12 层平板模型中沿 [11̄2] 滑移的 (111) 面，每个点都沿面法线方向弛豫；冷晶体压缩到其体积的 70 %；以及 Hugoniot 曲线，即从 300 K 晶体出发经冲击能达到的状态，用 [Hugoniostat](../simulation/hugoniostat.md)（[Ravelo et al. 2004](../reference/references.md#ravelo2004)）对 2048 个原子做分子动力学得到，其恒压器各轴一致，每个压强运行 20 ps，取最后 10 ps 平均：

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

*a：(111) 面上沿 [11̄2] 的广义层错能。b：冷晶体和 Hugoniot 曲线上压强随体积的变化，附 1100 铝合金的实测 Hugoniot 曲线（[Marsh 1980](../reference/references.md#marsh1980)）。c：冲击波速度随粒子速度的变化，实测值附其数据表的线性拟合。*

- **层错**：DFT 的不稳定最大值为 175 mJ/m²，内禀层错为 143；两个模型分别为 172 和 169，以及 145 和 146。训练晶胞中没有一个含层错：内禀层错是两层按 hcp 方式堆垛的原子面，由 hcp 相对 fcc 的能量决定（DFT 中每原子 29.6 meV），这由晶体附近的 hcp 晶胞提供。滑移最大值在 DFT 中为 502 mJ/m²，模型给出的值高 16 % 和 19 %，即 583 和 598。
- **冷压缩**到 70 % 体积在 DFT 中需 60.7 GPa，两个模型为 63.3 和 61.7；80 % 时为 28.5，对比模型的 29.1 和 28.5。
- **Hugoniot 曲线**：模型的曲线与 1100 铝合金的实测曲线一致：10 到 50 GPa 的冲击波速度介于实测线性拟合之下 1.7 % 和之上 0.8 % 之间，50 GPa 时受冲击晶体达到 1300 K。实测数据到粒子速度 1.8 km/s（约 33 GPa）；40 和 50 GPa 处模型与拟合的外推值比较。300 K 时模型的晶体密度比该合金低 1.6 %（2.671 和 2.669 g/cm³ 对 2.713）。

## 弹性常数与 k 点 { #elastic-constants-and-k-points }

弹性常数是能量在小应变下的曲率，而金属中费米面在应变下会改变：它们需要很密的网格，远密于标签的能量和力所需。用标签的网格（立方晶胞上 11 × 11 × 11），DFT 给出 C11、C12 和 C44 为 79、78 和 28 GPa；网格加密一倍时为 103、66 和 31。在四原子立方晶胞每个轴 8 到 32 个 k 点的网格上（[`kconv.py`](dft-potential/kconv.py)）：

![DFT 的 C11、C12 和 C44 随 k 点网格的变化，两种展宽](images/dft-potential-kpoints.png){ width="60%" }

*DFT 弹性常数在每个轴约 20 个 k 点以内随网格跳变，从 24 起稳定，32 时为 114、58 和 33 GPa，两种展宽一致。星号：标签网格（每轴 11 个 k 点）和加密一倍网格上的 DFT；右侧的菱形：两个模型。*

| | C11 (GPa) | C12 (GPa) | C44 (GPa) |
|---|---:|---:|---:|
| DFT，标签网格（立方晶胞上 11³） | 79 | 78 | 28 |
| DFT，k 点加密一倍（22³） | 103 | 66 | 31 |
| DFT，24³ | 117 | 57 | 32 |
| DFT，32³ | 114 | 58 | 33 |
| MIRAP，种子 0 | 118 | 60 | 35 |
| MIRAP，种子 1 | 117 | 59 | 35 |

*DFT 与标签一样采用 0.25 eV 的 Marzari–Vanderbilt 展宽。*

声子对网格的依赖弱得多：k 点加密一倍时声子变化 0.5 %（上表），而 C11 变化四分之一。1 % 的应变使晶胞能量改变几个 meV，而应变使能带越过费米能级时，粗网格计入能带的方式会产生同样大小的能量台阶；声子则来自 4 × 4 × 4 原胞超胞中位移 0.01 Å 的原子上的力，这是变化平滑的导数，而超胞使网格更密。声子中真正需要密网格的是金属的 Kohn 反常，即声子跨越费米面处色散的精细特征。

展宽是用能量偏差换取网格。宽度 σ 把能带占据在费米能级附近 σ 范围内展开，使较少的 k 点就能平滑地对费米面取样，自洽场也更容易收敛；此时计算的能量是某电子温度下的自由能 E − TS。用 Marzari–Vanderbilt（“冷”）或 Methfessel–Paxton 展宽时，偏差为 σ 的高阶量，金属取 0.2 到 0.3 eV（VASP 对金属的建议是 ISMEAR = 1、SIGMA = 0.2）；高斯展宽的偏差是二阶的，取 0.05 到 0.1 eV；Fermi–Dirac 是物理的电子温度。对标签而言，最重要的是整个数据集用同一个 σ，且 σ 与网格一起收敛：用高斯或 Fermi–Dirac 时，−TS 约为每原子 1 meV 或更小，或外推到 σ → 0；用冷展宽时，即使 −TS 不小，偏差也很小。这里 0.25 eV 的 MV 展宽在密网格上给出的弹性常数与 0.1 eV 的高斯展宽相同。

模型给出的是收敛的 DFT 的弹性常数，尽管它们的标签所用 DFT 给出的是另一组。模型并没有学到 DFT 有限差分得出的结果：在标签网格上，每个晶胞的能量带有一个 k 点误差，随能带越过费米能级在晶胞间跳变，台阶与 1 % 应变的弹性能一样大。模型是原子位置的光滑函数，拟合了几百个应变最大达 5 % 的晶胞；它无法跟随这些台阶，而是把它们平均掉，保留其下的光滑曲率。拟合平均掉的是标签的散布，而不是它们的偏差：每个晶胞中相同的误差（赝势、泛函或展宽带来的），模型会原样学到。Quantum ESPRESSO 在相同晶胞、赝势、网格和高斯展宽下，每轴 16 和 24 个 k 点时给出 C11 为 156.8 和 123.4 GPa，MDAPY 给出 157.0 和 123.7：跳变是铝本身的性质，而不是程序的问题。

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

脚本：[`dft_training.py`](dft-potential/dft_training.py)、[`kconv.py`](dft-potential/kconv.py) 和 [`figures.py`](dft-potential/figures.py)。

DFT 的性质计算在 H100 上用标签网格需 34 分钟，在 A100 上用加密一倍的网格需两小时，其中大部分时间用于 107 个原子的空位，它的层错在 V100 上需 4.4 小时；一个模型的性质计算只需一秒，其五个点的 Hugoniot 曲线在 RTX A2000 的 GPU 上需 4 到 6 分钟。

## 另见 { #see-also }

- [DFT 计算器](../dft/dft.md)、它的[验证](../dft/verification.md)和它的[速度](../performance/dft.md)。
- [用生成结构构建铝的训练集](aluminium-training.md)，同样的结构由通用 MIRAP 模型标注。
- [MIRAP](../simulation/potentials/mirap.md)。

!!! quote "请引用"
    赝势：[van Setten et al. (2018)](../reference/references.md#vansetten2018)；模型：MIRAP，按 [mirap 的 README](https://github.com/mushroomfire/mirap#citation) 的要求。

下一篇（大批量计算部分）：[多进程筛选合金](high-throughput.md)。

<!-- translated from 301392e5c436 -->
