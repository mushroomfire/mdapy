# 电子阻止

<p class="runs-on" markdown>**运行环境** CPU，可以用多个进程 · [GPU](gpu.md) · [LAMMPS](in-lammps.md)，对应 `fix electron/stopping`</p>

!!! tip "使用 LAMMPS 势函数时"
    在 LAMMPS 中，`fix electron/stopping` 不把能量交给 `TwoTemperature`。使用 LAMMPS 计算器时，`MolecularDynamics(..., engine="mdapy")` 在 MDAPY 动力学中同时运行两者，力由 LAMMPS 计算。见 [MDAPY 动力学中的 LAMMPS 势函数](in-lammps.md#a-lammps-potential-in-mdapys-dynamics)。

`ElectronicStopping` 是[分子动力学](running.md)运行的一个[控制项](controls.md)，用电子的摩擦减慢快原子。势函数描述原子如何相互推挤。几百 eV 或更高的原子（如辐照损伤级联中被中子或离子撞出的原子）还会把能量损失给它穿过的电子，而势函数没有包含这一损失。

300 K 铜中 500 eV 的初级离位原子，带与不带 [Lindhard and Scharff (1961)](../reference/references.md#lindhard1961) 阻止运行：

```python
import numpy as np

from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.elements import atomic_masses
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import AdaptiveTimestep, ElectronicStopping

copper = EAM.zhou(["Cu"])
crystal = build_crystal(
    "fcc", 3.615, elements="Cu", repeat=(14, 14, 14)
)  # 10 976 个原子
with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(500, ensemble="nvt", temperature=300)
    warm = md.system

# Lindhard–Scharff 给出的铜原子在铜中的阻止本领，正比于速度
z, a0, e2 = 29.0, 0.529177, 14.399645  # Bohr 半径（Å），e²（eV Å）
bohr = 21876.9  # Bohr 速度，Å/ps
density = 4 / 3.615**3  # 每 Å³ 原子数
area = 8 * np.pi * e2 * a0 * z ** (1 / 6) * z * z / (2 * z ** (2 / 3)) ** 1.5  # eV Å²
mass = atomic_masses(["Cu"])[0]
energies = np.geomspace(1.0, 2000.0, 100)  # eV
speeds = np.sqrt(2 * energies / (mass * units.AMU_A2_PER_PS2_TO_EV))  # Å/ps
stopping = ElectronicStopping({"Cu": (energies, density * area * speeds / bohr)})

# 最靠近盒子中心的原子沿无对称性方向以 500 eV 射出
middle = int(np.argmin(np.linalg.norm(
    warm["positions"] - warm.box.matrix.sum(axis=0) / 2, axis=1)))  # fmt: skip
direction = np.array([0.32, 0.55, 0.77]) / np.linalg.norm([0.32, 0.55, 0.77])
v = warm["velocities"].copy()
v[middle] = np.sqrt(2 * 500.0 / (mass * units.AMU_A2_PER_PS2_TO_EV)) * direction
shot = warm.with_columns(velocities=v)

runs = {}
for name, controls in (("with", [stopping]), ("without", [])):
    with MolecularDynamics(shot, copper, timestep=0.001) as md:
        md.run(1500, thermo=10, controls=[AdaptiveTimestep(0.05), *controls])
        runs[name] = md.thermo
```

`thermo` 记录 `electronic_loss`，即自运行开始以来原子交给电子的能量。它等于晶体总能量的减少量：

```python
from mdapy.visualization import plot

with plot.style():
    fig, (a, b) = plot.figure("double", 60, nrows=1, ncols=2)
    with_ = runs["with"]
    t = with_["time"].to_numpy()
    a.plot(t, with_["electronic_loss"], label="Given to the electrons")
    a.plot(t, with_["total_energy"][0] - with_["total_energy"], "--",
           label="Lost by the crystal")  # fmt: skip
    a.set(xlabel="Time (ps)", ylabel="Energy (eV)")
    a.legend()
    for name, run in runs.items():
        b.plot(run["time"], run["temperature"], label=f"{name.capitalize()} stopping")
    b.set(xlabel="Time (ps)", ylabel="Temperature (K)")
    b.legend()
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/electronic-stopping", formats=("png",))
```

![铜中 500 eV 原子交给电子的能量随时间变化，以及有无电子阻止时晶体的温度](images/electronic-stopping.png)

*a：原子交给电子的能量与晶体损失的总能量，两者相差在 0.2 eV 内。0.12 ps 内级联中的原子减慢到 10 eV 以下，电子取走了 110 eV，即 500 eV 的五分之一。b：晶体温度，起初因初级离位原子的 500 eV 为 650 K，之后晶体把它分配到动能和势能。有阻止时它稳定的温度低 40 K，这对应电子取走的 110 eV。*

## 参数 { #parameters }

`ElectronicStopping(stopping, *, min_energy=10.0, min_neighbors=1, mask=None)`，通过 `controls` 传给 `run` 或 `iterate`，一次运行一个。

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `stopping` | dict | | eV, eV/Å | 每种元素的 `(energies, values)`：动能（正且递增，各元素相同）和各处的电子阻止本领；中间线性插值 |
| `min_energy` | float64 | 10.0 | eV | 原子动能低于它时不受阻止 |
| `min_neighbors` | int32 | 1 | | 原子要受阻止需要在势函数截断半径内具有的近邻数，使离开材料的原子不受阻止；0 表示不要求 |
| `mask` | (N,) bool | `None` | | 可能受阻止的原子；`None` 为全部原子 |

`ElectronicStopping.read(path, elements, **options)` 读取 LAMMPS 格式的表：每个能量（eV）一行，后接各元素的阻止本领（eV/Å），按 `elements` 的顺序；行中 `#` 之后是注释。`options` 为 `min_energy`、`min_neighbors` 和 `mask`。

| 名称 | 类型 | 含义 |
|---|---|---|
| `path` | str 或 os.PathLike | 文件 |
| `elements` | str 序列 | 能量之后各列的元素 |

## 结果 { #results }

| `thermo` 的列 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `electronic_loss` | float64 | eV | 运行开始以来原子交给电子的能量 |

## 如何起作用 { #how-it-acts }

- 每一步中，在势函数的力之后，组内动能 $E = m |\mathbf{v}|^2 / 2$ 达到 `min_energy` 及以上、达到表的首个能量及以上，且在势函数截断半径内有 `min_neighbors` 个及以上原子的每个原子受力
  $$\mathbf{F} = -S_e(E)\, \frac{\mathbf{v}}{|\mathbf{v}|},$$
  其中 $\mathbf{v}$ 是该步中点的速度，即计算力时 velocity Verlet 所持有的速度，$S_e$ 在表中 $E$ 两侧能量之间线性。
- 运行开始、第一步之前的力没有这一项，同 LAMMPS。
- `electronic_loss` 在每一步累加每个原子的 $S_e |\mathbf{v}|\, \Delta t$。
- 表中的阻止是材料中原子的阻止，通常取自 [SRIM](http://www.srim.org)（阻止本领的单位选 eV/Å），或由 [`electronic_stopping`](../dft/electronic-stopping.md) 计算（其 `table()` 就是一个）；在级联原子的能量范围它约正比于速度，如示例。
- 在 [GPU](gpu.md) 上它在设备上起作用。在[多进程](processes.md)上每个进程减慢自己的原子，运行与单进程一致，误差仅为力的舍入。
- 在 LAMMPS 中它是 `fix electron/stopping`，运行与 MDAPY 逐步一致。LAMMPS 在截断半径加近邻列表 skin（metal 单位下 2 Å）范围内计数近邻，MDAPY 只在截断半径内计数；处于两者之间（靠近表面）的原子在 LAMMPS 中受阻止而在 MDAPY 中不受。

## 错误 { #errors }

当 `stopping` 不是 `(energies, values)` 的字典、能量不是正且递增或各元素不同、能量少于两个、值为负或非有限、`min_energy` 为负，以及 `min_neighbors` 不是 0 或更大的整数时，`ElectronicStopping` 抛出 `InvalidParameter`。`read` 在无法读取文件或缺少某元素的列时抛出该异常。

运行在以下情况抛出 `InvalidParameter`：第二个 `ElectronicStopping`、原子数不对的 `mask`、组内原子的元素没有表、原子没有 `element` 列，以及 `min_neighbors` 大于 0 而计算器没有截断半径。当受阻止的原子快于表的最后一个能量时抛出 `CalculationFailed`。

## 另见 { #see-also }

- LAMMPS 的 [`fix electron/stopping`](https://docs.lammps.org/fix_electron_stopping.html)
- [SRIM](http://www.srim.org)，物质中离子的阻止与射程

<!-- translated from 73f14049c5fb -->
