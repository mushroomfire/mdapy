# 电子阻止

<p class="runs-on" markdown>**运行环境** CPU，可以用多个进程 · [GPU](gpu.md) · [LAMMPS](in-lammps.md)，对应 `fix electron/stopping`</p>

!!! tip "使用 LAMMPS 势函数时"
    LAMMPS 不能把 `fix electron/stopping` 的能量传给 [`TwoTemperature`](two-temperature.md)。要用 LAMMPS 的势函数同时使用这两项，请把 LAMMPS 计算器传给 `MolecularDynamics(..., engine="mdapy")`。这时动力学由 MDAPY 完成，力由 LAMMPS 计算，详见 [在 MDAPY 自带的分子动力学中使用 LAMMPS 势函数](in-lammps.md#a-lammps-potential-in-mdapys-dynamics)。

能量达到几百 eV 或更高的原子，穿过材料时会把一部分能量损失给电子。辐照损伤中就有这样的原子，例如被中子撞出的原子，或者注入的离子。势函数只描述原子之间怎样相互推挤，不包含这部分损失。要考虑它，请使用 `ElectronicStopping`。它是[分子动力学](running.md)的一个[控制项](controls.md)，用摩擦力减慢快原子。

下面的例子中，300 K 的铜晶体里有一个原子以 500 eV 出发，相当于辐照损伤中的初级离位原子。模拟做两次，一次使用 [Lindhard and Scharff (1961)](../reference/references.md#lindhard1961) 的阻止本领，一次没有电子阻止：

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

# Lindhard–Scharff 公式：铜原子在铜中的阻止本领，与速度成正比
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

`thermo` 记录 `electronic_loss`，也就是这段模拟开始以来原子损失给电子的能量。它应当等于晶体总能量减少的量，所以把两者画在一起：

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

*a：交给电子的能量和晶体损失的总能量，两者相差不超过 0.2 eV。b：有电子阻止和没有电子阻止时，晶体的温度。*

**能量（a）。** 0.12 ps 之内，级联碰撞中的所有原子都减慢到 10 eV 以下，这是 `min_energy` 的默认值，电子阻止到此结束。到这时，电子一共拿走了 110 eV，约为 500 eV 的五分之一。

**温度（b）。** 晶体的温度从 650 K 开始，因为离位原子的 500 eV 也算作热。随后晶体把一部分动能变成势能，温度下降。有电子阻止时，温度最后低 40 K，因为电子拿走了 110 eV。

## 参数 { #parameters }

`ElectronicStopping(stopping, *, min_energy=10.0, min_neighbors=1, mask=None)` 通过 `controls` 传给 `run` 或 `iterate`，一段模拟只能有一个：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `stopping` | dict | | eV, eV/Å | 每种元素一个表 `(energies, values)`：两个或更多个动能，必须为正并且递增，以及每个动能下的电子阻止本领，中间线性插值。所有元素的表必须使用同一组动能 |
| `min_energy` | float64 | 10.0 | eV | 动能低于它的原子不会减慢 |
| `min_neighbors` | int32 | 1 | | 势函数的截断半径之内至少有这么多个原子时，才会减慢这个原子。这样，已经离开材料的原子就能自由飞行。设为 0 时不看近邻 |
| `mask` | (N,) bool | `None` | | 哪些原子可以减慢，`None` 表示全部原子 |

如果阻止本领存在 LAMMPS 格式的文件里，可以用 `ElectronicStopping.read(path, elements, **options)` 读取。文件的每一行先写能量，单位 eV，再写每种元素的阻止本领，单位 eV/Å。`#` 之后都是注释。`options` 是 `min_energy`、`min_neighbors` 和 `mask`。

| 名称 | 类型 | 含义 |
|---|---|---|
| `path` | str 或 os.PathLike | 文件 |
| `elements` | str 序列 | 能量之后各列对应的元素，按列的顺序 |

**从哪里得到这个表。** 这里需要的，是原子在你的材料中运动时的阻止本领。它通常来自 [SRIM](http://www.srim.org)，阻止本领的单位要选 eV/Å。也可以用 [`electronic_stopping`](../dft/electronic-stopping.md) 计算，它的结果有一个 `table()` 方法，返回的正是这种形式。在级联碰撞的能量范围内，阻止本领大致与速度成正比，例子里就是这样。

## 结果 { #results }

| `thermo` 的列 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `electronic_loss` | float64 | eV | 这段模拟开始以来，原子损失给电子的能量 |

## 如何起作用 { #how-it-acts }

每一步算完势函数的力以后，MDAPY 会减慢 `mask` 中满足下列条件的原子：动能 $E = m |\mathbf{v}|^2 / 2$ 不低于 `min_energy`，也不低于表中的第一个能量，并且有 `min_neighbors` 个近邻。摩擦力是

$$\mathbf{F} = -S_e(E)\, \frac{\mathbf{v}}{|\mathbf{v}|},$$

其中 $S_e$ 是阻止本领，在表中 $E$ 两侧的两个能量之间插值。速度 $\mathbf{v}$ 是一步中点的速度，velocity Verlet 计算力时用的正是它。这一步损失的能量 $S_e |\mathbf{v}|\, \Delta t$ 会加到 `electronic_loss` 上。一段模拟开始时，第一步之前的力不包含摩擦力，与 LAMMPS 相同。

使用[多个进程](processes.md)时，每个进程减慢自己的原子。结果与单进程一致，只差力的舍入误差。

LAMMPS 的 `fix electron/stopping` 每一步的做法相同，只有近邻的计数方式不同。LAMMPS 数的是截断半径加上近邻列表的 skin 之内的原子，在 metal 单位下 skin 是 2 Å；MDAPY 只数截断半径之内的原子。因此在表面附近，如果一个原子的近邻全都在这两个距离之间，它在 LAMMPS 中会减慢，在 MDAPY 中不会。

## 错误 { #errors }

`ElectronicStopping` 在下面几种情况会抛出 `InvalidParameter`：

- `stopping` 不是由 `(energies, values)` 组成的字典；
- 某个表的能量少于两个，能量不为正或不是递增，阻止本领为负或不是有限的数，或者各元素的表使用了不同的能量；
- `min_energy` 为负，或者 `min_neighbors` 不是大于等于 0 的整数。

文件无法读取，或者文件中不是每种元素恰好一列时，`ElectronicStopping.read` 也会抛出该异常。

`run` 和 `iterate` 在下面几种情况会抛出 `InvalidParameter`：

- 一段模拟中有两个 `ElectronicStopping`，或者它与 [`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics) 一起使用；
- `mask` 的原子数与体系不同；
- 体系没有 `element` 列，或者可以减慢的原子中有某种元素没有表；
- `min_neighbors` 大于 0，而计算器没有截断半径。

如果某个要减慢的原子，动能超过表中最后一个能量，它们会抛出 `CalculationFailed`。这时请把表延伸到更高的能量。

## 另见 { #see-also }

- LAMMPS 的 [`fix electron/stopping`](https://docs.lammps.org/fix_electron_stopping.html)
- [SRIM](http://www.srim.org)，计算离子在物质中的阻止和射程

<!-- translated from 253a1b3e7687 -->
