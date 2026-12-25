# 双温模型

<p class="runs-on" markdown>**运行位置** CPU，可在多进程上 · [GPU](gpu.md) · [LAMMPS](in-lammps.md)，即 `fix ttm`，要求热容、热导率和耦合不随温度变化、原子质量单一且每个格子都有原子</p>

!!! tip "使用 LAMMPS 势函数时"
    LAMMPS 的 `fix ttm` 要求热容、热导率和耦合不随温度变化、原子质量单一、盒子中网格每个格子都有原子，且不接收 `ElectronicStopping` 的能量。其余情况下，LAMMPS 计算器以 `MolecularDynamics(..., engine="mdapy")` 在 MDAPY 动力学中运行，力由 LAMMPS 计算。见 [MDAPY 动力学中的 LAMMPS 势函数](in-lammps.md#a-lammps-potential-in-mdapys-dynamics)。

`TwoTemperature` 是[分子动力学](running.md)运行的一个[控制项](controls.md)，在覆盖盒子的格子网格上给金属的电子一个独立温度。每个格子的电子向相邻格子导热，并与格子中的原子交换热量：电子较热时加热原子，较冷时冷却原子。短于皮秒的激光脉冲先加热电子、再加热原子，辐照损伤级联中的电子通过[电子阻止](electronic-stopping.md)取走快原子的能量、带走并交还一部分：仅靠势函数两者都描述不了。

一根镍棒，中部薄片内电子温度 3000 K、其余 300 K（如短脉冲之后），电子热容为 γT、热导率取镍电子的值，两者随电子温度变化：

```python
import numpy as np

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import TwoTemperature

nickel = EAM.zhou(["Ni"])
bar = build_crystal(
    "fcc", 3.52, elements="Ni", repeat=(4, 4, 48)
)  # 3 072 个原子，长 169 Å
with MolecularDynamics(bar, nickel, timestep=0.001) as md:
    md.velocities(600, seed=1)
    md.run(500, ensemble="nvt", temperature=300)
    warm = md.system

cells = (1, 1, 24)  # 沿棒 7 Å
temperatures = np.array([10.0, 30000.0])  # K
heat_capacity = (temperatures, 1065.0 * temperatures)  # J/(m³ K)
conductivity = (temperatures, 91.0 * temperatures / 300.0)  # W/(m K)
coupling = 3.6e17  # W/(m³ K)
start = np.full(cells, 300.0)
start[:, :, 10:14] = 3000.0

profiles = {0.0: start[0, 0]}
with MolecularDynamics(warm, nickel, timestep=0.001) as md:
    for k, at in enumerate((0.02, 0.1, 0.5, 3.0)):  # ps
        electrons = TwoTemperature(
            cells, heat_capacity, conductivity, coupling,
            temperature=start if k == 0 else None, seed=k + 1,
        )  # fmt: skip
        md.run(round(at / 0.001) - md.step, thermo=10, controls=[electrons])
        profiles[at] = md.electron_temperatures[0, 0]
    thermo = md.thermo
```

第一次之后的每次运行从上次运行留下的电子网格接续，因此 `md.electron_temperatures` 给出各时刻的网格。`thermo` 除原子总能量外记录电子能量 `electron_energy`：

```python
from mdapy.visualization import plot

with plot.style():
    fig, (a, b) = plot.figure("double", 60, nrows=1, ncols=2)
    z = (np.arange(cells[2]) + 0.5) * warm.box.matrix[2, 2] / cells[2] / 10  # nm
    for at, profile in profiles.items():
        a.plot(z, profile, drawstyle="steps-mid", label=f"{at:g} ps")
    a.set(
        xlabel="Position along the bar (nm)", ylabel="Temperature of the electrons (K)"
    )
    a.legend()
    time = thermo["time"]
    electrons = thermo["electron_energy"]
    atoms = thermo["total_energy"] - thermo["total_energy"][0]
    b.plot(time, electrons - electrons[0], label="Electrons")
    b.plot(time, atoms, label="Atoms")
    b.set(xlabel="Time (ps)", ylabel="Energy gained (eV)")
    b.legend()
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/two-temperature", formats=("png",))
```

![热薄片之后各时刻沿镍棒的电子温度，以及电子失去和原子获得的能量随时间变化](images/two-temperature.png)

*a：各格子电子温度：薄片内的电子在十分之一皮秒内沿棒把热导开，然后一起冷却。b：原子在皮秒尺度上吸收热量，3 ps 内 122 eV，与电子失去的一样多。*

## 带真空的盒子 { #in-a-box-with-vacuum }

只有有原子的格子持有电子，因此薄膜、线、颗粒或激光烧蚀的靶可以放在带真空的盒子中。11 nm 厚的镍薄膜，电子被脉冲从其左面加热，盒子长度为两倍，金属参数同上例：

```python
film = build_crystal("fcc", 3.52, elements="Ni", repeat=(4, 4, 30))  # 1 920 个原子
box = film.box.matrix.copy()
box[2, 2] *= 2  # 周围为真空，共 211 Å
film = film.with_columns(positions=film["positions"] + [0.0, 0.0, 50.16])
film = film.with_box(mdapy.Box(box))
with MolecularDynamics(film, nickel, timestep=0.001) as md:
    md.velocities(600, seed=2)
    md.run(500, ensemble="nvt", temperature=300)
    film = md.system

cells = (1, 1, 30)  # 7 Å
z = (np.arange(30) + 0.5) * box[2, 2] / 30
start = np.full(cells, 300.0)
start[0, 0] += 9000.0 * np.exp(-np.maximum(z - 49.28, 0.0) / 30.0)

profiles = {}
with MolecularDynamics(film, nickel, timestep=0.001) as md:
    for k, at in enumerate((0.001, 0.02, 0.2, 3.0)):  # ps
        electrons = TwoTemperature(
            cells, heat_capacity, conductivity, coupling,
            temperature=start if k == 0 else None, seed=k + 1,
        )  # fmt: skip
        md.run(round(at / 0.001) - md.step, thermo=10, controls=[electrons])
        profiles[at] = md.electron_temperatures[0, 0]
    thermo = md.thermo
print(np.isfinite(profiles[0.001]).sum(), np.isfinite(profiles[3.0]).sum())
```

```python
with plot.style():
    fig, (a, b) = plot.figure("double", 60, nrows=1, ncols=2)
    for at, profile in profiles.items():
        a.plot(z / 10, profile, drawstyle="steps-mid", label=f"{at:g} ps")
    a.set(xlabel="Position (nm)", ylabel="Temperature of the electrons (K)")
    a.set(xlim=(0, box[2, 2] / 10))
    a.legend()
    time = thermo["time"]
    electrons = thermo["electron_energy"]
    atoms = thermo["total_energy"] - thermo["total_energy"][0]
    b.plot(time, electrons - electrons[0], label="Electrons")
    b.plot(time, atoms, label="Atoms")
    b.plot(time, electrons - electrons[0] + atoms, label="Both")
    b.set(xlabel="Time (ps)", ylabel="Energy gained (eV)")
    b.legend()
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/two-temperature-film", formats=("png",))
```

![一面被脉冲加热后各时刻跨真空中镍薄膜的电子温度，以及电子、原子和两者之和的能量随时间变化](images/two-temperature-film.png)

*a：持有电子的格子的电子温度：热在 0.2 ps 内扩散到远面并停在那里，真空不带走任何热量。热薄膜膨胀，到 3 ps 时两侧各多一个格子持有电子，起始 15 个变为 17 个。b：3 ps 内电子给原子 342 eV；两者之和的能量保持在 0.1 eV 以内，即时间步长误差。*

- 一个格子只要所含原子数至少为该材料满格子的十分之一、且至少有一个原子，就持有电子，即 [Ivanov and Zhigilei (2003)](../reference/references.md#ivanov2003) 的规则。所有原子都计入，`mask` 排除的也计入：固定或受恒温控制层的电子继续导热。
- 没有热量穿过通向无电子格子的面，这种格子中的原子（蒸气）不受电子的摩擦和随机力。
- 每步之后重新清点格子。新获得电子的格子分享最近的持有电子格子的能量：只与一个这样的格子相邻时，取走它一半的能量；夹在两个之间时，从两者各取三分之一。失去电子的格子把电子能量等分给最近的持有电子的格子。每一次这样的变化中，原子与电子的总能量都守恒；穿越网格飞行的层带着其电子一起走。
- 耦合速率按材料密度，即 `density`；不给时取开始时所填格子中原子的密度。在同一盒子中从上次网格接续的运行（`temperature=None`）和续算文件保持它，无论原子走到哪里。当表面在格子面上时它是精确的；表面在格子内部时它偏低，偏差最多相当于把薄膜长度多算了一个格子：对几个格子的薄膜、多孔靶或开始时已散开的原子，请给出 `density`，镍为 0.0917 1/Å³。
- `md.electron_temperatures` 在无电子格子中为 NaN，`electron_temperature` 是其余格子的平均。
- 格子从十分之一起，不论实际含多少原子，都有一个满格子的热容和热导率。当表面移入新格子时，最后一个格子的电子分到两个上，其温度下降直到导热把它抹平，薄膜多出一个格子电子的热容。薄膜厚度方向取若干格子，每个含数十个或更多原子：格子面落在原子面上的小格子仅靠振动就会获得和失去电子。
- 使用 LAMMPS 计算器时需要 `MolecularDynamics(..., engine="mdapy")`：`fix ttm` 给每个格子电子，LAMMPS 引擎拒绝开始时不是所有格子都持有电子的运行。开始时所有格子都填满的运行中，`fix ttm` 保留后来变空的格子的电子。

## 参数 { #parameters }

`TwoTemperature(cells, heat_capacity, conductivity, coupling, *, temperature=None,
density=None, mask=None, seed=None)`，通过 `controls` 传给 `run` 或 `iterate`，一次运行一个，配系综 `"nve"`。

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cells` | (3,) int32 | | | `(nx, ny, nz)`，沿 x、y、z 的网格格子数，各为盒子均分 |
| `heat_capacity` | float64 或 tuple | | J/(m³ K) | 单位体积电子热容，须为正；或 `(temperatures, values)`，两个及以上正的递增温度（K）与各处热容的表，中间线性，之外取最近端值 |
| `conductivity` | float64 或 tuple | | W/(m K) | 电子热导率，0 或更大；或如 `heat_capacity` 的表 |
| `coupling` | float64 或 tuple | | W/(m³ K) | 电子与原子的耦合 G，须为正；或其随电子温度的表，同 `heat_capacity` |
| `temperature` | float64 或 (nx, ny, nz) float64 | `None` | K | 开始时电子温度，全部格子或每个格子；`None` 为上次带 `TwoTemperature` 的运行留下的同样格子的网格；无原子格子的值不使用 |
| `density` | float64 | `None` | 1/Å³ | 单位体积材料原子数，须为正，`mask` 排除的也计入；`None` 取开始时所填格子中原子的密度，或在同一盒子中接续上次网格时取上次的 |
| `mask` | (N,) bool | `None` | | 与电子耦合的原子；`None` 为全部原子 |
| `seed` | int32 | `None` | | 耦合噪声的种子，须为正；`None` 时随机；带种子的运行抽取[同一个序列](ensembles.md#seeds-over-several-runs) |

## 结果 { #results }

| `thermo` 的列 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `electron_temperature` | float64 | K | 持有电子格子的电子平均温度 |
| `electron_energy` | float64 | eV | 全部格子电子的能量 |

在没有 `TwoTemperature` 的运行中两者为 null。`md.electron_temperatures`（(nx, ny, nz) float64，单位 K）是上次带它的运行结束时的网格，无电子格子为 NaN，之前为 `None`；续算文件保存它。

## 如何起作用 { #how-it-acts }

- 一个格子的电子单位体积持有能量 $u = \int_0^{T_e} C_e(T)\, dT$，其温度 $T_e$ 由 $u$ 得出。
- 它们按 $\partial u / \partial t = \nabla \cdot (\kappa_e \nabla T_e)$ 导热，用相邻格子间的有限差分，两格子间热导率取两者平均，沿每个方向周期，通向无电子格子的面不导热。同 LAMMPS 的 `fix ttm`，动力学一步内做足够多的导热子步使其稳定。
- 格子中每个耦合原子受格子电子温度下 Langevin 热浴的摩擦和随机力，速率 $\Gamma = G / (3 n k_B)$，$n$ 是开始时持有它们的那部分材料中单位体积的耦合原子数：平均地，格子原子单位体积获得 $G\, (T_e - T)$，$T$ 为其温度。一半热浴作用在步首、一半在步末；原子获得的能量恰好由格子电子失去，使原子与电子的总能量守恒。
- 用耦合表时，格子原子以步首电子温度下 $G(T_e)$ 的速率弛豫，步的两个半段相同。各值都相同的表与给一个数的作用相同。
- `mask` 为一个区域时（如除去由 `Langevin` 热浴保持温度的层以外全部），$n$ 是材料密度，耦合原子像全耦合盒子中一样弛豫。`mask` 为合金中一种元素时，$n$ 是该元素的密度：只有其原子交换该体积的热量 $G\, (T_e - T)$，数目越少弛豫越快。区分区域与稀元素的依据是：是否有格子本应含五个及以上耦合原子，实际却一个也没有；因此区域 `mask` 要求格子中的原子数多于此。
- 同一运行中有 [`ElectronicStopping`](electronic-stopping.md) 时，每个原子因电子阻止损失的能量进入其所在格子的电子。
- 金属电子的热容和热导率常取 $C_e = \gamma T_e$ 和 $\kappa_e = \kappa_0 T_e / T$（如示例）；两者随温度的表可覆盖更宽范围，耦合的表给出电子热到能激发 d 带处 $G$ 的变化 ([Lin et al. (2008b)](../reference/references.md#lin2008b))。[`hot_electrons`](../dft/hot-electrons.md) 用 DFT 计算器计算晶体的热容与耦合表，其 `table` 以这些单位给出；[`electron_phonon`](../dft/electron-phonon.md) 从第一性原理计算金属的耦合。
- 盒子必须正交、每个方向周期且体积固定：只用系综 `"nve"`，且不带 `Deform`。
- 在 [GPU](gpu.md) 上它在设备上起作用，以定点数累加每个格子能量，使运行可复现；同一种子下与 CPU 一致（在舍入内）。在[多进程](processes.md)上每个进程耦合自己的原子，运行与单进程一致，误差仅为力的舍入。
- 在 LAMMPS 中它是 `fix ttm`，其网格步进同 MDAPY。其随机力为均匀分布而非高斯，且作用于力而非速度，因此运行只在平均上与 MDAPY 一致，不是逐步一致。`fix ttm` 对每个原子用一个摩擦，因此只能耦合单一质量的原子，且不支持表，也不支持同一运行中的 `ElectronicStopping`。它在运行最后一步写网格，因此提前停止的运行使 `md.electron_temperatures` 为 `None`。

## 错误 { #errors }

当 `cells` 不是三个正整数，`heat_capacity` 或 `coupling` 不为正，`conductivity` 为负，表没有两个及以上正的递增温度和同样多的值（热容与耦合的值须为正），`temperature` 不为正或形状不同于 `cells`，`density` 不是正数，`mask` 不是 bool mask，以及 `seed` 不是正整数时，`TwoTemperature` 抛出 `InvalidParameter`。

运行在以下情况抛出 `InvalidParameter`：第二个 `TwoTemperature`、`"nve"` 以外的系综、`Deform`、盒子不正交或并非每个方向周期、没有耦合原子、没有格子含有足以持有电子的原子（如 `density` 远高于原子密度）、耦合原子在 `Langevin` 热浴中或由 `Move` 移动、原子数不对的 `mask`，以及之前没有运行留下同样格子网格时没给 `temperature`。当某格子电子失去全部能量（如格子太小、电子热容小于耦合随机力在一步中移动的量）、原子使每个格子原子数都少于材料的十分之一，以及一个时间步内导热需超过一百万子步时抛出 `CalculationFailed`。

## 另见 { #see-also }

- LAMMPS 的 [`fix ttm`](https://docs.lammps.org/fix_ttm.html)
- [Duffy and Rutherford (2007)](../reference/references.md#duffy2007)，辐照损伤级联中的该模型
- [Ivanov and Zhigilei (2003)](../reference/references.md#ivanov2003)，激光加热金属原子的该模型

<!-- translated from 981e4e8cd270 -->
