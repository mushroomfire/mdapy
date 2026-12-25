# 双温模型

<p class="runs-on" markdown>**运行环境** CPU，可以用多个进程 · [GPU](gpu.md) · [LAMMPS](in-lammps.md)，对应 `fix ttm`，有[一些限制](#in-lammps)</p>

!!! tip "使用 LAMMPS 势函数时"
    LAMMPS 的 `fix ttm` 只能完成[下面的一部分功能](#in-lammps)。其余的功能，请把 LAMMPS 计算器传给 `MolecularDynamics(..., engine="mdapy")`。这时动力学由 MDAPY 完成，力由 LAMMPS 计算，详见 [在 MDAPY 自带的分子动力学中使用 LAMMPS 势函数](in-lammps.md#a-lammps-potential-in-mdapys-dynamics)。

短于一皮秒的激光脉冲先加热金属的电子，再由电子加热原子。在辐照损伤的级联碰撞中，快原子通过[电子阻止](electronic-stopping.md)把能量损失给电子，电子把能量带走，再把其中一部分还给原子。这两种过程，单靠势函数都描述不了。

要考虑电子，请使用 `TwoTemperature`。它是[分子动力学](running.md)的一个[控制项](controls.md)，把盒子划分成网格，电子在每个格子中有自己的温度。电子在相邻的格子之间导热，并与所在格子中的原子交换热量：电子比原子热时加热原子，比原子冷时冷却原子。

下面的例子是一根刚受到短脉冲照射的镍棒。中部一段的电子温度是 3000 K，其他地方是 300 K。电子的热容 γT 和热导率取镍的值，两者都随电子温度变化：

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

从第二段模拟起，每一段都从上一段留下的电子温度继续。所以每段结束时，`md.electron_temperatures` 就是当时的网格。`thermo` 除了原子的总能量，还记录电子的能量 `electron_energy`：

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

*a：五个时刻沿镍棒各格子的电子温度。b：电子和原子各自增加的能量。*

**导热（a）。** 中部的电子在十分之一皮秒之内就把热量传遍整根棒，此后所有电子一起冷却。

**与原子交换热量（b）。** 原子吸收热量慢得多，需要几皮秒。3 ps 内原子增加了 122 eV，与电子失去的一样多。

## 带真空的盒子 { #in-a-box-with-vacuum }

薄膜、线、颗粒，或者激光烧蚀的靶材，都可以放在带真空的盒子里，因为只有含原子的格子才有电子。下面的例子是一块 11 nm 厚的镍薄膜，盒子的长度是它的两倍，电子的参数与上面相同。脉冲刚刚从左侧表面加热了电子：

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

*a：四个时刻，有电子的各格子中的电子温度。b：电子、原子以及两者合计增加的能量。*

**导热（a）。** 热量在 0.2 ps 内到达另一侧的表面，然后留在薄膜里，因为真空不导热。变热的薄膜还会膨胀。3 ps 以后，两侧各多出一个有电子的格子，从 15 个变成 17 个。

**与原子交换热量（b）。** 3 ps 内，电子把 342 eV 传给原子。两者的能量之和保持不变，偏差在 0.1 eV 以内，这是时间步长的误差。

### 哪些格子有电子 { #which-cells-have-electrons }

一个格子至少含有一个原子，并且原子数至少是材料填满格子时的十分之一，它才有电子。这是 [Ivanov and Zhigilei (2003)](../reference/references.md#ivanov2003) 的规则。所有原子都计入，包括 `mask` 以外的，所以固定的层或热浴中的层，它们的电子仍然导热。

热量不会流进没有电子的格子。这种格子中的原子，例如蒸气，不受电子的摩擦力和随机力。`md.electron_temperatures` 在这些格子中是 NaN，`electron_temperature` 是其他格子的平均值。

每一步之后，MDAPY 都会重新数一遍原子。如果有一层原子飞过网格，它的电子也跟着走。格子获得或失去电子时，原子和电子的总能量守恒：

- 新获得电子的格子，从最近的有电子的格子分得一份能量。如果旁边只有一个这样的格子，就取走它一半的能量；如果在两个这样的格子之间，就从两边各取三分之一。
- 失去电子的格子，把电子的能量平均分给最近的有电子的格子。

### 怎样选格子 { #how-to-choose-the-cells }

沿薄膜厚度方向要有好几个格子，每个格子要有几十个或更多的原子。格子太小会不准确，原因有两个：

- 一个格子只要含有十分之一的原子，它的热容和热导率就按填满的格子计算。表面移进一个新格子时，原来最外面那个格子的电子会分到两个格子里。那里的温度会下降，直到导热把它拉平，薄膜的电子热容也多出一个格子的份额。
- 如果格子很小，它的边界又正好落在原子面上，单是原子的振动就会使格子不断获得和失去电子。

### 什么时候要设密度 { #when-to-give-the-density }

电子与原子交换热量的速率，与材料的密度有关。没有设 `density` 时，MDAPY 用开始时原子所填充的那些格子来计算密度。如果表面正好在格子的边界上，这样得到的密度是准确的。如果表面在格子内部，MDAPY 就会高估薄膜的厚度，最多高估将近两个格子，于是密度偏低，热量交换偏快。所以薄膜只有几个格子厚，或者靶材多孔，或者原子一开始就已经散开时，请设定 `density`。镍的密度是 0.0917 1/Å³。

如果接着使用上一段模拟的电子（`temperature=None`），并且盒子相同，密度就保持不变，无论原子已经到了哪里。续算文件也会保存它。

## 参数 { #parameters }

`TwoTemperature(cells, heat_capacity, conductivity, coupling, *, temperature=None, density=None, mask=None, seed=None)` 通过 `controls` 传给 `run` 或 `iterate`，一段模拟只能有一个，系综必须是 `"nve"`。盒子必须是正交的，在每个方向上都是周期的，体积不能改变。

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cells` | (3,) int32 | | | `(nx, ny, nz)`，沿 x、y 和 z 方向的格子数，格子把盒子均分 |
| `heat_capacity` | float64 或 tuple | | J/(m³ K) | 单位体积的电子热容，必须为正；也可以是一个表，见下文 |
| `conductivity` | float64 或 tuple | | W/(m K) | 电子的热导率，大于等于 0；也可以是一个表 |
| `coupling` | float64 或 tuple | | W/(m³ K) | 电子与原子的耦合系数 G，必须为正；也可以是一个表 |
| `temperature` | float64 或 (nx, ny, nz) float64 | `None` | K | 开始时的电子温度，可以是一个值，也可以每个格子一个值。没有电子的格子，设的值会忽略。`None` 表示从上一次使用 `TwoTemperature` 的模拟留下的网格继续，格子数必须相同 |
| `density` | float64 | `None` | 1/Å³ | 单位体积的材料中有多少个原子，必须为正，包括 `mask` 以外的原子。`None` 的含义见[什么时候要设密度](#when-to-give-the-density) |
| `mask` | (N,) bool | `None` | | 哪些原子与电子交换热量，`None` 表示全部原子 |
| `seed` | int32 | `None` | | 随机力的种子，必须为正。`None` 表示随机的种子。几段模拟用同一个种子时，会延续[同一个随机数序列](ensembles.md#seeds-over-several-runs) |

**表。** 电子的这三个参数都可以随电子温度变化。这时请传入元组 `(temperatures, values)`，其中至少有两个温度，单位 K，必须为正并且递增。MDAPY 在各温度之间线性插值，超出范围时用第一个或最后一个值。

**从哪里得到这些值。** 对许多金属，$C_e = \gamma T_e$ 和 $\kappa_e = \kappa_0 T_e / T$ 是很好的近似，例子里就是这样。用表可以覆盖更宽的温度范围。电子热到足以激发 d 带时，耦合系数 $G$ 会改变（[Lin et al. (2008b)](../reference/references.md#lin2008b)）。这些值也可以用第一性原理计算。[`hot_electrons`](../dft/hot-electrons.md) 计算晶体的热容和耦合系数随温度的变化，它的 `table` 返回的就是这里的单位。[`electron_phonon`](../dft/electron-phonon.md) 计算金属的耦合系数。

## 结果 { #results }

| `thermo` 的列 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `electron_temperature` | float64 | K | 电子的平均温度，对有电子的格子取平均 |
| `electron_energy` | float64 | eV | 所有电子的能量 |

没有使用 `TwoTemperature` 时，这两列是空值（null）。`md.electron_temperatures`，(nx, ny, nz) float64，单位 K，是上一次使用 `TwoTemperature` 的模拟结束时的网格。没有电子的格子是 NaN；在第一次使用之前，它是 `None`。续算文件会保存它。

## 如何起作用 { #how-it-acts }

**电子的能量。** 一个格子的电子，单位体积的能量是 $u = \int_0^{T_e} C_e(T)\, dT$。MDAPY 跟踪 $u$，再由它算出温度 $T_e$。

**导热。** 能量按 $\partial u / \partial t = \nabla \cdot (\kappa_e \nabla T_e)$ 变化。MDAPY 用相邻格子之间的有限差分求解，周期边界两侧的格子也算相邻，热导率取两个格子的平均值。动力学的一个时间步会分成若干个导热步，步数以保证稳定为准，与 LAMMPS 的 `fix ttm` 相同。

**与原子交换热量。** 每个耦合的原子都受到 Langevin 热浴的摩擦力和随机力，热浴的温度是所在格子的电子温度。速率是

$$
\Gamma = \frac{G}{3 n k_B},
$$

其中 $n$ 是开始时单位体积中耦合原子的个数，体积只算材料中含有耦合原子的部分。平均来说，格子中的原子在单位体积、单位时间内获得的热量是 $G\, (T_e - T)$，$T$ 是原子自己的温度。热浴一半作用在一步的开始，一半作用在一步的结束。格子中的电子失去的能量，恰好等于原子获得的能量，所以总能量守恒。耦合系数是一个表时，一步的两半都用这一步开始时的电子温度下的 $G(T_e)$。

**使用 `mask` 时。** 掩码可以选出一个区域或一种元素，$n$ 由选中的原子决定：

- 选出一个区域，例如除了由 `Langevin` 热浴保持温度的一层以外的全部原子。这时 $n$ 是材料的密度，耦合原子交换热量的速率与全部原子都耦合时相同。
- 选出合金中的一种元素。这时 $n$ 是这种元素的密度。整个体积的热量 $G\, (T_e - T)$ 都只由这些原子交换，所以它们越少，弛豫得越快。

MDAPY 逐个格子判断区域的范围。如果一个格子中的耦合原子少于应有数目的十分之一，这个格子就算在区域之外。这种判断只有在应有的数目不少于五个时才可行，因为数目更少时，格子里可能碰巧没有耦合原子。所以用掩码选区域时，格子中的原子要比这更多。

**与电子阻止一起使用。** 如果同一段模拟中还有 [`ElectronicStopping`](electronic-stopping.md)，每个原子损失的能量会传给它所在格子的电子。

**在 GPU 上和使用多个进程时。** 在 [GPU](gpu.md) 上，每个格子的能量用定点数求和，所以重复同一段模拟，结果完全相同。种子相同时，结果与 CPU 上的只差舍入误差。使用[多个进程](processes.md)时，每个进程处理自己的原子，结果与单进程只差力的舍入误差。

### 在 LAMMPS 中 { #in-lammps }

使用 LAMMPS 计算器时，MDAPY 调用 `fix ttm`，它处理网格的步骤与 MDAPY 相同。它的随机力服从均匀分布，不是高斯分布，而且加在力上，不是加在速度上。所以两者的结果平均来说一致，但不是逐步一致。`fix ttm` 还有一些限制：

- 热容、热导率和耦合系数必须是数，不能是表。
- 所有耦合的原子质量必须相同，因为 `fix ttm` 对它们用同一个摩擦系数。
- 开始时，每个格子中的原子都必须多到足以有电子，因为 `fix ttm` 让每个格子都有电子。后来变空的格子，电子仍会保留。
- 同一段模拟中不能有 `ElectronicStopping`。
- `fix ttm` 只在最后一步写出网格。如果模拟提前停止，`md.electron_temperatures` 就是 `None`。

模拟违反前四条中的任何一条，LAMMPS 引擎都会拒绝运行。这时请用 `MolecularDynamics(..., engine="mdapy")`。

## 错误 { #errors }

`TwoTemperature` 在下面几种情况会抛出 `InvalidParameter`：

- `cells` 不是三个正整数；
- `heat_capacity` 或 `coupling` 不为正，或者 `conductivity` 为负，表中的值也有同样的要求；
- 表中的温度少于两个，不为正，或者不是递增的，或者值的个数与温度不同；
- `temperature` 不为正，或者形状与 `cells` 不符；
- `density` 不是正数，`mask` 不是 bool 掩码，或者 `seed` 不是正整数。

`run` 和 `iterate` 在下面几种情况会抛出 `InvalidParameter`：

- 系综不是 `"nve"`，或者盒子不是正交的，或者不是在每个方向上都是周期的；
- 一段模拟中有两个 `TwoTemperature`，或者它与 [`Deform`](deformation.md)、[`Deposit`](deposition.md) 或 [`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics) 一起使用；
- 某个耦合的原子在 `Langevin` 热浴中，或者由 `Move` 移动；
- `mask` 的原子数与体系不同，或者一个原子也没有选中；
- 没有一个格子的原子多到足以有电子，例如 `density` 远高于原子的实际密度；
- `temperature` 是 `None`，而之前没有模拟留下格子数相同的网格。

它们在下面几种情况会抛出 `CalculationFailed`：

- 某个格子的电子失去了全部能量。格子太小时会这样：其中电子的热量，比随机力在一步中搬运的还少；
- 原子散得太开，没有一个格子的原子多到足以有电子；
- 一个时间步中，导热需要一百万步以上。

## 另见 { #see-also }

- LAMMPS 的 [`fix ttm`](https://docs.lammps.org/fix_ttm.html)
- [Duffy and Rutherford (2007)](../reference/references.md#duffy2007)，辐照损伤级联碰撞中的双温模型
- [Ivanov and Zhigilei (2003)](../reference/references.md#ivanov2003)，激光加热金属的双温模型

<!-- translated from 33d4fb2c595a -->
