# 原子组与控制项

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md) · [LAMMPS](in-lammps.md)，对应 `fix setforce`、`move`、`addforce` 和 `langevin`</p>

!!! tip "使用 LAMMPS 势函数时"
    LAMMPS 有两个限制：如果只沿某些方向固定原子，盒子的第一个矢量必须沿 x，第二个必须在 xy 平面内；一段模拟最多用 24 个控制项。给 `MolecularDynamics` 加上 `engine="mdapy"` 就没有这两个限制，这时由 MDAPY 移动原子，LAMMPS 计算力，见[在 MDAPY 自带的分子动力学中使用 LAMMPS 势函数](in-lammps.md#a-lammps-potential-in-mdapys-dynamics)。

很多模拟需要对一部分原子另作处理，例如固定住的壁、拉动样品的夹头，或者保持恒温的一层原子。控制项就是做这些事的。把它们放在 `run` 或 `iterate` 的 `controls` 列表里，只在这一段模拟中起作用。

有四个控制项作用在一组原子上，这组原子用一个 (N,) 的 bool 掩码选出，体系中每个原子对应一个值。本页介绍这四个：`Hold` 固定原子，`Move` 让原子以给定速度移动，`AddForce` 给原子加力，`Langevin` 让原子保持在某个温度。其他控制项作用于盒子、时间步长、势函数或所有原子，各有自己的页面，链接在[下表](#controls)中。

控制项从单独的模块导入：`from mdapy.simulation.controls import Hold, Move`。

下面的例子在 300 K 下剪切夹在两个壁之间的铜。底壁固定不动，顶壁沿 x 以 0.2 Å/ps（即 20 m/s）移动，同时记录晶体作用在顶壁上的力：

```python
import numpy as np

import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Hold, Move

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 8))
crystal = crystal.with_box(mdapy.Box(crystal.box.matrix, pbc=(True, True, False)))
z = crystal["positions"][:, 2]
bottom, top = z < 5.0, z > z.max() - 5.0  # 两个壁，各两层晶胞
copper = EAM.zhou(["Cu"])

with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(300, seed=1)
    md.run(2000, ensemble="nvt", temperature=300, controls=[Hold(bottom), Hold(top)])
    md.run(
        15000,
        ensemble="nvt",
        temperature=300,
        thermo=250,
        controls=[Hold(bottom), Move(top, (0.2, 0.0, 0.0), name="top")],
    )
    thermo = md.thermo
```

`thermo` 的 `top_force` 列是势函数作用在顶壁原子上的力。把它反号再除以壁的面积，就是晶体的剪应力；顶壁移动的距离除以两壁的间距，就是应变：

```python
from mdapy.visualization import plot

shear = thermo.filter(thermo["top_force"].is_not_null())
time = shear["time"].to_numpy() - shear["time"][0]
area = crystal.box.matrix[0, 0] * crystal.box.matrix[1, 1]
gap = crystal["positions"][top, 2].mean() - crystal["positions"][bottom, 2].mean()
strain = 0.2 * time / gap
stress = -np.stack(shear["top_force"])[:, 0] / area * 160.21766  # eV/Å³ 换算成 GPa

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(strain, stress, marker="o", markersize=3)
    ax.set(xlabel="Shear strain", ylabel="Shear stress (GPa)")
    plot.save(fig, "images/controls-shear", formats=("png",))
```

![两壁之间铜的剪应力随剪应变的变化](images/controls-shear.png)

*300 K 下铜的剪应力随应变的变化，剪切沿 (001) 面上的 [100] 方向。起初，应变每增加 1，应力上升 68 GPa，接近这个势函数在 0 K 时的弹性常数 C44 = 75 GPa；300 K 时 C44 更低一些。约 11 GPa 时晶体屈服，应力下降，随后随着顶壁继续移动又上升。每个点是某一步的力，所以会因原子振动而散布。*

## 控制项 { #controls }

| 控制项 | 含义 |
|---|---|
| `Hold(mask, *, directions="xyz")` | 让原子沿 `directions` 中的轴保持不动，可以是 `"x"`、`"y"`、`"z"` 的任意组合。原子沿这些轴的速度为零，受力也不会动，与 `movable` 列在这些方向设为 False 相同 |
| `Move(mask, velocity, *, name=None)` | 让这组原子一起以 `velocity` 移动，不管受到什么力。速度是 (3,) float64，单位 Å/ps，坐标轴与体系相同。设了 `name` 时，`thermo` 记录 `<name>_force`，即势函数作用在它们上的力 |
| `AddForce(mask, force)` | 给每个原子加上力 `force`，(3,) float64，单位 eV/Å，坐标轴与体系相同 |
| `Langevin(mask, temperature, *, damping=None, seed=None, name=None)` | 热浴：给这组原子加摩擦力和随机力，就像 `run` 的 `"langevin"` 恒温器对所有原子做的那样。设了 `name` 时，`thermo` 记录 `<name>_energy`，即这段模拟开始以来热浴传给这组原子的热量（eV），取走热量时为负 |
| `Deform(*, xx=0.0, yy=0.0, zz=0.0, yz=0.0, xz=0.0, xy=0.0, kind="engineering")` | 以恒定应变率拉伸、压缩或剪切盒子，原子随盒子一起移动，见[变形](deformation.md) |
| `AdaptiveTimestep(max_distance, *, min_timestep=None, max_timestep=None, every=1)` | 按最快的原子调整时间步长，使任何原子在一步中移动的距离都不超过 `max_distance`，见[自适应时间步长](adaptive-timestep.md) |
| `Switch(target, *, start=0.0, stop=1.0, name=None)` | 在模拟过程中把势函数逐渐换成另一个，用于热力学积分，见[势函数之间的切换](switching.md) |
| `Wall(axis="z", *, side="low", position=None, velocity=0.0)` | 反射原子的平面壁，可以静止，也可以像活塞那样移动，见[壁面](walls.md) |
| `Indenter(shape="sphere", *, center=None, radius=None, axis=None, position=None, side=None, stiffness=10.0, velocity=None, name=None)` | 虚拟压头，把原子推出一个球、一个圆柱或平面另一侧的区域。设了 `name` 时，`thermo` 记录压头受到的力，见[压痕](indentation.md) |
| `ElectronicStopping(stopping, *, min_energy=10.0, min_neighbors=1, mask=None)` | 用电子的摩擦减慢动能超过某个值的原子，并记录它们损失的能量，见[电子阻止](electronic-stopping.md) |
| `TwoTemperature(cells, heat_capacity, conductivity, coupling, *, temperature=None, density=None, mask=None, seed=None)` | 让电子有自己的温度。电子分布在一套网格上，在格子之间导热，并与原子交换热量，见[双温模型](two-temperature.md) |
| `SpinLangevin(temperature, damping, *, longitudinal=None, precession=True, seed=None)` | 磁矩的热浴，用于 `SpinHamiltonian` 或磁性模型的磁矩，由阻尼和给定温度下的随机场组成，见[自旋-晶格 MD](spin-lattice.md) |
| `SwapAtoms(*, every, swaps, temperature=None, pairs=None, mask=None, max_distance=None, seed=None, name=None)` | 蒙特卡洛交换原子：每隔 `every` 步，让不同元素的原子尝试交换位置，由能量的变化决定是否接受，见[蒙特卡洛交换原子](swap-monte-carlo.md#swaps-in-molecular-dynamics) |
| `ChangeElements(*, every, changes, chemical_potentials, fractions=None, stiffness=None, temperature=None, mask=None, seed=None, name=None)` | 蒙特卡洛改变元素：每隔 `every` 步，让原子在给定的化学势下尝试变成另一种元素，组分因此会改变，见[蒙特卡洛改变元素](semi-grand-monte-carlo.md#changes-in-molecular-dynamics) |
| `ExchangeAtoms(element, *, every, chemical_potential, trials=None, min_distance=1.0, temperature=None, seed=None, name=None)` | 巨正则蒙特卡洛：每隔 `every` 步，在给定的化学势下，一种元素的原子在随机位置出现，另一些消失，见[巨正则蒙特卡洛](grand-canonical-monte-carlo.md#in-molecular-dynamics) |
| `ForceBias(*, every, moves, max_move, temperature=None, mask=None, seed=None, name=None)` | 力偏置蒙特卡洛：每隔 `every` 步，所有原子随机移动 `moves` 次，移动偏向受力的方向，见[力偏置蒙特卡洛](force-bias.md#between-the-steps-of-molecular-dynamics) |
| `Deposit(elements, *, every, energy, atoms=1, angle=0.0, azimuth=None, position=None, seed=None, name=None)` | 每隔 `every` 步让原子飞向表面，并移除离开表面的原子，见[沉积](deposition.md) |

这些控制项都能用于 MDAPY 自带的分子动力学，在 CPU 和 [GPU](gpu.md) 上都可以。`Switch`、`SpinLangevin`、`SwapAtoms`、`ChangeElements`、`ExchangeAtoms`、`ForceBias` 和 `Deposit` 不能在 LAMMPS 中使用。

上面四个作用于原子组的控制项，参数如下：

| 参数 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `mask` | (N,) bool | | | 原子组 |
| `directions` | str | `"xyz"` | | `Hold` 沿哪些轴固定原子 |
| `velocity` | (3,) float64 | | Å/ps | `Move` 移动原子的速度 |
| `force` | (3,) float64 | | eV/Å | `AddForce` 加在每个原子上的力 |
| `temperature` | float64 或 (float64, float64) | | K | `Langevin` 热浴的温度；给两个值时，分别是模拟开始和结束时的温度 |
| `damping` | float64 | 100 个时间步 | ps | `Langevin` 热浴的阻尼时间 |
| `seed` | int32 | `None` | | `Langevin` 热浴的随机力所用的种子，必须是正数。为 `None` 时每次模拟都不同。几段模拟用同一个种子时，会[接着用同一个随机数序列](ensembles.md#seeds-over-several-runs) |
| `name` | str | `None` | | 一个单词，`thermo` 用它命名 `<name>_force` 或 `<name>_energy` 列 |

## 控制项怎样起作用 { #how-they-act }

每个控制项在一步中的什么位置起作用，可以看[时间步的流程图](ensembles.md#how-mdapy-integrates)。

**固定和移动的原子。** 它们的速度在模拟开始时设好，之后一直不变，力和恒温器都不会改变它们。

**使用恒压器时。** 由 `Hold` 或 `movable` 列固定的原子保持它们相对于盒子的位置，所以盒子变化时会随之移动。压强是所有原子的压强，但其中的动能部分只计入原子能运动的方向。恒压器不能与 `Move` 同时使用，因为盒子变化时会带着壁一起移动；在 LAMMPS 中也不能与 `Hold` 同时使用。

**使用 `Deform` 时。** 由 `Hold` 或 `movable` 列固定的原子与其他原子一样随盒子移动。沿 x、y、z 都固定的原子，以盒子矢量为单位的坐标不变，速度保持为零。`Move` 不能与 `Deform` 同时使用。

**温度。** `thermo` 里的温度，也就是恒温器控制的温度，只计算原子能够运动的方向，不包括被控制项或 `movable` 列固定或移动的方向。这种模拟的总动量不守恒，所以不再为它减去三个方向。`thermo` 里的动能和总能量则包括所有原子。

**记录的力。** `<name>_force` 只是势函数的力，单位 eV/Å，坐标轴与体系相同，不包括其他控制项加上的力。没有用这个控制项的模拟，对应的行是空值（null）。

**附加的力。** `AddForce` 的力对原子做功，但不计入维里，所以 `pressure` 和 `stress` 只包含势函数和速度的贡献。

**热浴。** `Langevin` 控制项代替模拟的恒温器，所以要与 `"nve"` 或 `"nph"` 一起用。例如，在晶体一端放高温热浴、另一端放低温热浴，就能让热量流过晶体；也可以让边界上的一层原子吸收级联碰撞放出的热量。热浴传给原子多少热量，原子的能量就变化多少，只差积分器的误差。

**顺序。** 控制项在列表里的先后没有关系。在每一步中，MDAPY 总按下面的顺序应用它们：

1. 热浴作用半步。[`TwoTemperature`](two-temperature.md) 的原子与电子交换半步的热量。
2. 原子移动，[壁面](walls.md)把越过它的原子反射回来。[磁矩](spin-lattice.md)也在这个阶段转动，`SpinLangevin` 同时作用在磁矩上。
3. 势函数计算力，[`Switch`](switching.md) 把它与目标势函数的力混合，然后 MDAPY 记录每个设了名称的 `Move` 原子组受到的力。
4. [压头](indentation.md)、[电子阻止](electronic-stopping.md)和 `AddForce` 加上各自的力。
5. `Hold` 和 `Move` 去掉各自原子上的力。
6. 热浴和 `TwoTemperature` 再作用后半步，然后电子导热。

[`Deposit`](deposition.md) 在这一切之前起作用，`Switch` 的 λ 也在那时设定。`SwapAtoms`、`ChangeElements`、`ExchangeAtoms`、`ForceBias`、`Deform` 和 `AdaptiveTimestep` 按这个先后在一步结束时起作用。完整的一步见[流程图](ensembles.md#how-mdapy-integrates)。

**在 LAMMPS 中。** `Hold` 变成 `fix setforce` 加 `velocity set`，`Move` 变成 `fix move linear`，`AddForce` 变成 `fix addforce`，`Langevin` 变成 `fix langevin`。系综的 fix 作用于自由运动的原子，计算温度时所用的方向与 MDAPY 相同。LAMMPS 按定义的先后执行 fix，所以 MDAPY 最先定义压头和附加的力。这样得到的模拟与 MDAPY 中的逐步一致，只有使用 `Langevin` 热浴时例外：LAMMPS 产生的随机力不同，两者只在平均值上一致。

**在 GPU 上。** 控制项的作用与 CPU 上相同。`seed` 相同时，`Langevin` 热浴在两边产生的随机数也相同。

## 错误 { #errors }

创建控制项时，下面几种情况会抛出 `InvalidParameter`：

- 掩码不是 (N,) bool，或者 `directions` 不是由 x、y、z 组成；
- 速度或力不是三个有限的数；
- 温度或阻尼时间不是正数，或者种子不是正整数；
- 名称不是一个单词。

`run` 和 `iterate` 在下面几种情况会抛出 `InvalidParameter`：

- `controls` 里有的东西不是上面的控制项；
- 掩码的长度与原子数不符；
- 同一个原子既固定又移动、由两个控制项移动、处在两个热浴中，或者既移动又处在热浴中；
- 两个控制项同名；
- 用 `Move` 移动原子时用了恒压器或 `Deform`，或者在 LAMMPS 中固定原子时用了恒压器；
- `Langevin` 热浴与 `"nvt"`、`"npt"` 或 `"nphug"` 一起用，或者 `"msst"` 用了任何控制项；
- 在 GPU 上，一段模拟用了超过 31 个原子组，`Move`、`Langevin` 的原子组以及 `ElectronicStopping`、`TwoTemperature` 的 `mask` 都计算在内；
- 在 LAMMPS 中，用了超过 24 个控制项；或者只沿某些方向固定原子，而盒子的第一个矢量不沿 x，或第二个不在 xy 平面内。

其他控制项的错误列在它们各自的页面上。

<!-- translated from fe782140881b -->
