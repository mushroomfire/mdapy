# 原子组与控制项

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md) · [LAMMPS](in-lammps.md)，对应 `fix setforce`、`move`、`addforce` 和 `langevin`</p>

!!! tip "使用 LAMMPS 势函数时"
    在 LAMMPS 中，沿某些方向固定原子要求盒子的第一个矢量沿 x、第二个在 xy 平面内，并且一次运行至多 24 个控制项。使用 LAMMPS 计算器时，`MolecularDynamics(..., engine="mdapy")` 在 MDAPY 动力学中运行它们，两个限制都不存在，力由 LAMMPS 计算。见 [MDAPY 动力学中的 LAMMPS 势函数](in-lammps.md#a-lammps-potential-in-mdapys-dynamics)。

[分子动力学](running.md)运行可以固定一些原子、以某速度移动另一些、推动另一些、并把另一些保持在某温度：这就是运行的控制项。每个控制项作用于一个原子组，即体系原子上的 (N,) bool mask，通过 `run` 或 `iterate` 的 `controls` 给出，在该次运行内有效。另一些控制项作用于整个运行：[`Deform`](deformation.md) 使盒子变形，[`AdaptiveTimestep`](adaptive-timestep.md) 设定时间步长，[`Switch`](switching.md) 把势函数过渡为另一个，[`Wall`](walls.md) 或 [`Indenter`](indentation.md) 推开碰到它的原子，[`ElectronicStopping`](electronic-stopping.md) 减慢快原子，[`TwoTemperature`](two-temperature.md) 给电子独立的温度并由它加热和冷却原子，[`SpinLangevin`](spin-lattice.md) 是磁矩的热浴，[`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics) 用蒙特卡洛让不同元素的原子交换位置，[`Deposit`](deposition.md) 则让原子到达表面。它们都在 MDAPY 中起作用，在 CPU 和 [GPU](gpu.md) 上；除 `Switch`、`SpinLangevin`、`SwapAtoms` 和 `Deposit` 外也都在 LAMMPS 中起作用。它们位于独立的模块中，与 `MolecularDynamics` 并列：`from mdapy.simulation.controls import Hold, Move`。

下面是 300 K 铜在两个壁之间剪切：底壁固定，顶壁以 0.2 Å/ps（20 m/s）沿 x 移动，记录晶体对它的作用力。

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

`thermo` 记录 `top_force`，即势函数作用在顶壁原子上的力；晶体的应力是反向力除以壁面积，应变是顶壁移动的距离除以两壁间距：

```python
from mdapy.visualization import plot

shear = thermo.filter(thermo["top_force"].is_not_null())
time = shear["time"].to_numpy() - shear["time"][0]
area = crystal.box.matrix[0, 0] * crystal.box.matrix[1, 1]
gap = crystal["positions"][top, 2].mean() - crystal["positions"][bottom, 2].mean()
strain = 0.2 * time / gap
stress = -np.stack(shear["top_force"])[:, 0] / area * 160.21766  # eV/Å³ 到 GPa

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(strain, stress, marker="o", markersize=3)
    ax.set(xlabel="Shear strain", ylabel="Shear stress (GPa)")
    plot.save(fig, "images/controls-shear", formats=("png",))
```

![两壁之间铜的剪应力随剪应变的变化](images/controls-shear.png)

*300 K 下铜在 (001) 面上沿 [100] 剪切的剪应力。起初每单位应变上升 68 GPa，接近该势函数 0 K 下的弹性常数 C44 = 75 GPa，300 K 时较软；约 11 GPa 时晶体屈服，应力下降，随着壁继续运动又再次上升。每个点是某一步的力，受原子振动扰动。*

## 控制项 { #controls }

| 控制项 | 含义 |
|---|---|
| `Hold(mask, *, directions="xyz")` | 原子沿体系的轴 `directions`（`"x"`、`"y"`、`"z"` 中任意几个）保持静止：这些方向速度为零且力不起作用，如同 `movable` 列在这些方向为 False |
| `Move(mask, velocity, *, name=None)` | 原子整体以 `velocity`（(3,) float64，Å/ps，体系坐标轴）运动，不论受力如何；给出 `name` 时，`thermo` 记录 `<name>_force`，即势函数作用在它们上的力 |
| `AddForce(mask, force)` | 给每个原子加力 `force`（(3,) float64，eV/Å，体系坐标轴）（LAMMPS 的 `fix addforce`） |
| `Langevin(mask, temperature, *, damping=None, seed=None, name=None)` | 热浴：只对该组原子加摩擦和随机力，同 `run` 的 `"langevin"` 恒温器对每个原子所做的；给出 `name` 时，`thermo` 记录 `<name>_energy`，即自运行开始以来给该组的热量（eV），取走热量时为负 |
| `Deform(*, xx=0.0, yy=0.0, zz=0.0, yz=0.0, xz=0.0, xy=0.0, kind="engineering")` | 以恒定应变率拉伸、压缩或剪切盒子，原子随之移动：见[变形](deformation.md) |
| `AdaptiveTimestep(max_distance, *, min_timestep=None, max_timestep=None, every=1)` | 由最快原子决定时间步长，使任何原子的移动不超过 `max_distance`：见[自适应时间步长](adaptive-timestep.md) |
| `Switch(target, *, start=0.0, stop=1.0, name=None)` | 沿运行把势函数过渡为另一个，用于热力学积分：见[势函数之间的切换](switching.md) |
| `Wall(axis="z", *, side="low", position=None, velocity=0.0)` | 反射原子的平面壁，静止或作为活塞运动：见[壁面](walls.md) |
| `Indenter(shape="sphere", *, center=None, radius=None, axis=None, position=None, side=None, stiffness=10.0, velocity=None, name=None)` | 虚拟压头，把原子推出球、圆柱或平面之外的区域，记录作用在它上的力：见[压痕](indentation.md) |
| `ElectronicStopping(stopping, *, min_energy=10.0, min_neighbors=1, mask=None)` | 电子对能量高于某值的原子的摩擦，记录它带走的能量：见[电子阻止](electronic-stopping.md) |
| `TwoTemperature(cells, heat_capacity, conductivity, coupling, *, temperature=None, density=None, mask=None, seed=None)` | 位于格子网格上、具有独立温度的电子，它们导热并与原子交换热量：见[双温模型](two-temperature.md) |
| `SpinLangevin(temperature, damping, *, longitudinal=None, precession=True, seed=None)` | `SpinHamiltonian` 磁矩的热浴，在某温度下的阻尼和随机场：见[自旋-晶格动力学](spin-lattice.md) |
| `SwapAtoms(*, every, swaps, temperature=None, pairs=None, mask=None, max_distance=None, seed=None, name=None)` | 每隔若干步的原子交换蒙特卡洛：不同元素的原子交换位置，按能量变化决定是否接受：见[原子交换蒙特卡洛](swap-monte-carlo.md#swaps-in-molecular-dynamics) |
| `Deposit(elements, *, every, energy, atoms=1, angle=0.0, azimuth=None, position=None, seed=None, name=None)` | 每隔若干步到达表面的原子，离开表面的原子被移除：见[沉积](deposition.md) |

| 参数 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `mask` | (N,) bool | | | 原子组 |
| `directions` | str | `"xyz"` | | `Hold` 固定原子的轴 |
| `velocity` | (3,) float64 | | Å/ps | `Move` 移动原子的速度 |
| `force` | (3,) float64 | | eV/Å | `AddForce` 给每个原子加的力 |
| `temperature` | float64 或 (float64, float64) | | K | `Langevin` 热浴的温度，或运行开始和结束时的值 |
| `damping` | float64 | 100 个时间步 | ps | `Langevin` 热浴的阻尼时间 |
| `seed` | int32 | `None` | | `Langevin` 热浴随机力的种子，须为正；`None` 时不可预测；带种子的运行抽取[同一个序列](ensembles.md#seeds-over-several-runs) |
| `name` | str | `None` | | 一个单词：`thermo` 的 `<name>_force` 或 `<name>_energy` 列 |

## 如何起作用 { #how-they-act }

[积分器的步骤](ensembles.md#how-mdapy-integrates)图给出每个控制项在一步中起作用的位置。

- `controls` 中控制项的顺序无关紧要。每一步中，原子移动后，[壁面](walls.md)把越过它的原子放回；接着是势函数的力，记录每个命名 `Move` 组上的力，[压头](indentation.md)、[电子阻止](electronic-stopping.md)和 `AddForce` 加上各自的力，最后 `Hold` 和 `Move` 设定其原子的速度。热浴像恒温器一样在每个半步起作用。在 LAMMPS 中，压头和附加力最先定义，因为 LAMMPS 按定义顺序施加 fix。
- 固定和移动原子的速度在运行开始时设定并保持：积分步和恒温器不改变它们，它们的受力不起作用。
- 温度（`thermo` 的温度和恒温器保持的温度）只计自由运动的方向，即没有被控制项或 `movable` 列固定或移动的方向；有固定或移动的原子时，总动量不守恒，也不为此扣除任何方向。动能和总能量是全部原子的。
- `<name>_force` 是势函数的力，不含控制项添加的力，单位 eV/Å，体系坐标轴；在没有该控制项的运行所对应的行中为 null。
- 附加力对原子做功，但不计入维里：压强和应力由势函数和速度决定。
- `Langevin` 热浴代替运行的恒温器，配合 `"nve"` 或 `"nph"`：晶体一端的热浴和另一端的冷浴驱动热量通过它，吸收碰撞级联热量的边界使其余部分保持温度。原子能量的变化等于热浴给出的热量，误差为积分器的误差。MDAPY 中每个热浴像 `"langevin"` 恒温器一样在半步上抽取随机力；在 LAMMPS 中它是 `fix langevin`，随机力不同，因此两种运行只在平均值上一致。
- 使用恒压器时，固定的原子保持相对盒子的位置并随盒子一起移动，`Hold` 固定的和 `movable` 列固定的都是如此。压强是全部原子的，其中的动能部分只计自由运动的方向。在 LAMMPS 中 `Hold` 不能与恒压器并用；`Move` 在两者中都不能，因为盒子会带着壁一起运动。它们都不能与 `Deform` 并用。
- 在 LAMMPS 中控制项是它的 fix：`Hold` 为带 `velocity set` 的 `setforce`，`Move` 为 `move linear`，`AddForce` 为 `addforce`，系综作用于自由运动的原子，其温度计同样的方向；运行与 MDAPY 逐步一致。只沿某些方向固定的原子在那里要求盒子第一个矢量沿 x、第二个在 xy 平面内，即 LAMMPS 的坐标轴。
- 在 [GPU](gpu.md) 上控制项像 CPU 上一样在设备上起作用，原子组跟随原子；热浴在那里像 GPU 的 `"langevin"` 恒温器一样抽取随机力，同一种子结果相同，但与 CPU 的不同。

## 错误 { #errors }

在以下情况下 `run` 和 `iterate` 抛出 `InvalidParameter`：控制项不是 `Hold`、`Move`、`AddForce`、`Langevin`、`Deform`、`AdaptiveTimestep`、`Switch`、`Wall`、`Indenter`、`ElectronicStopping`、`TwoTemperature`、`SpinLangevin`、`SwapAtoms` 或 `Deposit`；原子组的原子数不对；某原子同时被固定和移动、被两个控制项移动、被移动又在热浴中，或在两个热浴中；两个控制项同名；移动原子与恒压器并用（在 LAMMPS 中固定原子也不行）；固定或移动原子与 `Deform` 并用；热浴与 `"nvt"` 或 `"npt"` 的恒温器并用；在 GPU 上超过 31 个原子组（带名称移动的、处于热浴中的，或由带 `mask` 的 `ElectronicStopping` 减速的）；以及在 LAMMPS 中超过 24 个控制项，或在非 LAMMPS 形式的盒子中沿某些方向固定原子。当 mask 不是 (N,) bool、`directions` 不是 x、y、z 中若干个、速度或力不是三个有限数、温度不为正、阻尼时间不为正、种子不是正整数，或名称不是一个单词时，控制项抛出该异常。

<!-- translated from e57bcec2ec84 -->
