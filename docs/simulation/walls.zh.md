# 壁面

<p class="runs-on" markdown>**运行位置** CPU · [GPU](gpu.md) · [LAMMPS](in-lammps.md)，即 `fix wall/reflect`，以及沿 z 从下方向上运动的壁面用 `fix wall/piston`</p>

!!! tip "使用 LAMMPS 势函数时"
    LAMMPS 的壁面要求盒子第一个矢量沿 x、第二个在 xy 平面内，且 LAMMPS 只能让壁面从 z 的低侧向上运动。使用 LAMMPS 计算器时，`MolecularDynamics(..., engine="mdapy")` 在 MDAPY 动力学中运行任意壁面，力由 LAMMPS 计算。见 [MDAPY 动力学中的 LAMMPS 势函数](in-lammps.md#a-lammps-potential-in-mdapys-dynamics)。

`Wall` 是[分子动力学](running.md)运行的一个[控制项](controls.md)，是垂直于某轴的平面壁，反射到达它的原子。静止的壁面是运动晶体撞击的动量镜面；运动的壁面是活塞，向它前方的晶体驱动冲击波。

沿 z 开放的 300 K 铜，被下方以 1 km/s 运动的活塞推动 3 ps：

```python
import numpy as np

import mdapy
from mdapy.analysis import SpatialBinning
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Wall

copper = EAM.zhou(["Cu"])
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 60))  # 8640 个原子
with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(2000, ensemble="npt", temperature=300, pressure=0.0, barostat="aniso")
    warm = md.system

# 沿 z 开放：顶部和底部为自由表面
box = mdapy.Box(warm.box.matrix, origin=warm.box.origin, pbc=(True, True, False))
warm = warm.with_box(box)
bottom = float(warm["positions"][:, 2].min())
piston = Wall("z", position=bottom - 1.0, velocity=10.0)  # 沿 z 向上 1 km/s

profile = SpatialBinning("velocities.z", 120, axes="z")  # 厚 1.8 Å 的薄层
times, profiles = [], []
with MolecularDynamics(warm, copper, timestep=0.001) as md:
    for frame in md.iterate(3000, save_every=100, controls=piston):
        times.append(frame.info["time"])
        profiles.append(profile.compute(frame).values)
centers = profile.compute(warm).centers[0]
```

冲击波前沿是运动速度超过活塞一半的最高薄层：

```python
from mdapy.visualization import plot

times, profiles = np.array(times), np.array(profiles)
fronts = np.array(
    [centers[v > 5.0].max() if (v > 5.0).any() else np.nan for v in profiles]
)
late = times >= 0.5
speed, start = np.polyfit(times[late], fronts[late], 1)  # Å/ps

with plot.style():
    fig, (a, b) = plot.figure("double", 60, nrows=1, ncols=2)
    for t in (1.0, 2.0, 3.0):
        k = int(np.argmin(np.abs(times - t)))
        a.plot(centers, profiles[k], label=f"{t:g} ps")
    a.set(xlabel="z (Å)", ylabel="Velocity along z (Å/ps)")
    a.legend()
    b.plot(times, fronts, "o", markersize=3)
    b.plot(times[late], start + speed * times[late])
    b.set(xlabel="Time (ps)", ylabel="Front (Å)")
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/walls", formats=("png",))
```

![活塞后铜在 1、2、3 ps 时沿 z 的速度，以及冲击波前沿位置随时间的变化](images/walls.png)

*a：每个薄层中原子沿 z 的平均速度。前沿之后铜随活塞以 10 Å/ps 运动；前沿之前铜静止。活塞下方的薄层是空的。b：活塞在 0.1 ps 后到达晶体；从 0.5 ps 起前沿以恒定的 51.8 Å/ps（5.18 km/s）运动，是活塞速度的五倍。*

## 参数 { #parameters }

`Wall(axis="z", *, side="low", position=None, velocity=0.0)`，通过 `controls` 传给 `run` 或 `iterate`。

| 参数 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `axis` | str | `"z"` | | `"x"`、`"y"` 或 `"z"`，壁面所垂直的体系轴 |
| `side` | str | `"low"` | | `"low"` 使原子留在壁面上方，`"high"` 使其留在下方 |
| `position` | float64 | `None` | Å | 运行开始时壁面沿该轴的坐标；`None` 为该侧的盒子面 |
| `velocity` | float64 | 0.0 | Å/ps | 壁面沿该轴的速度，沿轴正向为正；0 为静止壁面 |

## 如何起作用 { #how-it-acts }

- 每一步中，在原子移动之后、计算力之前，越过壁面的原子按越过的距离放回，其垂直于壁面的速度变为 $2u - v$，$u$ 是壁面速度，$v$ 是原子速度。平行于壁面的速度不变。静止壁面把垂直速度反向。
- 运动壁面在运行开始时位于其位置，并以其速度运动。每次运行重新从 `position` 或盒子面开始，因此在另一次运行中继续运动的活塞需要给出它到达的位置。
- 壁面作用于每个原子。一次运行在某轴的每一侧至多一个壁面，例如垂直于 z 的地板和天花板。
- 盒子的周期矢量必须垂直于该轴。原子像没有壁面时一样从开放面离开盒子，例如冲击波到达自由表面时晶体卸载或层裂，盒子随之增大以容纳它们，如同任何非周期矢量方向（[运行](running.md#parameters)）。要让各帧的分布使用相同的分箱，请给 [`SpatialBinning`](../analysis/spatial-binning.md#fixed-bins) 超出原子范围的 `bounds`。
- 给晶体以朝向静止壁面的速度 $-u$，与静止晶体被速度为 $u$ 的活塞撞击相同（从活塞参考系看）。这就是动量镜面。
- 在 LAMMPS 中静止壁面是 `fix wall/reflect`，运动壁面是 `fix wall/piston`，都带 `units box`。LAMMPS 只让 z 低侧的壁面沿 z 向上运动，并且运行中对 z 低侧做收缩包裹，因为 `fix wall/piston` 需要这样。运行与 MDAPY 逐步一致。在 [GPU](gpu.md) 上壁面像 CPU 上一样在设备上起作用。

## 错误 { #errors }

当 `axis` 不是 `"x"`、`"y"` 或 `"z"`，`side` 不是 `"low"` 或 `"high"`，或 `position`、`velocity` 不是有限数时，`Wall` 抛出 `InvalidParameter`。同一轴同一侧有两个壁面、盒子有不垂直于壁面轴的周期矢量、壁面与 [`Deform`](deformation.md) 并用、运动壁面与 [`AdaptiveTimestep`](adaptive-timestep.md) 并用时，`run` 和 `iterate` 抛出该异常。在 LAMMPS 中，当盒子第一个矢量不沿 x 或第二个不在 xy 平面内，以及运动壁面不是 z 低侧沿 z 向上运动的那种时，它们抛出该异常。

<!-- translated from 98d55f76ecbf -->
