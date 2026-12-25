# 壁面

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md) · [LAMMPS](in-lammps.md)，对应 `fix wall/reflect`；沿 z 从下方向上移动的壁面对应 `fix wall/piston`</p>

!!! tip "使用 LAMMPS 势函数时"
    LAMMPS 的壁面要求盒子的第一个矢量沿 x，第二个在 xy 平面内，而且 LAMMPS 只能让壁面从 z 的低侧向上移动。如果需要其他壁面，请写成 `MolecularDynamics(..., engine="mdapy")`，仍然使用你的 LAMMPS 计算器。这时由 MDAPY 做动力学，LAMMPS 计算力，见[在 MDAPY 自带的分子动力学中使用 LAMMPS 势函数](in-lammps.md#a-lammps-potential-in-mdapys-dynamics)。

`Wall` 是[分子动力学](running.md)的[控制项](controls.md)，它放置一个与某个轴垂直的平面壁面，反射到达壁面的原子。移动的壁面相当于活塞，会在前方的晶体里产生冲击波；静止的壁面对撞向它的晶体来说，相当于动量镜。

在下面的例子里，活塞以 1 km/s 从下方推动铜，持续 3 ps。铜的温度是 300 K，沿 z 有自由表面：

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

要找到波阵面的位置，可以取速度超过活塞速度一半的薄层中最高的那一层：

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

![活塞推动后 1、2 和 3 ps 时铜沿 z 的速度，以及波阵面的位置随时间的变化](images/walls.png)

*a：三个时刻各薄层中原子沿 z 的平均速度。波阵面后面的铜随活塞以 10 Å/ps 移动，波阵面前面的铜静止。活塞下方的薄层是空的。b：波阵面的位置随时间的变化。活塞在 0.1 ps 后到达晶体。从 0.5 ps 起，波阵面以恒定的 51.8 Å/ps 前进，也就是 5.18 km/s，是活塞速度的五倍。*

## 参数 { #parameters }

`Wall(axis="z", *, side="low", position=None, velocity=0.0)` 通过 `controls` 传给 `run` 或 `iterate`。

| 参数 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `axis` | str | `"z"` | | `"x"`、`"y"` 或 `"z"`，壁面与体系的这个轴垂直 |
| `side` | str | `"low"` | | `"low"` 让原子留在壁面上方，`"high"` 让原子留在壁面下方 |
| `position` | float64 | `None` | Å | 模拟开始时壁面沿这个轴的坐标；`None` 表示盒子在这一侧的面 |
| `velocity` | float64 | 0.0 | Å/ps | 壁面沿这个轴的速度，沿轴的正方向为正；0 表示静止的壁面 |

## 怎样起作用 { #how-it-acts }

- **反射。** 每一步中，先移动原子，再由壁面反射，最后计算力。越过壁面的原子，越过多远就放回多远。它垂直于壁面的速度 $v$ 变为 $2u - v$，其中 $u$ 是壁面的速度，所以静止的壁面会让这个速度反向。平行于壁面的速度不变。
- **几段模拟。** 每段模拟开始时，移动的壁面都从 `position` 或盒子的面出发。如果要接着上一段模拟继续，请传入活塞已经到达的位置。
- **原子和壁面的数目。** 壁面作用于每个原子。在一段模拟中，每个轴的每一侧最多有一个壁面，例如垂直于 z 的一个地板和一个顶板。
- **盒子。** 盒子的周期矢量必须与壁面的轴垂直。原子仍然可以从开放的面离开盒子，例如冲击波到达自由表面，晶体卸载或层裂的时候。这时盒子会变大，把它们包括进来，与沿任何非周期矢量的情况一样（[运行](running.md#parameters)）。如果希望各帧的剖面使用同样的区间，请给 [`SpatialBinning`](../analysis/spatial-binning.md#fixed-bins) 传入超出原子范围的 `bounds`。
- **动量镜。** 让晶体以速度 $-u$ 撞向静止的壁面，与活塞以 $u$ 撞击静止的晶体产生的冲击波相同，只是观察者随活塞一起运动。
- **在 LAMMPS 中**，静止的壁面对应 `fix wall/reflect`，移动的壁面对应 `fix wall/piston`，都设了 `units box`。有活塞时，LAMMPS 让 z 的低侧随原子收缩（shrink-wrap），因为 `fix wall/piston` 要求这样。得到的模拟与 MDAPY 逐步一致。

## 错误 { #errors }

如果 `axis` 不是 `"x"`、`"y"` 或 `"z"`，`side` 不是 `"low"` 或 `"high"`，或者 `position` 或 `velocity` 不是有限的数，`Wall` 会抛出 `InvalidParameter`。

`run` 和 `iterate` 在下面几种情况会抛出该异常：

- 一个轴的同一侧有两个壁面；
- 盒子的某个周期矢量不与壁面的轴垂直；
- 壁面与 [`Deform`](deformation.md) 一起使用，移动的壁面与 [`AdaptiveTimestep`](adaptive-timestep.md) 一起使用，或者 z 高侧的壁面与 [`Deposit`](deposition.md) 一起使用；
- 在 LAMMPS 中，盒子的第一个矢量不沿 x 或第二个不在 xy 平面内，或者移动的壁面不在 z 的低侧或不是向上移动。

<!-- translated from c76a9572d7e6 -->
