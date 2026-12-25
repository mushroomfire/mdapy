# 7. 纳米颗粒的熔化

在第 4 课中，你从文件读取了轨迹，即一系列体系。本课由你自己生成一条轨迹：把一个铜纳米颗粒加热到熔化，并观察这个过程。分子动力学在 MDAPY 自身中运行，在笔记本电脑上约需半分钟。

## 准备 { #set-up }

与第 2 课一样，从晶体中切出颗粒，再把它放在一个大的非周期盒子的中央。势函数与第 5 课相同：

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal
from mdapy.calculators import EAM

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(12, 12, 12))
center = crystal["positions"].mean(axis=0)
inside = crystal.filter(np.linalg.norm(crystal["positions"] - center, axis=1) < 16)
particle = mp.System(
    inside["positions"] - center + 60.0, mp.Box(120.0, pbc=False), elements="Cu"
)

potential = EAM.zhou(["Cu"])
print(len(particle))
```

```text
1436
```

## 加热 { #heat-it }

先给原子随机的速度，让它们在 300 K 下稳定下来。然后温度在 60 ps 内从 300 K 升到 1500 K。使用 `save_every=500` 时，引擎每 500 步保存一次原子：

```python
from mdapy.simulation import MolecularDynamics

with MolecularDynamics(particle, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(2500, ensemble="nvt", temperature=300)
    md.run(30000, ensemble="nvt", temperature=(300, 1500), save_every=500)
    frames, thermo = md.frames, md.thermo
print(len(frames), frames[0])
```

```text
61 System: 1436 atoms (Cu1436)
  box:      120 × 120 × 120 Å, orthogonal, not periodic
  columns:  element, positions (3), velocities (3), image (3)
  info:     timestep = 2500, time = 5
```

`frames` 是由普通体系组成的元组，因此前面各课的一切都可以用在其中的每一个上。`thermo` 是一张 polars 表，包含模拟过程中的温度、能量和其他量。

## 每帧一个数 { #one-number-per-frame }

`TimeSeries` 为每一帧计算一个数。你可以给它自己的函数，这里的函数返回 fcc 原子的比例。然后 `np.interp` 求出每一帧所在时刻的温度和能量：

```python
from mdapy.analysis import TimeSeries
from mdapy.identify import CommonNeighborAnalysis


def fcc_fraction(frame):
    """The share of the atoms still in an fcc crystal."""
    return CommonNeighborAnalysis().compute(frame).counts()["fcc"] / len(frame)


series = TimeSeries(fcc_fraction).compute(frames)
temperature = np.interp(series.timestep, thermo["step"], thermo["temperature"])
energy = np.interp(series.timestep, thermo["step"], thermo["potential_energy"])
```

## 熔化曲线 { #the-melting-curve }

```python
from mdapy.visualization import plot

with plot.style():
    fig, (top, bottom) = plot.figure("single", 100, nrows=2, sharex=True)
    top.plot(temperature, series.values)
    top.set_ylabel("Share of fcc atoms")
    bottom.plot(temperature, energy / len(particle))
    bottom.set_ylabel("Energy (eV/atom)")
    bottom.set_xlabel("Temperature (K)")
    plot.save(fig, "images/melting", formats=("png",))
```

![fcc 原子占比和能量随温度的变化](images/melting.png)

*fcc 原子的比例和每个原子的能量随温度的变化。到大约 1200 K 时，已经没有 fcc 原子。在此之前能量上升得更快，因为熔化要吸收热量。块体铜在 1358 K 熔化。3 nm 的颗粒熔化得更早，因为它有许多原子在表面上，结合得较弱。*

## 看一看 { #look-at-it }

画出三帧：开始、中间和结束。按结构着色后可以看到，表面先熔化，而内部仍是晶体：

```python
from mdapy.visualization import render

for name, frame in (("start", frames[0]), ("middle", frames[35]), ("end", frames[-1])):
    half = frame["positions.x"] < frame["positions.x"].mean()
    render(
        frame,
        f"images/melt-{name}.png",
        atoms=half,
        color=CommonNeighborAnalysis().compute(frame),
        box=False,
        width=500,
        height=500,
        legend=True,
    )
```

![开始](images/melt-start.png){ width="32%" }
![中间](images/melt-middle.png){ width="32%" }
![结束](images/melt-end.png){ width="32%" }

*切成两半的颗粒，温度约为 300 K、1000 K 和 1500 K。fcc 原子为蓝色。*

## 保存到文件，再读回来 { #keep-it-in-a-file-and-read-it-back }

`write` 把所有的帧保存在一个文件中。与第 4 课一样，`read_trajectory` 打开文件时并不读取各帧，所以你可以每十帧取一帧，只读取这些帧：

```python
from mdapy.io import read_trajectory, write

write("melt.xyz", frames)

with read_trajectory("melt.xyz") as trajectory:
    print(len(trajectory))
    every_tenth = trajectory[::10]  # 此时还没有读取任何内容
    again = TimeSeries(fcc_fraction).compute(every_tenth)
    print(np.round(again.values, 2))
```

这些数是每十帧取一帧得到的 fcc 原子比例。不同计算机上的熔化过程略有不同，所以你得到的数也可能不同：

```text
61
[0.61 0.6  0.49 0.26 0.06 0.   0.  ]
```

## 动手试试 { #try-it }

1. [Lindemann 指数](../../analysis/lindemann.md)衡量原子之间的距离涨落有多大，在固体中很小，在液体中很大。用 `LindemannIndex().compute(frames[-20:])` 计算最后 20 帧的值，再计算最初 20 帧的值。
2. 把颗粒加大到半径 25 Å。它的熔化温度更高吗？

??? note "参考答案"

    ```python
    from mdapy.analysis import LindemannIndex

    print(LindemannIndex().compute(frames[:20]).index)  # 固体：约 0.01
    print(LindemannIndex().compute(frames[-20:]).index)  # 液体：约 0.13
    ```

下一课：[受载的晶体](load.md)。另见[分子动力学](../../simulation/running.md)、[轨迹](../../structures/trajectory.md)和[时间序列](../../analysis/time-series.md)。

<!-- translated from c8f51f572125 -->
