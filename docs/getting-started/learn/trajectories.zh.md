# 7. 纳米颗粒的熔化

第 4 课从文件中读取轨迹（一系列原子体系）。本课生成一条轨迹：加热一个铜纳米颗粒直到熔化，并观察整个过程。分子动力学在 MDAPY 内部用它的铜 EAM 势运行；在笔记本电脑上约半分钟。

## 准备 { #set-up }

颗粒放在一个非周期盒子的中央。势函数是 MDAPY 自带的，无需下载任何东西：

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

给原子赋予速度，让它们在 300 K 下平衡，然后在 60 ps 内升温到 1500 K。`save_every=500` 每 500 步保存一次原子：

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

`frames` 是由普通原子体系组成的元组，因此你学过的一切都适用于其中的每一个。轨迹分析接受整个序列。`thermo` 是沿运行过程记录的温度、能量等的 polars 表。

## 每帧一个数 { #one-number-per-frame }

`TimeSeries` 每帧给出一个数，这里来自你自己写的函数。针对单帧的函数可以使用前面各课的任何内容：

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

*到约 1200 K 时已没有 fcc 原子，在此过程中能量上升得更快：这就是熔化热。块体铜在 1358 K 熔化。3 nm 的颗粒熔化得更早，因为它有许多结合较弱的表面原子。*

## 观察一下 { #look-at-it }

选三帧：开始、中间和结束。按结构着色可以看到表面先熔化，而内部仍保留着晶体：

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

*切成两半，温度分别约为 300 K、1000 K 和 1500 K。*

## 存成文件并读回 { #keep-it-in-a-file-and-read-it-back }

`mdapy.io.write` 接受整个序列，`read_trajectory` 打开文件时不读取帧内容，和第 4 课一样：

```python
from mdapy.io import read_trajectory, write

write("melt.xyz", frames)

with read_trajectory("melt.xyz") as trajectory:
    print(len(trajectory))
    every_tenth = trajectory[::10]  # 此时还没有读取任何内容
    again = TimeSeries(fcc_fraction).compute(every_tenth)
    print(np.round(again.values, 2))
```

不同计算机上的熔化过程略有差异，因此你得到的数字也可能略有不同：

```text
61
[0.61 0.6  0.49 0.26 0.06 0.   0.  ]
```

## 动手试试 { #try-it }

1. 分别在最后 20 帧和最初 20 帧上计算 [Lindemann 指数](../../analysis/lindemann.md)：`LindemannIndex().compute(frames[-20:])`。
2. 把颗粒做大一些，半径取 25 Å。它会更晚熔化吗？

??? note "参考答案"

    ```python
    from mdapy.analysis import LindemannIndex

    print(LindemannIndex().compute(frames[:20]).index)  # 固体：约 0.01
    print(LindemannIndex().compute(frames[-20:]).index)  # 液体：约 0.13
    ```

下一课：[受载的晶体](load.md)。另见[分子动力学](../../simulation/running.md)、[轨迹](../../structures/trajectory.md)和[时间序列](../../analysis/time-series.md)。

<!-- translated from ad9a9eb096a6 -->
