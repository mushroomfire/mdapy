# 铜团簇的熔化

[第 7 课](../getting-started/learn/trajectories.md)熔化一个纳米颗粒，并把帧保存在内存中。本页按较长时间运行的做法来完成：用 [`MolecularDynamics`](../simulation/running.md) 把真空中含 627 个铜原子的团簇在 120 ps 内加热，动力学在 MDAPY 自身中进行，使用 Zhou 等人的 EAM 势；运行到每一帧时把它写入文件，之后逐帧读回，并由能量求出熔化热。

## 真空中的团簇 { #a-cluster-in-vacuum }

从晶体中切出半径 12 Å 的球，放在 60 Å、三个方向都非周期的盒子中并弛豫：

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics, minimize

potential = EAM.zhou(["Cu"])
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 8))
center = crystal.box.matrix.sum(axis=0) / 2
inside = np.linalg.norm(crystal["positions"] - center, axis=1) < 12.0
cluster = crystal.filter(inside).with_box(
    mp.Box(np.eye(3) * 60.0, origin=center - 30.0, pbc=False)
)
cluster = minimize(cluster, potential).system  # 627 个原子
```

## 加热，边运行边写帧 { #heating-the-frames-written-as-the-run-goes }

先在 300 K 运行 10 ps，再在 120 ps 内从 300 K 升到 1500 K，使用 Langevin 动力学，使每个原子都保持在恒温器的温度。`iterate` 随着运行推进每隔 2 ps 给出一次原子，[`mdapy.io.write`](../structures/io.md) 把每一帧写入文件后即释放，因此没有帧滞留在内存中：

```python
with MolecularDynamics(cluster, potential, timestep=0.002) as md:
    md.velocities(300, seed=1)
    md.run(5000, ensemble="nvt", temperature=300, thermostat="langevin", seed=2)
    frames = md.iterate(
        60000,
        save_every=1000,
        ensemble="nvt",
        temperature=(300, 1500),
        thermostat="langevin",
        seed=3,
        thermo=500,
    )
    mp.io.write("heating.xyz", frames)  # 61 帧
    thermo = md.thermo
```

这 65000 步在 Apple M5 上用四个线程约需 25 s。每一帧保存原子的位置、速度和镜像标志、盒子，以及该帧的步数和时间。若改为对 `md.iterate(...)` 做循环，则每一帧到来时直接交给分析，无需文件；详见[写入文件的帧](../simulation/records.md#frames-in-files)。

## 能量与晶体 { #the-energy-and-the-crystal }

下面把来自 `thermo` 的势能，以及从文件中逐帧读回、由[共近邻分析](../analysis/cna.md)在各帧中判为 fcc 的原子，对恒温器温度作图：

```python
import polars as pl
from mdapy.identify import CommonNeighborAnalysis
from mdapy.io import read_trajectory
from mdapy.visualization import plot


def heated(step):
    """The temperature of the thermostat at a step of the heating, in K."""
    return 300 + (np.asarray(step) - 5000) / 60000 * 1200


heating = thermo.filter(pl.col("step") >= 5000)
cna = CommonNeighborAnalysis()
steps, fcc = [], []
with read_trajectory("heating.xyz") as trajectory:
    for frame in trajectory:
        steps.append(frame.info["timestep"])
        fcc.append(cna.compute(frame).counts()["fcc"] / len(frame))

with plot.style():
    fig, (top, bottom) = plot.figure("single", 100, nrows=2, sharex=True)
    top.plot(heated(heating["step"]), heating["potential_energy"] / len(cluster))
    top.set_ylabel("Potential energy (eV/atom)")
    bottom.plot(heated(steps), fcc, marker="o")
    bottom.set(xlabel="Temperature (K)", ylabel="Fraction in fcc", ylim=(0, None))
    plot.save(fig, "images/cluster-melting", formats=("png",))
```

![熔化中铜团簇的能量与 fcc 原子](images/cluster-melting.png)

*团簇中约一半原子位于表面，共近邻分析在那里找不到 fcc。从约 600 K 起，内部的晶体缩小，到 1100 K 时最后的晶体原子消失：团簇成为液体。在约 1000 到 1200 K 之间，能量上升得比更低和更高温度处更快：这就是分布在该温度区间内的熔化热。*

切去一半的团簇，原子按结构着色，分别在 300、900 和 1500 K：

```python
from mdapy.visualization import render, write_png

with read_trajectory("heating.xyz") as trajectory:
    pictures = []
    for frame in (trajectory[0], trajectory[30], trajectory[60]):
        front = frame["positions"][:, 2] < center[2]
        pictures.append(
            render(
                frame,
                atoms=front,
                color=cna.compute(frame),
                box=False,
                view="top",
                width=500,
                height=500,
            )
        )
write_png("images/cluster-melting-atoms.png", np.hstack(pictures))
```

![300、900 和 1500 K 时的铜团簇](images/cluster-melting-atoms.png)

*从上方看 300、900 和 1500 K 时团簇的下半部分：fcc 原子为蓝色，hcp 为红色，bcc 为琥珀色，其他为白色。900 K 时内部仍有部分晶体，1500 K 时则没有。*

## 另见 { #see-also }

- [运行分子动力学](../simulation/running.md)和[记录与帧](../simulation/records.md)。
- [EAM](../simulation/potentials/eam.md) 和[能量最小化](../simulation/minimize.md)。
- [共近邻分析](../analysis/cna.md)和[绘图](../analysis/visualization/plots.md)。

下一篇：[钨与 MoNbTaVW 的辐照损伤](radiation-cascade.md)。

<!-- translated from 60f1c218f209 -->
