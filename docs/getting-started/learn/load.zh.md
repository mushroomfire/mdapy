# 8. 受载的晶体

在第 6 课中晶体是静止的，在第 7 课中你加热了一个颗粒。大多数材料模拟都对材料加载：拉伸、压缩、剪切、压入或冲击晶体，看什么最先被破坏。本课把铜拉伸到屈服，然后找出其中的缺陷。模拟在笔记本电脑上需要半分钟。

## 拉伸 { #pull-it }

这个模拟是一次拉伸试验：

1. `orientation` 旋转晶体，使它的 [111] 方向沿 x。
2. 晶体在 300 K、无应力的条件下稳定下来。
3. `Deform` 使盒子沿 x 每 ps 伸长其长度的 2 %。与此同时，恒压器使 y 和 z 方向保持无应力，就像真实试验中试棒的侧面。

```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Deform

potential = EAM.zhou(["Cu"])
crystal = build_crystal(
    "fcc",
    3.615,
    elements="Cu",
    orientation=[[1, 1, 1], [-1, 1, 0], [-1, -1, 2]],
    repeat=(5, 12, 7),
)  # 2520 个原子，边长 31 Å
rate = 0.02  # 1/ps
with MolecularDynamics(crystal, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(2500, ensemble="npt", temperature=300, pressure=0.0, barostat="aniso")
    md.run(
        3000,
        ensemble="npt",
        temperature=300,
        pressure=0.0,
        barostat="aniso",
        controls=[Deform(xx=rate)],
        thermo=50,
        save_every=250,
    )
    thermo, frames = md.thermo, md.frames
pulled = thermo.filter(thermo["step"] >= 2500)
strain = rate * (pulled["time"].to_numpy() - pulled["time"][0])
stress = np.stack(pulled["stress"].to_numpy())[:, 0]  # xx，GPa
print(
    f"largest stress {stress.max():.1f} GPa at a strain of {strain[stress.argmax()]:.3f}"
)
```

```text
largest stress 8.3 GPa at a strain of 0.084
```

每 ps 2 % 的拉伸速率相当于每秒 2 × 10¹⁰，比实验室中快约十三个数量级，因为分子动力学通常只能达到纳秒。应力也远高于真实晶体所能承受的。真实晶体有缺陷，它们最先屈服。

## 应力-应变曲线 { #the-curve }

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(strain * 100, stress)
    ax.set_xlabel("Strain (%)")
    ax.set_ylabel("Stress xx (GPa)")
    plot.save(fig, "images/tension", formats=("png",))
```

![沿 x 方向拉伸的铜的应力-应变曲线](images/tension.png)

*沿 x 的应力随应变的变化。晶体逐渐软化，曲线随之变平。应变为 8.4 % 时晶体屈服，在此后 2 % 的应变内，应力从 8.3 GPa 降到 3 GPa 以下。*

开始时曲线的斜率约为 130 GPa。由[第 6 课](property.md)的弹性常数得到沿 [111] 的值为 191 GPa，但它适用于 0 K 和小应变。这个晶体处于 300 K，并且在拉伸时软化。

## 屈服时发生了什么 { #what-gave-way }

晶体屈服时，位错在其中滑移。在 fcc 铜中，一个位错分解为两个不全位错。第一个留下层错，层错处的原子具有 hcp 结构；第二个又把层错消除。这个晶体中留下了许多层错，共近邻分析可以找出其中的原子：

```python
from mdapy.identify import CommonNeighborAnalysis
from mdapy.visualization import render

before, after = frames[0], frames[-1]
for name, frame in (("before", before), ("after", after)):
    counts = CommonNeighborAnalysis().compute(frame).counts()
    print(name, {k: v for k, v in counts.items() if v})

structure = CommonNeighborAnalysis().compute(after)
render(
    after,
    "images/tension-faults.png",
    atoms=structure.structure != structure.names.index("fcc"),
    color=structure,
    width=600,
    height=600,
    legend=True,
)
```

```text
before {'fcc': 2520}
after {'other': 725, 'fcc': 952, 'hcp': 802, 'bcc': 41}
```

![屈服后铜中非 fcc 的原子](images/tension-faults.png)

*模拟结束时不是 fcc 的原子。由 hcp 原子组成的平面是层错。它们位于 {111} 面上，与拉伸方向成一定角度。其他原子大多不属于任何晶体结构。它们是层错边缘的不全位错的位错芯，以及层错相交处的无序区。*

## 动手试试 { #try-it }

1. 以每 ps 1 % 拉伸，用 6000 步达到同样的应变。晶体屈服时的应力更小吗？
2. 用 [`DislocationAnalysis`](../../analysis/dislocations.md) 找出最后一帧中的位错。
3. 在 10 K 下拉伸晶体，两次运行都用 `md.velocities(20, seed=1)` 和 `temperature=10`。它能承受更大的应力吗？开始时的斜率更接近第 6 课的 191 GPa 吗？

??? note "参考答案"

    1. 是的，稍小一些。每种速率用三个种子各运行一次，每 ps 1 % 时为 7.7 到 7.9 GPa，2 % 时为 8.3 到 8.5 GPa。时间越长，原子的热运动就能在越低的应力下启动第一个位错。每种速率只运行一次看不出这一点，因为仅仅换一个种子，结果就会相差 0.2 GPa。
    2. Shockley 不全位错 1/6⟨112⟩ 位于层错的边缘。压杆位错 1/6⟨110⟩ 和少量 1/6⟨310⟩ 位于不同 {111} 面上的两个层错相交的地方：

        ```python
        from mdapy.analysis import DislocationAnalysis

        dislocations = DislocationAnalysis("fcc").compute(after)
        print({k: round(v) for k, v in dislocations.lengths().items() if v})  # Å
        ```

        ```text
        {'1/6<112>': 311, '1/6<110>': 209, '1/6<310>': 18}
        ```

    3. 它能承受 11.8 GPa，在应变约 10 % 时屈服。开始时的斜率约为 160 GPa。它达不到 191 GPa，因为晶体在拉伸时软化。

## 接下来 { #where-next }

你现在了解了 MDAPY 的主要思想，[速查表](cheat-sheet.md)对它们作了总结。本文档的每个部分都从一页总览开始：

- [结构](../../structures/index.md)：体系、文件、构建结构，以及与其他程序交换数据。
- [DFT](../../dft/index.md)：在 GPU 上从电子出发的计算。
- [MLIP](../../mlip/index.md)：训练集，以及用它们训练的模型。
- [模拟](../../simulation/index.md)：能量最小化、分子动力学和能垒。
- [性质](../../properties/index.md)：弹性常数、声子、热和自由能。
- [分析](../../analysis/index.md)：哪种分析回答哪个问题。

[示例](../../examples/index.md)是完整的研究，一步一步地讲解。

<!-- translated from 4125a16c9eda -->
