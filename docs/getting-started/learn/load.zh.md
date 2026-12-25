# 8. 受载的晶体

第 6 课让晶体保持静止，第 7 课加热了一个颗粒。材料模拟中更常见的是给材料加载：拉伸、压缩、剪切、压入或冲击，再看是什么发生了破坏。本课拉伸铜直到它屈服，然后找出让它屈服的缺陷；在笔记本电脑上约半分钟。

## 拉伸 { #pull-it }

`orientation` 旋转晶体，使 x 方向沿它的 [111] 方向。晶体在 300 K、零应力下达到平衡。然后 `Deform` 让盒子沿 x 方向每 ps 伸长其长度的 2 %，同时恒压器保持 y 和 z 方向无应力，就像拉伸试验中棒材的侧面：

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

每 ps 2 %（即每秒 2 × 10¹⁰）的应变速率，比实验室的拉伸试验快约十三个数量级：分子动力学最多只能到纳秒量级。而且完美晶体能承受的应力远高于实际晶体，实际晶体的缺陷会先让它屈服。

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

*应力随应变上升，随着晶体软化而越升越慢，直到应变达到 8.4 % 时，应力在随后 2 % 的应变内从 8.3 GPa 降到 3 GPa 以下：晶体屈服了。*

起始斜率约 130 GPa，低于[第 6 课](property.md)的弹性常数给出的沿 [111] 的 191 GPa。后者是 0 K、小应变下的值；本课的晶体处于 300 K，而且随拉伸而软化。

## 是什么让它屈服 { #what-gave-way }

共近邻分析能区分仍处于 fcc 晶体中的原子和处于 hcp 堆垛中的原子，后者是不全位错滑移后留下的原子面：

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

*隐藏 fcc 原子后：hcp 原子面（即层错）沿与拉伸方向倾斜的 {111} 面穿过晶体，边缘是不属于任何晶体结构的原子：留下层错的不全位错的位错芯，以及层错相交处的无序区。*

## 动手试试 { #try-it }

1. 以每 ps 1 % 拉伸，用 6000 步达到相同的应变。晶体会在更小的应力下屈服吗？
2. 在最后一帧上用 [`DislocationAnalysis`](../../analysis/dislocations.md) 找出位错本身。
3. 在 10 K 下拉伸晶体：两次运行都用 `md.velocities(20, seed=1)` 和 `temperature=10`。它能承受更大的应力吗？起始斜率是否更接近第 6 课的 191 GPa？

??? note "参考答案"

    1. 会，略小一些：各取三个随机种子，每 ps 1 % 时为 7.7 至 7.9 GPa，每 ps 2 % 时为 8.3 至 8.5 GPa。时间越长，原子的热运动会在更低的应力下启动第一个位错。各做一次运行看不出这一点，因为仅随机种子不同就会相差 0.2 GPa。
    2. Shockley 不全位错 1/6⟨112⟩ 围在层错边缘；压杆位错 1/6⟨110⟩ 和少量 1/6⟨310⟩ 位于两个不同 {111} 面上的层错相交处：

        ```python
        from mdapy.analysis import DislocationAnalysis

        dislocations = DislocationAnalysis("fcc").compute(after)
        print({k: round(v) for k, v in dislocations.lengths().items() if v})  # Å
        ```

        ```text
        {'1/6<112>': 311, '1/6<110>': 209, '1/6<310>': 18}
        ```

    3. 它能承受 11.8 GPa，直到应变约 10 %，起始斜率为 159 GPa。与 191 GPa 的其余差距来自拉伸过程中的软化。

## 下一步 { #where-next }

你已经看到了 MDAPY 的全貌。[速查表](cheat-sheet.md)做了总结。本站的每个标签页是这本书的一个部分，每部分开头都有一页总览：

- [结构](../../structures/index.md)：原子体系、文件、构建器和其他程序。
- [模拟](../../simulation/index.md)：能量最小化、分子动力学和路径。
- [DFT](../../dft/index.md)：GPU 上的电子。
- [性质](../../properties/index.md)：弹性常数、声子、热和自由能。
- [分析](../../analysis/index.md)：哪种分析回答哪个问题。
- [MLIP](../../mlip/index.md)：训练集和在其上训练的模型。

[示例](../../examples/index.md)完整演示了若干研究案例。

<!-- translated from acaeab82f093 -->
