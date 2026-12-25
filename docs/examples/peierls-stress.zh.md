# 铁中螺位错的 Peierls 应力

从原子出发计算 0 K 下使位错运动的应力：对含有一条 1/2⟨111⟩ 螺位错的圆柱以小步长施加剪切，每步之后弛豫，直到位错芯离开原位置。除势函数外不需要任何其他输入，这与 [Peierls–Nabarro 模型](../properties/peierls-nabarro.md)不同，该模型对这种位错芯不成立：它并不在单一平面内扩展。

## 位错 { #the-dislocation }

采用[位错](../structures/build/dislocations.md)一页的模型，外壳原子固定在位错的弹性场位置上，用 Zhou 等人的 EAM 势弛豫。弛豫前先让原子做少量随机位移，否则高对称性的位错芯会保持构建时的样子：

```python
import numpy as np
from mdapy.analysis import DifferentialDisplacement
from mdapy.build import DISLOCATIONS, build_crystal, dislocation_cylinder
from mdapy.calculators import EAM
from mdapy.properties.elastic import elastic_constants
from mdapy.simulation import minimize

iron, a = EAM.zhou(["Fe"]), 2.866
model = ("bcc screw", a, (229.6, 135.5, 116.7), 35.0)
perfect = dislocation_cylinder(*model, elements="Fe", displaced=False)
core = dislocation_cylinder(*model, elements="Fe")
kick = np.random.default_rng(1).normal(0, 0.05, (len(core), 3)) * core["movable"]
core = core.with_columns(positions=core["positions"] + kick)
core = minimize(core, iron, max_force=1e-3).system
```

位错芯位于彼此相差三分之一个 Burgers 矢量的三列原子处，即[微分位移](../analysis/dislocation-cores.md)最大的位置：

```python
burgers = [0, 0, -a * np.sqrt(3) / 2]
displacements = DifferentialDisplacement(perfect, burgers, cutoff=1.2 * a)


def center(system):
    """Å, across the line."""
    pairs = displacements.compute(system)
    largest = np.argsort(-np.abs(pairs.screw))[:3]
    return ((pairs.start + pairs.end)[largest, :2] / 2).mean(axis=0)
```

## 应力 { #the-stress }

剪应力 $\sigma_{yz}$ 推动螺位错沿 x 方向运动。所需的应变由模型坐标轴下的弹性常数得到；这样取向的晶体会将该应力与其他剪切耦合，这些剪切分量也要一并施加应变，使应力只有这一个分量。所有原子（包括外壳原子）都按该应变移动，可动原子随后弛豫：

```python
axes = DISLOCATIONS["bcc screw"].orientation
cell = build_crystal("bcc", a, elements="Fe", orientation=axes, repeat=(2, 3, 3))
constants = elastic_constants(cell, iron).constants  # GPa，顺序为 xx yy zz yz xz xy

step = 0.1  # GPa
xx, yy, zz, yz, xz, xy = np.linalg.solve(constants, [0, 0, 0, step, 0, 0])
gradient = np.array([[xx, xy, 0], [0, yy, 0], [xz, yz, 0]])  # 位错线保持其周期
strain = (perfect["positions"] - perfect.box.matrix.sum(axis=0) / 2) @ gradient.T

start, sheared, stresses, moved = center(core), core, [0.0], [0.0]
while moved[-1] < 6.0 and stresses[-1] < 3.0:
    sheared = sheared.with_columns(positions=sheared["positions"] + strain)
    sheared = minimize(sheared, iron, max_force=1e-3, max_steps=20000).system
    stresses.append(stresses[-1] + step)
    moved.append(np.linalg.norm(center(sheared) - start))

held = max(s for s, d in zip(stresses, moved) if d < 0.5)
held  # GPa，0.9：在 1.0 时位错芯已离开原位置
```

```python
from mdapy.visualization import plot

with plot.style():
    fig, axs = plot.figure("double", ncols=2)
    axs[0].plot(stresses, moved, "o-", ms=3)
    axs[0].set(xlabel="shear stress (GPa)", ylabel="distance moved (Å)")
    plot.differential_displacement(displacements.compute(core), ax=axs[1])
    axs[1].set(xlim=(start[0] - 9, start[0] + 9), ylim=(start[1] - 7, start[1] + 7))
    plot.save(fig, "images/peierls-stress", formats=("png",))
```

![铁中受应力作用的螺位错](images/peierls-stress.png)

*左：位错芯偏离原位置的距离随应力的变化。右：无应力时位错芯的微分位移。*

直到 0.9 GPa，位错芯完全不动，在 1.0 GPa 时离开原位置：这就是该势函数在此剪切方向下的 Peierls 应力，精度为步长 0.1 GPa。位错芯在通往下一个位置的途中停下，到 1.2 GPa 时继续前进，此后应力每增加一次就走得更远一些；走得越远，外壳对它的回拉越强。它并不沿应力推动最强的 x 方向运动，而是斜向运动。

## 这个数值有多可靠 { #how-sure-the-number-is }

- **步长。**应力值介于位错芯仍然不动的最后一个应力与开始移动的第一个应力之间；步长越小，范围越窄。
- **尺寸。**外壳固定在位于中心的位错的弹性场上，当位错芯移动时会把它拉回。半径取 50 Å 时，位错芯在同样的应力下离开原位置。
- **方向。**bcc 金属中的螺位错并不只取决于分切应力：另一个剪切面，或对位错不做功的应力，都可能改变它。
- **势函数。**不同势函数给出的位错芯及其 Peierls 应力相差很大；应先将位错芯与密度泛函理论的结果进行比较。

## 另见 { #see-also }

- [位错芯](../analysis/dislocation-cores.md)和[位错](../structures/build/dislocations.md)。
- [Peierls–Nabarro 模型](../properties/peierls-nabarro.md)，适用于在滑移面内扩展的位错芯。
- [能量最小化](../simulation/minimize.md)和[弹性常数](../properties/elastic-constants.md)。

下一篇：[铜和钛的弹性各向异性](elastic-anisotropy.md)。

<!-- translated from cb4ddcc45ca3 -->
