# 铁中螺位错的 Peierls 应力

Peierls 应力是 0 K 下使位错运动的应力。本页直接从原子出发，计算铁中 1/2⟨111⟩ 螺位错的 Peierls 应力。对含有位错的圆柱以小步长施加剪切，每步之后弛豫，直到位错芯离开原位置。

唯一的输入是势函数。用 [Peierls–Nabarro 模型](../properties/peierls-nabarro.md)得到 Peierls 应力更简单，但它不适用于这种位错芯，因为这种位错芯不在单一平面内扩展。

## 位错 { #the-dislocation }

圆柱就是[位错](../structures/build/dislocations.md)一页介绍的模型。圆柱表面的一层外壳原子按位错的弹性场固定不动，其他原子用 Zhou 等人的 EAM 势函数弛豫。弛豫之前，先使这些原子稍作随机移动。否则，对称性高的位错芯可能保持构建时的样子：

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

要找到位错芯，请查找彼此错开三分之一 Burgers 矢量的三列相邻原子。它们的[微分位移](../analysis/dislocation-cores.md)最大：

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

剪切应力 $\sigma_{yz}$ 推动螺位错沿 x 运动。由模型坐标轴下的弹性常数，可以得到产生这个应力的应变。在这种取向的晶体中，该剪切与其他剪切耦合。这些剪切分量也要施加应变，使 $\sigma_{yz}$ 成为唯一的应力。在每一步中，包括外壳原子在内的所有原子都按这个应变移动，然后可动的原子弛豫：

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

*左：位错芯到最初位置的距离随剪切应力的变化。右：无应力时位错芯的微分位移。*

直到 0.9 GPa，位错芯完全不动，在 1.0 GPa 时离开原位置。这就是这个势函数在该剪切方向下的 Peierls 应力，不确定度为步长 0.1 GPa。位错芯先停在通往下一个位置的途中。到 1.2 GPa 时它才继续运动，到 1.4 GPa 时再次运动。每前进一步都需要更大的应力，因为位错芯走得越远，外壳把它拉回的作用越强。应力沿 x 推动位错芯，但它的运动方向与 x 成一定角度。

## 这个数值有多可靠 { #how-sure-the-number-is }

- **步长。** Peierls 应力介于位错芯仍停留的最后一个应力与不再停留的第一个应力之间。步长越小，两者越接近。
- **尺寸。** 外壳按中心处位错的弹性场固定，位错芯移动后会被它拉回。半径取 50 Å 时，位错芯在同样的应力下离开原位置。
- **方向。** bcc 金属中螺位错的运动不只取决于分切应力。换一个剪切面可能改变 Peierls 应力，对位错不做功的应力也可能改变它。
- **势函数。** 不同势函数给出的位错芯及其 Peierls 应力相差很大。请先把位错芯与 DFT 的结果比较。

## 另见 { #see-also }

- [位错芯](../analysis/dislocation-cores.md)和[位错](../structures/build/dislocations.md)。
- [Peierls–Nabarro 模型](../properties/peierls-nabarro.md)，适用于在滑移面内扩展的位错芯。
- [能量最小化](../simulation/minimize.md)和[弹性常数](../properties/elastic-constants.md)。

下一篇：[铜和钛的弹性各向异性](elastic-anisotropy.md)。

<!-- translated from 7e5820aebf25 -->
