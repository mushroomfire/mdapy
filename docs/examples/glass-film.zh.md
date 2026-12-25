# 金属玻璃薄膜

合金的蒸气落在冷的表面上，就形成金属玻璃薄膜。本页用 [`Deposit`](../simulation/deposition.md) 在铜上生长一层 Zr<sub>47</sub>Cu<sub>46</sub>Al<sub>7</sub> 薄膜，并检查它是否为玻璃。然后把薄膜与由熔体淬火得到的同一合金比较。

## 势函数 { #the-potential }

[Cheng 等 (2009)](../reference/references.md#cheng2009) 的势函数是针对这种合金拟合的。请从[作者的页面](https://sites.google.com/site/eampotentials/table/zrcual)下载 `ZrCuAl.lammps.eam`。它可以用于来自蒸气的原子，但不能用于高能原子，因为相距小于约 1.9 Å 的两个原子可能相互吸引。

[`EAM.zhou`](../simulation/potentials/eam.md#potentials-of-zhou-johnson-and-wadley) 也有这些元素，但没有针对它们的合金拟合。使用它时，铝不留在薄膜中，而是浮在薄膜表面。

## 生长薄膜 { #growing-the-film }

以 1400 K 蒸发的 8000 个原子逐个落到铜晶体上。晶体的最底层固定，它上面的两层保持在 300 K。最后留出 400 ps，让薄膜通过铜冷却：

<!-- skip-test -->
```python
import numpy as np

import mdapy
from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Deposit, Hold, Langevin

potential = EAM("ZrCuAl.lammps.eam", device="cuda")
copper = build_crystal("fcc", 3.639, elements="Cu", repeat=(16, 16, 3))  # 3072 个原子
matrix = copper.box.matrix.copy()
matrix[2, 2] = 80.0  # Å，原子从盒子的顶面进入
copper = copper.with_box(mdapy.Box(matrix, pbc=(True, True, False)))
z = copper["positions"][:, 2]


def layers(atoms):
    """The lowest layer held, a bath in the two above it."""
    more = (0, atoms - len(copper))
    bath = Langevin(np.pad((z > 1.0) & (z < 5.0), more), 300.0, seed=1)
    return [Hold(np.pad(z < 1.0, more)), bath]


rng = np.random.default_rng(1)
vapour = rng.gamma(2.0, units.BOLTZMANN * 1400.0, 10_000)  # eV，1400 K 蒸发
arrivals = Deposit(
    {"Zr": 0.47, "Cu": 0.46, "Al": 0.07}, every=165, energy=vapour, seed=1, name="film"
)

with MolecularDynamics(copper, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(2000, controls=layers(len(copper)))
    md.run(8000 * 165, thermo=5000, controls=[*layers(len(copper)), arrivals])
    md.run(200_000, thermo=5000, controls=layers(len(md.system)))  # 冷却 400 ps
    film = md.system
mdapy.io.write("film.xyz", film)
```

在 NVIDIA V100 上需要 11 分钟。要在 CPU 上运行，请去掉 `device="cuda"`。薄膜的生长速率为 1.6 m/s，远快于任何实验。如果把 `every` 取得小很多，运行会以 `CalculationFailed` 停止，因为慢原子还停留在投放平面附近，下一个原子没有位置可放。

## 同一合金的淬火样品 { #the-same-alloy-quenched }

在同一块 GPU 上需要 19 分钟：

<!-- skip-test -->
```python
from mdapy.build import random_alloy

crystal = build_crystal("fcc", 4.15, elements="Cu", repeat=(13, 13, 13))
alloy = random_alloy(crystal, {"Zr": 0.47, "Cu": 0.46, "Al": 0.07}, seed=1)
npt = dict(ensemble="npt", pressure=0.0, thermo=5000)
with MolecularDynamics(alloy, potential, timestep=0.002) as md:
    md.velocities(2000, seed=1)
    md.run(50_000, temperature=2000, **npt)
    md.run(850_000, temperature=(2000, 300), **npt)  # 1 K/ps
    md.run(50_000, temperature=300, **npt)
    mdapy.io.write("quenched.xyz", md.system)
```

## 是玻璃吗？ { #is-it-a-glass }

考察薄膜中介于铜混合区与表面之间的部分。在玻璃中，[多面体模板匹配](../analysis/ptm.md)找不到晶体。[Voronoi 胞](../analysis/voronoi.md)显示哪些铜原子是二十面体的中心，其指数为 ⟨0, 0, 12, 0⟩：

<!-- skip-test -->
```python
from mdapy.analysis import VoronoiAnalysis
from mdapy.identify import PolyhedralTemplateMatching

film, quenched = mdapy.io.read("film.xyz"), mdapy.io.read("quenched.xyz")
height = film["positions"][:, 2]
inside = (height > 22.0) & (height < 42.0)
for system, part in ((film, inside), (quenched, np.ones(len(quenched), dtype=bool))):
    structure = PolyhedralTemplateMatching().compute(system).structure[part]
    cells = VoronoiAnalysis(faces=True).compute(system)
    icosahedra = (cells.index(6) == [0, 0, 12, 0]).all(axis=1)[part]
    elements = np.asarray(system["element"])[part]
    print((structure > 0).mean())  # 处于晶体中的原子
    print(icosahedra[elements == "Cu"].mean())
    print(cells.volume[part].mean())  # Å³
    print((elements == "Al").mean())
```

| | 薄膜 | 淬火样品 |
|---|---|---|
| 处于晶体中的原子 | 0 % | 0.01 % |
| 位于二十面体中的铜原子 | 7.4 % | 7.3 % |
| 每个原子的体积 | 17.53 Å³ | 17.49 Å³ |
| 铝 | 7.0 % | 7.0 % |

薄膜是玻璃，从这些数值看，它与淬火样品相同。

<!-- skip-test -->
```python
from mdapy.visualization import element_colors, plot, render

picture = render(film, view=(1.0, 2.0, -0.4), width=700, height=700, box=False)
names = ("Zr", "Cu", "Al")
elements = np.asarray(film["element"])
edges = np.arange(0.0, 52.0, 3.0)
counts = np.array([np.histogram(height[elements == e], edges)[0] for e in names])
with plot.style():
    fig, (left, right) = plot.figure("double", 75, ncols=2)
    left.imshow(picture)
    left.axis("off")
    for name, color, part in zip(names, element_colors(names), counts / counts.sum(0)):
        right.plot(part, edges[:-1] + 1.5, color=color, label=name)
    right.set_xlabel("Fraction of the atoms")
    right.set_ylabel("z (Å)")
    right.legend(loc="center right")
    plot.save(fig, "images/glass-film", formats=("png",))
```

![铜晶体上的薄膜及其沿高度的成分](images/glass-film.png)

*左：铜晶体上的薄膜，锆为青色，铜为橙色，铝为浅蓝灰色。右：每 3 Å 厚的薄层中各元素的分数。*

铜与薄膜在几个原子层内互相混合。在这几层之上，薄膜的成分与蒸气相同。

## 用于你自己的薄膜 { #in-your-own-film }

- 把势函数用于合金之前，请先把几种化合物的形成能与已发表的值比较。
- 请在相同的温度下比较薄膜和淬火玻璃。薄膜生长时，温度高于热浴。
- 如果二十面体稍多一些，它们可能属于晶体，见[藏在玻璃中的晶体](crystal-in-glass.md)。

下一篇：[藏在玻璃中的晶体](crystal-in-glass.md)。

<!-- translated from 0b8e8d4d976d -->
