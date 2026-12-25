# 金属玻璃薄膜

金属玻璃薄膜是让合金蒸气在冷表面上沉积制成的。本页用 [`Deposit`](../simulation/deposition.md) 在铜上生长一层 Zr<sub>47</sub>Cu<sub>46</sub>Al<sub>7</sub> 薄膜，检查它是否是玻璃，并与同一合金的熔体淬火样品比较。

## 势函数 { #the-potential }

[Cheng et al. (2009)](../reference/references.md#cheng2009) 的势函数是针对这一合金拟合的。从[作者的页面](https://sites.google.com/site/eampotentials/table/zrcual)下载 `ZrCuAl.lammps.eam`。它适用于来自蒸气的原子，但不适用于高能原子：相距小于约 1.9 Å 的两个原子可能相互吸引。

[`EAM.zhou`](../simulation/potentials/eam.md#potentials-of-zhou-johnson-and-wadley) 也包含这些元素，但没有针对它们的合金拟合：用它时，铝不留在薄膜内，而是浮到表面。

## 生长薄膜 { #growing-the-film }

以 1400 K 蒸发的 8000 个原子逐个落到铜晶体上，铜晶体下部几层保持在 300 K。之后薄膜通过铜基底冷却：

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
matrix[2, 2] = 80.0  # Å，原子从上表面到达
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

在 NVIDIA V100 上需要 11 分钟；去掉 `device="cuda"` 则在 CPU 上运行。薄膜生长速率为 1.6 m/s，远快于任何实验。`every` 小得多时，运行会以 `CalculationFailed` 停止：仍停留在投放平面附近的慢原子，使下一个原子没有位置可放。

## 同一合金的淬火样品 { #the-same-alloy-quenched }

在同一 GPU 上需 19 分钟：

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

考察薄膜中介于与铜混合区和表面之间的部分。玻璃中，[多面体模板匹配](../analysis/ptm.md)找不到晶体，[Voronoi 胞](../analysis/voronoi.md)显示铜原子处于二十面体中，指数为 ⟨0, 0, 12, 0⟩：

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
| 处于二十面体中的铜原子 | 7.4 % | 7.3 % |
| 原子体积 | 17.53 Å³ | 17.49 Å³ |
| 铝 | 7.0 % | 7.0 % |

薄膜是玻璃，并且按这些指标与淬火样品相同。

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

*左：铜晶体上的薄膜，锆为青色，铜为橙色，铝为浅蓝灰色。右：以 3 Å 为一层统计的各元素。*

铜与薄膜在几层原子范围内互混；在此之上，薄膜的成分与蒸气一致。

## 用于你自己的薄膜 { #in-your-own-film }

- 将某个势函数用于合金之前，先把其若干化合物的形成能与已发表的数值进行比较。
- 薄膜与淬火玻璃应在同一温度下比较：薄膜在生长时比热浴更热。
- 二十面体略多一些，可能是晶体：见[藏在玻璃中的晶体](crystal-in-glass.md)。

<!-- translated from d2c99874ec91 -->
