# 藏在玻璃中的晶体

铜锆玻璃中充满二十面体，它们可能转变成的晶体也是如此：即 Laves 相，其中较小的原子全部位于二十面体中心（[Ryltsev et al. (2018)](../reference/references.md#ryltsev2018) 在长时间保温的 Cu-Zr-Al 玻璃模型中看到了它们的生长）。因此，开始这样结晶的玻璃会显示出更多二十面体，与弛豫得更充分的玻璃一样，而常用的晶体检测方法什么也看不出来。本页在玻璃中藏一个小的 Laves 晶体，再用 [Voronoi 胞](../analysis/voronoi.md)、[团簇](../analysis/clusters.md)和[键取向关联](../analysis/bond-orientational-correlation.md)把它找出来。

## 两种玻璃 { #two-glasses }

取 Cu<sub>2</sub>Zr 的 Laves 相 C15，4 × 4 × 4 个晶胞。第一种玻璃：把所有原子打乱，在 2500 K 熔化并在 10 ps 内淬火。第二种玻璃：中部半径 9 Å 的球保持不动，直到周围其余部分成为玻璃；然后让所有原子自由，对两者做能量最小化。所用势函数 [`EAM.zhou`](../simulation/potentials/eam.md#potentials-of-zhou-johnson-and-wadley) 并未针对这一合金拟合，这里只用来演示函数的用法：

```python
import numpy as np
import mdapy as mp
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics, minimize
from mdapy.simulation.controls import Hold
from mdapy.transform import replicate

potential = EAM.zhou(["Cu", "Zr"])
fcc = np.array([[0, 0, 0], [0, 4, 4], [4, 0, 4], [4, 4, 0]])
basis = np.array([[0, 0, 0], [2, 2, 2], [5, 5, 5], [5, 7, 7], [7, 5, 7], [7, 7, 5]])
places = (fcc[:, None] + basis).reshape(-1, 3) % 8 / 8  # Zr, Zr, Cu, Cu, Cu, Cu
a = 6.96  # Å，该势函数的值
cell = mp.System(places * a, mp.Box(a), elements=(["Zr"] * 2 + ["Cu"] * 4) * 4)
laves = replicate(cell, (4, 4, 4))  # 1536 个原子

middle = laves.box.matrix.diagonal() / 2
nucleus = np.linalg.norm(laves["positions"] - middle, axis=1) < 9.0  # 235 个原子


def quench(held):
    """The crystal turned into a glass but for the atoms held."""
    rng = np.random.default_rng(0)
    move = rng.normal(0, 0.8, (len(laves), 3)) * ~held[:, None]
    system = laves.with_columns(positions=laves["positions"] + move)
    system = minimize(system, potential, max_force=1.0).system
    controls = [Hold(held)] if held.any() else None
    with MolecularDynamics(system, potential, timestep=0.004) as md:
        md.velocities(2500, seed=1)
        md.run(1000, ensemble="nvt", temperature=2500, controls=controls)
        md.run(2500, ensemble="nvt", temperature=(2500, 300), controls=controls)
        system = md.system
    return minimize(system, potential, cell="isotropic", max_steps=5000).system


glass = quench(np.zeros(len(laves), dtype=bool))
hiding = quench(nucleus)
```

## 常用检测方法的结果 { #what-the-usual-tests-say }

```python
from mdapy.analysis import SteinhardtParameters
from mdapy.identify import PolyhedralTemplateMatching

for system in (glass, hiding):
    print(PolyhedralTemplateMatching().compute(system).counts())
    solid = SteinhardtParameters((6,), voronoi=True, solid=True).compute(system).solid
    print(solid.sum())  # 具有类固键的原子：两者中都几乎没有
```

两种方法都不认识这种结构：多面体模板匹配没有它的模板；而在 Laves 相中，相邻原子的键取向彼此相对转动，因此没有一个键是类固键。

## Laves 相的局域环境 { #the-neighborhood-of-a-laves-phase }

Laves 相中的局域环境是已知的。每个较小原子是一个二十面体的中心，Voronoi 指数 ⟨0, 0, 12, 0⟩，近邻中有 6 个同类小原子和 6 个大原子；每个较大原子有 16 个近邻，指数 ⟨0, 0, 12, 4⟩，即 12 个小原子和 4 个大原子。一个原子若满足以上全部条件，就在两层壳内都有正确位置上的正确近邻，这几乎不可能是偶然的：

```python
from mdapy.analysis import ClusterAnalysis, VoronoiAnalysis


def laves_atoms(system):
    """The icosahedra, and the atoms with the neighborhood of a Laves phase."""
    cells = VoronoiAnalysis(faces=True).compute(system)
    index, n = cells.index(6), len(system)
    small = (cells.coordination == 12) & (index == [0, 0, 12, 0]).all(axis=1)
    large = (cells.coordination == 16) & (index == [0, 0, 12, 4]).all(axis=1)
    owner = np.repeat(np.arange(n), np.diff(cells.offsets))
    near_small = np.bincount(owner, small[cells.j], minlength=n)
    near_large = np.bincount(owner, large[cells.j], minlength=n)
    found = small & (near_small == 6) & (near_large == 6)
    return small, found | (large & (near_small == 12) & (near_large == 4))


for system in (glass, hiding):
    icosahedra, found = laves_atoms(system)
    print(icosahedra.mean(), found.sum())  # 约 0.06 和 0；约 0.18 和 70

crystals = ClusterAnalysis(cutoff=3.6).compute(hiding.filter(found))
crystals.sizes  # 一个晶体
nucleus[found].mean()  # 全部位于藏入晶体的地方
```

该检测找到的是晶体内部：晶体表面原子的近邻中有玻璃原子。找到的原子连同它们的近邻共约 200 个原子，是对藏入的 235 个原子的更好估计。盒子是周期性的，因此每个面的另一侧都有原子；若盒子有开放的边，需去掉 `cells.j` 为 −1 的面。

```python
from mdapy.visualization import render, write_png

look = dict(width=500, height=500, view=(-1, -0.6, -0.45), box=True)
front = hiding["positions"] @ [1, 0.6, 0.45] < middle @ [1, 0.6, 0.45]
write_png(
    "images/crystal-in-glass.png",
    np.hstack(
        [
            render(hiding, atoms=front, **look),
            render(hiding, atoms=found, **look),
        ]
    ),
)
```

![切开的玻璃以及在其中找到的晶体](images/crystal-in-glass.png)

*左：藏有晶体的玻璃，从中间切开，铜和锆用元素颜色表示。右：找到的原子。*

## 有序能延伸多远 { #how-far-the-order-reaches }

```python
from mdapy.analysis import BondOrientationalCorrelation
from mdapy.visualization import plot

order = BondOrientationalCorrelation(cutoff=12.0, bins=48)
with plot.style():
    fig, ax = plot.figure("single")
    for system, name in ((glass, "glass"), (hiding, "with the crystal")):
        result = order.compute(system)
        ax.plot(result.r, result[6], label=name)
    for n in range(1, 6):  # 晶体中等价位置之间的距离
        ax.axvline(a * np.sqrt(n / 2), color="0.8", lw=0.8, zorder=0)
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("$G_6(r)$")
    ax.set_ylim(-0.3, 0.5)
    ax.legend()
    plot.save(fig, "images/crystal-in-glass-order", formats=("png",))
```

![两种玻璃的键取向关联](images/crystal-in-glass-order.png)

*相距 r 的原子对的键取向关联。灰线是 Laves 晶体中等价位置之间的距离 a√(n/2)。*

在玻璃中，关联在三个壳层内就衰减掉。藏入的晶体占原子数的 15 %，它在晶格距离处增添了峰，一直到 11 Å。这些峰不需要对该相有任何了解，但它们是对所有原子的平均：更小的晶体，或处于更大玻璃中的晶体，会淹没在平均值里，而局域环境仍能找到它。

## 用于你自己的玻璃 { #in-your-own-glass }

- 比较热历史不同的玻璃时，先查找晶体：二十面体更多，可能意味着玻璃弛豫得更好，也可能意味着晶体开始形成，`laves_atoms` 能区分是哪一种。
- 一个这样的原子都没有，并不能证明没有晶体：别的相有别的局域环境。B2 结构的晶体 CuZr 可由[多面体模板匹配](../analysis/ptm.md)找出。
- 三种 Laves 相 C14、C15 和 C36 的局域环境相同；本检测无法区分它们。
- 玻璃中二十面体如何相互连接：见[团簇连接](../analysis/voronoi-connections.md)。原子被束缚得多牢：见[原子振动](../analysis/atomic-vibrations.md)。

<!-- translated from 560ed68f8d1b -->
