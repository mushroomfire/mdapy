# 藏在玻璃中的晶体

铜和锆的玻璃中充满二十面体。这类玻璃可能转变成的晶体，即 Laves 相，也是如此，因为其中较小的原子全都是二十面体的中心。[Ryltsev 等 (2018)](../reference/references.md#ryltsev2018) 在过冷 Cu-Zr 和 Cu-Zr-Al 熔体的长时间模拟中看到了 Laves 相的生长。

因此，已经开始结晶的玻璃含有更多的二十面体，但弛豫得更充分的玻璃也是这样，而通常的晶体检测方法什么也找不到。本页在玻璃中藏入一个小的 Laves 晶体，再用 [Voronoi 胞](../analysis/voronoi.md)、[团簇](../analysis/clusters.md)和[键取向关联](../analysis/bond-orientational-correlation.md)把它找出来。

## 两种玻璃 { #two-glasses }

两种玻璃都从 Cu<sub>2</sub>Zr 的 Laves 相 C15 开始，有 4 × 4 × 4 个晶胞：

- 对第一种玻璃，把所有原子随机移动，在 2500 K 熔化，并在 10 ps 内淬火。
- 对第二种玻璃，固定中间半径 9 Å 的球，使周围的其余部分成为玻璃。

最后对两者都做能量最小化，这时所有原子都可以自由移动。势函数 [`EAM.zhou`](../simulation/potentials/eam.md#potentials-of-zhou-johnson-and-wadley) 没有针对这种合金拟合，这里只用来演示这些函数的用法：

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

两种检测方法都不能识别这种结构。多面体模板匹配没有它的模板。在 Laves 相中，相邻原子的键彼此转过一定角度，因此没有一个键算作类固键。

## Laves 相的局域环境 { #the-neighborhood-of-a-laves-phase }

在 Laves 相中，每个原子的局域环境都是已知的：

- 每个较小的原子是二十面体的中心，Voronoi 指数为 ⟨0, 0, 12, 0⟩。它的近邻是 6 个较小的原子和 6 个较大的原子。
- 每个较大的原子有 16 个近邻，其中 12 个较小，4 个较大，指数为 ⟨0, 0, 12, 4⟩。

如果一个原子和它的近邻都满足以上全部条件，它周围两个壳层内的排列就都符合 Laves 相。这几乎不可能偶然发生：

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

这种检测找到的是晶体的内部，因为晶体表面的原子有近邻在玻璃中。找到的原子连同它们的近邻约有 200 个，更接近实际藏入的 235 个。盒子是周期性的，因此 Voronoi 胞每个面的另一侧都有原子。如果盒子在某个方向上没有周期性，请去掉 `cells.j` 为 −1 的面。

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

*左：藏有晶体的玻璃，从中间切开，铜和锆用元素的颜色表示。右：找到的原子。*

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

*相距 r 的原子对的键取向关联。灰线标出 Laves 晶体中等价位置之间的距离 a√(n/2)。*

在玻璃中，关联在三个壳层内消失。藏入的晶体含有 15 % 的原子，它在自己的晶格所对应的距离处增加了峰，一直到 11 Å。看到这些峰并不需要知道是什么相。但关联是对所有原子的平均，因此更小的晶体，或更大玻璃中的同一晶体，就不再显示出来。局域环境仍能找到它。

## 用于你自己的玻璃 { #in-your-own-glass }

- 比较经历不同的玻璃时，请先查找晶体。二十面体更多，可能说明玻璃弛豫得更充分，也可能说明开始结晶，`laves_atoms` 能说明是哪一种。
- 即使 `laves_atoms` 没有找到原子，仍可能有晶体，因为其他相的局域环境不同。[多面体模板匹配](../analysis/ptm.md)能找到 B2，即 CuZr 的晶体。
- C14、C15 和 C36 三种 Laves 相的局域环境相同，因此这种检测不能区分它们。
- 要了解玻璃中的二十面体怎样连接，请用[团簇连接](../analysis/voronoi-connections.md)。要了解其中的原子被束缚得多牢，请用[原子振动](../analysis/atomic-vibrations.md)。

下一篇：[从 MDAPY 运行 LAMMPS](molecular-dynamics.md)。

<!-- translated from cea15b646586 -->
