# γ 面

[层错能](../properties/defect-energies.md)沿一个滑移方向计算。γ 面（gamma surface，广义层错能面）则是面内每个滑移矢量的能量图。图中的谷显示位错怎样分解，以及滑移沿哪些路径进行。本页用 Zhou 等人的 EAM 势函数，计算铜在 {111} 面上和钨在 {110} 面上的 γ 面。

## 晶体 { #the-crystals }

在每个晶体中，z 垂直于滑移面，x 和 y 沿面内的两个方向，因此能量图沿 x 和 y 随盒子重复。晶体沿 z 有自由表面，因此可以在层错处膨胀。如果盒子沿 z 周期且高度不变，层错会挤压晶体的其余部分，能量随层数只缓慢收敛。

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal
from mdapy.calculators import EAM


def slab(structure, a, element, orientation):
    crystal = build_crystal(
        structure, a, elements=element, orientation=orientation, repeat=(1, 1, 4)
    )
    return crystal.with_box(mp.Box(crystal.box.matrix, pbc=(True, True, False)))


copper = slab("fcc", 3.615, "Cu", [(1, 1, -2), (-1, 1, 0), (1, 1, 1)])
tungsten = slab("bcc", 3.165, "W", [(1, -1, 0), (0, 0, 1), (1, 1, 0)])
```

## 能量图 { #the-map }

[`gamma_surface`](../properties/defect-energies.md) 让晶体的上半部分依次按一个盒子周期内的各个滑移矢量平移。与 `stacking_fault_energy` 一样，原子只沿该面的法线弛豫。结果是单位面积上高出无滑移晶体的能量：

```python
from mdapy.properties.defects import gamma_surface

fcc = gamma_surface(copper, EAM.zhou(["Cu"]), (36, 18))
bcc = gamma_surface(tungsten, EAM.zhou(["W"]), (24, 16))
```

## 结果说明 { #what-it-shows }

```python
from mdapy.visualization import plot

lx, ly = copper.box.lengths[:2]
wx, wy = tungsten.box.lengths[:2]
with plot.style():
    fig, axes = plot.figure("double", ncols=2)
    for ax, surface, title in zip(axes, (fcc, bcc), ("Cu {111}", "W {110}")):
        # 在数据点之间，结果对象的 at() 给出任意滑移的能量
        x = np.linspace(0.0, surface.vectors[0, 0], 145)
        y = np.linspace(0.0, surface.vectors[1, 1], 97)
        slips = np.stack([*np.meshgrid(x, y), np.zeros((97, 145))], axis=-1)
        shown = ax.pcolormesh(
            x, y, surface.at(slips), cmap="viridis", shading="gouraud", rasterized=True
        )
        ax.set_title(title)
        fig.colorbar(shown, ax=ax, label="γ (J/m²)")
    axes[0].set(xlabel="along [11-2] (Å)", ylabel="along [-110] (Å)")
    axes[1].set(xlabel="along [1-10] (Å)", ylabel="along [001] (Å)")
    # 晶胞中内禀层错的两个位置
    axes[0].plot(
        [lx / 3, 5 * lx / 6], [0.0, ly / 2], "o", color="white", ms=4, clip_on=False
    )
    axes[0].annotate(
        "ISF", (5 * lx / 6, ly / 2), (5 * lx / 6 - 0.15, ly / 2 + 0.2), color="white"
    )
    # Burgers 矢量 a/2 <111>，穿过晶胞中央
    axes[1].plot([0.0, wx / 2], [0.0, wy / 2], "--", color="white", lw=1)
    axes[1].annotate("b", (wx / 2, wy / 2), (wx / 2 + 0.1, wy / 2), color="white")
    plot.save(fig, "images/gamma-surface", formats=("png",))

(
    fcc.energy[12, 0],
    fcc.energy[6, 0],
)  # 0.0225 和 0.111 J/m²：层错，以及通向层错的途中
(
    bcc.energy[6, 4],
    bcc.energy.max(),
)  # b 中点处为 1.73；3.57 J/m²，原子正对原子
```

![铜和钨的 γ 面](images/gamma-surface.png)

*铜在 {111} 面上（左）和钨在 {110} 面上（右）的 γ 面。白点标出内禀层错，虚线是 Burgers 矢量 a/2 <111>。*

在铜中，能量在点阵矢量处为零。它们之间是内禀层错的浅极小值，位于 a/6 <11-2>。因此位错可以分解为两个不全位错。在钨中，沿 Burgers 矢量 a/2 <111>，能量升到位于中点的唯一极大值，途中没有极小值。因此钨没有稳定的层错，位错也不分解。

移动一个点阵矢量后，晶体与自身重合，因此那里的能量为零。能量图还具有该面的对称性：在 {111} 面上，晶胞中层错的两个位置能量相同，而且每张图都与自身的镜像相同。

## 另见 { #see-also }

- [Peierls–Nabarro 模型](../properties/peierls-nabarro.md)，由这些能量图计算位错芯。
- [缺陷能量](../properties/defect-energies.md)和[点缺陷、层错与表面](../structures/build/defects.md)。
- [EAM](../simulation/potentials/eam.md) 和[能量最小化](../simulation/minimize.md)。
- [绘图](../analysis/visualization/plots.md)。

下一篇：[铁中螺位错的 Peierls 应力](peierls-stress.md)。

<!-- translated from 43049a69320f -->
