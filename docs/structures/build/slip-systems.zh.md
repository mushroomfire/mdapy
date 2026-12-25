# 表面与滑移系

要研究某个表面或滑移面，就要构建 z 轴垂直于这个面的晶体。`build_crystal` 的 [`orientation`](crystals.md#parameters) 设定沿 x、y 和 z 的晶向。研究滑移时，x 沿滑移方向。本页的表格给出常见表面和滑移系的取向，每组三个方向都是右手系。除了锥面滑移系，这三个方向都互相正交（$\mathbf z = \mathbf x \times \mathbf y$）。

下面的例子用 `surface_energy` 计算铜的一个表面的能量，再用 `stacking_fault_energy` 计算沿 x 滑移的能量，后者让晶体的上半部分相对下半部分移动：

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.defects import stacking_fault_energy, surface_energy

copper = EAM.zhou(["Cu"])
# fcc 铜的 (111) 面，x 沿不全位错的滑移方向 [11-2]
orientation = [(1, 1, -2), (-1, 1, 0), (1, 1, 1)]
cell = build_crystal("fcc", 3.615, elements="Cu", orientation=orientation)
period = cell.box.matrix[0, 0]  # 沿 x 的完整滑移矢量：a sqrt(6) / 2

crystal = build_crystal(
    "fcc", 3.615, elements="Cu", orientation=orientation, repeat=(1, 4, 5)
)
surface_energy(crystal, copper).energy  # J/m²，(111) 表面
curve = stacking_fault_energy(crystal, copper, [period, 0, 0], points=25)
curve.energy[8]  # J/m²，三分之一处的内禀层错：1/6 [11-2]
```

**滑移矢量。** 沿 x 方向，`build_crystal` 使盒子的长度等于晶体在这个方向的最短周期。因此，单个晶胞的盒子长度 `cell.box.matrix[0, 0]` 就是从一个完美堆垛到下一个完美堆垛的滑移矢量。

**尺寸。** 沿 z 方向重复晶胞，直到表面或层错不再互相影响，这大约需要 20 Å。在面内，平坦的表面或层错只要一个周期就够了。

## 常见表面 { #common-surfaces }

| 晶体 | 表面 | x | y | z |
|---|---|---|---|---|
| fcc、金刚石 | (100) | [100] | [010] | [001] |
| fcc、金刚石 | (110) | [001] | [1-10] | [110] |
| fcc、金刚石 | (111) | [1-10] | [11-2] | [111] |
| bcc | (100) | [100] | [010] | [001] |
| bcc | (110) | [001] | [1-10] | [110] |
| bcc | (112) | [11-1] | [-110] | [112] |
| hcp | 基面 (0001) | [10-10] | [-12-10] | [0001] |
| hcp | 棱柱面 (10-10) | [-12-10] | [0001] | [10-10] |

六方晶体的方向用四个 Miller–Bravais 指数表示。

下一个例子用 Zhou 等人的 EAM 势函数计算铜和铁的表面能，并画出从上方看到的铜的表面：

```python
import numpy as np
from mdapy.visualization import render, write_png

iron = EAM.zhou(["Fe"])
surfaces = {
    ("fcc", "(100)"): [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
    ("fcc", "(110)"): [(0, 0, 1), (1, -1, 0), (1, 1, 0)],
    ("fcc", "(111)"): [(1, -1, 0), (1, 1, -2), (1, 1, 1)],
    ("bcc", "(100)"): [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
    ("bcc", "(110)"): [(0, 0, 1), (1, -1, 0), (1, 1, 0)],
    ("bcc", "(112)"): [(1, 1, -1), (-1, 1, 0), (1, 1, 2)],
}
energies, pictures = {}, []
for (kind, plane), orientation in surfaces.items():
    element, a, potential = (
        ("Cu", 3.615, copper) if kind == "fcc" else ("Fe", 2.865, iron)
    )
    cell = build_crystal(kind, a, elements=element, orientation=orientation)
    # 横向至少 8 x 8 Å，厚 24 Å
    repeat = np.ceil([8, 8, 24] / cell.box.matrix.diagonal()).astype(int)
    crystal = build_crystal(
        kind, a, elements=element, orientation=orientation, repeat=repeat
    )
    energies[kind, plane] = surface_energy(crystal, potential).energy
    if kind == "fcc":
        top = crystal["positions.z"]
        pictures.append(
            render(crystal, color=top, view="top", box=False, width=400, height=400)
        )
energies  # J/m²：fcc (111) 1.50 < (100) 1.56 < (110) 1.74；bcc (110) 1.43 < (100)、(112) 1.69
write_png("images/surfaces.png", np.hstack(pictures))
```

![铜的 (100)、(110) 和 (111) 表面](images/surfaces.png)

*从上方看到的 fcc 铜的 (100)、(110) 和 (111) 表面。原子按高度着色，最上层是黄色，依次构成正方、矩形和三角晶格。(111) 表面排列最密，能量也最低。*

## 常见滑移系 { #common-slip-systems }

$a$ 和 $c$ 是晶体的晶格常数：

| 晶体 | 滑移系 | x（滑移） | y | z（法向） | 完整滑移矢量 |
|---|---|---|---|---|---|
| fcc | {111}<110>，全位错 | [1-10] | [11-2] | [111] | $a/\sqrt2$ |
| fcc | {111}<112>，Shockley 不全位错 | [11-2] | [-110] | [111] | $a\sqrt6/2$，不全位错 $a/\sqrt6$ 在三分之一处 |
| bcc | {110}<111> | [111] | [11-2] | [-110] | $a\sqrt3/2$ |
| bcc | {112}<111> | [111] | [1-10] | [11-2] | $a\sqrt3/2$；沿两个相反方向的滑移不等价，其中一个是孪生方向 |
| hcp | 基面 (0001)<10-10>，不全位错 | [10-10] | [-12-10] | [0001] | $\sqrt3 a$，不全位错在三分之一处 |
| hcp | 基面 (0001)<11-20>，$\langle a\rangle$ | [2-1-10] | [01-10] | [0001] | $a$ |
| hcp | 棱柱面 {10-10}<11-20>，$\langle a\rangle$ | [-12-10] | [0001] | [10-10] | $a$ |
| hcp | I 型锥面 {10-11}<11-20>，$\langle a\rangle$ | [-12-10] | [-1012] | [0001] | $a$ |
| hcp | I 型锥面 {10-11}<11-23>，$\langle c+a\rangle$ | [-1-123] | [-12-10] | [0001] | $\sqrt{a^2 + c^2}$ |
| hcp | II 型锥面 {11-22}<11-23>，$\langle c+a\rangle$ | [-1-123] | [1-100] | [0001] | $\sqrt{a^2 + c^2}$ |
| 金刚石 | {111}<110>，shuffle 或 glide 组 | [1-10] | [11-2] | [111] | $a/\sqrt2$ |
| 金刚石 | {111}<112>，glide 组 | [11-2] | [-110] | [111] | $a\sqrt6/2$ |

锥面滑移系的盒子不是正交的。第三个方向 [0001] 不垂直于锥面，因为没有哪个短的晶格矢量垂直于锥面。六方晶体允许这样的盒子（见[晶体](crystals.md#parameters)）。层错面仍然垂直于 z，符合 `stacking_fault_energy` 的要求。

棱柱面和 I 型锥面的面间距一窄一宽交替出现，与下面的金刚石类似。用这里的盒子时，层错位于盒子中部的一个宽间隙中，那里最容易滑移。

下一个例子用 Zhou 等人的 EAM 势函数计算这些滑移系的广义层错能。镁取 $a$ = 3.20 Å 和 $c$ = 5.20 Å，这是该势函数能量最低处的值：

```python
from mdapy.visualization import plot

magnesium = EAM.zhou(["Mg"])
mg = ("hcp", 3.20, {"elements": "Mg", "c": 5.20}, magnesium)
# 晶体、其势函数，以及每个滑移系的 x、y、z
systems = {
    "fcc Cu": ("fcc", 3.615, {"elements": "Cu"}, copper, {
        "{111}<112>": [(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
        "{111}<110>": [(1, -1, 0), (1, 1, -2), (1, 1, 1)],
    }),
    "bcc Fe": ("bcc", 2.865, {"elements": "Fe"}, iron, {
        "{110}<111>": [(1, 1, 1), (1, 1, -2), (-1, 1, 0)],
        "{112}<111>": [(1, 1, 1), (1, -1, 0), (1, 1, -2)],
    }),
    "hcp Mg, basal and prismatic": (*mg, {
        "basal <10-10>": [(1, 0, -1, 0), (-1, 2, -1, 0), (0, 0, 0, 1)],
        "basal <a>": [(2, -1, -1, 0), (0, 1, -1, 0), (0, 0, 0, 1)],
        "prismatic <a>": [(-1, 2, -1, 0), (0, 0, 0, 1), (1, 0, -1, 0)],
    }),
    "hcp Mg, pyramidal": (*mg, {
        "pyramidal I <a>": [(-1, 2, -1, 0), (-1, 0, 1, 2), (0, 0, 0, 1)],
        "pyramidal I <c+a>": [(-1, -1, 2, 3), (-1, 2, -1, 0), (0, 0, 0, 1)],
        "pyramidal II <c+a>": [(-1, -1, 2, 3), (1, -1, 0, 0), (0, 0, 0, 1)],
    }),
}  # fmt: skip
with plot.style():
    fig, axes = plot.figure("double", 110, nrows=2, ncols=2, sharex=True, sharey=True)
    for ax, (name, (kind, a, options, potential, paths)) in zip(
        axes.flat, systems.items()
    ):
        for label, orientation in paths.items():
            cell = build_crystal(kind, a, orientation=orientation, **options).box.matrix
            # 面内约 8 Å，沿法向约 30 Å
            across = max(1, int(np.ceil(8 / np.linalg.norm(cell[1]))))
            repeat = (1, across, int(np.ceil(30 / cell[2, 2])))
            crystal = build_crystal(
                kind, a, orientation=orientation, repeat=repeat, **options
            )
            curve = stacking_fault_energy(
                crystal, potential, [cell[0, 0], 0, 0], points=25
            )
            plot.stacking_fault(curve, ax=ax, label=label)
        ax.set_title(name)
        ax.legend()
        ax.label_outer()
    plot.save(fig, "images/slip-systems", formats=("png",))
```

![广义层错能](images/slip-systems.png)

*沿滑移矢量的广义层错能。左上，铜：不全位错的路径在三分之一处有一个局部极小，也就是内禀层错，它的势垒低于沿整个 <110> 矢量的势垒。这就是 fcc 金属中位错会分解的原因。右上，铁：{112} 的曲线关于二分之一处不对称，因为沿孪生方向滑移比沿相反方向滑移所需的能量低。左下，镁：在基面上，沿 <10-10> 的路径越过 60 mJ/m² 的势垒，在三分之一处到达层错；这个势垒是沿 $\langle a\rangle$ 直接滑移的势垒的三分之一。棱柱面只有一个势垒。右下，镁：在锥面的各滑移矢量中，只有 $\langle c+a\rangle$ 使晶体沿 c 应变。在 I 型锥面上沿 $\langle a\rangle$ 滑移只有一个 230 mJ/m² 的势垒。在 I 型和 II 型锥面上沿 $\langle c+a\rangle$ 滑移，先到达约 200 mJ/m² 的平台，然后是更高的势垒。*

## 金刚石的 shuffle 面和 glide 面 { #shuffle-and-glide-planes-of-diamond }

金刚石和硅的 (111) 面间距一窄一宽交替出现，窄间隙是宽间隙的三分之一。因此层错可以在两种位置：

- **shuffle 组。** 层错在宽间隙中，平均每个原子有一个键被切断。
- **glide 组。** 层错在窄间隙中，平均每个原子有三个键被切断。

要选择其中一种，就把 `stacking_fault_energy` 的 `height`（层错在盒子中的分数高度）设在宽间隙或窄间隙的中间。下面的例子用 Stillinger–Weber 势函数计算硅，并按 LAMMPS 的格式写出它的参数文件：

```python
from pathlib import Path

from mdapy.calculators import StillingerWeber

Path("Si.sw").write_text(
    "Si Si Si 2.1683 2.0951 1.80 21.0 1.20 -0.333333333333 7.049556277 0.6022245584 "
    "4.0 0.0 0.0\n"
)
silicon = StillingerWeber("Si.sw")
a = 5.431
partial = [(1, 1, -2), (-1, 1, 0), (1, 1, 1)]  # x 沿 <112>，y 沿 <110>
crystal = build_crystal(
    "diamond", a, elements="Si", orientation=partial, repeat=(1, 2, 4)
)

# 原子面之间的间隙，以及一个宽间隙和一个窄间隙的中间
side = crystal.box.matrix[2, 2]
planes = np.unique(np.round(crystal["positions.z"] % side, 4))
gaps = np.diff(np.append(planes, planes[0] + side))
middles = (planes + gaps / 2) / side
wide = gaps > gaps.mean()
heights = {
    "shuffle": min(middles[wide], key=lambda h: abs(h - 0.5)),
    "glide": min(middles[~wide], key=lambda h: abs(h - 0.5)),
}
vectors = {"<110>": [0, a / np.sqrt(2), 0], "<112>": [a * np.sqrt(6) / 2, 0, 0]}

with plot.style():
    fig, ax = plot.figure("single")
    for name, height in heights.items():
        for path, vector in vectors.items():
            curve = stacking_fault_energy(
                crystal, silicon, vector, points=25, height=height
            )
            plot.stacking_fault(curve, ax=ax, label=f"{name} {path}")
    ax.set_yscale("symlog", linthresh=100)
    ax.set_ylim(0, None)
    ax.legend(loc="lower left", bbox_to_anchor=(0.4, 0.02))
    plot.save(fig, "images/shuffle-glide", formats=("png",))
```

![硅的 shuffle 面和 glide 面](images/shuffle-glide.png)

*硅在 shuffle 组和 glide 组上的广义层错能。沿 <110> 滑移时，shuffle 组的势垒约为 0.9 J/m²，glide 组的接近 7 J/m²。沿 <112> 滑移时，glide 组在三分之一处有内禀层错。用这个势函数时，这个层错的能量为零，因为该势函数只包含最近邻之间的相互作用。在硅中，不全位错在 glide 组上运动，全位错在 shuffle 组上运动。*

## 另见 { #see-also }

- [晶体](crystals.md)介绍 `orientation`。
- [点缺陷、层错与表面](defects.md)介绍 `slip` 和 `add_vacuum`。
- [缺陷能量](../../properties/defect-energies.md)介绍 `surface_energy` 和 `stacking_fault_energy`。
- [位错](dislocations.md)在这些滑移系上构建位错。

<!-- translated from 0cf1e42b556f -->
