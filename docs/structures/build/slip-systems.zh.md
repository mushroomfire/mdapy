# 表面与滑移系

表面或滑移面是用 [`orientation`](crystals.md#parameters) 构建的晶体的 xy 平面：z 沿面的法向，对滑移，x 沿滑移方向。这样晶体的平板就有两个这样的表面，`stacking_fault_energy` 让上半部分沿 x 滑移。下面的表给出常见表面和滑移系的取向，每个都是一组右手系三矢量（$\mathbf z = \mathbf x \times \mathbf y$）。

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.defects import stacking_fault_energy, surface_energy

copper = EAM.zhou(["Cu"])
# fcc 铜的 (111) 面，x 沿分滑移方向 [11-2]
orientation = [(1, 1, -2), (-1, 1, 0), (1, 1, 1)]
cell = build_crystal("fcc", 3.615, elements="Cu", orientation=orientation)
period = cell.box.matrix[0, 0]  # 沿 x 的完整滑移矢量：a sqrt(6) / 2

crystal = build_crystal(
    "fcc", 3.615, elements="Cu", orientation=orientation, repeat=(1, 4, 5)
)
surface_energy(crystal, copper).energy  # J/m²，(111) 表面
curve = stacking_fault_energy(crystal, copper, [period, 0, 0], points=25)
curve.energy[8]  # J/m²，三分之一处的本征层错：1/6 [11-2]
```

盒子沿 x 是晶体在该方向的最短周期，因此从一个完美堆垛到下一个的一整个周期的滑移矢量，就是单个晶胞盒子的长度 `cell.box.matrix[0, 0]`。在垂直于面的方向重复晶胞，直到表面或层错彼此感受不到，约 20 Å；在面内，对平的层错和表面，一个周期就够了。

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

六方方向是四指数的 Miller–Bravais 指数。用 Zhou 等人的 EAM 势函数得到的铜和铁的表面能，以及从上方看到的各表面：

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

*从上方看到的 fcc 铜的 (100)、(110) 和 (111) 表面，每个原子按高度着色，顶层为黄色：分别为正方、矩形和三角格子。最密排的 (111) 表面能量最低。*

## 常见滑移系 { #common-slip-systems }

记 $a$ 和 $c$ 为晶体的晶格常数：

| 晶体 | 滑移系 | x（滑移） | y | z（法向） | 完整滑移矢量 |
|---|---|---|---|---|---|
| fcc | {111}<110>，全位错 | [1-10] | [11-2] | [111] | $a/\sqrt2$ |
| fcc | {111}<112>，Shockley 分位错 | [11-2] | [-110] | [111] | $a\sqrt6/2$，三分之一处为分位错 $a/\sqrt6$ |
| bcc | {110}<111> | [111] | [11-2] | [-110] | $a\sqrt3/2$ |
| bcc | {112}<111> | [111] | [1-10] | [11-2] | $a\sqrt3/2$；两个指向不同，其中一个是孪生指向 |
| hcp | 基面 (0001)<10-10>，分位错 | [10-10] | [-12-10] | [0001] | $\sqrt3 a$，三分之一处为分位错 |
| hcp | 基面 (0001)<11-20>，$\langle a\rangle$ | [2-1-10] | [01-10] | [0001] | $a$ |
| hcp | 棱柱面 {10-10}<11-20>，$\langle a\rangle$ | [-12-10] | [0001] | [10-10] | $a$ |
| hcp | I 型锥面 {10-11}<11-20>，$\langle a\rangle$ | [-12-10] | [-1012] | [0001] | $a$ |
| hcp | I 型锥面 {10-11}<11-23>，$\langle c+a\rangle$ | [-1-123] | [-12-10] | [0001] | $\sqrt{a^2 + c^2}$ |
| hcp | II 型锥面 {11-22}<11-23>，$\langle c+a\rangle$ | [-1-123] | [1-100] | [0001] | $\sqrt{a^2 + c^2}$ |
| 金刚石 | {111}<110>，shuffle 或 glide 组 | [1-10] | [11-2] | [111] | $a/\sqrt2$ |
| 金刚石 | {111}<112>，glide 组 | [11-2] | [-110] | [111] | $a\sqrt6/2$ |

锥面不垂直于某个短晶格矢量：其第三个方向 [0001] 相对该面倾斜，盒子不是正交的，这在六方晶体中是允许的（见[晶体](crystals.md#parameters)）。层错仍垂直于 z，正如 `stacking_fault_energy` 所需。棱柱面和 I 型锥面是成对出现的，对内间距小、对间间距大，如下面的金刚石；这里盒子中部的层错落在间距大的两个面之间，那里最容易滑移。

用 Zhou 等人的 EAM 势函数得到的各滑移系的广义层错能（镁：$a$ = 3.20 Å、$c$ = 5.20 Å，即其能量极小值处）：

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

*左上：在铜中，分位错路径在三分之一处有本征层错（一个局部极小值），且势垒低于沿整个 <110> 矢量的路径，这就是 fcc 金属的位错会分解的原因。右上：在铁中，{112} 曲线关于二分之一处不对称：沿一个方向（孪生指向）滑移比另一个方向代价低。左下：在镁中，基面在 <10-10>（分位错的路线）的三分之一处有层错，之前的势垒为 60 mJ/m²，是沿 $\langle a\rangle$ 直接路径势垒的三分之一；棱柱面越过单个势垒滑移。右下：锥面，其中只有 $\langle c+a\rangle$ 使晶体沿 c 发生应变：I 型锥面上的 $\langle a\rangle$ 越过单个 230 mJ/m² 的势垒，I 型和 II 型锥面上的 $\langle c+a\rangle$ 越过约 200 mJ/m² 的平台，然后是更高的势垒。*

## 金刚石的 shuffle 面和 glide 面 { #shuffle-and-glide-planes-of-diamond }

金刚石和硅的 (111) 面成对出现：对内间隙是对间间隙的三分之一。两对之间的层错（shuffle 组）每个原子切断一个键；一对之内的层错（glide 组）切断三个键。`height` 把层错放在盒子某个分数高度处：即原子面之间宽间隙或窄间隙的中间。用 Stillinger–Weber 势函数的硅，其参数文件格式与 LAMMPS 的势函数文件相同：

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

*shuffle 组沿 <110> 滑移需越过约 0.9 J/m²，glide 组接近 7 J/m²；沿 <112>，glide 组在三分之一处有本征层错，用该势函数时能量为零，因为它没有超出最近邻的相互作用。硅的分位错在 glide 组上运动，全位错在 shuffle 组上运动。*

## 另见 { #see-also }

- `orientation` 见[晶体](crystals.md)，`slip` 和 `add_vacuum` 见[点缺陷、层错与表面](defects.md)，`surface_energy` 和 `stacking_fault_energy` 见[缺陷能量](../../properties/defect-energies.md)。
- 建立在这些滑移系上的[位错](dislocations.md)。

<!-- translated from 8015bedfcf11 -->
