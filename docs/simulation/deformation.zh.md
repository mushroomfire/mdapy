# 变形

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md) · [LAMMPS](in-lammps.md)，对应 `fix deform`</p>

模拟拉伸、压缩或剪切试验时，用 `Deform`。它是[分子动力学](running.md)的[控制项](controls.md)，以恒定的速率拉伸、压缩或剪切盒子，原子随盒子一起移动。

第一个例子用三种方式让 300 K 的铜变形，应变率都是每 ps 2 %，直到应变达到 20 %。单轴应变时，盒子沿 x 拉伸，侧面固定；单轴应力时，y 和 z 上的恒压器让侧面在零应力下自由移动；第三段模拟则在 xy 平面内剪切盒子。

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Deform

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(12, 12, 12))  # 6912 个原子
copper = EAM.zhou(["Cu"])
rate = 0.02  # 1/ps

runs = {
    "uniaxial strain": {"ensemble": "nvt", "controls": Deform(xx=rate)},
    "uniaxial stress": {
        "ensemble": "npt",
        "pressure": 0.0,
        "barostat": "aniso",
        "controls": Deform(xx=rate),
    },
    "shear": {"ensemble": "nvt", "controls": Deform(xy=rate)},
}
with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(300, seed=1)
    md.run(2500, ensemble="npt", temperature=300, pressure=0.0, barostat="aniso")
    warm = md.system  # 300 K、无压强，带速度

curves = {}
for name, options in runs.items():
    with MolecularDynamics(warm, copper, timestep=0.002) as md:
        md.run(5000, temperature=300, thermo=10, **options)
        pulled = md.thermo  # 从运行开始每 10 步一条
    time = pulled["time"].to_numpy() - pulled["time"][0]
    curves[name] = (rate * time, np.stack(pulled["stress"].to_numpy()))
```

第二个例子以同样的应变率把石墨烯拉伸到 30 %，一次沿 x，即碳环的锯齿方向，一次沿 y，即扶手椅方向，另一个方向保持不变。势函数是石墨烯多晶例子中的[碳的 NEP 模型](../examples/graphene-polycrystal.md#the-boundaries-settle)，请先把 [`nep.txt`](../examples/carbon/nep.txt) 下载到工作目录。

<!-- files: ../examples/carbon -->

<!-- skip-test -->
```python
import mdapy
from mdapy.calculators import NEP
from mdapy.transform import orthogonal_cell, replicate

carbon = NEP("nep.txt")
cell = orthogonal_cell(build_crystal("graphene", 2.46, c=20.0, elements="C"))
sheet = replicate(cell, (20, 12, 1))  # 960 个原子，4.9 nm × 5.1 nm
sheet = sheet.with_box(mdapy.Box(sheet.box.matrix, pbc=(True, True, False)))
with MolecularDynamics(sheet, carbon, timestep=0.0005) as md:
    md.velocities(300, seed=1)
    md.run(10000, ensemble="npt", temperature=300, pressure=0.0, barostat="xy")
    flat = md.system

pulls = {}
for name, deform in (
    ("zigzag, along x", Deform(xx=rate)),
    ("armchair, along y", Deform(yy=rate)),
):
    with MolecularDynamics(flat, carbon, timestep=0.0005) as md:
        md.run(30000, ensemble="nvt", temperature=300, thermo=20, controls=deform)
        pulled = md.thermo
    time = pulled["time"].to_numpy() - pulled["time"][0]
    # 厚 3.35 Å（石墨层间距）薄片的应力，
    # 由高 20 Å（含真空层）的盒子上的应力换算
    stress = np.stack(pulled["stress"].to_numpy())[:, :2] * flat.box.matrix[2, 2] / 3.35
    pulls[name] = (rate * time, stress)
```

应变等于应变率乘以从这段模拟开始算起的时间。每 ps 内，盒子长度的增量是应变率乘以开始时的长度，倾斜量 xy 的增量是应变率乘以沿 y 的长度。

`thermo` 的 `stress` 列按 xx、yy、zz、yz、xz、xy 的顺序排列，受拉时为正。对二维薄片，它用盒子的体积计算，[与 LAMMPS 相同](../properties/sheets.md#molecular-dynamics)。下面画出这些曲线，每个点是某一步的应力，铜每 10 步一个点，石墨烯每 20 步一个点：

<!-- skip-test -->
```python
from mdapy.visualization import plot

with plot.style():
    fig, (a, b, c) = plot.figure("double", 60, nrows=1, ncols=3)
    for name in ("uniaxial strain", "uniaxial stress"):
        strain, stress = curves[name]
        a.plot(strain * 100, stress[:, 0], label=name, lw=0.8)
    strain, stress = curves["uniaxial stress"]
    a.plot(
        strain * 100,
        stress[:, 1:3].mean(axis=1),
        label="uniaxial stress, along y and z",
        lw=0.8,
    )
    a.set(xlabel="Strain along x (%)", ylabel="Stress (GPa)")
    a.legend()
    strain, stress = curves["shear"]
    b.plot(strain * 100, stress[:, 5], lw=0.8)
    b.set(xlabel="Shear strain xy (%)", ylabel="Shear stress xy (GPa)")
    for (name, (strain, stress)), k in zip(pulls.items(), (0, 1)):
        c.plot(strain * 100, stress[:, k], label=name, lw=0.8)
    c.set(xlabel="Strain (%)", ylabel="Stress of graphene (GPa)")
    c.legend()
    for ax, label in zip((a, b, c), "abc"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/deformation", formats=("png",))
```

![铜沿 x 拉伸（侧面固定或自由）和在 xy 平面内剪切，以及石墨烯沿锯齿方向和扶手椅方向拉伸时的应力–应变曲线](images/deformation.png)

*应力随应变的变化。a：铜沿 x 拉伸，侧面固定（单轴应变）或自由（单轴应力）。b：铜在 xy 平面内剪切。c：石墨烯沿锯齿方向和扶手椅方向拉伸，厚度取 3.35 Å。*

**单轴应变（a）。** 在最初 1 % 的应变内，沿 x 的应力按每单位应变 134 GPa 上升。这个势函数在 300 K 的弹性常数 C11 是 137 GPa，算法见[用分子动力学计算弹性常数](../properties/md-elastic.md)。0 K 时它是 169 GPa，可见用这个势函数时，原子的振动让铜软化了五分之一。应变增大后，应力上升得慢一些，20 % 时是 15 GPa。

**单轴应力（a）。** 恒压器让侧面收缩之后，应力在最初 2 % 内按每单位应变 45 GPa 上升，而 300 K 时沿 [100] 的杨氏模量是 46.5 GPa。应变为 14.6 % 时，应力达到 8.2 GPa，晶体屈服。恒压器稳定下来之前，沿 y 和 z 的应力在零附近振荡。

**剪切（b）。** 剪应力按每单位应变 54 GPa 上升，与 300 K 时的 C44 = 55 GPa 接近。应变为 17 % 时，剪应力达到 9.3 GPa，晶体屈服。

**石墨烯（c）。** 应变在 15 % 以内时，两个方向的曲线一致，因为六方薄片在面内各个方向的弹性响应相同；应变更大时，两条曲线分开。沿扶手椅方向，薄片在 125 GPa、21.1 % 时断裂；沿锯齿方向，在 125 GPa、22.2 % 时断裂。断裂之后，应力在零附近振荡。实验中用针尖压悬空的薄片，测得杨氏模量为 1.0 TPa，强度为 130 ± 10 GPa（[Lee 等 2008](../reference/references.md#lee2008)）。

用 8 核时，铜的模拟约需 2 分钟，石墨烯的约需 3.5 分钟。每 ps 2 %，也就是每秒 2 × 10¹⁰，是分子动力学中常见的应变率，但比实验室里的试验快几十亿倍。曲线的弹性部分与应变率无关，晶体屈服时的应力则与它有关。

## 参数 { #parameters }

`Deform(*, xx=0.0, yy=0.0, zz=0.0, yz=0.0, xz=0.0, xy=0.0, kind="engineering")` 通过 `controls` 传给 `run` 或 `iterate`，可以单独使用，也可以与其他控制项一起放在列表里。

| 参数 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `xx`、`yy`、`zz` | float64 | 0.0 | 1/ps | 盒子沿 x、y、z 的长度的应变率。正值拉伸盒子，负值压缩盒子；为 0 时，这个控制项不改变该长度 |
| `yz`、`xz`、`xy` | float64 | 0.0 | 1/ps | 剪切应变率。每 ps 内，倾斜量 yz 和 xz 的增量是应变率乘以模拟开始时沿 z 的长度，xy 的增量是应变率乘以沿 y 的长度 |
| `kind` | str | `"engineering"` | | 长度怎样变化。`"engineering"` 时，每 ps 的增量是应变率乘以模拟开始时的长度，速度恒定；`"true"` 时，增量是应变率乘以当前长度，按指数变化 |

## 怎样起作用 { #how-it-acts }

- 每一步结束时，盒子的长度和倾斜量按应变率更新，长度以盒子的中点为中心变化。原子随盒子一起移动，以盒子矢量为单位的坐标不变。这个控制项不直接改变原子的速度，盒子的运动只通过力影响速度。
- 由 [`Hold`](controls.md) 固定的原子同样随盒子移动。沿 x、y、z 都固定的原子严格按应变移动，不振动：例如，在面内拉伸盒子时固定薄膜底部的几层，它们就相当于一块受应变的刚性衬底。只沿某些轴固定的原子，沿这些轴没有自己的速度，但仍会被盒子带着移动。
- 应变率只在传入它的那段模拟中起作用。下一段模拟从变形后的盒子开始，如果没有 `Deform`，盒子就保持这个形状。
- 恒压器，也就是设了 `barostat="iso"` 或 `"aniso"` 的 `"npt"` 或 `"nph"`，控制变形没有涉及的那些长度方向上的压强。例如沿 x 拉伸时，`"iso"` 让 y 和 z 一起变化，`"aniso"` 则分别控制它们。
- 在 LAMMPS 中，`Deform` 对应 `fix deform 1`，使用 `erate` 或 `trate`、`remap x` 和 `flip no`，恒压器作用在其余的长度上。得到的模拟与 MDAPY 逐步一致。

## 错误 { #errors }

如果应变率不是有限的数或者全为零，或者 `kind` 不是 `"engineering"` 或 `"true"`，`Deform` 会抛出 `InvalidParameter`。

`run` 和 `iterate` 在下面几种情况会抛出该异常：

- 一段模拟用了两个 `Deform`；
- 用 [`Move`](controls.md) 移动原子，或者同时用了 [`Wall`](walls.md)、[`Indenter`](indentation.md)、[`AdaptiveTimestep`](adaptive-timestep.md)、[`TwoTemperature`](two-temperature.md)、[`Deposit`](deposition.md) 或热场；
- `kind="true"` 时给倾斜量设了应变率；
- 要改变的长度不是周期的，或者要改变的倾斜量跨过不是周期的方向（yz 和 xz 跨过 z，xy 跨过 y）；
- 盒子的第一个矢量不沿 x，或者第二个不在 xy 平面内；
- 用了恒压器，而它不是 `"iso"` 或 `"aniso"`，或者盒子被剪切、三个长度都在变形、体系是二维薄片。

<!-- translated from 78918b37fd5a -->
