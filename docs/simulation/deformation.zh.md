# 变形

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md) · [LAMMPS](in-lammps.md)，对应 `fix deform`</p>

`Deform` 是[分子动力学](running.md)运行的一个[控制项](controls.md)，以恒定速率拉伸、压缩或剪切盒子，原子随之移动：即拉伸、压缩或剪切试验的加载。

300 K 的铜沿 x 以每 ps 为其长度 2 % 的速率拉伸到 20 %，一次固定侧面（单轴应变），一次侧面在零应力下自由（y 和 z 上加恒压器，单轴应力），并以同样速率在 xy 面内剪切：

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

石墨烯薄片沿 x（其六元环的锯齿方向）和沿 y（扶手椅方向）拉伸，另一方向固定，同样速率拉到 30 %，使用石墨烯多晶示例的[碳 NEP 模型](../examples/graphene-polycrystal.md#the-boundaries-settle)：把 [`nep.txt`](../examples/carbon/nep.txt) 下载到工作目录。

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

应变是速率乘以自运行开始以来的时间：每个长度每 ps 的增量为速率乘以其起始长度，倾斜量 xy 每 ps 的增量为速率乘以沿 y 的长度。`thermo` 的 `stress` 按 xx、yy、zz、yz、xz、xy 排列，拉伸为正；薄片的应力是对其盒子体积取的，[同 LAMMPS](../properties/sheets.md#molecular-dynamics)。每个点是某一步的应力，铜每 10 步、石墨烯每 20 步一个：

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

![铜沿 x 拉伸（侧面固定或自由）和在 xy 面内剪切，以及石墨烯沿锯齿和扶手椅方向拉伸的应力-应变曲线](images/deformation.png)

*a：固定侧面时，沿 x 的应力在最初百分之一应变内每单位应变上升 134 GPa，而该势函数在 300 K 下由[分子动力学计算弹性常数](../properties/md-elastic.md)得到 C11 = 137 GPa（0 K 时为 169 GPa：原子振动使该势函数的铜软化五分之一），随应变增大上升得更慢，20 % 时为 15 GPa。侧面自由时，一旦恒压器让侧面收缩，应力在最初 2 % 内每单位应变上升 45 GPa，对应 300 K 下沿 [100] 的杨氏模量 46.5 GPa，在 14.6 % 时达到 8.2 GPa，晶体失效；沿 y 和 z 的应力在恒压器起作用时在零附近摆动。b：剪应力每单位应变上升 54 GPa，300 K 下 C44 = 55 GPa，在 17 % 时达到 9.3 GPa，晶体失效。c：石墨烯沿两个方向拉伸：15 % 以内两条曲线重合，因为六方薄片的弹性响应在面内各方向相同，应变更大时分开。按 3.35 Å 厚度计，薄片沿扶手椅方向在 125 GPa、21.1 % 处断裂，沿锯齿方向在 125 GPa、22.2 % 处断裂，之后应力在零附近振荡。用针尖压悬空薄片得到杨氏模量 1.0 TPa、强度 130 ± 10 GPa（[Lee et al. 2008](../reference/references.md#lee2008)）。*

铜的运行在 8 个核上约需 2 分钟，石墨烯约 3.5 分钟。速率为每 ps 长度的 2 %（即每秒 2 × 10¹⁰），是分子动力学的量级，比实验室试验快数十亿倍：曲线的弹性部分与速率无关，晶体失效处的应力则与之有关。

## 参数 { #parameters }

`Deform(*, xx=0.0, yy=0.0, zz=0.0, yz=0.0, xz=0.0, xy=0.0, kind="engineering")`，通过 `controls` 传给 `run` 或 `iterate`，可单独或与其他控制项一起使用。

| 参数 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `xx`、`yy`、`zz` | float64 | 0.0 | 1/ps | 盒子沿 x、y、z 长度的应变率，正值拉伸，负值压缩；0 保持长度不变 |
| `yz`、`xz`、`xy` | float64 | 0.0 | 1/ps | 剪切应变率：倾斜量 yz 每 ps 的增量为速率乘以运行开始时沿 z 的长度，xz 相同，xy 为速率乘以沿 y 的长度 |
| `kind` | str | `"engineering"` | | 长度的变化方式：`"engineering"`，每个长度每 ps 的增量为速率乘以起始长度，匀速变化；`"true"`，增量为速率乘以当前长度，按指数变化 |

## 如何起作用 { #how-it-acts }

- 每一步结束时盒子取速率给出的长度和倾斜量（长度关于盒子中心对称变化），原子随之移动：它们在盒子中的相对位置不变，即相对于盒子矢量的分数坐标不变。速度保持不变；盒子的运动通过力传给它们。
- 速率只在给出它的运行中有效；下一次运行从当前盒子开始，不带 `Deform` 的运行保持盒子不变。
- 恒压器（`"npt"` 或 `"nph"`，`barostat="iso"` 或 `"aniso"`）保持变形未控制的长度的压强：沿 x 拉伸时，`"iso"` 一起控制 y 和 z，`"aniso"` 分别控制。
- 在 LAMMPS 中它是带 `erate` 或 `trate`、`remap x` 和 `flip no` 的 `fix deform 1`，恒压器作用于其余长度：运行与 MDAPY 逐步一致。在 [GPU](gpu.md) 上盒子像 CPU 上一样变化。

## 错误 { #errors }

当速率非有限、全为零，或 `kind` 不是 `"engineering"` 或 `"true"` 时，`Deform` 抛出 `InvalidParameter`。在以下情况下 `run` 和 `iterate` 抛出该异常：一次运行中有两个 `Deform`；`Deform` 与固定或移动原子并用；倾斜量使用 true 速率；对非周期长度给速率，或倾斜跨非周期方向（yz 和 xz 跨 z，xy 跨 y）；盒子第一个矢量不沿 x、第二个不在 xy 平面内；以及带恒压器时，恒压器不是 `"iso"` 或 `"aniso"`、有剪切、三个长度都在变形，或是薄片。

<!-- translated from 31542c70700b -->
