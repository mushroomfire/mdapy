# 压痕

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md) · [LAMMPS](in-lammps.md)，对应 `fix indent`</p>

`Indenter` 是[分子动力学](running.md)运行的一个[控制项](controls.md)，即虚拟压头，同 LAMMPS 的 `fix indent`：球、圆柱或平面一侧的区域，用力 $K d^2$ 把其内部的原子推出，$d$ 为进入的深度。以恒定速度压入晶体就形成压痕；原子对它的作用力就是载荷。

在 [GPU](gpu.md) 上把一个 4 nm 的球以 50 m/s 压入厚 36 nm 的铜薄膜：

<!-- skip-test -->
```python
import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Hold, Indenter

copper = EAM.zhou(["Cu"], device="cuda")
film = build_crystal("fcc", 3.615, elements="Cu", repeat=(80, 80, 100))  # 2560000 个原子
with MolecularDynamics(film, copper, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(5000, ensemble="npt", temperature=300, pressure=0.0, barostat="aniso")
    warm = md.system

# 沿 z 开放：顶面为自由表面，底部 5 Å 固定
box = mdapy.Box(warm.box.matrix, origin=warm.box.origin, pbc=(True, True, False))
warm = warm.with_box(box)
z = warm["positions.z"]
surface, bottom = float(z.max()), z < z.min() + 5.0
radius = 40.0
middle = warm.box.matrix[0, 0] / 2
tip = Indenter(
    center=(middle, middle, surface + radius + 2.0),
    radius=radius,
    velocity=(0.0, 0.0, -0.5),  # Å/ps，即 50 m/s
    name="tip",
)
with MolecularDynamics(warm, copper, timestep=0.002) as md:
    md.run(
        22000, ensemble="nvt", temperature=300, thermo=100, controls=[tip, Hold(bottom)]
    )
    thermo, deepest = md.thermo, md.system
```

载荷随表面以下深度的变化（压头在 4 ps 后到达表面），并用前 5 Å 拟合弹性接触的 Hertz 曲线 $P = \tfrac{4}{3} E^* R^{1/2} h^{3/2}$：

<!-- skip-test -->
```python
import numpy as np

from mdapy import units
from mdapy.visualization import plot

nN = units.ELEMENTARY_CHARGE * 1e19  # 1 eV/Å 对应的 nN
depth = 0.5 * thermo["time"].to_numpy() - 2.0  # Å
load = np.stack(thermo["tip_force"].to_numpy())[:, 2] * nN
early = (depth > 0) & (depth <= 5.0)
hertz = (load[early] * depth[early] ** 1.5).sum() / (depth[early] ** 3).sum()
modulus = 0.75 * hertz / np.sqrt(radius) * 100.0  # GPa，1 nN/Å² = 100 GPa
h = np.linspace(0.0, depth.max(), 200)
with plot.style():
    fig, ax = plot.figure("single", 70)
    ax.plot(depth, load, label="MDAPY")
    ax.plot(
        h, hertz * h**1.5, ls="--", color="0.5", label=f"Hertz, E* = {modulus:.0f} GPa"
    )
    ax.set(xlabel="Depth (Å)", ylabel="Load (nN)", xlim=(0, None), ylim=(0, None))
    ax.legend()
    plot.save(fig, "images/indentation-load", formats=("png",))
```

![压入铜的 4 nm 球的载荷随深度的变化及 Hertz 曲线](images/indentation-load.png)

*载荷沿 Hertz 弹性接触曲线变化（约化模量 84 GPa），直到约 8 Å；之后晶体在压头下屈服，载荷增长变慢，随着位错形核并滑移离开，载荷不时回落 20 到 30 nN，在 20 Å 处达到 310 nN。该运行在一块 V100 上用时 8 分钟。*

压入最深时的薄膜：[共近邻分析](../analysis/cna.md)认定不是 fcc 的原子（顶表面的除外），以及[位错分析](../analysis/dislocations.md)得到的位错线：

<!-- skip-test -->
```python
import numpy as np

from mdapy.analysis import DislocationAnalysis
from mdapy.identify import CommonNeighborAnalysis
from mdapy.visualization import render, write_png

structures = CommonNeighborAnalysis().compute(deepest)
dislocations = DislocationAnalysis("fcc").compute(deepest)
below = deepest["positions.z"] < surface - 3.0  # 顶表面以外的全部
kinds = {"1/2<110>": "perfect", "1/6<112>": "Shockley", "1/6<110>": "stair-rod",
         "1/3<100>": "Hirth", "1/3<111>": "Frank"}  # fmt: skip
palette = DislocationAnalysis.FAMILY_COLORS["fcc"]
families = sorted({line.family for line in dislocations.lines})
view = (0.6, -1.0, -0.12)
# 两张图用同一取景
middle = deepest.box.origin + deepest.box.matrix.sum(axis=0) / 2
pictures = [
    render(
        deepest,
        atoms=(structures.structure != structures.names.index("fcc")) & below,
        color=structures,
        view=view,
        focus=middle,
        span=490.0,
        width=900,
        height=640,
        legend=True,
    ),
    render(
        deepest,
        atoms=[],  # 只画位错线
        dislocations=dislocations,
        dislocation_radius=1.0,
        view=view,
        focus=middle,
        span=490.0,
        width=900,
        height=640,
        legend={f"{kinds.get(f, '')} {f}".strip(): palette[f] for f in families},
    ),
]
write_png("images/indentation-defects.png", np.hstack(pictures))
```

![压入铜 2 nm 的球下方的层错和位错线](images/indentation-defects.png)

*左：压痕下方，接触区原子为白色；层错位于四个 {111} 面上，各为两层 hcp 原子，从压头向外延伸，以不全位错为界：20 Å 时约有 9300 个 hcp 原子。其中一些位错环沿 ⟨110⟩ 滑移离开，最深的到达薄膜一半处，下半部分仍为 fcc。散布在薄膜中的原子是因 300 K 的振动暂时脱离 fcc 的。右：位错线按其 Burgers 矢量族着色：共 481 nm，其中 426 nm 是层错边缘的 Shockley 不全位错（琥珀色），两个 {111} 面上的层错相交处有压杆位错（品红色）和 Hirth 锁（绿色），它们使滑移离开的位错环闭合。*

## 参数 { #parameters }

`Indenter(shape="sphere", *, center=None, radius=None, axis=None, position=None, side=None, stiffness=10.0, velocity=None, name=None)`，通过 `controls` 传给 `run` 或 `iterate`。

| 参数 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `shape` | str | `"sphere"` | | `"sphere"`、沿 `axis` 的 `"cylinder"`，或垂直于 `axis` 的 `"plane"` |
| `center` | (3,) float64 | | Å | 运行开始时球心，或圆柱轴线上的一点 |
| `radius` | float64 | | Å | 球或圆柱的半径，不能为负 |
| `axis` | str | `None` | | `"x"`、`"y"` 或 `"z"`：圆柱的轴，或平面所垂直的轴 |
| `position` | float64 | | Å | 运行开始时平面沿其轴的坐标 |
| `side` | str | 球或圆柱为 `"out"` | | `"out"` 把原子推出其外，`"in"` 把原子留在内部；对平面为 `"low"` 或 `"high"`，即它占据的一侧 |
| `stiffness` | float64 | 10.0 | eV/Å³ | $K$，不能为负 |
| `velocity` | (3,) float64，平面为 float64 | `None`，静止 | Å/ps | 中心的速度，或平面沿其轴的速度 |
| `name` | str | `None` | | 记录 `<name>_force`（(3,) float64，eV/Å），即原子对压头的力，以及 `<name>_energy`（eV） |

## 如何起作用 { #how-it-acts }

- 在势函数的力之后，离球心（或圆柱轴线）距离为 $r$、且 $r < R$ 的每个原子沿 $r$ 向外受力 $K (R - r)^2$，压头受等大反向力；其能量为 $K (R - r)^3 / 3$。`side="in"` 时，外部原子 $r > R$ 受向内的力 $K (r - R)^2$。越过平面 $d$ 的原子受到把它推回平面另一侧的力 $K d^2$。
- 距离取最近周期镜像的距离，同 LAMMPS。压头的能量不计入势能，其力不计入应力。
- 运动的压头在运行开始时从给定处开始；接续上一次运行的运行需要给出它到达的位置。固定原子保持固定，压头对它们的力与其他力一起去除。
- 由原子构成的刚性压头（例如从金刚石切出的针尖）是由 [`Move`](controls.md) 移动的原子组；作用在它上的力以 `Move` 的名称记录。
- 在 LAMMPS 中它是带 `units box` 的 `fix indent`，运动坐标是以运行步数为自变量的 equal-style 变量；运行与 MDAPY 逐步一致。在 [GPU](gpu.md) 上压头像 CPU 上一样在设备上起作用。

## 错误 { #errors }

当形状不是 `"sphere"`、`"cylinder"` 或 `"plane"`，刚度或半径为负，以及某形状的参数给了另一形状或缺失时，`Indenter` 抛出 `InvalidParameter`：球或圆柱没有中心或半径、给了位置，或 side 不是 `"out"` 或 `"in"`；圆柱或平面没有轴；平面没有有限的位置、没有 `"low"` 或 `"high"` 的 side、给了中心或半径，或速度不是一个数。两个控制项同名、压头与 [`Deform`](deformation.md) 并用、运动压头与 [`AdaptiveTimestep`](adaptive-timestep.md) 并用、盒子第一个矢量不沿 x 或第二个不在 xy 平面内，以及平面所垂直的轴上盒子是周期的，`run` 和 `iterate` 抛出该异常。

<!-- translated from 28e311b18786 -->
