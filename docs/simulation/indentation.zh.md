# 压痕

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md) · [LAMMPS](in-lammps.md)，对应 `fix indent`</p>

要把压头压进晶体并记录载荷，用 `Indenter`。它是[分子动力学](running.md)的[控制项](controls.md)，与 LAMMPS 的 `fix indent` 一样是虚拟的压头：一个球、一个圆柱，或平面一侧的整个区域。进入压头的原子会被推出去，力的大小是 $K d^2$，其中 $d$ 是原子进入压头的深度。让压头以恒定的速度压进晶体，原子对压头的力就是载荷。

下面的例子在 [GPU](gpu.md) 上把半径 4 nm 的球以 50 m/s 压进 36 nm 厚的铜薄膜：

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

4 ps 后，压头到达表面。画出载荷随压入表面以下深度的变化，以及弹性接触的 Hertz 曲线 $P = \tfrac{4}{3} E^* R^{1/2} h^{3/2}$，后者用最初 5 Å 的数据拟合：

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

![4 nm 的球压进铜时载荷随深度的变化，以及 Hertz 曲线](images/indentation-load.png)

*球上的载荷随深度的变化，以及拟合的 Hertz 曲线。到约 8 Å 为止，载荷符合弹性接触，约化模量是 84 GPa。之后晶体在压头下屈服，载荷增长变慢，20 Å 时达到 310 nN。其间位错形核并滑移离开时，载荷会下降 20 到 30 nN。*

这段模拟在一块 V100 上用了 8 分钟。

下面用两张图显示压得最深时的薄膜。第一张是按[共近邻分析](../analysis/cna.md)不属于 fcc 的原子，去掉了上表面的原子。第二张是[位错分析](../analysis/dislocations.md)得到的位错线：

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

![把球压进铜 2 nm 后，球下方的层错和位错线](images/indentation-defects.png)

*左：深度为 20 Å 时，压头下方不属于 fcc 的原子。右：位错线，颜色表示它们的 Burgers 矢量属于哪一族。*

**层错（左）。** 接触处的原子是白色的。层错从压头出发，沿四个 {111} 面延伸，每个层错是两层 hcp 原子，边界是不全位错。hcp 原子约有 9300 个。一些由层错组成的环沿 ⟨110⟩ 滑移离开，最深的到了薄膜厚度的一半。薄膜的下半部分仍是 fcc。散布在薄膜各处的原子，只是因为 300 K 的振动而一时没有被认作 fcc。

**位错（右）。** 位错线总长 481 nm，其中 426 nm 是层错边缘的 Shockley 不全位错（琥珀色）。两个 {111} 面上的层错相交的地方，有压杆位错（品红色）和 Hirth 锁（绿色），滑移离开的环就是由它们闭合的。

## 参数 { #parameters }

`Indenter(shape="sphere", *, center=None, radius=None, axis=None, position=None, side=None, stiffness=10.0, velocity=None, name=None)` 通过 `controls` 传给 `run` 或 `iterate`。

| 参数 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `shape` | str | `"sphere"` | | `"sphere"`、沿 `axis` 的 `"cylinder"`，或垂直于 `axis` 的 `"plane"` |
| `center` | (3,) float64 | | Å | 模拟开始时的球心，或圆柱轴线上的一点 |
| `radius` | float64 | | Å | 球或圆柱的半径，不能为负 |
| `axis` | str | `None` | | `"x"`、`"y"` 或 `"z"`：圆柱的轴，或与平面垂直的轴。球没有这个参数 |
| `position` | float64 | | Å | 模拟开始时平面沿这个轴的坐标 |
| `side` | str | 球和圆柱为 `"out"` | | 对球和圆柱，`"out"` 把原子推到外面，`"in"` 让原子留在里面。对平面，`"low"` 或 `"high"` 是它占据的一侧，没有默认值 |
| `stiffness` | float64 | 10.0 | eV/Å³ | 常数 $K$，不能为负 |
| `velocity` | (3,) float64，平面为 float64 | `None`，静止 | Å/ps | 中心的速度，或平面沿其轴的速度 |
| `name` | str | `None` | | 设了名称时，`thermo` 记录 `<name>_force`，即原子对压头的力（(3,) float64，eV/Å），以及 `<name>_energy`（eV） |

## 怎样起作用 { #how-it-acts }

- **力。** MDAPY 在势函数的力之后加上压头的力。原子到球心或圆柱轴线的距离为 $r < R$ 时，受到沿 $r$ 向外的力 $K (R - r)^2$，压头受到相反的力，能量是 $K (R - r)^3 / 3$。`side="in"` 时，在外面即 $r > R$ 的原子受到 $K (r - R)^2$ 的力，被推回里面。越过平面距离 $d$ 的原子受到 $K d^2$ 的力，被推回平面的另一侧。
- **周期镜像。** 距离按最近的周期镜像计算，与 LAMMPS 相同。
- **记录什么。** 压头的能量不计入势能，它的力也不计入应力。
- **几段模拟。** 每段模拟开始时，移动的压头都从你给的位置出发。如果要接着上一段模拟继续，请传入压头已经到达的位置。
- **固定的原子**保持固定，压头对它们的力与其他力一样会被去掉。
- **由原子组成的压头**，例如从金刚石切出的刚性针尖，是由 [`Move`](controls.md) 移动的一组原子。它受的力按 `Move` 的名称记录。
- **在 LAMMPS 中**，压头对应设了 `units box` 的 `fix indent`，移动的坐标是随模拟步数变化的 equal 型变量。得到的模拟与 MDAPY 逐步一致。

## 错误 { #errors }

如果形状不是 `"sphere"`、`"cylinder"` 或 `"plane"`，刚度或半径为负，缺少参数，或者给了属于其他形状的参数，`Indenter` 会抛出 `InvalidParameter`：

| 形状 | 需要 | 不接受 |
|---|---|---|
| 球 | 中心和半径 | 轴、位置，以及 `"out"` 和 `"in"` 以外的侧 |
| 圆柱 | 中心、半径和轴 | 位置，以及 `"out"` 和 `"in"` 以外的侧 |
| 平面 | 轴、有限的位置，以及侧 `"low"` 或 `"high"` | 中心、半径，以及不是单个数的速度 |

`run` 和 `iterate` 在下面几种情况会抛出该异常：

- 两个控制项同名；
- 压头与 [`Deform`](deformation.md) 一起使用，或者移动的压头与 [`AdaptiveTimestep`](adaptive-timestep.md) 一起使用；
- 盒子的第一个矢量不沿 x，或者第二个不在 xy 平面内；
- 盒子沿平面的轴是周期的。

<!-- translated from 5a4948a99243 -->
