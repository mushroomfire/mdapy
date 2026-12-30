# 振动与磁结构 { #vibrations-and-magnetic-structures }

单看频率，不知道是哪些原子在动，也不知道朝哪个方向动。单看一列磁矩，也看不出它们排成了什么磁序。这一页用 MDAPY 的[图片](rendering.md)、[视频](movies.md)和[绘图](plots.md)把这两样都画出来。振动就是 [`phonons`](../../properties/phonons.md) 的模式。磁矩可以来自任何计算或模拟，也可以由公式写出。

## 振动的方向 { #the-direction-of-a-vibration }

`displace` 返回原子沿一个模式位移后的超胞。其中的 `displacement` 列是每个原子偏离原位的位移，`render` 可以把这一列画成箭头。把位移取得很小，把箭头放得很长，图中的原子看上去就都在原位。下面的例子画出铜里的一个横波和一个纵波，波长都是八个晶胞：

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.phonons import phonons
from mdapy.simulation import minimize
from mdapy.visualization import render, write_png

eam = EAM.zhou(["Cu"])
copper = minimize(
    build_crystal("fcc", 3.615, elements="Cu"), eam, cell="isotropic"
).system
a = copper.box.matrix[0, 0]  # Å
vibrations = phonons(copper, eam)

q = [1 / 8, 0, 0]  # 沿 x 的波，每八个晶胞重复一次
vibrations.frequencies(q)[:3]  # THz: 1.0, 1.0, 1.5
arrows = dict(vectors="displacement", vector_radius=0.15, vector_color="#015ba6")
pictures = []
for mode in (0, 2):
    wave = vibrations.displace(q, mode, 0.05, supercell=(8, 2, 1))  # 0.05 Å
    pictures.append(
        render(
            wave,
            atoms=wave["positions.z"] < 1,  # 一层
            radius=0.5,
            vector_scale=30,
            **arrows,
            view="top",
            box=False,
            focus=(3.75 * a, 0.75 * a, 0),
            span=2.4 * a,
            width=1000,
            height=280,
        )
    )
write_png("images/mode-arrows.png", np.vstack(pictures))
```

![一层铜原子中的横波和纵波](images/mode-arrows.png)

*一层铜原子在两个波中的位移，波都沿 x，即向右。上面是横波，原子垂直于波的方向运动。下面是纵波，原子沿波的方向运动，所以有的地方原子靠得更近，有的地方离得更远。*

箭头表示某一时刻的原子。换一个 `phase`，`displace` 就返回振动的另一个时刻。

## 波的视频 { #a-movie-of-a-wave }

`phase` 变化 2π，原子就经历一个振动周期。所以，只含一个周期的视频在循环播放时看不出接缝。下面的例子展示沿铜表面传播的波。那里的原子不走直线，而是走椭圆，`lines` 用各帧中的位置把椭圆画出来：

```python
from mdapy.build import add_vacuum

slab = add_vacuum(build_crystal("fcc", a, elements="Cu", repeat=(1, 1, 7)), 12.0)
slab = minimize(slab, eam, max_force=1e-5).system
surface = phonons(slab, eam, supercell=(4, 4, 1))

count = 20  # 帧数
frames = [
    surface.displace(
        [1 / 4, 0, 0], 0, 0.6, phase=-2 * np.pi * k / count, supercell=(4, 1, 1)
    )
    for k in range(count)
]
paths = np.stack([frame["positions"] for frame in [*frames, frames[0]]], axis=1)
top = slab["positions.z"].max()
upper = np.tile(slab["positions.z"] > top - 1.7 * a, 4)  # 每个晶胞中的四层
pictures = [
    render(
        frame,
        atoms=upper,
        radius=0.42,
        lines=paths[upper],
        line_radius=0.05,
        line_color="#015ba6",
        view="front",
        box=False,
        focus=(1.75 * a, 0, top - 0.75 * a),
        span=2.2 * a,
        width=560,
        height=286,
    )
    for frame in frames
]
```

<!-- skip-test -->
```python
from mdapy.visualization import write_movie

write_movie("images/surface-wave.gif", pictures, fps=20)
```

![波向右传播时，铜表面下的原子沿椭圆运动](images/surface-wave.gif)

*沿铜的 (001) 表面向右传播的波，以及最上面四层原子的路径。表面的原子沿椭圆逆时针运动，所以在最高处，它们的运动方向与波相反，这和 Rayleigh 波一样。第二层的原子上下运动，第三层的原子则沿相反的方向转。*

**波的方向。** 像例子中那样让 `phase` 从 0 减小到 −2π，波就沿 **q** 传播；让它增大，波就逆着 **q** 传播。

**GIF 还是 MP4。** `write_movie` 按文件名选择格式。GIF 在网页和幻灯片里会自动循环播放。视频较长时，MP4 要小得多。

## 按运动方式给声子谱着色 { #bands-colored-by-what-moves }

使用 `parts=True` 时，`band_structure` 还会算出[每个模式中是什么在动](../../properties/phonons.md#mode-parts)，`plot.band_structure` 可以据此给声子谱着色。下面的例子把有序合金 Cu<sub>3</sub>Au 的声子谱画了两遍：

```python
from mdapy.visualization import plot

alloys = EAM.zhou(["Cu", "Au"])
ordered = build_crystal("l1_2", 3.75, elements=["Cu", "Au"])  # Cu3Au
ordered = minimize(ordered, alloys, cell="isotropic").system
bands = phonons(ordered, alloys).band_structure("sc", parts=True)

with plot.style():
    fig, (left, right) = plot.figure("double", 60, ncols=2)
    plot.band_structure(bands, ax=left, color_by="Au")
    plot.band_structure(bands, ax=right, color_by="longitudinal")
    plot.panel_label(left, "a")
    plot.panel_label(right, "b")
    plot.save(fig, "images/bands-by-parts", formats=("png",))
```

![有序铜金合金的声子谱，分别按金的占比和纵向占比着色](images/bands-by-parts.png)

*Cu<sub>3</sub>Au 的声子谱。a：颜色表示金原子在模式动能中的占比。重的金原子主要在较低的分支中运动。4 THz 以上，大部分动能在铜原子上。b：颜色表示纵向占比，原子沿波矢运动时为 1，垂直于波矢运动时为 0。从 Γ 到 X、M 和 R，都有三个分支从零频率出发，其中最陡的一个是纵波。*

## 局域模 { #localized-modes }

在完美晶体中，每个模式都遍及所有晶胞。在缺陷周围或玻璃中，有些模式只让少数原子运动，用参与率（participation ratio）就能把它们找出来。晶胞中所有原子在模式中的占比都相同时，参与率为 1；n 个原子中只有一个运动时，参与率为 1/n。对这样的大晶胞，只看 Γ 处的模式就够了。

下面的例子在铜里多放一个原子。它与另一个原子共用一个格点，两者组成一个哑铃：

```python
from mdapy.build import add_interstitials, add_vacancies

crystal = build_crystal("fcc", a, elements="Cu", repeat=(4, 4, 4))
site = np.full(3, 2 * a)
shared = int(np.argmin(np.linalg.norm(crystal["positions"] - site, axis=1)))
dumbbell = add_interstitials(
    add_vacancies(crystal, atoms=[shared]),
    "Cu",
    positions=[site - [0, 0, 1.1], site + [0, 0, 1.1]],
)
dumbbell = minimize(dumbbell, eam, max_force=1e-6).system  # 257 个原子

gamma = [0, 0, 0]
local = phonons(dumbbell, eam, supercell=1)
parts = local.mode_parts(gamma)
ratio = parts.participation_ratio
chosen = [int(np.argmin(ratio)), 3]  # 最局域的模式、最低的模式

near = np.linalg.norm(dumbbell["positions"] - site, axis=1) < 4.5  # Å
pictures = []
for mode in chosen:
    moved = local.displace(gamma, mode, 0.05, phase=np.pi)
    pictures.append(
        render(
            moved,
            atoms=near,
            color=np.linalg.norm(moved["displacement"], axis=1),
            colormap="coolwarm",
            value_range=(-0.05, 0.05),  # 静止的原子为白色
            radius=0.45,
            vector_scale=36,
            **arrows,
            view=(0.25, 1, -0.2),
            box=False,
            width=600,
            height=600,
        )
    )

with plot.style():
    fig, axes = plot.figure("double", 58, ncols=3)
    axes[0].plot(parts.frequencies, ratio, ".", ms=3)
    axes[0].plot(parts.frequencies[chosen], ratio[chosen], "o", mfc="none", color="C3")
    axes[0].set(xlabel="frequency (THz)", ylabel="participation ratio", ylim=(0, 1.05))
    for ax, picture, label in zip(axes[1:], pictures, "bc"):
        ax.imshow(picture)
        ax.axis("off")
        plot.panel_label(ax, label, x=0.0)
    plot.panel_label(axes[0], "a")
    plot.save(fig, "images/localized-modes", formats=("png",))
```

![含一个额外原子的铜的各模式的参与率，以及其中两个模式里哑铃周围的原子](images/localized-modes.png)

*a：含一个哑铃的 257 个铜原子的各模式的参与率。两个圆圈标出 b 和 c 中的模式。b：在频率最高的模式（10.9 THz）中，哑铃的两个原子相对运动，只有大约三个原子参与。c：在零频率以上最低的模式（0.9 THz）中，哑铃作为一个整体沿自己的轴上下运动。*

0 THz 处参与率为 1 的三个模式是整个晶体的平移。用这个势函数算，完美铜晶体的最高频率是 8.5 THz，所以频率更高的模式无法离开哑铃传播出去。

## 磁结构 { #magnetic-structures }

`render` 把 `magmoms` 列中的磁矩画成箭头。磁矩是矢量，即 (N, 3) 时，箭头沿它的方向。磁矩是数值时，例如来自共线计算，箭头沿 +z 或 −z。使用 `vector_color="atom"` 时，箭头与它的原子同色，例如按磁矩的正负着色。下面的例子直接写出三种磁序：

```python
import mdapy as mp
from mdapy.properties.magnetism import spiral_supercell

iron = build_crystal("bcc", 2.87, elements="Fe", repeat=(3, 2, 3))
parallel = iron.with_columns(magmoms=np.full(len(iron), 2.2))  # μB
opposite = iron.with_columns(magmoms=np.tile([2.2, -2.2], len(iron) // 2))
lattice = mp.Box([[2.8, 0, 0], [-1.4, 1.4 * np.sqrt(3), 0], [0, 0, 8]])
triangle = mp.System([[0.0, 0, 0]], lattice, elements=["Mn"])
triangle = spiral_supercell(
    triangle.with_columns(magmoms=[[2.2, 0, 0]]),
    [1 / 3, 1 / 3, 0],
    supercell=[[6, 0, 0], [3, 6, 0], [0, 0, 1]],
)

moments = dict(
    vectors="magmoms",
    vector_radius=0.15,
    vector_alignment="center",
    vector_color="atom",
)
size = dict(radius=0.32, width=400, height=400)
side = dict(color="magmoms", colormap="coolwarm", value_range=(-2.2, 2.2))
pictures = [
    render(parallel, **moments, **side, **size, view=(-0.3, 1, -0.25)),
    render(opposite, **moments, **side, **size, view=(-0.3, 1, -0.25)),
    render(
        triangle,
        **moments,
        **size,
        color="magmoms.x",
        colormap="coolwarm",
        view="top",
        box=False,
    ),
]
write_png("images/magnetic-orders.png", np.hstack(pictures))
```

![铁磁体、反铁磁体和三角晶格的磁矩](images/magnetic-orders.png)

*三种磁序。左：铁磁体，所有磁矩都沿 z。中：反铁磁体，bcc 晶胞的两个原子磁矩相反，红色向上，蓝色向下。右：三角晶格上的磁矩，与近邻的磁矩成 120°，从上方看。*

[`DFT`](../../dft/magnetism.md) 计算得到的磁矩在 `last["magnetic_moments"]` 中，用 `system.with_columns(magmoms=dft.last["magnetic_moments"])` 加入体系后就能画图。在[自旋-晶格（spin-lattice）MD](../../simulation/spin-lattice.md) 中，各帧和 `md.system` 已经含有 `magmoms`。

### 自旋螺旋 { #spin-spirals }

在[自旋螺旋](../../dft/spin-spirals.md)中，磁矩从一个晶胞到下一个晶胞逐渐转动。DFT 只需要一个晶胞就能计算它，但画图需要整个波。`spiral_supercell` 重复晶胞并转动磁矩，所用的 **q** 和磁矩与 `DFT(spin_spiral=q)` 相同：

```python
atom = build_crystal("sc", 2.8, elements="Fe")
q = np.array([1 / 12, 0, 0])
camera = dict(view=(0, 1, -0.8), box=False, radius=0.32)
pictures = []
for moment in ([2.2, 0, 0], [1.2, 0, 1.85]):  # 平面的，以及向 z 倾斜的
    spiral = spiral_supercell(
        atom.with_columns(magmoms=[moment]), q, supercell=(12, 2, 1)
    )
    pictures.append(
        render(
            spiral,
            **moments,
            **camera,
            color="magmoms.x",
            focus=(5.5 * 2.8, 1.4, 0),
            span=6.5,
            width=1000,
            height=190,
        )
    )
write_png("images/spin-spirals.png", np.vstack(pictures))
```

![平面自旋螺旋和锥形自旋螺旋](images/spin-spirals.png)

*斜着从上方看的两排原子的磁矩。上面是平面螺旋，下面是锥形螺旋。波沿 x，即向右，磁矩每过十二个晶胞绕 z 转一整圈。颜色表示磁矩沿 x 的分量。*

### 自旋波 { #spin-waves }

在铁磁体的自旋波中，每个磁矩都倾斜同样的角度，绕共同的方向进动，并沿着波的方向依次滞后。每一时刻的磁矩都构成一个锥形螺旋，所以让 `spiral_supercell` 的 `phase` 逐渐增大，做成的视频就是自旋波：

```python
tilted = atom.with_columns(magmoms=[[1.1, 0, 1.9]])
count = 24  # 帧数
frames = [
    spiral_supercell(tilted, -q, phase=2 * np.pi * k / count, supercell=(12, 2, 1))
    for k in range(count)
]
tips = np.stack(
    [frame["positions"] + 0.5 * frame["magmoms"] for frame in [*frames, frames[0]]],
    axis=1,
)
pictures = [
    render(
        frame,
        **moments,
        **camera,
        color="magmoms.x",
        value_range=(-1.1, 1.1),
        lines=tips,
        line_radius=0.03,
        focus=(5.5 * 2.8, 1.4, 0.2),
        span=6.5,
        width=800,
        height=152,
    )
    for frame in frames
]
```

<!-- skip-test -->
```python
write_movie("images/spin-wave.gif", pictures, fps=20)
```

![自旋波向右传播时，磁矩绕 z 进动](images/spin-wave.gif)

*自旋波在磁矩沿 z 的铁磁体中向右传播。磁矩的尖端沿灰色的圆运动，从上方看是逆时针方向，每个磁矩都比它左边的近邻稍晚一点。*

**方向和快慢。** 指向 +z 的磁矩绕 +z 逆时针进动，所以 `phase` 随时间增大。这时，**q** 的锥形螺旋对应的波逆着 **q** 传播。要让波沿 **q** 传播，就像例子中那样取 −**q**。一个周期的时间是 h/E，其中 E 是自旋波的能量，例如 [`Exchange.magnons`](../../dft/exchange.md#results) 的结果。E 以 meV 为单位时，周期为 4.136/E ps。

**没有的功能。** `Exchange` 描述的是晶胞中只有一个磁性原子的铁磁体，其中所有磁矩的倾斜角都相同。如果有多个磁性原子，各原子的倾斜角和相位就不同，MDAPY 不计算它们。`spiral_supercell` 的晶胞可以含任意多个原子，所以你可以给出由其他计算得到的磁矩。

## 参数 { #parameters }

`spiral_supercell(system, q, *, phase=0.0, supercell=None)` 返回一个 `System`，其中是螺旋的磁矩：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 原点处的晶胞，`magmoms` 列是矢量形式的磁矩，(N, 3) |
| `q` | (3,) float64 | | | 波矢，以晶胞的倒格矢为单位 |
| `phase` | float64 | 0.0 | rad | 所有磁矩再绕 z 多转的角度 |
| `supercell` | int32、(3,) int32 或 (3, 3) int32 | `None` | | 晶胞沿各矢量重复的次数，或整数矩阵。超胞必须含整数个波。默认情况下，MDAPY 沿每个矢量取满足这一条件的最少重复次数，至多 24 |

格矢 **R** 处的晶胞，其磁矩等于 `system` 的磁矩绕 z 转过 2π **q** · **R** + `phase`，从 +z 看为逆时针方向。超胞中的原子按晶胞逐个排列，并带有原来的所有列。如果晶胞中有多个原子，而且相位要跟随它们的位置，请先转动它们的磁矩，做法见[自旋螺旋的 DFT 计算](../../dft/spin-spirals.md#parameters)。

其他函数的参数见各自的页面：[`displace`](../../properties/phonons.md#displaced-supercells)、[`mode_parts`](../../properties/phonons.md#mode-parts)、[`render`](rendering.md#parameters)、[`write_movie`](movies.md#parameters) 和 [`plot.band_structure`](plots.md#parameters)。

## 错误 { #errors }

`spiral_supercell` 在下列情况下抛出 `InvalidParameter`：

- 体系没有 `magmoms` 列，或磁矩是数值而不是矢量；
- `q` 不是三个有限的数，或 `phase` 不是有限值；
- 超胞不含整数个波，或沿某个矢量重复 24 次以内的超胞都不含整数个波。

<!-- translated from 8ff663847237 -->
