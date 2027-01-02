# 晶粒追踪 { #grain-tracking }

`GrainTracking` 在整条轨迹中追踪多晶的晶粒。它用[晶粒分割](grain-segmentation.md)找出每一帧的晶粒，一个晶粒只要保留大部分原子和取向，在各帧中就使用同一个编号。每一帧都能得到每个晶粒的大小、位置和取向，以及每对相邻晶粒之间晶界的取向差和面积。事件表记录哪些晶粒出现、消失、合并或分裂。

下面的例子追踪铜单晶内部一个不断缩小的圆柱形晶粒，温度为 800 K：

```python
import numpy as np
import mdapy as mp
from mdapy.analysis import GrainTracking
from mdapy.build import build_crystal, build_polycrystal, rotations_about
from mdapy.calculators import EAM
from mdapy.neighbor import find_overlapping
from mdapy.simulation import MolecularDynamics

# 铜单晶内有一个半径 18 Å 的圆柱形晶粒，绕 z 轴转过 30 度；
# 晶格常数取 800 K 时的值
a = 3.658
copper = build_crystal("fcc", a, elements="Cu", repeat=(16, 16, 3))
box = copper.box
center = box.matrix.sum(0) / 2
turned = build_polycrystal(
    build_crystal("fcc", a, elements="Cu"),
    box,
    [center],
    orientations=rotations_about("z", [30.0]),
)


def inside(system):
    return np.linalg.norm(system["positions"][:, :2] - center[:2], axis=1) < 18.0


positions = np.concatenate(
    [copper["positions"][~inside(copper)], turned["positions"][inside(turned)]]
)
start = mp.System(positions, box, elements="Cu")
start = start.filter(~find_overlapping(start, 0.7 * a / np.sqrt(2)))

md = MolecularDynamics(start, EAM.zhou(["Cu"]), timestep=0.002)
md.velocities(800.0, seed=1)
frames = list(md.iterate(8000, save_every=500, ensemble="nvt", temperature=800.0))

result = GrainTracking(atom_grains=True).compute(frames)
result.events  # 第 11 帧：晶粒 1 消失，原子并入晶粒 0
inner = result.grains.filter(grain=1)
inner["atoms"]  # 760, 773, 670, ..., 368, 334
inner["rotation"]  # 相对第一帧转过的角度（度），0 到 3
result.boundaries["angle"]  # 30, 31, ..., 33 度
result.boundaries["area"]  # Å², 1159, 1186, ..., 786
```

图片和面积曲线来自同一个结果：

```python
from mdapy.visualization import LABEL_COLORS, plot, render

for k, name in ((0, "start"), (8, "end")):
    grain = result.atom_grains[k]
    color = np.full((len(grain), 3), 0.8)
    color[grain >= 0] = LABEL_COLORS[grain[grain >= 0] % len(LABEL_COLORS)]
    render(
        frames[k],
        f"images/grain-tracking-{name}.png",
        color=color,
        view="top",
        width=600,
        height=600,
    )

volume = np.linalg.det(box.matrix) / len(frames[0])  # 每个原子的体积（Å³）
height = box.matrix[2, 2]
radius = np.sqrt(inner["atoms"].to_numpy() * volume / (np.pi * height))
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(inner["time"], result.boundaries["area"], "o", label="boundaries['area']")
    ax.plot(inner["time"], 2 * np.pi * radius * height, label="2πRL from the atoms")
    ax.set_xlabel("Time (ps)")
    ax.set_ylabel("Boundary area (Å²)")
    ax.legend()
    plot.save(fig, "images/grain-tracking-area", formats=("png",))
```

![起始时的圆柱形晶粒](images/grain-tracking-start.png){ width="300" }
![8 ps 后的同一晶粒](images/grain-tracking-end.png){ width="300" }

*沿圆柱轴线看到的晶粒，左图为起始时刻，右图为 8 ps 后。晶粒缩小了，两个晶粒都保持原来的编号，所以颜色不变。*

![缩小晶粒的晶界面积](images/grain-tracking-area.png)

*圆点是每一帧的晶界面积，曲线是圆柱面积 $2\pi RL$，其中半径 $R$ 由内部晶粒的原子数算出。两者相差 1% 到 5%。*

晶粒更多时，每个晶粒同样保持自己的编号。这里把四个柱状晶粒在 600 K 下加热 4 ps：

```python
a = 3.658
box = mp.Box(np.diag([16 * a, 16 * a, 3 * a]))
seeds = np.array(
    [[0.2, 0.25, 0.5], [0.72, 0.2, 0.5], [0.3, 0.75, 0.5], [0.78, 0.68, 0.5]]
)
grains = build_polycrystal(
    build_crystal("fcc", a, elements="Cu"),
    box,
    seeds @ box.matrix,
    orientations=rotations_about("z", [0, 22, 45, 67]),
)
grains = grains.filter(~find_overlapping(grains, 0.7 * a / np.sqrt(2)))
md = MolecularDynamics(grains, EAM.zhou(["Cu"]), timestep=0.002)
md.velocities(600.0, seed=1)
frames = list(md.iterate(2000, save_every=500, ensemble="nvt", temperature=600.0))

result = GrainTracking(atom_grains=True).compute(frames)
result.frames["grains"]  # 每一帧都是 4
result.events  # 为空
result.boundaries.filter(frame=0)  # 6 对相邻晶粒

for k, name in ((0, "first"), (4, "last")):
    grain = result.atom_grains[k]
    color = np.full((len(grain), 3), 0.8)
    color[grain >= 0] = LABEL_COLORS[grain[grain >= 0] % len(LABEL_COLORS)]
    render(
        frames[k],
        f"images/grain-tracking-grains-{name}.png",
        color=color,
        view="top",
        width=600,
        height=600,
    )
```

![起始时的四个晶粒](images/grain-tracking-grains-first.png){ width="300" }
![4 ps 后的四个晶粒](images/grain-tracking-grains-last.png){ width="300" }

*四个柱状晶粒，左图为起始时刻，右图为 4 ps 后。晶界略有移动，每个晶粒在两幅图中颜色相同。*

## 参数 { #parameters }

`GrainTracking(segmentation=None, *, max_rotation=10.0, min_frames=3,
boundary_smoothing=6.0, atom_grains=False)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `segmentation` | `GrainSegmentation` | `None` | | 每一帧的晶粒怎样找出，需要 `adopt_orphans=True`；默认是 `GrainSegmentation()` |
| `max_rotation` | float64 | 10 | 度 | 从一帧到下一帧取向变化超过这个角度的晶粒算作另一个晶粒；大于 0 且小于 30 |
| `min_frames` | int64 | 3 | 帧 | 第一帧之后出现且持续帧数更少的晶粒不报告，见下文 |
| `boundary_smoothing` | float64 | 6 | Å | 计算晶界面积时对晶界法向取平均的半径 |
| `atom_grains` | bool | `False` | | 同时保存每一帧中每个原子所属的晶粒 |

`compute(frames, *, progress=None, cancel=None)` 接受同一次模拟按时间顺序排列的各帧，例如列表、`Trajectory` 或 `MolecularDynamics.iterate`，各帧只读一遍。原子按 `id` 列对应，没有这一列时按顺序对应，每一帧的原子必须相同。帧的时间是 `info["time"]`（ps），没有时为空值。`progress` 和 `cancel` 的用法与[所有分析](index.md#parameters)相同。

`segmentation` 没有设置 `threshold` 时，每一帧使用为该帧自动选出的阈值，但不会低于第一帧的阈值。阈值过低会把大晶粒切成几块，而合并距离随晶粒增大而增大。因此第一帧应当能代表整段模拟，例如用弛豫过的结构，而不是刚构建的结构。你自己设置的 `threshold` 会用于每一帧，所以请检查它在模拟末尾是否仍然适用。

`min_frames` 按帧数计，不按时间计，所以保存帧的间隔改变后，同一个值对应的时长也不同。第一帧之后出现、持续帧数少于它的晶粒，原子还给原先拥有其中大部分原子的晶粒。一个晶粒消失不超过 `min_frames - 2` 帧后重新出现时，沿用原来的编号。想看到所有晶粒，设 `min_frames=1`。

## 结果 { #results }

`compute` 返回 `GrainTrackingResult`。晶粒编号从 0 开始。第一帧的晶粒按大小从大到小编号，之后出现的晶粒取下一个空闲编号。其中四个属性是 polars 数据表，每一行开头是 `frame`（int64）和 `time`（float64，ps，帧没有时间时为空值）。

| 属性 | 列或含义 |
|---|---|
| `grains` | 每帧每个晶粒一行：`grain`、`atoms`、`structure`、`x y z`（中心，Å）、`qx qy qz qw`（取向，各帧间连续）、`rotation`（自晶粒首次出现起转过的角度，度）、`axis_x axis_y axis_z`（转轴，盒子坐标系）、`overlap`（上一帧原子中保留下来的比例）、`neighbors` |
| `boundaries` | 每帧每对相邻晶粒一行：`grain_1` < `grain_2`、`angle`（最小取向差角 disorientation，度）、`axis_1 axis_2 axis_3`（其转轴，晶体坐标系）、`area`（Å²）；两个晶粒结构不同时，角度和转轴为空值 |
| `events` | `kind`（`"appeared"`、`"vanished"`、`"merged"` 或 `"split"`）、`grain`、`other`（原子的主要来源或去向晶粒，-1 表示没有）、`atoms` |
| `frames` | `grains`、`crystalline`（多面体模板匹配能识别的原子比例）、`threshold`（该帧分割所用的阈值） |
| `threshold` | float64，第一帧的阈值 |
| `atom_grains` | (T, N) int32，每帧每个原子所属的晶粒，-1 表示不属于任何晶粒，原子顺序与第一帧相同；仅当 `atom_grains=True` |

帧数多、体系大时，`atom_grains` 占用很多内存，每帧每个原子 4 字节。数据表需要的内存少得多。

## 错误 { #errors }

遇到下面几种情况，构造函数报 `InvalidParameter`：

- `segmentation` 不是 `GrainSegmentation`，或者它的 `adopt_orphans=False`；
- `max_rotation` 不大于 0 或不小于 30；
- `min_frames` 不是正整数；
- `boundary_smoothing` 不是正数。

没有任何帧或帧中没有原子、各帧的原子数或 id 不一致、某一帧的[分割](grain-segmentation.md#errors)失败时，`compute` 报 `InvalidParameter`。错误信息会指出是哪一帧。

相邻两帧间晶粒重叠比例的中位数低于 0.7 时，`compute` 发出警告。这时帧间隔很可能太大，无法追踪晶粒。

## 限制 { #limits }

- 晶界面积在 `boundary_smoothing` 半径内做了平均。平直晶界的结果与实际面积相差在 1% 以内，球形晶粒偏低 1% 到 3%。
- 在自由表面处，MDAPY 在真空一侧截断表面原子的 Voronoi 胞。对含两个晶粒的薄膜，厚度 18 Å 及以上时面积误差在 3% 以内，12 Å 时在 7% 以内。
- 两部分晶格只差平移、取向相同的晶体，可能被分成两个晶粒，两者之间有一个 0 度的晶界。构建结构时晶粒与周期盒子不匹配，就可能出现这种情况。
- 每一帧的晶粒来自晶粒分割，所以无序区域的原子归入相邻晶粒。

## 定义 { #definition }

**哪些晶粒是同一个。** 一帧中的晶粒可以延续为下一帧中的晶粒，条件是两者共有的原子至少占较小者的一半，结构相同，取向差不超过 `max_rotation`。配对按共有原子数从多到少进行，每个晶粒至多配对一次。晶粒的 `overlap` 是它上一帧的原子中保留下来的比例。

**事件。** 没有配对的晶粒记为出现。没有配对的晶粒如果大部分原子来自一个仍然存在的晶粒，就记为那个晶粒分裂。一个晶粒消失，且原子大多并入取向相近的已配对晶粒时，记为合并，否则记为消失。

**最小取向差。** 两个晶粒的最小取向差角（disorientation）是把一个晶格转到另一个晶格所需的最小转角，立方晶格在 24 个旋转中取最小，六方晶格在 12 个旋转中取最小。转轴用晶体坐标系给出，符号的任意性由对称性去除。

**晶界面积。** MDAPY 取两个晶粒的原子之间的 Voronoi 胞面。每个面的法向与 `boundary_smoothing` 半径内同一对晶粒的其他面的法向做加权平均，权重为 $1 - (r / R)^2$。然后把面积投影到这个平均法向上，这样原子尺度的粗糙不会增大面积。

!!! quote "请引用"
    引用[晶粒分割](grain-segmentation.md)的文献；晶粒追踪请引用 [Panzarino and Rupert (2014)](../reference/references.md#panzarino2014) 和 [Hoffrogge and Barrales-Mora (2017)](../reference/references.md#hoffrogge2017)。

<!-- translated from 17f7ef813345 -->
