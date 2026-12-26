# 轨迹

`mdapy.io.read_trajectory` 打开一个有很多帧的文件，但并不马上读取这些帧。用到哪一帧，才读哪一帧，所以再长的轨迹也不必全部装进内存，循环也能立即开始。

```python
import numpy as np
import mdapy as mp
from mdapy.io import read_trajectory, write

rng = np.random.default_rng(0)
system = mp.System(rng.random((10, 3)) * 5, mp.Box(5.0), elements="Ar")
frames = (
    system.with_columns(positions=system["positions"] + 0.01 * k).with_info(step=k)
    for k in range(100)
)
write("run.xyz", frames)

with read_trajectory("run.xyz") as trajectory:
    first = trajectory[0]  # 读取一帧
    every_tenth = trajectory[::10]  # 含 10 帧的轨迹，什么都未读取
    steps = [frame.info["step"] for frame in every_tenth]
    count = len(trajectory)  # 100
    write("every_tenth.mdapy", every_tenth)  # 写出选中的帧
```

## 用法 { #use }

`mdapy.io.read_trajectory(path, format=None, *, topology=None, **options)` 的参数和 [`mdapy.io.read`](io.md#reading) 相同，只是没有 `frame`。格式的选项对每一帧都有效。另外多了两点：`path` 可以指[多个文件](#several-files)；`topology` 是一个体系，为各帧补上它们没有的[化学键和其他列](#a-topology-for-the-frames)。

这个函数返回一个 `Trajectory`：

| 操作 | 结果 |
|---|---|
| `trajectory[i]` | 第 `i` 帧，从文件读取。负数从末尾往前数 |
| `trajectory[a:b:c]` | 由选中的帧组成的 `Trajectory`，共用已经打开的文件 |
| `trajectory.file_of(i)` | 第 `i` 帧所在文件的路径，不读取这一帧 |
| `for frame in trajectory` | 按顺序逐帧读取 |
| `len(trajectory)` | 帧数 |
| `trajectory.path`、`trajectory.format` | 文件名和格式。有多个文件时，`path` 是模式或第一个文件，`format` 是第一个文件的格式 |
| `trajectory.close()`、`with ...` | 关闭文件 |
| `trajectory.map(function)` | 每一帧经过一个函数处理后的结果（见[下文](#frames-through-a-function)） |

MDAPY 能读的格式都可以这样打开。如果格式只能存一帧，得到的轨迹就只有一帧。轨迹是由体系组成的可迭代对象，所以可以把它或它的切片传给 `mdapy.io.write`，写成任何一种支持多帧的格式。

## 读取帧 { #reading-frames }

MDAPY 只在用到某一帧时，才在文件里往后找到这一帧。所以即使文件有很多 GB，循环也能立即开始。`len`、负数索引和切片需要知道总帧数，第一次用到它们时，会把整个文件过一遍，但不会把原子留在内存里。

压缩文件在打开时就解压到内存里，没有压缩的文件则不会装进内存。文件会一直开着，直到调用 `close()`、`with` 代码块结束，或者不再有轨迹使用它。

如果文件在某一帧的中间就结束了，它前面的帧可以正常读取。读到这个不完整的帧时，MDAPY 会抛出 [`FileFormatError`](../reference/api/utilities.md#mdapy.errors.FileFormatError)。

## 经函数处理的帧 { #frames-through-a-function }

有时要对每一帧做同样的处理，例如做几种分析，再把结果加成列。这时可以写一个函数，接受一帧，返回新的一帧。`trajectory.map(function)` 会返回处理后的各帧，每一帧也是用到时才计算。

它的结果用起来和轨迹一样，可以用索引、切片、`len` 和循环，还可以再次调用 `map`，加上另一个函数。凡是接受轨迹的地方也都接受它，例如 [`TimeAverage`](../analysis/time-average.md)、[`TimeSeries`](../analysis/time-series.md)、[`remove_drift`](../analysis/drift.md) 和 [`smooth_trajectory`](../analysis/smooth-trajectory.md)。

```python
from mdapy.analysis import TimeSeries


def with_height(frame):
    """The frame with the height of each atom above the middle of the box."""
    return frame.with_columns(height=frame["positions.z"] - 2.5)


with read_trajectory("run.xyz") as trajectory:
    analyzed = trajectory.map(with_height)
    mean = TimeSeries("height", "mean").compute(analyzed)  # 每帧一个值
    last = analyzed[-1]  # 最后一帧，读取时带上高度
```

## 多个文件 { #several-files }

如果一条轨迹分散在几个文件里，可以给一个带 `*` 的模式，也可以给一个列表。模式代表所有与它匹配的文件，按文件名中数字的大小排序，所以 `dump.10.lammpstrj` 排在 `dump.9.lammpstrj` 后面。列表则保持自己的顺序。后一个文件的帧接在前一个文件的帧之后，单帧文件和多帧文件可以混在一起：

```python
for k in range(3):
    write(f"part.{k * 50}.xyz", [system.with_info(step=k)] * 2)

parts = read_trajectory("part.*.xyz")  # part.0、part.50、part.100：6 帧
chosen = read_trajectory(["part.100.xyz", "part.0.xyz"])  # 4 帧
```

MDAPY 根据每个文件的文件名判断它的格式，所以不同的格式也可以混用。如果从文件名看不出格式，就按第一个文件的格式读取。用 `format=` 可以给所有文件指定同一种格式。同时打开的文件最多两个，所以一个模式可以匹配几千个文件。

## 为各帧提供拓扑 { #a-topology-for-the-frames }

LAMMPS dump 里除了原子位置，往往没有多少别的数据，而键、键角、电荷和分子都在 data 文件里。可以先把 data 文件读成一个体系，再作为 `topology` 传入，这样每一帧就都有了这个体系的化学键和各列：

```python
from mdapy.io import read

oxygens = rng.random((4, 3)) * 12 + 1
positions = np.stack(
    [oxygens, oxygens + [0.96, 0, 0], oxygens + [-0.24, 0.93, 0]], axis=1
).reshape(-1, 3)
water = mp.System(
    positions,
    mp.Box(15.0),
    elements=["O", "H", "H"] * 4,
    topology=mp.Topology(
        bonds=[[3 * k, 3 * k + i] for k in range(4) for i in (1, 2)],
        angles=[[3 * k + 1, 3 * k, 3 * k + 2] for k in range(4)],
    ),
).with_columns(
    charge=[-0.8476, 0.4238, 0.4238] * 4, molecule=np.repeat([1, 2, 3, 4], 3)
)
write("water.data", water, atom_style="full")
data = read("water.data")  # id 为 1 到 12

# 只含位置的 dump，原子顺序任意
for step in range(3):
    shuffled = data.gather(rng.permutation(12)).select("id", "type", "positions")
    write(f"water.{step}.dump", shuffled.with_info(timestep=step))

for frame in read_trajectory("water.*.dump", topology=data):
    frame.topology.bonds  # data 文件中的八个键
    frame["charge"]  # 其中的电荷，按其顺序
```

这样读取的每一帧，按下面的规则生成，和 OVITO 的 load trajectory 修改器大体相同：

- **原子。** 原子按拓扑体系的顺序排列，用 id 来对应。如果某一帧缺少一些原子，就把这些原子连同它们的键、键角、二面角和反常二面角一起去掉，其余的重新编号。原子齐全的帧共用拓扑体系的 `Topology` 对象。
- **列。** 每一帧有它自己的列，再加上拓扑体系里有而它没有的列。例如类型、电荷和自己添加的列。只属于某一个构型的内容不从拓扑体系中取：原子的速度、力、能量和位力，磁矩，DFT 算出的电荷，位移和镜像标志。
- **盒子。** 盒子用这一帧的。LAMMPS dump、扩展 XYZ 和 MDAPY 文件记录了盒子沿哪些方向是周期的，就按文件的记录。POSCAR 等其他格式只是按惯例当作周期的，所以周期性取自拓扑体系。
- **全局值。** 两者的全局值都保留。如果有同名的条目，用这一帧的。拓扑体系的能量、位力、应力、DFT 的其他结果、时间和时间步会略去，因为它们属于它自己的构型。

周期性之所以取自 dump，是因为 LAMMPS data 文件无法记录模拟的边界条件。这样，平板模型的 data 文件和它的 dump 一起读入后，仍然是平板模型。OVITO 则保留拓扑的周期性。

如果各帧没有 id，每一帧的原子数就必须和拓扑体系相同，顺序也要一致。这时如果拓扑体系有 id，它们必须依次是 1 到 N。

遇到下面的情况，读取某一帧时会抛出 [`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter)：

- 这一帧有拓扑体系里没有的原子（OVITO 会把它们加进来）；
- 这一帧或者拓扑体系里有重复的 id；
- 这一帧有 id，而拓扑体系没有；
- 这一帧没有 id，而原子数和拓扑体系不同，或者拓扑体系的 id 不是依次从 1 到 N。

<!-- translated from 0f019ef537a8 -->
