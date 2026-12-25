# 轨迹

`mdapy.io.read_trajectory` 打开文件中的各帧而不读取它们。帧在使用时才读取，因此长轨迹从不需要装入内存，遍历也可立即开始。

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

`mdapy.io.read_trajectory(path, format=None, *, topology=None, **options)` 接受与 [`mdapy.io.read`](io.md#reading) 相同的参数，但没有 `frame`；该格式的选项作用于每一帧。`path` 也可以指[多个文件](#several-files)，`topology` 可以指一个体系，各帧[移动](#a-topology-for-the-frames)它的原子。它返回一个 `Trajectory`：

| 操作 | 结果 |
|---|---|
| `trajectory[i]` | 第 `i` 帧，从文件读取；负索引从末尾倒数 |
| `trajectory[a:b:c]` | 选中帧组成的 `Trajectory`，共享已打开的文件 |
| `trajectory.file_of(i)` | 保存第 `i` 帧的文件路径，无需读取该帧 |
| `for frame in trajectory` | 按顺序逐个给出各帧 |
| `len(trajectory)` | 帧数 |
| `trajectory.path`、`trajectory.format` | 文件，或多个文件时的模式或第一个文件，以及第一个文件的格式 |
| `trajectory.close()`、`with ...` | 释放文件 |
| `trajectory.map(function)` | 经函数处理的各帧，见[下文](#frames-through-a-function) |

任何格式都适用；只能保存一帧的格式给出含一帧的轨迹。轨迹是体系的可迭代对象，因此 `mdapy.io.write` 可以把它或它的切片写成任何能保存多帧的格式。

## 读取帧 { #reading-frames }

帧在使用时才读取，打开轨迹时不读任何其他内容：即使是数 GB 的文件，遍历也立即开始。`len`、负索引和切片要把整个文件读一遍，但不保存其中的原子。

打开轨迹时，压缩文件会解压到内存中；未压缩的文件则不会。文件由 `close()`、`with` 代码块结束时，或不再有任何轨迹使用它时释放。

如果文件在某一帧中间结束，它之前的帧正常读取，读到不完整的那一帧时抛出 [`FileFormatError`](../reference/api/utilities.md#mdapy.errors.FileFormatError)。

## 经函数处理的帧 { #frames-through-a-function }

`trajectory.map(function)` 给出经过一个单帧函数处理的各帧，例如一串添加各自列的分析，每一帧在使用时才计算。它和轨迹一样是序列：支持索引、切片（切片同样经过映射）、`len` 和遍历，遍历时逐帧读取；它的 `map` 再叠加一个函数。轨迹分析，例如 [`TimeAverage`](../analysis/time-average.md) 或 [`TimeSeries`](../analysis/time-series.md)，以及 [`remove_drift`](../analysis/drift.md) 或 [`smooth_trajectory`](../analysis/smooth-trajectory.md)，像接受轨迹一样接受它。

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

带 `*` 的模式代表与之匹配的文件，按文件名中数字的顺序排列，因此 `dump.10.lammpstrj` 排在 `dump.9.lammpstrj` 之后；列表则按列表中的顺序给出文件。每个文件的帧接在前一个文件的帧之后，单帧文件和多帧文件可以混用：

```python
for k in range(3):
    write(f"part.{k * 50}.xyz", [system.with_info(step=k)] * 2)

parts = read_trajectory("part.*.xyz")  # part.0、part.50、part.100：6 帧
chosen = read_trajectory(["part.100.xyz", "part.0.xyz"])  # 4 帧
```

每个文件按其文件名确定格式，因此格式可以混用；文件名无法判断时，沿用第一个文件的格式；`format=` 给所有文件指定同一种格式。同时最多打开两个文件，因此模式可以匹配数千个文件。

## 为各帧提供拓扑 { #a-topology-for-the-frames }

LAMMPS dump 保存位置，data 文件保存化学键、键角、电荷和分子。给 `topology` 时，每一帧取用某个体系的原子（例如从 data 文件读入的体系），并带上所有这些内容：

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

每一帧的结果与 OVITO 的 load trajectory 大体相同：

- 按拓扑体系的顺序排列其原子，按 id 匹配，带有该帧的列，以及拓扑体系中有、该帧没有的列；
- 不取拓扑体系中只属于某一个构型的量：速度、力、原子的能量和位力、磁矩、DFT 给出的电荷、位移和镜像标志，以及全局信息中的能量、位力、应力、时间和时间步。MDAPY 不认识的列（如您自己的列）和分析的结果保持拓扑体系中的值；
- 略去该帧缺少的原子，连同它们的键、键角、二面角和反常二面角，其余项重新编号；含全部原子的帧共享该体系的 `Topology` 对象；
- 采用该帧的盒子，周期方向取该帧文件所记录的方向（LAMMPS dump、扩展 XYZ 和 MDAPY 文件）；对按惯例为周期的文件（如 POSCAR），则取拓扑体系的周期方向；两者的全局信息都保留，同名项以该帧的为准。

LAMMPS data 文件无法说明模拟的边界条件，而它的 dump 可以：和它的 dump 一起读入的平板仍是平板。OVITO 则保持拓扑体系的周期性。

没有 id 时，帧的原子数必须与拓扑体系相同，按顺序对应，而拓扑体系的 id（如有）必须依次为 1 到 N。当帧中有拓扑体系没有的原子（OVITO 会把它们加进来）、id 重复，或没有 id 而原子数不同时，读取帧抛出 [`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter)。

<!-- translated from 1efe8130dd9d -->
