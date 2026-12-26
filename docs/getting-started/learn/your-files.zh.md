# 4. 你自己的文件

现在可以分析你自己的模拟了。典型的任务从一个装有 LAMMPS dump 文件的文件夹开始。你要分析每一帧，并把结果保存为 OVITO 能打开的文件，或保存为表格。为了让本页在任何地方都能运行，先生成四个小的 dump 文件。如果你有自己的文件，请跳过这一段：

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.io import write

rng = np.random.default_rng(0)
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(10, 10, 10))
crystal = crystal.with_columns(id=np.arange(1, len(crystal) + 1))
for step in (0, 1000, 2000, 10000):
    shaken = crystal.with_columns(
        positions=crystal["positions"]
        + rng.normal(0, 0.1 + step / 25000, (len(crystal), 3))
    )
    write(f"dump.{step}.lammpstrj", shaken.with_info(timestep=step))
```

## 一帧 { #one-frame }

`read` 读入一个文件，由文件名判断格式。打印这一帧，就能看到它有哪些列：

```python
from mdapy.io import read

frame = read("dump.1000.lammpstrj")
print(frame)
```

```text
System: 4000 atoms (Cu4000)
  box:      36.15 × 36.15 × 36.15 Å, orthogonal, periodic x y z
  columns:  id, type, element, positions (3)
  info:     timestep = 1000
```

有些 dump 文件只包含原子的类型，不包含元素。这时可以用 `with_columns` 添加元素，或者从 [data 文件](../../structures/trajectory.md#a-topology-for-the-frames)读取元素。

## 所有的帧 { #all-the-frames }

`read_trajectory` 把许多文件作为一条轨迹打开。使用 `dump.*.lammpstrj` 这样的模式时，它按文件名中数字的顺序读取文件，因此 `dump.10000` 排在 `dump.2000` 之后。要分析所有的帧，请把一帧的分析写成函数，再交给 `map`：

```python
from mdapy.identify import CommonNeighborAnalysis
from mdapy.io import read_trajectory


def analyzed(frame):
    """The frame with the structure of each atom."""
    return frame.with_columns(CommonNeighborAnalysis().compute(frame))


with read_trajectory("dump.*.lammpstrj") as trajectory:
    print(len(trajectory))
    for frame in trajectory.map(analyzed):
        print(frame.info["timestep"], (frame["cna_structure"] == 1).mean())
```

```text
4
0 0.99875
1000 0.904
2000 0.5
10000 0.0
```

`cna_structure` 列用一个数字表示每种结构，1 表示 fcc。程序打印 fcc 原子的比例，原子偏离得越远，比例越低。`map` 在用到某一帧时才运行你的函数，因此无论轨迹多长，内存中每次只有一帧。

## 写出结果 { #write-the-result }

`write` 也接受分析后的轨迹。OVITO 可以打开这个文件，并显示 `cna_structure` 列：

```python
with read_trajectory("dump.*.lammpstrj") as trajectory:
    write("analyzed.xyz", trajectory.map(analyzed))
```

## 结果的表格 { #a-table-of-the-results }

如果每一帧只需要几个数，请把它们收集到一个列表中。polars 把列表变成表格，并写成 CSV 或其他格式：

```python
import polars as pl

rows = []
with read_trajectory("dump.*.lammpstrj") as trajectory:
    for frame in trajectory.map(analyzed):
        rows.append(
            {
                "timestep": frame.info["timestep"],
                "fcc": int((frame["cna_structure"] == 1).sum()),
                "z_max": frame["positions.z"].max(),
            }
        )
table = pl.DataFrame(rows)
table.write_csv("results.csv")
print(table)
```

```text
shape: (4, 3)
┌──────────┬──────┬───────────┐
│ timestep ┆ fcc  ┆ z_max     │
│ ---      ┆ ---  ┆ ---       │
│ i64      ┆ i64  ┆ f64       │
╞══════════╪══════╪═══════════╡
│ 0        ┆ 3995 ┆ 34.595473 │
│ 1000     ┆ 3616 ┆ 34.749221 │
│ 2000     ┆ 2000 ┆ 34.774301 │
│ 10000    ┆ 0    ┆ 35.635328 │
└──────────┴──────┴───────────┘
```

## 大体系 { #large-systems }

对于几百万个原子，三件事会有帮助：

- **选择线程数。** MDAPY 默认使用所有的线程，在共用的机器上这通常不合适。`mdapy.set_num_threads(8)` 把线程数限制为 8。
- **共用近邻列表。** 需要相同近邻的几种分析可以使用同一个列表，这样能省去搜索近邻的大部分时间。见[共享近邻列表](../../examples/neighbor-lists.md)。
- **在 GPU 上绘图。** 在带有光线追踪单元的 GPU 上，`render(..., device="gpu")` 大约快十倍。见[渲染](../../analysis/visualization/rendering.md)。

## 动手试试 { #try-it }

1. 逐帧地只把不是 fcc 的原子写入 `defects.xyz`。`frame.filter("...")` 保留满足条件的原子。
2. 每两个 dump 文件取一个，统计其中的 fcc 原子。

??? note "参考答案"

    ```python
    with read_trajectory("dump.*.lammpstrj") as trajectory:
        not_fcc = (frame.filter("cna_structure != 1") for frame in trajectory.map(analyzed))
        write("defects.xyz", not_fcc)  # 5、384、2000 和 4000 个原子

    with read_trajectory("dump.*.lammpstrj") as trajectory:
        for frame in trajectory[::2].map(analyzed):  # 用到时才读取
            print(frame.info["timestep"], int((frame["cna_structure"] == 1).sum()))
    ```

    ```text
    0 3995
    2000 2000
    ```

## 接下来 { #next }

到目前为止，你分析的是结构。后面四课用结构进行计算：[能量与弛豫](energy.md)、[材料的一个性质](property.md)、[纳米颗粒的熔化](trajectories.md)和[受载的晶体](load.md)。

<!-- translated from f5b5a4222867 -->
