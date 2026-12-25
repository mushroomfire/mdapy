# 4. 你自己的文件

现在把学到的内容用到你自己的模拟结果上。常见的任务是：一个文件夹的 LAMMPS dump 文件，对每一帧做分析，结果写入供 OVITO 打开的文件或画成图。本页先生成几个 dump 文件，这样在任何地方都能运行；请替换成你自己的。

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

## 单帧 { #one-frame }

`mdapy.io.read` 根据文件名判断格式。打印读到的内容，就知道有哪些列：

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

如果 dump 文件不含元素名，原子只有类型。可以用 `with_columns` 给它们命名，或者读入一个[提供拓扑的 data 文件](../../structures/trajectory.md#a-topology-for-the-frames)。

## 所有帧 { #all-the-frames }

带 `*` 的文件名模式按文件名中数字的顺序读取文件，因此 `dump.10000` 排在 `dump.2000` 之后。把单帧分析写成一个函数，`map` 会在用到某一帧时对它调用该函数：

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

列 `cna_structure` 保存的是分析结果名称表中的索引，1 代表 fcc。无论轨迹多长，内存中同一时刻只有一帧。

## 写出结果 { #write-the-result }

用同一个函数配合 `mdapy.io.write`。OVITO 打开该文件时就能看到其中的 `cna_structure` 列：

```python
with read_trajectory("dump.*.lammpstrj") as trajectory:
    write("analyzed.xyz", trajectory.map(analyzed))
```

## 结果表格 { #a-table-of-the-results }

要从每一帧收集一个数值，可以构造一个列表并生成 polars 表，它能写出 CSV 或其他任何格式：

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

处理数百万原子时，以下三点很有帮助：

- `mdapy.set_num_threads(8)` 设置线程数。MDAPY 默认使用全部线程，在共享的机器上这通常不是你想要的。
- 需要相同近邻的分析可以共享一个列表，从而省去大部分搜索开销：[共享近邻列表](../../examples/neighbor-lists.md)。
- `render(..., device="gpu")` 在显卡上绘制，通常快十倍：[渲染](../../analysis/visualization/rendering.md)。

## 动手试试 { #try-it }

1. 逐帧只把非 fcc 的原子写入 `defects.xyz`。`frame.filter("...")` 保留满足基于各列的条件的原子。
2. 只对每隔一个的 dump 文件统计 fcc 原子数。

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

## 下一步 { #next }

前面的课程分析结构。接下来的四课用结构做计算：[能量与弛豫](energy.md)、[材料的一个性质](property.md)、[纳米颗粒的熔化](trajectories.md)和[受载的晶体](load.md)。

<!-- translated from 7dc9d9867a00 -->
