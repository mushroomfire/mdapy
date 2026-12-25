# MDAPY 文件

`mdapy` 格式（扩展名 `.mdapy`）原样存储内存中的一个或多个体系：每一列及其类型、盒子、信息和拓扑。它是由 [Parquet](https://parquet.apache.org) 表组成的 ZIP 归档，因此不借助 MDAPY，用任何 Parquet 读取器也能读出其内容。

```python
import numpy as np
import mdapy as mp
from mdapy.io import read, write

rng = np.random.default_rng(0)
system = mp.System(
    positions=rng.random((4, 3)) * 5,
    box=mp.Box(5.0),
    elements=["Cu", "Cu", "Zr", "Zr"],
)
frames = [system.with_info(energy=-3.5 - 0.1 * k, step=k) for k in range(3)]
write("run.mdapy", frames)
last = read("run.mdapy", frame=-1)
assert last.table.equals(frames[-1].table)
```

## 内容 { #contents }

| 成员 | 内容 |
|---|---|
| `manifest.json` | `format`（`"mdapy"`）、`version`（1）、写出它的 MDAPY 版本、时间、帧数和单位。 |
| `frames.parquet` | 每帧一行：`frame`、`atoms`（原子数）、`member`（其原子表）、`topology`（其拓扑，或 null）、`box_matrix`、`box_origin`、`box_pbc`、`info`（全部信息，JSON），以及带类型的列 `info.<key>`。 |
| `atoms/00000000.parquet`, ... | 每一帧的表。其 Parquet 元数据还保存该帧的盒子、信息和拓扑。 |
| `topology/00000000/bonds.parquet`, ... | 拓扑的键、键角、二面角和反常二面角；共用同一拓扑的连续帧只写一次。 |

带类型的列 `info.<key>` 重复存放每一帧都以同一简单类型拥有的信息：数字、布尔值或文本，或同一形状的数值数组。这样无需读取原子即可读出整条轨迹的某个量：

```python
import io
import zipfile
import polars as pl

with zipfile.ZipFile("run.mdapy") as archive:
    frames_table = pl.read_parquet(io.BytesIO(archive.read("frames.parquet")))
frames_table["info.energy"].to_list()  # [-3.5, -3.6, -3.7]
```

成员在归档中不再另行压缩；Parquet 表用 zstd 压缩。成员的日期是固定的，因此写出相同的体系得到相同的成员。

## 保留哪些内容 { #what-is-kept }

- **列：**每一列及其类型，包括元素类型、任意形状的数组、各种位宽的整数和实数（如 `int8` 和 `float32`）以及文本。
- **信息：**数字、布尔值、文本、`None`、保留类型和形状的 NumPy 数组（包括 0 维和空数组）、嵌套的映射和序列，以及 NaN 和无穷大。NumPy 标量变为 Python 数字。其他值引发 [`InvalidParameter`](../api/utilities.md#mdapy.errors.InvalidParameter)。
- **盒子**和**拓扑**，包括其各表的类型标签和附加列。

## 未关闭的文件 { #files-that-were-not-closed }

归档在写出结束时才完成。如果写出程序提前中止（例如模拟被终止），归档中就没有目录、`frames.parquet` 和 manifest。此时 MDAPY 按顺序读取完整的原子成员，并从其元数据中取每帧的盒子、信息和拓扑，因此每个完整写出的帧都能读出。这适用于未压缩的文件。

由版本号 `version` 更高的新版 MDAPY 写出的文件引发 [`UnsupportedFormat`](../api/utilities.md#mdapy.errors.UnsupportedFormat)。

<!-- translated from 111a15decb23 -->
