# MDAPY 文件

MDAPY 自己的格式把一个或多个体系按内存中的样子原样保存，包括每一列及其类型、盒子、`info` 和拓扑。文本格式会丢失一部分类型，因此如果以后还要接着使用这些数据，就适合用这种格式。扩展名为 `.mdapy` 时，`read` 和 `write` 会自动把文件识别为 `mdapy` 格式。

文件是由 [Parquet](https://parquet.apache.org) 表组成的 ZIP 归档，因此不用 MDAPY，用任何能读取 Parquet 的程序也能打开。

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
| `manifest.json` | `format`（`"mdapy"`）、`version`（1）、写出文件的 MDAPY 版本、时间、帧数、单位，以及说明其他成员内容的 `members` |
| `frames.parquet` | 每帧一行：`frame`、`atoms`（原子数）、`member`（该帧的原子表）、`topology`（该帧的拓扑，或 null）、`box_matrix`、`box_origin`、`box_pbc`、`info`（全部内容，JSON 格式），以及各个 `info.<key>` 列 |
| `atoms/00000000.parquet`, ... | 每一帧的原子表。它的 Parquet 元数据中还有该帧的盒子、`info` 和拓扑 |
| `topology/00000000/bonds.parquet`, ... | 拓扑的键、键角、二面角和反常二面角。连续几帧共用同一拓扑时，只写一次 |

如果每一帧的 `info` 中都有同一个键，而且它的值是数字、布尔值、文本或形状相同的数值数组，`frames.parquet` 中就另有一列 `info.<key>`。这样不必读取原子，就能得到整条轨迹的某个量：

```python
import io
import zipfile
import polars as pl

with zipfile.ZipFile("run.mdapy") as archive:
    frames_table = pl.read_parquet(io.BytesIO(archive.read("frames.parquet")))
frames_table["info.energy"].to_list()  # [-3.5, -3.6, -3.7]
```

Parquet 表用 zstd 压缩，归档不再重复压缩。各成员的日期是固定的，因此相同的体系总是得到相同的表。只有 `manifest.json` 不同，因为其中有写出的时间。

## 保留哪些内容 { #what-is-kept }

- **列：** 每一列及其类型，包括元素类型、文本、任意形状的数组，以及各种位宽的整数和实数，如 `int8` 和 `float32`。
- **`info`：** 数字（包括 NaN 和无穷大）、布尔值、文本、`None`、由数字、布尔值或文本组成的 NumPy 数组及其类型和形状，以及嵌套的映射和序列。NumPy 标量会变成 Python 的数字。遇到其他类型的值，或者超出 `int64` 的整数，`write` 会抛出 [`InvalidParameter`](../api/utilities.md#mdapy.errors.InvalidParameter)。
- **盒子**和**拓扑**，包括拓扑各表的类型标签和附加列。

## 未关闭的文件 { #files-that-were-not-closed }

写出结束时，归档才算完成。如果程序提前中止，例如模拟被终止，归档中就没有末尾的文件目录，也没有 `frames.parquet` 和 `manifest.json`。这样的文件仍然可以读取：MDAPY 按顺序取出完整的原子表，再从元数据中得到每帧的盒子、`info` 和拓扑，因此凡是完整写出的帧都能读出。但如果整个文件又经过压缩（如 `.gz`），就无法这样读取。

## 错误 { #errors }

如果文件由更新的 MDAPY 写出，而且 `version` 更高，`read` 会抛出 [`UnsupportedFormat`](../api/utilities.md#mdapy.errors.UnsupportedFormat)。

<!-- translated from cf936c263bda -->
