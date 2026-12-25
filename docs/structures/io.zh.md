# 读写文件

`mdapy.io.read` 把文件中的一帧读入 [`System`](system.md)，`mdapy.io.write` 把一个或多个体系写入文件。要逐帧遍历一个文件的各帧，见[轨迹](trajectory.md)。格式由文件名判断，压缩文件自动处理。

```python
import mdapy as mp
from mdapy.io import formats, read, write

water = mp.System(
    positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
    box=mp.Box(10.0),
    elements=["O", "H", "H"],
    info={"energy": -14.2},
)
write("water.xyz", water)
same = read("water.xyz")
assert same.table.equals(water.table.select(same.table.columns))

write("frames.xyz.gz", [water, water.with_columns(positions=water["positions"] + 1.0)])
last = read("frames.xyz.gz", frame=-1)
formats()  # mdapy 能读写的格式
```

## 读取 { #reading }

`mdapy.io.read(path, format=None, *, frame=0, **options)`

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `path` | str 或路径 | | 文件。 |
| `format` | str | 由文件名判断 | 格式名称；见[格式](#formats)。 |
| `frame` | int32 | `0` | 从含多帧的文件中读取哪一帧；负值从末尾倒数。 |
| `**options` | | | 该格式的选项，列在其页面上。 |

它返回一个 `System`。压缩文件根据开头几个字节识别，与文件名无关：gzip、bzip2、xz，以及 Python 3.14 或更新版本下的 zstd。

读取第 `k` 帧时，它之前的帧被跳过，不读其中的原子；`frame=-1` 则遍历整个文件。对未压缩的文件，只加载读到的部分；压缩文件先解压到内存中。

## 写入 { #writing }

`mdapy.io.write(path, systems, format=None, **options)`

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `path` | str 或路径 | | 文件；已存在时被替换。 |
| `systems` | `System` 或 `System` 的可迭代对象 | | 一个体系，或对可保存多帧的格式给多个体系。 |
| `format` | str | 由文件名判断 | 格式名称。 |
| `**options` | | | 该格式的选项，列在其页面上。 |

体系的迭代器（例如生成器）逐个体系写出，因此长轨迹不必全部装入内存。写入失败时，不完整的文件会被删除。

## 压缩文件 { #compressed-files }

以 `.gz`、`.bz2`、`.xz` 或 `.zst` 结尾的文件名会压缩文件，读取时无需任何额外操作。

请用 `.gz`。MDAPY 用所有线程压缩它，其他能读压缩文件的程序也能读它。其余几种只用单线程压缩，因此耗时长得多，而文件小不了多少。gzip 的耗时见[读写文件](../performance/files.md)。

## 格式 { #formats }

| 名称 | 扩展名 | 读 | 写 | 帧数 | 页面 |
|---|---|---|---|---|---|
| `cif` | `.cif` | 是 | 否 | 多帧 | [CIF](../reference/formats/cif.md) |
| `extxyz` | `.xyz`、`.extxyz` | 是 | 是 | 多帧 | [扩展 XYZ](../reference/formats/extxyz.md) |
| `lammps-data` | `.data`、`.lmp`、文件名 `data.*` | 是 | 是 | 单帧 | [LAMMPS data](../reference/formats/lammps-data.md) |
| `lammps-dump` | `.dump`、`.lammpstrj`、文件名 `dump.*` | 是 | 是 | 多帧 | [LAMMPS dump](../reference/formats/lammps-dump.md) |
| `outcar` | `.outcar`、文件名 `OUTCAR*` | 是 | 否 | 多帧 | [VASP OUTCAR](../reference/formats/outcar.md) |
| `pdb` | `.pdb`、`.ent` | 是 | 否 | 多帧 | [PDB](../reference/formats/pdb.md) |
| `poscar` | `.vasp`、`.poscar`、文件名 `POSCAR*`、`CONTCAR*` | 是 | 是 | 单帧 | [VASP POSCAR](../reference/formats/poscar.md) |
| `mdapy` | `.mdapy` | 是 | 是 | 多帧 | [MDAPY 文件](../reference/formats/mdapy.md) |

`mdapy.io.detect_format(path)` 返回文件名对应的格式。它忽略压缩后缀，比较扩展名时不区分大小写；`data.*` 之类的名称模式只在没有扩展名匹配时才起作用。当没有格式或多于一种格式与文件名相符时，它抛出 [`UnsupportedFormat`](../reference/api/utilities.md#mdapy.errors.UnsupportedFormat)；此时请传 `format=`。`mdapy.io.formats()` 以 polars DataFrame 返回此表。

## 文本文件中的数 { #numbers-in-text-files }

- **读取**给出与文件中的十进制数最接近的双精度数，与 Python 的 `float()` 完全一致。小数点始终是 `.`，即使程序像 GUI 工具包那样设置了使用逗号的 locale 也是如此。
- **写入**使用能读回同一个双精度数的最短文本，因此 MDAPY 写出的文件读回时得到完全相同的数值。
- **按 10 的幂做单位换算**（例如文件中的速度用 Å/fs，MDAPY 中用 Å/ps）不引入舍入误差，往返同样精确。

## 错误 { #errors }

| 异常 | 何时抛出 |
|---|---|
| [`FileFormatError`](../reference/api/utilities.md#mdapy.errors.FileFormatError) | 文件不符合其格式。信息以 `file:line:` 开头，异常带有 `path` 和 `line` 属性。 |
| [`UnsupportedFormat`](../reference/api/utilities.md#mdapy.errors.UnsupportedFormat) | 未知的格式名称、不能读或写的格式，或在 Python 3.14 之前使用 zstd。 |
| [`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter) | 帧不存在，或体系无法按该格式写出。 |
| `FileNotFoundError` | 文件不存在。 |

<!-- translated from f78ee97be3fb -->
