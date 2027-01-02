# 读写文件

`mdapy.io.read` 读取文件中的一帧，返回一个 [`System`](system.md)。`mdapy.io.write` 把一个或多个体系写入文件。MDAPY 根据文件名判断格式，压缩文件也不需要额外的步骤。要处理一个文件里的所有帧，用 [`read_trajectory`](trajectory.md)。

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
| `path` | str 或路径 | | 要读取的文件。 |
| `format` | str | 由文件名判断 | [格式](#formats)的名称。 |
| `frame` | int32 | `0` | 文件有多帧时，读取哪一帧。负数从末尾往前数。 |
| `**options` | | | 该格式的选项，列在该格式的页面上。 |

`read` 返回一个 `System`。它根据文件开头的几个字节识别压缩文件，和文件名无关，支持 gzip、bzip2、xz，以及 Python 3.14 或更新版本下的 zstd。

读取第 `k` 帧时，MDAPY 会跳过它前面的帧，不读其中的原子。`frame` 为负数时，例如 `frame=-1`，要把整个文件过一遍。没有压缩的文件不会整个装进内存，压缩文件则要先解压到内存里。

## 写入 { #writing }

`mdapy.io.write(path, systems, format=None, **options)`

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `path` | str 或路径 | | 要写入的文件。已有的同名文件会被替换。 |
| `systems` | `System` 或由 `System` 组成的可迭代对象 | | 一个体系；如果格式支持多帧，也可以是多个体系。 |
| `format` | str | 由文件名判断 | [格式](#formats)的名称。 |
| `**options` | | | 该格式的选项，列在该格式的页面上。 |

如果格式支持多帧，又传入了生成器之类的迭代器，`write` 每次只取一个体系，所以很长的轨迹不必全部装进内存。文件写完之后才会得到正式的文件名。如果中途失败，没写完的文件会删除，原有的同名文件保持不变。

## 压缩文件 { #compressed-files }

要写出压缩文件，让文件名以 `.gz`、`.bz2`、`.xz` 或 `.zst` 结尾即可。

建议用 `.gz`。MDAPY 会用所有线程来压缩它，其他能读压缩文件的程序大多也能读它。另外三种只用一个线程压缩，所以慢得多，文件也小不了多少。gzip 的耗时见[读写文件](../performance/files.md)。

## 格式 { #formats }

| 名称 | 扩展名 | 读 | 写 | 帧数 | 页面 |
|---|---|---|---|---|---|
| `cif` | `.cif`、`.mcif` | 是 | 是 | 多帧 | [CIF](../reference/formats/cif.md) |
| `extxyz` | `.xyz`、`.extxyz` | 是 | 是 | 多帧 | [扩展 XYZ](../reference/formats/extxyz.md) |
| `lammps-binary` | `.bin`、`.lammpsbin` | 是 | 否 | 多帧 | [LAMMPS dump](../reference/formats/lammps-dump.md#binary) |
| `lammps-data` | `.data`、`.lmp`、文件名 `data.*` | 是 | 是 | 单帧 | [LAMMPS data](../reference/formats/lammps-data.md) |
| `lammps-dump` | `.dump`、`.lammpstrj`、文件名 `dump.*` | 是 | 是 | 多帧 | [LAMMPS dump](../reference/formats/lammps-dump.md) |
| `outcar` | `.outcar`、文件名 `OUTCAR*` | 是 | 否 | 多帧 | [VASP OUTCAR](../reference/formats/outcar.md) |
| `pdb` | `.pdb`、`.ent` | 是 | 是 | 多帧 | [PDB](../reference/formats/pdb.md) |
| `pos` | `.pos` | 是 | 是 | 单帧 | [POS 和 ePOS](../reference/formats/pos.md) |
| `epos` | `.epos` | 是 | 是 | 单帧 | [POS 和 ePOS](../reference/formats/pos.md) |
| `poscar` | `.vasp`、`.poscar`、文件名 `POSCAR*`、`CONTCAR*` | 是 | 是 | 单帧 | [VASP POSCAR](../reference/formats/poscar.md) |
| `vasprun` | 文件名 `*vasprun*.xml` | 是 | 否 | 多帧 | [VASP vasprun.xml](../reference/formats/vasprun.md) |
| `xdatcar` | `.xdatcar`、文件名 `XDATCAR*` | 是 | 否 | 多帧 | [VASP XDATCAR](../reference/formats/xdatcar.md) |
| `mdapy` | `.mdapy` | 是 | 是 | 多帧 | [MDAPY 文件](../reference/formats/mdapy.md) |

`mdapy.io.detect_format(path)` 返回文件名对应的格式。它会忽略压缩后缀，扩展名也不区分大小写。`data.*` 这样的名称模式，只有在没有扩展名能对上时才起作用。如果没有格式符合这个文件名，或者符合的不止一种，它会抛出 [`UnsupportedFormat`](../reference/api/utilities.md#mdapy.errors.UnsupportedFormat)，这时要给 `read` 或 `write` 传入 `format=`。

`mdapy.io.formats()` 返回一个 polars DataFrame，列出各种格式、它们的扩展名，以及 MDAPY 能不能读写它们。

## 文本文件中的数 { #numbers-in-text-files }

MDAPY 以文本形式读写数值时，会避免舍入误差：

- **读取**时，得到的是最接近文件中十进制数的双精度数，和 Python 的 `float()` 完全一样。小数点始终是 `.`，即使程序像 GUI 工具包那样，设置了用逗号作小数点的 locale。
- **写入**时，用的是能读回同一个双精度数的最短文本。
- **按 10 的幂换算单位**时，不产生舍入误差，两个方向都是精确的。例如，速度在文件里以 Å/fs 为单位，在 MDAPY 里以 Å/ps 为单位。

因此，只要文件里存的就是体系中的数值，读回来就和原来完全相同。下面几种格式会把其中一部分数值换一种形式保存：

- [POSCAR](../reference/formats/poscar.md) 默认保存分数坐标，所以原子位置的最后几位可能改变。它也不记录盒子的原点。如果原点不为零，这个原点就会丢失，原子位置随盒子一起平移。
- [LAMMPS dump](../reference/formats/lammps-dump.md) 保存的是倾斜盒子的外边界，盒子矢量和原点要由它算出，最后几位可能改变。
- [CIF](../reference/formats/cif.md) 和 [PDB](../reference/formats/pdb.md) 文件会把盒子转到各自规定的取向，并丢失原点；PDB 的坐标只保留三位小数。
- [POS 和 ePOS](../reference/formats/pos.md) 文件保存单精度数，约有 7 位有效数字。

## 错误 { #errors }

| 异常 | 何时抛出 |
|---|---|
| [`FileFormatError`](../reference/api/utilities.md#mdapy.errors.FileFormatError) | 文件不符合其格式。信息以 `file:line:` 开头，异常带有 `path` 和 `line` 属性。 |
| [`UnsupportedFormat`](../reference/api/utilities.md#mdapy.errors.UnsupportedFormat) | 未知的格式名称、不能读或写的格式，或在 Python 3.14 之前使用 zstd。 |
| [`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter) | 帧不存在，或体系无法按该格式写出。 |
| `FileNotFoundError` | 文件不存在。 |

<!-- translated from a31d1ec254da -->
