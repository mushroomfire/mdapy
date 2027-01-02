# LAMMPS dump

MDAPY 读写 LAMMPS 的 `dump atom` 和 `dump custom` 命令产生的文本文件，以 LAMMPS stable_30Sep2026 的写法为准，帧数不限。扩展名为 `.dump` 或 `.lammpstrj`，或者文件名以 `dump.` 开头时，`read` 和 `write` 会自动把文件识别为 `lammps-dump` 格式。

```python
import numpy as np
import mdapy as mp
from mdapy.io import read, write

rng = np.random.default_rng(0)
system = mp.System(
    positions=rng.random((4, 3)) * 5,
    box=mp.Box(5.0),
    elements=["Cu", "Cu", "Zr", "Zr"],
).with_columns(velocities=rng.standard_normal((4, 3)))
frames = (
    system.with_columns(positions=system["positions"] + 0.1 * k).with_info(
        timestep=100 * k
    )
    for k in range(3)
)
write("run.dump", frames)
last = read("run.dump", frame=-1)
last.info["timestep"]  # 200
```

## 选项 { #options }

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `units` | str | 读取：由文件决定，未注明时为 `"metal"`；写出：`"metal"` | `"metal"` 或 `"real"`。读取时指定文件的单位制，不管 `ITEM: UNITS` 写的是什么。写出时指定要写的单位制。MDAPY 不会记住 dump 是用哪种单位读入的 |
| `elements` | list of str | | 读取：按原子类型的顺序列出各类型的元素，用于没有 `element` 列的 dump。写出：把元素编为原子类型时的顺序，用于没有 `type` 列的体系。默认按元素在各帧中首次出现的顺序，这样同一元素在每一帧中的类型都相同 |
| `triclinic` | str | `"auto"` | 仅用于写出：`"auto"`、`"general"` 或 `"restricted"`，与 [LAMMPS data](lammps-data.md#box) 相同。`"restricted"` 会把原子的各种矢量随盒子一起旋转，[见下文](#frames) |
| `columns` | list of str | 所有列 | 仅用于写出：除 `id`、`type`、`element`、`type_label` 和原子位置以外，还要写出哪些列 |

## 帧 { #frames }

每一帧由以下条目组成：

| 条目 | 含义 | 在 MDAPY 中 |
|---|---|---|
| `ITEM: UNITS` | 单位制；LAMMPS 只在第一帧写出，适用于所有帧 | |
| `ITEM: TIME` | 经过的时间，ps（metal）或 fs（real） | `info["time"]`，ps |
| `ITEM: TIMESTEP` | 时间步 | `info["timestep"]` |
| `ITEM: NUMBER OF ATOMS` | | 行数 |
| `ITEM: BOX BOUNDS` | 盒子及其边界标志 | `box` |
| `ITEM: ATOMS` | 各列的名称 | 各列 |

边界标志为 `pp` 的方向是周期性的，为 `f`、`s` 或 `m` 的方向则不是，MDAPY 把后者写为 `ff`。

对于三斜盒子（`xy xz yz`），LAMMPS 写出的是包围它的长方体的边界，MDAPY 按照 LAMMPS 文档中的方法由此算出盒子本身。一般三斜盒子（`abc origin`）则保持原有的边矢量和原点。MDAPY 写出时，两种盒子也各用 LAMMPS 的相应写法。

使用 `triclinic="restricted"` 时，MDAPY 会旋转取向不同的盒子。原子位置、速度和力随之旋转，MDAPY 认识的其他矢量（`magmoms`、`mforces`、`sphere_moment` 和 `displacement`）和张量（`atomic_virials`、`born_charges` 和 `elastic_strain`）也是如此。其余的列都按原样写出。如果其中有些列可能含有方向，例如每个原子有 3、6 或 9 个值，警告会指出是哪些列。

## 列 { #columns }

| dump 列 | MDAPY 列 | 换算 |
|---|---|---|
| `id` | `id` | |
| `type` | `type` | |
| `element` | `element` | |
| `typelabel` | `type_label` | |
| `mol` | `molecule` | |
| `q` | `charge` | |
| `mass` | `mass` | |
| `x y z`，否则 `xs ys zs`，否则 `xu yu zu`，否则 `xsu ysu zsu` | `positions` | 分数（缩放）坐标转为笛卡尔坐标 |
| `ix iy iz` | `image`；原子位置取自 `xu yu zu` 或 `xsu ysu zsu` 时，为 `ix`、`iy` 和 `iz` 三列 | |
| `vx vy vz` | `velocities` | real：Å/fs 到 Å/ps，只移动小数点，没有舍入误差 |
| `fx fy fz` | `forces` | real：kcal/mol/Å 到 eV/Å |
| `name[1]` ... `name[k]` | `name`，数组列 | |

只有当文件中三个分量齐全时，MDAPY 才把它们合并为一个矢量列。其他的列都保留原来的名称和数值，没有用作原子位置的坐标也是如此。名称以 `i_` 或 `i2_` 开头的列，以及 `proc` 和 `procp1`，读为 `int64`，其余读为 `float64`。各行保持文件中的顺序。

**解折叠坐标。** `xu yu zu` 和 `xsu ysu zsu` 已经包含了周期镜像，旁边的镜像标志不能再加一次，因此它们保留为普通的列 `ix`、`iy` 和 `iz`，而 MDAPY 加上的 `image` 列全为零。这样，无论原子在两帧之间移动多远，[均方位移](../../analysis/msd.md#parameters)等分析都能跟踪它们，与 `x y z ix iy iz` 的情况相同。

写出时，各列的顺序如下：

1. `id`，没有这一列时为 1 到 N；`type`，取自 `type` 列，或者像 [LAMMPS data](lammps-data.md#types-masses-and-elements) 那样由元素得到；体系中有的 `element` 和 `typelabel`；以及 `x y z`。
2. 体系中有的 `mol`、`q`、`mass`、`ix iy iz`、`vx vy vz` 和 `fx fy fz`。
3. 其余的数值列，名称不变；数组列写为 `name[1]` 到 `name[k]`，布尔值写为 0 和 1。

如果体系有普通的列 `ix`、`iy` 和 `iz`，说明原子位置已经包含镜像。这时 MDAPY 把位置写为 `xu yu zu`，而不是 `x y z`，读回的结果就不变。如果体系同时还有不全为零的 `image` 列，例如用 `wrap` 处理之后，MDAPY 就写出 `x y z` 和这一列的标志，不写这三列。

第一帧以 `ITEM: UNITS` 开头。时间步取自 `info["timestep"]`，没有时为 0。只有 `info` 中有 `time` 时，才写出 `ITEM: TIME`。`info` 的其他内容不写出。dump 不保存各列的类型，因此除 `id`、`type`、`mol`、`ix iy iz` 和上面提到的整数列以外，其他数值列读回时都是 `float64`。要保留类型，请使用 [MDAPY 格式](mdapy.md)。

## 二进制 dump { #binary }

文件名以 `.bin` 结尾的 dump，LAMMPS 按二进制写出。MDAPY 把它作为 `lammps-binary` 格式读取，按扩展名 `.bin` 和 `.lammpsbin` 识别；其他文件名需要传入 `format="lammps-binary"`。帧、列和换算与上面的文本 dump 相同，与写出文件的机器采用哪种字节序无关，各进程写出的数据块会合在一起。MDAPY 不写二进制 dump。

<!-- skip-test -->
```python
from mdapy.io import read_trajectory

frames = read_trajectory("run.bin", elements=["Cu", "Zr"])
```

二进制 dump 不保存元素名称：`element` 和 `typelabel` 列保存的是类型编号。MDAPY 把它们读为 `type`，元素由 `elements=` 指定。其他参数是上面的 `units` 和 `elements`，以及 `columns`，即各列的名称，用于旧版本 LAMMPS 写出的、没有保存列名的文件：

<!-- skip-test -->
```python
read("old.bin", columns=["id", "type", "x", "y", "z"])
```

文件在一帧中间结束，或者不是 `atom` 或 `custom` 样式的二进制 dump 时，抛出 [`FileFormatError`](../api/utilities.md#mdapy.errors.FileFormatError)，并指出这一帧从哪个字节开始。

## 错误 { #errors }

- 把二进制 dump 当作文本 dump 读取，或者读取 `local`、`grid`、`cfg`、`yaml` 或 `xyz` 样式的 dump 时，`read` 会抛出 [`UnsupportedFormat`](../api/utilities.md#mdapy.errors.UnsupportedFormat)，并指出是哪种样式。`xyz` 样式的 dump 就是普通的 XYZ 文件：如果用 `dump_modify element` 写入了化学符号，而不是类型的编号，就可以用 `format="extxyz"` 读取（见[扩展 XYZ](extxyz.md)）。
- dump 使用 metal 和 real 以外的单位制时，`read` 会抛出 `UnsupportedFormat`。加上 `units="metal"` 就能读取，但数值不作任何换算。
- 要写出的列是文本，又不是 `element` 或 `type_label` 时，`write` 会抛出 `UnsupportedFormat`。有缺失值，或者列名中有空格时，会抛出 [`InvalidParameter`](../api/utilities.md#mdapy.errors.InvalidParameter)。

## 另见 { #see-also }

- LAMMPS 关于 `dump`、`dump_modify` 和 `read_dump` 的文档：
  <https://docs.lammps.org/dump.html>、
  <https://docs.lammps.org/dump_modify.html>、
  <https://docs.lammps.org/read_dump.html>
- LAMMPS 中的三斜盒子：<https://docs.lammps.org/Howto_triclinic.html>

<!-- translated from c08fa5b0dcae -->
