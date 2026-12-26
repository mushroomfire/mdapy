# LAMMPS dump

`lammps-dump` 格式读写 LAMMPS 的 `dump atom` 和 `dump custom` 命令生成的文本 dump 文件，遵循 LAMMPS stable_30Sep2026，帧数不限。扩展名为 `.dump` 或 `.lammpstrj`，或文件名以 `dump.` 开头的文件会被识别。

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
| `units` | str | 来自文件，否则 `"metal"` | `"metal"` 或 `"real"`。读取时覆盖 `ITEM: UNITS`；写出时为文件的单位制。 |
| `elements` | list of str | | 读取时：按类型顺序给出每个原子类型的元素，用于没有 `element` 列的 dump。写出时：对没有 `type` 列的体系，指定元素作为原子类型的顺序；不给出时按元素在各帧中首次出现的顺序，使一个元素在每一帧保持同一类型。 |
| `triclinic` | str | `"auto"` | 仅写出：`"auto"`、`"general"` 或 `"restricted"`，与 [LAMMPS data](lammps-data.md#box) 相同。 |
| `columns` | list of str | 所有列 | 仅写出：除 `id`、`type`、`element`、`type_label` 和原子位置外要写出的列。 |

## 帧 { #frames }

每一帧包含 LAMMPS 所写的以下条目：

| 条目 | 含义 | 在 MDAPY 中 |
|---|---|---|
| `ITEM: UNITS` | 单位制；LAMMPS 只在第一帧写出，适用于所有帧 | |
| `ITEM: TIME` | 经过的时间，ps（metal）或 fs（real） | `info["time"]`，ps |
| `ITEM: TIMESTEP` | 时间步 | `info["timestep"]` |
| `ITEM: NUMBER OF ATOMS` | | 行数 |
| `ITEM: BOX BOUNDS` | 盒子及其边界标志 | `box` |
| `ITEM: ATOMS` | 各列的名称 | 各列 |

边界标志 `pp` 表示该方向是周期性的；`f`、`s` 和 `m` 标志则不是。三斜盒子（`xy xz yz`）在 LAMMPS 中写为其包围盒，按 LAMMPS 关于三斜盒子的文档从中还原盒子；一般三斜盒子（`abc origin`）保持其边矢量和原点。写出时使用同样的形式。其他样式的 dump（local、grid、cfg、yaml、xyz）和二进制 dump 引发 [`UnsupportedFormat`](../api/utilities.md#mdapy.errors.UnsupportedFormat)；xyz dump 可作为[扩展 XYZ](extxyz.md) 读取。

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
| `ix iy iz` | `image`；若原子位置来自 `xu yu zu` 或 `xsu ysu zsu`，则仍为 `ix`、`iy`、`iz` 列 | |
| `vx vy vz` | `velocities` | real：Å/fs 到 Å/ps，按十进制换算 |
| `fx fy fz` | `forces` | real：kcal/mol/Å 到 eV/Å |
| `name[1]` ... `name[k]` | `name`，数组列 | |

矢量需要三个分量齐全。其他列，包括未用于原子位置的坐标组，保持其名称和值；名称以 `i_` 开头的读为 `int64`，其余读为 `float64`。行保持文件中的顺序。

解折叠坐标（`xu yu zu`、`xsu ysu zsu`）已经包含了镜像，旁边的镜像标志不能再加一次，因此不生成 `image` 列。含 `x y z ix iy iz` 的 dump 无论原子在两帧之间移动多远都能跟踪；对于解折叠坐标，[均方位移](../../analysis/msd.md#parameters)等分析用 `unwrap=False` 做到这一点。

写出时，首先是 `id`（或 1 到 N）、`type`（来自 `type` 列，或按 [LAMMPS data](lammps-data.md#types-masses-and-elements) 的规则由元素得到）、如有的 `element` 和 `typelabel`，以及 `x y z`，接着是存在的 `mol`、`q`、`mass`、`ix iy iz`、`vx vy vz` 和 `fx fy fz`，然后是其余每个数值列（用自身名称），数组列写为 `name[1]` 到 `name[k]`。布尔值写为 0 和 1；除 LAMMPS 自身整数列以外的列读回时为 `float64`，因为 dump 不保存类型；[MDAPY 格式](mdapy.md)可保留类型。第一帧以 `ITEM: UNITS` 开头；当 `info` 有 `time` 时写出 `ITEM: TIME`。`info` 的其他值不写出。若体系带有普通列 `ix`、`iy` 和 `iz`，其原子位置写为 `xu yu zu`，这样读回的结果不变；若同时有 `image` 列，则不写出这三列。

`triclinic="restricted"` 会把其他取向的盒子转过来，同时转动原子位置、速度和力，MDAPY 认识的其他矢量（`magmoms`、`mforces`、`sphere_moment` 和 `displacement`）以及张量（`atomic_virials`、`born_charges` 和 `elastic_strain`）。其他可能含有方向的列，包括有 3、6 或 9 个值的列，按原样写出，并发出警告指明是哪些列。

## 另见 { #see-also }

- LAMMPS 关于 `dump`、`dump_modify` 和 `read_dump` 的文档：
  <https://docs.lammps.org/dump.html>、
  <https://docs.lammps.org/dump_modify.html>、
  <https://docs.lammps.org/read_dump.html>
- LAMMPS 中的三斜盒子：<https://docs.lammps.org/Howto_triclinic.html>

<!-- translated from f7c2866472c8 -->
