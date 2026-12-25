# LAMMPS data

`lammps-data` 格式读写 LAMMPS（[Thompson et al. (2022)](../references.md#thompson2022)）的 `read_data` 和 `write_data` 数据文件，遵循 LAMMPS stable_30Sep2026，支持分子动力学的原子样式：`atomic`、`charge`、`bond`、`angle`、`molecular` 和 `full`。扩展名为 `.data` 或 `.lmp`，或文件名以 `data.` 开头的文件会被识别。

```python
import numpy as np
import mdapy as mp
from mdapy.io import read, write

water = mp.System(
    positions=[[1.0, 1.0, 1.0], [1.96, 1.0, 1.0], [0.76, 1.93, 1.0]],
    box=mp.Box(10.0),
    elements=["O", "H", "H"],
    topology=mp.Topology(bonds=[[0, 1], [0, 2]], angles=[[1, 0, 2]]),
).with_columns(charge=[-0.8476, 0.4238, 0.4238], molecule=[1, 1, 1])
write("water.data", water)
same = read("water.data")
same.table["element"].to_list()  # ['O', 'H', 'H']，来自 Masses 段的注释
```

`water.data` 的内容为

```text
LAMMPS data file via MDAPY 2.0.0, timestep = 0, units = metal

3 atoms
2 atom types
2 bonds
1 bond types
1 angles
1 angle types

0.0 10.0 xlo xhi
0.0 10.0 ylo yhi
0.0 10.0 zlo zhi

Masses

1 15.999 # O
2 1.008 # H

Atoms # full

1 1 1 -0.8476 1 1 1
2 1 2 0.4238 1.96 1 1
3 1 2 0.4238 0.76 1.93 1

Bonds

1 1 1 2
2 1 1 3

Angles

1 1 2 1 3
```

## 选项 { #options }

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `atom_style` | str | 来自文件 | 读取时：文件未注明时 Atoms 段的原子样式。写出时：要写出的原子样式。 |
| `units` | str | 来自文件 | `"metal"` 或 `"real"`。读取时覆盖首行中注明的单位（`units = ...`，由 `write_data` 写出），未注明则为 metal。写出时为要写出的单位，否则用读入该文件时的单位（`info["lammps"]["units"]`），再否则为 metal。 |
| `elements` | list of str | | 读取时：按类型顺序给出每个原子类型的元素。写出时：对没有 `type` 列的体系，指定元素作为原子类型的顺序。 |
| `triclinic` | str | `"auto"` | 仅写出：盒子的写法，见[盒子](#box)。 |

## 原子 { #atoms }

每种原子样式有以下各列，它们成为同名的列：

| 原子样式 | Atoms 行 |
|---|---|
| `atomic` | `id type x y z` |
| `charge` | `id type charge x y z` |
| `bond`, `angle`, `molecular` | `id molecule type x y z` |
| `full` | `id molecule type charge x y z` |

每行末尾的三个整数是周期镜像标志，即 `image` 列。原子类型可以是数字，也可以是 `Atom Type Labels` 段的类型标签；`type` 列保存数字，当文件带标签时，`type_label` 保存标签。

原子样式取自段关键字的注释，如 `Atoms # full`。没有注释时，5 个值的行是 `atomic`（带镜像标志为 8 个），7 个值的行是 `full`（10 个）。6 个值的行同时符合 `charge` 和 `molecular`：若文件头声明了 bonds、angles、dihedrals 或 impropers 则读为 `molecular`，否则需要 `atom_style=`。

其他原子样式（如 `sphere` 或 `ellipsoid`）以及有限尺寸粒子的段（Ellipsoids、Lines、Triangles、Bodies）引发 [`UnsupportedFormat`](../api/utilities.md#mdapy.errors.UnsupportedFormat)。

写出时，样式取 `atom_style=`，否则取读入该文件时的样式（`info["lammps"]["atom_style"]`），否则取能容纳体系的最简样式：有拓扑或 `molecule` 列且有 `charge` 列时为 `full`，只有前者时为 `molecular`，只有后者时为 `charge`，其他情况为 `atomic`。缺少的 `molecule` 列写为分子 ID 0，LAMMPS 读作“不属于任何分子”。ID 取 `id` 列，否则为 1 到 N。

## 类型、质量和元素 { #types-masses-and-elements }

data 文件没有元素信息。读取时，每个原子类型的元素取自下列各项中第一个能为所有含原子的类型命名的一项：

1. `elements=` 选项；
2. Masses 段中每个质量后的注释，如 `1 63.546 # Cu`；
3. 原子类型标签，当它们是大小写一致的元素符号时；
4. 质量，每个在 0.01 amu 内恰好匹配一种稳定元素。

否则体系没有 `element` 列。Masses 段的质量成为 `mass` 列。

写出时，原子类型取 `type` 列。没有该列时，每个元素为一个类型，按 `elements=` 的顺序，否则按首次出现的顺序。Masses 段对每个类型取 `mass` 列，否则取从文件读入的质量（`info["lammps"]["masses"]`），否则取元素的标准原子量；原子全为同一元素的类型加注释 `# symbol`。没有原子的类型保留从文件读入的质量和标签。

## 盒子 { #box }

data 文件不带周期性信息：盒子在所有方向周期性。由 `xlo xhi`、`ylo yhi`、`zlo zhi` 和 `xy xz yz` 给出的盒子成为以 (xhi − xlo, 0, 0)、(xy, yhi − ylo, 0)、(xz, yz, zhi − zlo) 为行、原点为 (xlo, ylo, zlo) 的盒子。由 `avec`、`bvec`、`cvec` 和 `abc origin` 给出的一般三斜盒子保持其边矢量和原点不变。缺失的边界为 −0.5 和 0.5，与 LAMMPS 一致。

写出时由 `triclinic` 选择形式：

| `triclinic` | 写出的盒子 |
|---|---|
| `"auto"` | 当 **a** 沿 x 且 **b** 在 xy 平面内时写边界和倾斜因子；否则写一般形式。原子位置从不旋转。 |
| `"general"` | 总是一般形式 `avec bvec cvec abc origin`。 |
| `"restricted"` | 总是边界和倾斜因子；盒子、原子位置和速度按 [`Box.to_lammps`](../../structures/box.md) 旋转。 |

LAMMPS 要求右手系的边矢量，因此对左手系盒子，交换 **b** 与 **c** 以及第二和第三个镜像标志；晶格和原子位置不变。

## 拓扑、标签和系数 { #topology-labels-and-coefficients }

Bonds、Angles、Dihedrals 和 Impropers 成为[拓扑](../../structures/topology.md)，原子 ID 转为行号；Bond、Angle、Dihedral 和 Improper Type Labels 段的类型标签成为其各表的 `type_label` 列。键的 ID 不保留：写出的各项从 1 编号。

其他段和文件头的值保存在 `info["lammps"]` 中并原样写回：

| 键 | 内容 |
|---|---|
| `atom_style`, `units` | 按读入值 |
| `atom_types`, `bond_types`, ... | 文件头的类型数 |
| `masses` | 每个原子类型的质量 |
| `type_labels` | 按种类（`atom`、`bond`、...）给出的每个类型的标签 |
| `coeffs` | 每个系数段（`Pair Coeffs`、`PairIJ Coeffs`、`Bond Coeffs`、class2 的各段、...），保存为其样式注释和行 |
| `extra` | 文件头的 `extra ... per atom` 值 |

首行的时间步成为 `info["timestep"]`。系数不做单位换算，因此在一种单位制下读入的文件不能在另一单位制下写出系数。

## 单位 { #units }

| `units` | 文件中的速度 | 其他量 |
|---|---|---|
| `metal` | Å/ps | 与 MDAPY 相同 |
| `real` | Å/fs，与 Å/ps 相互换算 | 与 MDAPY 相同（g/mol 等于 amu；系数不换算） |

换算通过移动小数点完成，不引入舍入误差。其他单位制引发 `UnsupportedFormat`；`units="metal"` 读取这类文件时数值保持不变。

## 另见 { #see-also }

- LAMMPS 关于 `read_data` 和 `write_data` 的文档：
  <https://docs.lammps.org/read_data.html>、
  <https://docs.lammps.org/write_data.html>

<!-- translated from a88d8dbb409b -->
