# LAMMPS data

MDAPY 读写 LAMMPS（[Thompson et al. (2022)](../references.md#thompson2022)）的 data 文件，也就是 `read_data` 和 `write_data` 命令所用的文件，以 LAMMPS stable_30Sep2026 的定义为准。支持分子动力学常用的原子样式：`atomic`、`charge`、`bond`、`angle`、`molecular` 和 `full`。扩展名为 `.data` 或 `.lmp`，或者文件名以 `data.` 开头时，`read` 和 `write` 会自动识别为 `lammps-data` 格式。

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

这样得到的 `water.data` 内容如下：

```text
LAMMPS data file via MDAPY 2.4.0, timestep = 0, units = metal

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
| `atom_style` | str | 由文件决定 | 读取：Atoms 段的原子样式，用于文件没有注明的情况。写出：要写的原子样式 |
| `units` | str | 由文件决定，否则为 `"metal"` | `"metal"` 或 `"real"`。读取时指定文件的单位制，不管首行写的是什么（`write_data` 会在首行写上 `units = ...`）。写出时指定要写的单位制，默认沿用读入文件时的单位制，即 `info["lammps"]["units"]` |
| `elements` | list of str | | 读取：按原子类型的顺序列出各类型的元素，必须列全。写出：把元素编为原子类型时的顺序，用于没有 `type` 列的体系 |
| `triclinic` | str | `"auto"` | 仅用于写出：盒子的写法，见[盒子](#box) |

## 原子 { #atoms }

Atoms 段有哪些列，由原子样式决定。它们成为体系中的同名列，`x y z` 则成为 `positions`：

| 原子样式 | Atoms 行 |
|---|---|
| `atomic` | `id type x y z` |
| `charge` | `id type charge x y z` |
| `bond`, `angle`, `molecular` | `id molecule type x y z` |
| `full` | `id molecule type charge x y z` |

如果每行末尾还有三个整数，它们就是周期镜像标志，读入后成为 `image` 列。原子类型可以写编号，也可以写 `Atom Type Labels` 段中的标签。`type` 列保存编号，文件带有标签时，`type_label` 列保存标签。

**读取时的样式。** 段名后面的注释注明原子样式，如 `Atoms # full`。没有注释时，MDAPY 根据每行有几个值来判断：5 个值（带镜像标志时 8 个）是 `atomic`，7 个值（带镜像标志时 10 个）是 `full`。6 个或 9 个值既可能是 `charge`，也可能是 `molecular`：如果文件头声明了键、键角、二面角或反常二面角，就当作 `molecular`，否则必须指定 `atom_style=`。

**写出时的样式。** 首先采用 `atom_style=`，其次采用读入文件时的样式 `info["lammps"]["atom_style"]`。两者都没有时，采用足以容纳体系的最简单的样式：

| 体系中有 | 样式 |
|---|---|
| 拓扑或 `molecule` 列，以及 `charge` 列 | `full` |
| 拓扑或 `molecule` 列 | `molecular` |
| `charge` 列 | `charge` |
| 以上都没有 | `atomic` |

没有 `molecule` 列时，分子 ID 写为 0，在 LAMMPS 中表示“不属于任何分子”。原子 ID 取自 `id` 列，没有这一列时为 1 到 N。

## 类型、质量和元素 { #types-masses-and-elements }

data 文件中没有专门存放元素的列，因此 MDAPY 从别处查找。下面几项中，哪一项最先能确定所有含原子的类型的元素，就采用哪一项：

1. `elements=` 选项；
2. Masses 段中质量后面的注释，如 `1 63.546 # Cu`；
3. 原子类型标签，前提是它们是大小写正确的元素符号；
4. 质量，前提是每个质量都恰好与一个有标准原子量的元素相符，误差不超过 0.01 amu（[元素](../elements.md#identifying-elements-from-masses)）。

如果都不行，体系就没有 `element` 列。Masses 段的质量成为 `mass` 列。

写出时，原子类型取自 `type` 列。没有这一列时，每种元素编为一个类型，顺序由 `elements=` 指定，默认按元素首次出现的顺序。既没有类型也没有元素的体系，只有一个类型 1。

Masses 段中每个类型的质量，首先取自 `mass` 列，其次取自读入的文件（`info["lammps"]["masses"]`），最后取元素的标准原子量。如果一个类型的原子都是同一种元素，质量后面会加上注释 `# symbol`。没有原子的类型，保留读入时的质量和标签。如果一个质量都不知道，文件中就没有 Masses 段。

## 盒子 { #box }

data 文件不说明哪些方向是周期性的，因此读入的盒子在所有方向上都是周期性的。

- 边界 `xlo xhi`、`ylo yhi`、`zlo zhi` 和倾斜因子 `xy xz yz` 给定的盒子，三个边矢量为 (xhi − xlo, 0, 0)、(xy, yhi − ylo, 0) 和 (xz, yz, zhi − zlo)，原点为 (xlo, ylo, zlo)。文件中没有的边界取 −0.5 和 0.5，与 LAMMPS 相同。
- 用 `avec`、`bvec`、`cvec` 和 `abc origin` 给定的一般三斜盒子，保持原有的边矢量和原点。

写出盒子的形式由选项 `triclinic` 决定：

| `triclinic` | 写出的盒子 |
|---|---|
| `"auto"` | 当 **a** 沿 x 且 **b** 在 xy 平面内时写边界和倾斜因子；否则写一般形式。原子位置从不旋转。 |
| `"general"` | 总是一般形式 `avec bvec cvec abc origin`。 |
| `"restricted"` | 总是边界和倾斜因子；盒子、原子位置和速度按 [`Box.to_lammps`](../../structures/box.md) 旋转。 |

LAMMPS 要求边矢量构成右手系。遇到左手系的盒子，MDAPY 会交换 **b** 和 **c**，同时交换第二个和第三个镜像标志。晶格和原子位置都不变。

## 拓扑、标签和系数 { #topology-labels-and-coefficients }

Bonds、Angles、Dihedrals 和 Impropers 段成为体系的[拓扑](../../structures/topology.md)，其中用行号而不是 ID 指代原子。它们的类型标签成为各自表中的 `type_label` 列。这些键和角的 ID 不保留，写出时从 1 开始重新编号。

其余的段和文件头中的数值保存在 `info["lammps"]` 中，写出时原样写回：

| 键 | 内容 |
|---|---|
| `atom_style`, `units` | 按读入值 |
| `atom_types`, `bond_types`, ... | 文件头的类型数 |
| `masses` | 每个原子类型的质量 |
| `type_labels` | 按种类（`atom`、`bond`、...）给出的每个类型的标签 |
| `coeffs` | 每个系数段（`Pair Coeffs`、`PairIJ Coeffs`、`Bond Coeffs`、class2 的各段、...），保存为其样式注释和行 |
| `extra` | 文件头的 `extra ... per atom` 值 |

首行中的时间步成为 `info["timestep"]`。

## 单位 { #units }

| `units` | 文件中的速度 | 其他量 |
|---|---|---|
| `metal` | Å/ps | 与 MDAPY 相同 |
| `real` | Å/fs，与 Å/ps 相互换算 | 与 MDAPY 相同（g/mol 等于 amu；系数不换算） |

换算速度只需移动小数点，因此没有舍入误差。

## 错误 { #errors }

- 文件使用其他原子样式（如 `sphere` 或 `ellipsoid`），或者含有有限尺寸粒子的段（Ellipsoids、Lines、Triangles、Bodies）时，`read` 会抛出 [`UnsupportedFormat`](../api/utilities.md#mdapy.errors.UnsupportedFormat)。
- 首行注明的单位制不是 metal 或 real 时，`read` 会抛出 `UnsupportedFormat`。加上 `units="metal"` 就能读取，但数值不作任何换算。
- 文件同时给出边界和边矢量，或者某一行无法读取时，`read` 会抛出 [`FileFormatError`](../api/utilities.md#mdapy.errors.FileFormatError)。
- 同一类型的原子质量不同，或者只知道一部分类型的质量时，`write` 会抛出 [`InvalidParameter`](../api/utilities.md#mdapy.errors.InvalidParameter)。
- 体系还带有读入的势函数系数时，不能换用另一种单位制写出，因为 MDAPY 不换算系数。这时 `write` 会抛出 `InvalidParameter`。

## 另见 { #see-also }

- LAMMPS 关于 `read_data` 和 `write_data` 的文档：
  <https://docs.lammps.org/read_data.html>、
  <https://docs.lammps.org/write_data.html>

<!-- translated from 74d203ad8822 -->
