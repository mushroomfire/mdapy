# 扩展 XYZ

扩展 XYZ 格式的文件包含一帧或多帧，每帧有逐原子的各列、晶格，以及能量等属于整帧的数值。训练集通常采用这种格式。MDAPY 按照 ASE（[Larsen et al. (2017)](../references.md#larsen2017)）和 GPUMD（[Fan et al. (2022)](../references.md#fan2022)）的约定读写。扩展名为 `.xyz` 或 `.extxyz` 时，`read` 和 `write` 会自动把文件识别为 `extxyz` 格式。

```python
from pathlib import Path
import numpy as np
import mdapy as mp
from mdapy.io import write

system = mp.System(
    positions=[[0.0, 0.0, 0.0], [1.8, 1.8, 0.0]],
    box=mp.Box(3.6),
    elements=["Cu", "Cu"],
    info={"energy": -7.0, "config_type": "fcc"},
).with_columns(forces=np.zeros((2, 3)))
write("cu.xyz", system)
print(Path("cu.xyz").read_text())
```

写出的内容为

```text
2
Lattice="3.6 0.0 0.0 0.0 3.6 0.0 0.0 0.0 3.6" Properties=species:S:1:pos:R:3:forces:R:3 pbc="T T T" energy=-7.0 config_type=fcc
Cu 0 0 0 0 0 0
Cu 1.8 1.8 0 0 0 0
```

每一帧的第一行是原子数，第二行是由 `key=value` 对组成的注释行，随后每个原子占一行，各列的含义由注释行中的 `Properties` 说明。下一帧紧接在后面，只有文件末尾才允许有空行。

## 选项 { #options }

读取没有选项。写出有一个：

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `columns` | list of str | 所有列 | 要写出的列。`element` 和 `positions` 总会写出，而且排在最前面 |

## 逐原子列 { #per-atom-columns }

`Properties` 用 `name:type:width` 描述每一列，其中 type 为 `R`（实数）、`I`（整数）、`L`（逻辑值，`T` 或 `F`）或 `S`（文本）。MDAPY 认识下面这些名称。如果某个属性的类型或宽度与表中不同，`read` 会抛出 [`FileFormatError`](../api/utilities.md#mdapy.errors.FileFormatError)。

| 属性 | MDAPY 列 | 换算 |
|---|---|---|
| `species:S:1` | `element` | 元素符号改为首字母大写，例如 `CU` 变为 `Cu`。 |
| `Z:I:1` | `element` | 原子序数；在没有 `species` 时使用。 |
| `pos:R:3` | `positions` | |
| `vel:R:3` | `velocities` | Å/fs（GPUMD）到 Å/ps。 |
| `momenta:R:3` | `velocities` | ASE 动量除以质量（取自 `mass`，否则用标准原子量），从 amu·Å 每 ASE 时间单位（Å·(amu/eV)<sup>1/2</sup> ≈ 10.18 fs）换算到 Å/ps。 |
| `force:R:3`、`forces:R:3` | `forces` | |
| `mass:R:1`、`masses:R:1` | `mass` | |
| `charge:R:1`、`initial_charges:R:1` | `charge` | |
| `energies:R:1`、`energy_atom:R:1` | `atomic_energies` | |
| `atomic_virials:R:9` | `atomic_virials` | 3×3，逐行。 |
| `born_charges:R:9` | `born_charges` | 3×3，逐行。 |
| `magmoms:R:1`、`magmoms:R:3` | `magmoms` | 以 Bohr 磁子为单位的磁矩：沿 z 的数值，或矢量。 |
| `mforces:R:1`、`mforces:R:3` | `mforces` | 每个磁矩所受的力 −∂E/∂**m**，单位为 eV 每 Bohr 磁子。 |
| `sphere_moment:R:1`、`sphere_moment:R:3` | `sphere_moment` | 每个原子周围球内的磁矩，单位为 Bohr 磁子（[DFT](../../dft/dft.md#the-results-in-the-system)）。 |

有时两个属性对应 MDAPY 的同一列，例如 `force` 和 `forces`。这时，与该列同名的属性成为这一列。如果都不同名，例如 `vel` 和 `momenta`，则采用文件中排在前面的那个。另一个属性保留自己的名称。

其他属性都成为同名的列，类型为 `float64`、`int64`、布尔或文本，宽度大于 1 时为数组列。没有 `Properties` 的帧，按 `species:S:1:pos:R:3` 读取，与普通的 XYZ 文件相同。

写出时，`element` 写为 `species`，`positions` 写为 `pos`，`velocities` 写为 `vel`，单位 Å/fs，`atomic_energies` 写为 `energies`。其他列的名称不变。如果每个原子的数组不止一维，就逐行展平后写出。

文件不保存数值的位宽，因此整数读回时都是 `int64`，`float32` 变为 `float64`。多维数组读回时是展平的，只有 `atomic_virials` 和 `born_charges` 例外。要保留所有的类型和形状，请使用 [MDAPY 格式](mdapy.md)。

## 注释行 { #the-comment-line }

| 键 | 含义 | 在 MDAPY 中 |
|---|---|---|
| `Lattice` | 9 个数：依次为晶格矢量 **a**、**b**、**c** | `box.matrix` |
| `pbc` | 每个方向各一个 `T` 或 `F`，也可以只写一个，表示所有方向；有 `Lattice` 时默认为 `T T T` | `box.pbc` |
| `Origin` | 3 个数：盒子的角点；仅在非零时写出 | `box.origin` |
| `Properties` | 逐原子列，见上文 | |
| `energy` | 总能量，eV | `info["energy"]` |
| `virial` | 按 Fortran 顺序的 9 个数，或按 Voigt 顺序（xx yy zz yz xz xy）的 6 个数，eV | `info["virial"]`，3×3 |
| `stress` | 同样的排列，eV/Å<sup>3</sup>，拉伸为正 | `info["stress"]`，3×3，GPa |

这些键不区分大小写，因为 GPUMD 把它们写成小写。没有 `Lattice` 的帧，盒子由 MDAPY 按原子的范围确定，而且没有周期性（见[模拟盒子](../../structures/box.md)）。这时不能有 `Origin`，`pbc` 也不能为真。如果 `Lattice` 全为零，而且 `pbc` 为假，就当作没有 `Lattice`。

**其他的键**成为 `info` 的条目，大小写不变。它们的值按下面的顺序尝试，采用第一个符合的类型：

- `int64`、`float64` 或布尔值（`T`、`F`、`True`、`False`、`true`、`false`、`TRUE`、`FALSE`）；
- 由上述某种类型的值组成的数组，以空格或逗号分隔；
- 前缀 `_JSON ` 之后的 JSON；
- 文本。

没有值的键为 `True`。值中有空格时，要用 `""`、`''`、`{}` 或 `[]` 括起来。反斜杠表示后一个字符按原样读取。

**自由注释。** 普通 XYZ 文件的注释行往往没有 `=`，例如 `water, relaxed with PBE`。MDAPY 把它整行保存为 `info["comment"]`，写出时写为 `comment="..."`。

**写出 `info`。** 数字、布尔值、文本，以及含有多个数字的一维数组直接写出。其他内容写为 `_JSON`，包括其他形状的数组、映射、`None`、超出 `int64` 的整数、含有换行的文本，以及读回时会变成数字的文本。数值不会改变，但数字列表读回时是 NumPy 数组，其他列表读回时是元组。

## 其他程序 { #other-programs }

- **ASE** 保存动量而不是速度，MDAPY 读取时会换算成速度。MDAPY 写出的是 `vel`，ASE 把它保存为同名的数组。ASE 会把属性 `charge` 当作计算器算出的电荷。
- **OVITO** 把速度写为 `velo`，单位与它得到速度时相同，并把 MDAPY 的 `vel` 读为同名的属性。文件中没有说明 `velo` 的单位，因此 MDAPY 只把它保存为同名的列。如果这些速度来自使用 metal 单位的 LAMMPS，单位就是 Å/ps，可以用 `system.with_columns(velocities=system["velo"])` 把它们设为体系的速度。
- **GPUMD** 的训练文件（`train.xyz`）包含 `energy`、每个原子的力 `force`，以及 `virial`（eV）或 `stress`（eV/Å<sup>3</sup>，符号与上表相同）。

!!! warning "`dump_exyz` 和 `dump_xyz` 的应力"
    GPUMD 的 `dump_exyz` 和 `dump_xyz` 命令把压强张量写在 `stress` 键下，以压缩为正，与上表的符号相反。MDAPY 按文件中的数值读取，因此对这类文件，你需要自己改变符号。

## 错误 { #errors }

- 体系没有 `element` 列时，`write` 会抛出 [`MissingProperty`](../api/utilities.md#mdapy.errors.MissingProperty)。
- 某一列的类型不受支持、有缺失值，或者其中的文本为空或含有空格时，`write` 会抛出错误，并指出是哪一列。
- `info` 中有键 `Lattice`、`pbc`、`Origin` 或 `Properties`（不论大小写），或者 `energy`、`virial`、`stress` 中含有大写字母，或者键中有换行时，`write` 会抛出 [`InvalidParameter`](../api/utilities.md#mdapy.errors.InvalidParameter)。

## 另见 { #see-also }

- 扩展 XYZ 规范，libAtoms：<https://github.com/libAtoms/extxyz>

<!-- translated from 6cfa373592f3 -->
