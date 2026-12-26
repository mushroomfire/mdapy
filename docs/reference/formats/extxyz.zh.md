# 扩展 XYZ

`extxyz` 格式（扩展名 `.xyz` 和 `.extxyz`）存储一帧或多帧，每帧带有逐原子的列、晶格和能量等全局值。MDAPY 读写 ASE（[Larsen et al. (2017)](../references.md#larsen2017)）和 GPUMD（[Fan et al. (2022)](../references.md#fan2022)）的约定。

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

每一帧由一行原子数、一行 `key=value` 对组成的注释行，以及每个原子一行组成，各列由 `Properties` 键描述。帧与帧直接相接；空行只能出现在文件末尾。

## 选项 { #options }

读取没有选项。写出有一个：

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `columns` | list of str | 所有列 | 要写出的逐原子列。`element` 和 `positions` 总是写出，且排在最前。 |

## 逐原子列 { #per-atom-columns }

`Properties` 把每一列列为 `name:type:width`，type 为 `R`（实数）、`I`（整数）、`L`（逻辑值，`T` 或 `F`）或 `S`（字符串）。某些名称成为 MDAPY 的列：

| 属性 | MDAPY 列 | 换算 |
|---|---|---|
| `species:S:1` | `element` | 符号首字母大写，故 `CU` 变为 `Cu`。 |
| `Z:I:1` | `element` | 原子序数；在没有 `species` 时使用。 |
| `pos:R:3` | `positions` | |
| `vel:R:3` | `velocities` | Å/fs（GPUMD）到 Å/ps。 |
| `momenta:R:3` | `velocities` | ASE 动量除以质量（取自 `mass`，否则用标准原子量），从 amu·Å 每 ASE 时间单位（Å·(amu/eV)<sup>1/2</sup> ≈ 10.18 fs）换算到 Å/ps。 |
| `force:R:3`, `forces:R:3` | `forces` | |
| `mass:R:1`, `masses:R:1` | `mass` | |
| `charge:R:1`, `initial_charges:R:1` | `charge` | |
| `energies:R:1`, `energy_atom:R:1` | `atomic_energies` | |
| `atomic_virials:R:9` | `atomic_virials` | 3×3，逐行。 |
| `born_charges:R:9` | `born_charges` | 3×3，逐行。 |
| `magmoms:R:1`, `magmoms:R:3` | `magmoms` | 以 Bohr 磁子为单位的磁矩：沿 z 的数值，或矢量。 |
| `mforces:R:1`, `mforces:R:3` | `mforces` | 每个磁矩所受的力 −∂E/∂**m**，单位 eV 每 Bohr 磁子。 |

当多个属性给出同一列时，与列同名的属性优先，如 `forces` 优于 `force`；否则第一个给出该列，如 `vel` 在 `momenta` 之前；其余保留各自名称。任何其他属性成为同名的列：`float64`、`int64`、布尔或字符串列，宽度大于 1 时为数组列。没有 `Properties` 时，一帧为 `species:S:1:pos:R:3`，与普通 XYZ 文件相同。

写出时，`element` 写为 `species`，`positions` 写为 `pos`，`velocities` 写为以 Å/fs 表示的 `vel`，`atomic_energies` 写为 `energies`。其他列保留名称；嵌套数组列逐行展平。文件只保存数字和文本而不保存位宽，因此任意位宽的整数列读回为 `int64`，`float32` 为 `float64`，除 `atomic_virials` 和 `born_charges` 以外的嵌套数组读回为展平的分量；[MDAPY 格式](mdapy.md)保留每种类型和形状。其他类型的列、缺失值，以及空字符串或含空格的字符串无法写出。

## 注释行 { #the-comment-line }

| 键 | 含义 | 在 MDAPY 中 |
|---|---|---|
| `Lattice` | 9 个数：依次为晶格矢量 **a**、**b**、**c** | `box.matrix` |
| `pbc` | 每个方向的 `T` 或 `F`；有 `Lattice` 时默认为 `T T T` | `box.pbc` |
| `Origin` | 3 个数：盒子的角点；仅在非零时写出 | `box.origin` |
| `Properties` | 逐原子列，见上文 | |
| `energy` | 总能量，eV | `info["energy"]` |
| `virial` | 按 Fortran 顺序的 9 个数，或按 Voigt 顺序（xx yy zz yz xz xy）的 6 个数，eV | `info["virial"]`，3×3 |
| `stress` | 同样的排列，eV/Å<sup>3</sup>，拉伸为正 | `info["stress"]`，3×3，GPa |

这些键不区分大小写，因为 GPUMD 用小写书写。没有 `Lattice` 的帧得到一个包围其原子的非周期盒子（见[模拟盒子](../../structures/box.md)），此时不能有为真的 `pbc` 或 `Origin`。全零的 `Lattice` 配假的 `pbc` 视为没有 `Lattice`。

其他每个键成为 `info` 的一个条目，保留其大小写。其值读为 `int64`、`float64`、布尔值（`T`、`F`、`True`、`False`、`true`、`false`、`TRUE`、`FALSE`）、上述类型之一的数组（以空格或逗号分隔）、`_JSON ` 前缀之后的 JSON，否则为文本。没有值的键为 `True`。含空格的值用 `""`、`''`、`{}` 或 `[]` 引起，反斜杠使下一个字符按字面处理。

不含 `=` 的注释行没有 `key=value` 对：它是普通 XYZ 文件的自由注释，如 `water, relaxed with PBE`，整体保存为 `info["comment"]`，其中的单词不作为键。写出时按 `comment="..."` 写回。

写出时，数字、布尔值、文本和一维数组按原样写出。其他值（其他形状的数组、映射、`None`、超出 `int64` 的整数、含换行的文本，以及读回时会变成数字的文本）写为 `_JSON`，以便原样读回。`info` 不能使用键 `Lattice`、`pbc`、`Origin` 和 `Properties`（大小写不论），键中也不能有换行。

## 其他程序 { #other-programs }

- **ASE** 存储动量而非速度；MDAPY 读取它们并写出 `vel`，ASE 将其保存为名为 `vel` 的数组。ASE 把 `charge` 属性读作由计算器计算的电荷。
- **OVITO** 把速度写为 `velo`，单位为给它时的单位，并把 MDAPY 的 `vel` 读作同名属性。MDAPY 把 `velo` 保存为同名列，因为其单位不在文件中；对于来自 metal 单位 LAMMPS 的速度，`system.with_columns(velocities=system["velo"])` 即按 Å/ps 采用。
- **GPUMD** 训练文件（`train.xyz`）给出 `energy`、eV 单位的 `virial` 或符号如上的 eV/Å<sup>3</sup> 单位 `stress`，以及逐原子的 `force`。GPUMD 的 `dump_exyz` 把其压强张量写在键 `stress` 下；它压缩为正，符号相反。MDAPY 按原样读取该值，因此请检查这类文件中 `stress` 的符号。

## 另见 { #see-also }

- 扩展 XYZ 规范，libAtoms：<https://github.com/libAtoms/extxyz>

<!-- translated from 9a91fb24f7a7 -->
