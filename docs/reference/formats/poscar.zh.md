# VASP POSCAR

MDAPY 读写 VASP 的 POSCAR 和 CONTCAR 文件，每个文件只有一个结构。文件名以 `POSCAR` 或 `CONTCAR` 开头，或者扩展名为 `.vasp` 或 `.poscar` 时，`read` 和 `write` 会自动把文件识别为 `poscar` 格式。

```python
import mdapy as mp
from mdapy.io import read, write

si = mp.System(
    positions=[[0.0, 0.0, 0.0], [1.3575, 1.3575, 1.3575]],
    box=mp.Box([[0.0, 2.715, 2.715], [2.715, 0.0, 2.715], [2.715, 2.715, 0.0]]),
    elements=["Si", "Si"],
).with_columns(movable=[[False, False, False], [True, True, True]])
write("POSCAR", si)
same = read("POSCAR")
```

写出的内容为

```text
written by MDAPY
1.0
0.0 2.715 2.715
2.715 0.0 2.715
2.715 2.715 0.0
Si
2
Selective dynamics
Direct
0 0 0 F F F
0.24999999999999997 0.25 0.25 T T T
```

## 选项 { #options }

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `elements` | list of str | | 仅用于读取：按文件中的顺序列出元素，用于没有元素符号行的文件（VASP 4） |
| `direct` | bool | `True` | 仅用于写出：`True` 写分数坐标（Direct），`False` 写笛卡尔坐标 |

## 读取 { #reading }

| 行 | 含义 | 在 MDAPY 中 |
|---|---|---|
| 1 | 注释 | `info["comment"]` |
| 2 | 缩放因子：一个数；或一个负数，绝对值为晶胞体积，单位 Å<sup>3</sup>；或三个数，分别缩放 x、y 和 z | 作用于盒子和笛卡尔坐标 |
| 3–5 | 晶格矢量 | `box.matrix`；盒子在所有方向周期性 |
| 6 | 元素符号。对于 `Na_pv` 或 `Na_pv/6a2f546d` 这样的 POTCAR 标签，`_` 或 `/` 之前的部分是元素 | `element` |
| 7 | 各元素的原子数 | |
| 8 | 可选的 `Selective dynamics`（首字母 S） | |
| 下一行 | `Direct`，或 `Cartesian`（首字母 C 或 K） | |
| N 行 | 坐标，在选择性动力学时另有三个标志 `T`（可移动）或 `F` | `positions`、`movable` |

坐标和标志后面的文字（如位点标签），以及 `!` 之后的内容，MDAPY 都会忽略。VASP 4 的文件没有元素符号行，读取时必须指定 `elements=`。

CONTCAR 中还可能有速度。坐标之后的一行说明速度用哪种坐标表示：以 D 开头为 `Direct`，否则为笛卡尔坐标（VASP 留空，ASE 写 `Cartesian`）。随后每个原子一行，单位 Å/fs，MDAPY 把它们换算成 Å/ps，存入 `velocities`。变胞计算的晶格速度和晶格矢量（从以 L 开头的一行开始），以及分子动力学的预测-校正数据，都会跳过。

## 写出 { #writing }

**原子的顺序。** VASP 要求同一种元素的原子排在一起。因此 MDAPY 按元素首次出现的顺序把原子分组，同一元素的原子保持原来的先后。如果体系中的原子已经按元素分组，顺序就不变。

**坐标。** POSCAR 无法保存盒子的原点，因此 MDAPY 写出相对于原点的坐标，读回的盒子原点为零。分数坐标由笛卡尔坐标算出，所以最后一位可能与整齐的数值略有差别，如上例所示。

**其他内容。** 注释行为 `info["comment"]`，没有时为“written by MDAPY”，缩放因子为 1。如果体系有 `movable` 列（每个原子三个布尔值），文件就带有选择性动力学。如果有 `velocities`，则在一个空行之后写出速度，单位 Å/fs，与 VASP 的写法相同。

体系必须有 `element` 列和至少一个原子，注释也只能有一行，否则 `write` 会抛出错误。

## 另见 { #see-also }

- VASP wiki 中的 POSCAR：<https://www.vasp.at/wiki/index.php/POSCAR>
- VASP wiki 中的 CONTCAR：<https://www.vasp.at/wiki/index.php/CONTCAR>

<!-- translated from 0c09462aedd6 -->
