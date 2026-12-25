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

**选择性动力学。** VASP 中每个原子的三个标志对应三个晶格矢量的方向，坐标为笛卡尔坐标时也是如此，而 `movable` 对应 x、y、z 方向。MDAPY 会作转换。例如，如果 **c** 沿 z，只能沿 **c** 移动的原子就成为只能沿 z 移动。如果一个原子可以移动的那些晶格矢量所张成的直线或平面，与 x、y、z 中某几个方向所张成的不同，就无法转换。这时 MDAPY 原样保留它的标志，并在警告中指出这些原子。三个标志相同的原子不需要转换。

**速度。** CONTCAR 中还可能有速度。坐标之后的一行说明速度用哪种坐标表示。与 VASP 一样，这一行为空或以 C、K 开头时为笛卡尔坐标，否则为 Direct。VASP 把这一行留空，ASE 写 `Cartesian`。随后每个原子一行，单位 Å/fs，MDAPY 把它们换算成 Å/ps，存入 `velocities`。Direct 速度的单位是每个时间步的晶格矢量，而文件中没有时间步长（`POTIM`），因此 MDAPY 舍去这些速度，并发出警告。VASP 自己从不写出 Direct 速度。变胞计算的晶格速度和晶格矢量（从以 L 开头的一行开始），以及分子动力学的预测-校正数据，都会跳过。

## 写出 { #writing }

**原子的顺序。** VASP 要求同一种元素的原子排在一起。因此 MDAPY 按元素首次出现的顺序把原子分组，同一元素的原子保持原来的先后。如果体系中的原子已经按元素分组，顺序就不变。

**坐标。** POSCAR 无法保存盒子的原点，因此 MDAPY 写出相对于原点的坐标，读回的盒子原点为零。分数坐标由笛卡尔坐标算出，所以最后一位可能与整齐的数值略有差别，如上例所示。

**左手系的盒子。** 晶格矢量构成左手系时，VASP 会停止运行。对这样的盒子，MDAPY 在文件中交换 **b** 和 **c**，晶格和原子的位置都不变。

**其他内容。** 注释行为 `info["comment"]`，没有时为“written by MDAPY”，缩放因子为 1。如果体系有 `movable` 列（每个原子三个布尔值），文件就带有选择性动力学，标志像读取时那样转换，对应晶格矢量的方向。如果有 `velocities`，则在一个空行之后写出速度，单位 Å/fs，与 VASP 的写法相同。

体系必须有 `element` 列和至少一个原子，注释也只能有一行，否则 `write` 会抛出错误。

## 另见 { #see-also }

- VASP wiki 中的 POSCAR：<https://www.vasp.at/wiki/index.php/POSCAR>
- VASP wiki 中的 CONTCAR：<https://www.vasp.at/wiki/index.php/CONTCAR>

<!-- translated from 75d31216a0c6 -->
