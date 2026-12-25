# VASP POSCAR

`poscar` 格式读写 VASP 的 POSCAR 和 CONTCAR 文件，每个文件一个结构。文件名为 `POSCAR*` 或 `CONTCAR*`，或扩展名为 `.vasp` 或 `.poscar` 的文件会被识别。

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
| `elements` | list of str | | 仅读取：各种类的元素，用于没有元素符号行的文件（VASP 4）。 |
| `direct` | bool | `True` | 仅写出：写分数（Direct）坐标；`False` 则写笛卡尔坐标。 |

## 读取 { #reading }

| 行 | 含义 | MDAPY 中 |
|---|---|---|
| 1 | 注释 | `info["comment"]` |
| 2 | 缩放因子：一个数；负数表示以 Å<sup>3</sup> 为单位的晶胞体积；或分别缩放 x、y、z 的三个数 | 作用于盒子和笛卡尔坐标 |
| 3–5 | 晶格矢量 | `box.matrix`；盒子在所有方向周期性 |
| 6 | 元素符号；`Na_pv` 或 `Na_pv/6a2f546d` 之类的 POTCAR 标签以 `_` 之前部分指明元素 | `element` |
| 7 | 各元素的原子数 | |
| 8 | 可选的 `Selective dynamics`（首字母 S） | |
| 下一行 | `Direct`，或 `Cartesian`（首字母 C 或 K） | |
| N 行 | 坐标，在选择性动力学时另有三个标志 `T`（可移动）或 `F` | `positions`, `movable` |

坐标和标志之后的单词（如位点标签）以及 `!` 之后的文本被忽略。没有元素符号行的 VASP 4 文件需要 `elements=`。

CONTCAR 可以继续带有速度：坐标之后的一行给出其坐标类型（以 D 开头为 `Direct`，否则为笛卡尔；VASP 留空，ASE 写 `Cartesian`），之后每个原子一行，单位 Å/fs，成为以 Å/ps 表示的 `velocities`。变胞运行的晶格速度和矢量（以 L 开头的一行）以及分子动力学的预测-校正块被跳过。

## 写出 { #writing }

VASP 要求同一元素的原子排在一起。原子按元素首次出现的顺序分组，元素内部保持原顺序，因此元素本已分组的体系保持原有顺序。POSCAR 没有盒子原点：坐标相对盒子原点写出，读回的盒子原点为零。分数坐标由笛卡尔位置计算，因此末位可能与整齐的数值略有出入，如上例所示。注释行为 `info["comment"]` 或 "written by MDAPY"。缩放因子为 1。有 `movable` 列（每个原子三个布尔值）时文件带选择性动力学；有 `velocities` 时在一个空行后写出以 Å/fs 表示的速度块，与 VASP 的写法相同。

## 另见 { #see-also }

- VASP wiki 中的 POSCAR：<https://www.vasp.at/wiki/index.php/POSCAR>
- VASP wiki 中的 CONTCAR：<https://www.vasp.at/wiki/index.php/CONTCAR>

<!-- translated from 9a9874440869 -->
