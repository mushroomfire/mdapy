# VASP XDATCAR

MDAPY 读取 VASP 的 XDATCAR 文件，其中是弛豫或分子动力学每一步的原子位置，但不写出。每个构型是一帧。文件名以 `XDATCAR` 开头或扩展名为 `.xdatcar` 时，`read` 会自动把文件识别为 `xdatcar` 格式。

```python
from mdapy.io import read_trajectory

text = """\
unknown system
   1.0
     3.6 0.0 0.0
     0.0 3.6 0.0
     0.0 0.0 3.6
   Cu
     2
Direct configuration=     1
  0.00 0.00 0.00
  0.50 0.50 0.50
Direct configuration=     2
  0.01 0.00 0.00
  0.50 0.50 0.50
"""
with open("XDATCAR", "w") as f:
    f.write(text)

frames = read_trajectory("XDATCAR")
frames[1]["positions"]  # Å
```

文件头与 [POSCAR](poscar.md) 相同：注释、缩放系数、晶格矢量、元素及其数目。晶胞不变时 VASP 只写一次文件头，晶胞变化时在每个构型之前都写，MDAPY 两种都能读。文件中是分数坐标，读入后以 Å 为单位，盒子各方向周期性。`info["comment"]` 是文件头的第一行。

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `elements` | list of str | | 按原子数目的顺序列出元素，用于没有元素符号行的 VASP 4 文件。 |

正在运行或中途终止的计算，其文件可能在某个构型中间结束。MDAPY 舍去这个构型并发出警告；最后一行没有换行符时也一样，因为最后一个数可能没有写完。

## 错误 { #errors }

遇到下面几种情况，`read` 抛出 [`FileFormatError`](../api/utilities.md#mdapy.errors.FileFormatError)，并指出是哪一行：文件头或 `Direct configuration=` 行不符合上述布局，某个坐标行不是三个数，或者文件没有元素符号而又没有传入 `elements`。

## 另见 { #see-also }

- [VASP vasprun.xml](vasprun.md)，其中还有力和能量
- [轨迹](../../structures/trajectory.md)

<!-- translated from 4bfba787f77a -->
