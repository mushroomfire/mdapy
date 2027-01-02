# VASP vasprun.xml

MDAPY 读取 VASP 的 vasprun.xml 文件，但不写出。单点计算、弛豫或分子动力学的每个离子步是一帧，带有力、能量和维里，名称和单位与从 [OUTCAR](outcar.md) 读入的相同。文件名含有 `vasprun` 且以 `.xml` 结尾时，`read` 会自动把文件识别为 `vasprun` 格式；其他文件名需要传入 `format="vasprun"`。

<!-- skip-test -->
```python
from mdapy.io import read, read_trajectory

steps = read_trajectory("vasprun.xml")  # 每个离子步一帧
last = read("vasprun.xml", frame=-1)
last["forces"]  # (N, 3) eV/Å
last.info["energy"]  # eV，自由能 e_fr_energy
last.info["virial"]  # (3, 3) eV
last.info["converged"]  # 电子步迭代是否在 NELM 之前结束
```

## 读取 { #reading }

| vasprun.xml 中 | 在 MDAPY 中 |
|---|---|
| `atominfo` 中的数组 `atoms` | `element` |
| 每步的 `structure`：`basis` 和 `positions` | `box.matrix`（各方向周期性）和 `positions`（Å） |
| `varray` `forces` | `forces`（eV/Å） |
| 每步的 `energy`，`e_fr_energy` | `info["energy"]`（eV） |
| `varray` `stress`（kB，受压时为正） | `info["virial"]`（eV），与 OUTCAR 的维里相同 |
| 该步 `scstep` 的个数与 NELM 比较 | `info["converged"]` |

**能量。** MDAPY 返回与力对应的自由能，即 OUTCAR 中的 TOTEN。设置了 PSTRESS 时，vasprun.xml 中的能量包含压强乘体积这一项，MDAPY 会把它扣除。

**收敛。** vasprun.xml 没有记录电子步迭代是否达到 EDIFF。当某一步用的电子步数少于 NELM 时，MDAPY 认为它已收敛，所以恰好在最后一步才收敛的情况会记为未收敛。

**应力。** ISIF = 1 时，VASP 只计算应力的迹。这时 MDAPY 不给出 `virial`，并发出警告。

**大文件。** MDAPY 在文本中找到每个离子步并单独解析，所以内存占用不随计算长度增加。本征值、态密度和 k 点会跳过。

正在运行或中途终止的计算，其文件可以读出完整的离子步。没有电子步的离子步（即机器学习力场步）会跳过。制作训练集时，只保留收敛的步（见[由 VASP 得到训练集](../../mlip/vasp.md)）。

## 错误 { #errors }

遇到下面几种情况，`read` 抛出 [`FileFormatError`](../api/utilities.md#mdapy.errors.FileFormatError)：

- 第一个离子步之前或某一步内部的 XML 损坏；
- 没有原子，或元素未知；
- 某一步缺少结构、力或自由能，或者某一行不是三个数；
- NELM、ISIF 或 PSTRESS 不是数字。

## 另见 { #see-also }

- [VASP OUTCAR](outcar.md) 和 [VASP XDATCAR](xdatcar.md)
- [VASP](../../structures/interop/vasp.md) 和 [VASP 计算器](../../simulation/potentials/vasp.md)

<!-- translated from bb7920d88281 -->
