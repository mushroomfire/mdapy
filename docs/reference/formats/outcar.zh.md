# VASP OUTCAR

`outcar` 格式读取 VASP 的 OUTCAR 文件：单点计算、结构弛豫或分子动力学中每个离子步一帧，带有各自的力、能量和维里。文件名为 `OUTCAR*` 或扩展名为 `.outcar` 的文件会被识别。MDAPY 读取 OUTCAR 文件但不写出。

<!-- skip-test -->
```python
from mdapy.io import read, read_trajectory

steps = read_trajectory("OUTCAR")  # 每个离子步一帧
last = read("OUTCAR", frame=-1)
last["forces"]  # (N, 3) eV/Å
last.info["energy"]  # eV，自由能 TOTEN
last.info["virial"]  # (3, 3) eV
last.info["converged"]  # 电子自洽循环是否达到 EDIFF
```

## 读取 { #reading }

| OUTCAR 中 | MDAPY 中 |
|---|---|
| `POTCAR:` 行（每行写两次）和 `ions per type` | `element`；允许某类型没有离子 |
| `direct lattice vectors`，取每步原子位置之前的最后一个 | `box.matrix`；各方向周期性 |
| `POSITION ... TOTAL-FORCE (eV/Angst)` | `positions` (Å) 和 `forces` (eV/Å) |
| `FORCE on cell =-STRESS` 的 `Total`（eV），当 VASP 计算整个应力时（ISIF ≥ 2）；ISIF = 1 时只有应力的迹是对的，因此舍去并发出警告 | `info["virial"]`，(3, 3) |
| `free  energy   TOTEN` | `info["energy"]` (eV)，自由能，力是它的斜率 |
| 该步中的 `aborting loop because EDIFF is reached` | `info["converged"]` |

每个离子步都读取，无论其电子自洽循环是否收敛，因此未收敛的单点计算仍给出其原子；`info["converged"]` 指出哪些步达到了 EDIFF，训练集保留这些步（见[由 VASP 得到训练集](../../mlip/vasp.md)）。

一个离子步在其 `FREE ENERGIE OF THE ION-ELECTRON SYSTEM` 行处结束；VASP 6 机器学习力场的行（以 `ML` 开头）不算离子步。文件末尾被截断的步舍去。VASP 不加空格相连写出的数字（如 `-10293.69148-10013.02274`）会被分开读取。

以 GPa 表示的应力为 `-virial / volume`（见[单位与约定](../units.md)），与 ASE 的相同，ASE 从以 kB 表示的行中取值。ASE 的 `get_potential_energy()` 给出外推到零展宽的能量，`get_potential_energy(force_consistent=True)` 给出 MDAPY 读取的自由能 TOTEN。

## 错误 { #errors }

以下情况在出错行引发 [`FileFormatError`](../api/utilities.md#mdapy.errors.FileFormatError)：第一步之前没有 ions per type 行、该行无法读取、POTCAR 行与 ions per type 不匹配、未知元素、某步缺少晶格矢量、原子位置与力，或自由能，以及某行的数字少于应有的个数。

## 另见 { #see-also }

- [由 VASP 得到训练集](../../mlip/vasp.md)
- [VASP](../../structures/interop/vasp.md) 和 [VASP 计算器](../../simulation/potentials/vasp.md)

<!-- translated from a4b30da9a1bf -->
