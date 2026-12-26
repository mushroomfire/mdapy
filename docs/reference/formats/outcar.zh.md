# VASP OUTCAR

MDAPY 读取 VASP 的 OUTCAR 文件，但不写出。无论是单点计算、结构弛豫还是分子动力学，每个离子步都成为一帧，带有各自的力、能量和维里。文件名以 `OUTCAR` 开头，或者扩展名为 `.outcar` 时，`read` 会自动把文件识别为 `outcar` 格式。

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

| 在 OUTCAR 中 | 在 MDAPY 中 |
|---|---|
| `POTCAR:` 行（每行写两次）和 `ions per type` | `element`；允许某类型没有离子 |
| `direct lattice vectors`，取每步原子位置之前的最后一个 | `box.matrix`；各方向周期性 |
| `POSITION ... TOTAL-FORCE (eV/Angst)` | `positions` (Å) 和 `forces` (eV/Å) |
| `FORCE on cell =-STRESS` 的 `Total`（eV），当 VASP 计算应力张量时（ISIF ≥ 2） | `info["virial"]`，(3, 3) |
| `free  energy   TOTEN` | `info["energy"]` (eV)，自由能，力是它的负梯度 |
| 该步中的 `aborting loop because EDIFF is reached` | `info["converged"]` |

MDAPY 读取每一个离子步，电子自洽循环没有收敛的也不例外。因此，即使单点计算没有收敛，你仍能得到它的原子。`info["converged"]` 说明哪些步达到了 EDIFF，训练集应当只保留这些步（见[由 VASP 得到训练集](../../mlip/vasp.md)）。

每个离子步到 `FREE ENERGIE OF THE ION-ELECTRON SYSTEM` 这一行为止。VASP 6 机器学习力场的行以 `ML` 开头，不算作离子步。如果文件末尾的一步不完整，就舍去这一步。有时 VASP 写出的两个数之间没有空格，如 `-10293.69148-10013.02274`，MDAPY 会把它们分开。

**应力。** 要得到以 GPa 为单位的应力，请计算 `-virial / volume * units.EV_PER_A3_TO_GPA`，见 [`mdapy.units`](../units.md#conversion-factors)。结果与 ASE 从以 kB 为单位的那一行读到的应力相同。ISIF = 1 时，VASP 只计算应力的迹，文件中的各个分量并不可靠，因此 MDAPY 舍去 `virial`，并发出警告。如果文件中没有注明 ISIF，MDAPY 会读入 `virial`，同时警告你它无法作此判断。

**能量。** VASP 写出两种能量。MDAPY 读取的是自由能 TOTEN，它与力相对应。在 ASE 中，这是 `get_potential_energy(force_consistent=True)`，而 `get_potential_energy()` 返回的是外推到零展宽的能量。

## 错误 { #errors }

文件无法读取时，`read` 会抛出 [`FileFormatError`](../api/utilities.md#mdapy.errors.FileFormatError)，并指出是哪一行。具体有下面几种情况：

- 第一步之前没有 ions per type 这一行，或者无法读取它；
- POTCAR 行与 ions per type 不匹配，或者其中有未知的元素；
- 某一步缺少晶格矢量、原子位置和力，或者自由能；
- 某一步的原子数少于 ions per type 给出的数目，或者某一行的数字不够。

## 另见 { #see-also }

- [由 VASP 得到训练集](../../mlip/vasp.md)
- [VASP](../../structures/interop/vasp.md) 和 [VASP 计算器](../../simulation/potentials/vasp.md)

<!-- translated from 0ec90ab7c690 -->
