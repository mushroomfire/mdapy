# ASE

`mdapy.interop.to_ase` 和 `from_ase` 在 `System` 与 `ase.Atoms` 之间相互转换，包括速度、电荷、约束和计算结果。

```python
from ase.build import bulk
from ase.constraints import FixAtoms
from mdapy.interop import from_ase, to_ase

atoms = bulk("Cu", "fcc", a=3.615, cubic=True).repeat(2)
atoms.set_constraint(FixAtoms(indices=[0, 1]))
system = from_ase(atoms)  # 7.23 Å 盒子中的 32 个原子
system.table["movable"]  # 前两个原子为 False
back = to_ase(system)
back.constraints  # [FixAtoms(indices=[0, 1])]
```

两者都需要 ASE（`pip install "mdapy[ase]"`）。计算器也可以在 ASE 和 MDAPY 之间互用；见 [ASE 计算器](../../simulation/potentials/ase-calculators.md)。

## 参数 { #parameters }

| 函数 | 参数 | 返回 |
|---|---|---|
| `to_ase(system)` | 一个 `System` | 一个新的 `ase.Atoms` |
| `from_ase(atoms)` | 一个 `ase.Atoms` | 一个新的 `System` |

结果与来源不共享内存。

## 结果 { #results }

| System | ase.Atoms |
|---|---|
| `positions` | positions |
| `box.matrix`、`box.pbc` | cell、pbc |
| `box.origin` | cell displacement (`celldisp`) |
| `element` | 化学符号；没有 element 列时为 `X` |
| `mass` | masses（仅当原子上设置了质量时） |
| `velocities` (Å/ps) | momenta，以 ASE 的时间单位 Å·(amu/eV)<sup>1/2</sup> 计 |
| `charge` | initial charges |
| `movable` | 不能移动的原子为 `FixAtoms`，沿某些轴固定的原子为 `FixCartesian` |
| `magmoms` (μB) | 同名数组，并作为初始磁矩：全部沿 z 方向时为单个数值，否则为矢量 |
| 其他数值列 | 同名数组 |
| `info` | `info` |
| `info["energy"]`、`forces`、`info["stress"]` (GPa) 或 `info["virial"]` (eV) | 带能量、力和应力 (eV/Å³) 的单点计算器 |

只有当计算器的结果属于当前的这些原子时，`from_ase` 才取用它们，判断方法与 ASE 自身相同：原子移动之后的旧结果，以及共用的计算器最后为其他原子算出的结果，都不取。转换之前应重新计算，例如调用 `atoms.get_forces()`。计算器同时给出力和 `free_energy` 时，以后者作为 `energy`，因为力由它导出。

为供 MDAPY 的[磁性模型](../../simulation/potentials/mirap.md)使用，`from_ase` 给出 `magmoms` 列，(N, 3)，单位为玻尔磁子：计算器给出磁矩时取它，否则取原子名为 `magmoms` 的数组，再否则取初始磁矩；单个数值的磁矩沿 z 方向。

字符串列（如 `type_label`）不转换。ASE 以 eV/Å³ 给出应力，顺序为 xx、yy、zz、yz、xz、xy；MDAPY 将其保存为 GPa 单位的 (3, 3) 数组。两者都以拉伸为正。

## 错误 { #errors }

遇到 `FixAtoms` 和 `FixCartesian` 以外的约束时，`from_ase` 抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)。

## 另见 { #see-also }

- [ase.Atoms](https://wiki.fysik.dtu.dk/ase/ase/atoms.html) 对象。

<!-- translated from 29f08a04392f -->
