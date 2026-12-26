# ASE

`to_ase` 把 `System` 转换成 `ase.Atoms`，`from_ase` 把 `ase.Atoms` 转换成 `System`。两者都在 `mdapy.interop` 中。速度、电荷、约束和计算结果会随原子一起转换。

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

两个函数都需要 ASE，可以用 `pip install "mdapy[ase]"` 安装。计算器也可以在两个软件之间互用，见 [ASE 计算器](../../simulation/potentials/ase-calculators.md)。

## 参数 { #parameters }

| 函数 | 参数 | 返回 |
|---|---|---|
| `to_ase(system)` | 一个 `System` | 一个新的 `ase.Atoms` |
| `from_ase(atoms)` | 一个 `ase.Atoms` | 一个新的 `System` |

结果是新的对象，修改它不会改变原来的对象。

## 结果 { #results }

| System | ase.Atoms |
|---|---|
| `positions` | positions |
| `box.matrix`、`box.pbc` | cell、pbc |
| `box.origin` | 晶胞的位移（`celldisp`） |
| `element` | 化学符号；没有 element 列时为 `X` |
| `mass` | 质量；只有原子上设置了质量时，`from_ase` 才会读取 |
| `velocities`（Å/ps） | 动量，时间用 ASE 的单位，即 Å·(amu/eV)<sup>1/2</sup> |
| `charge` | 初始电荷 |
| `magmoms`（μB） | 同名的数组，同时也是初始磁矩：所有磁矩都沿 z 时，每个原子一个数；否则是矢量 |
| `movable` | 完全不能移动的原子是 `FixAtoms`，沿某些轴固定的原子是 `FixCartesian` |
| 其他数值列 | 同名的数组 |
| `info` | `info` |
| `info["energy"]`、`forces`、`info["stress"]`（GPa）或 `info["virial"]`（eV） | 单点计算器，带有能量、力和应力（eV/Å³） |

**应力。** ASE 的应力以 eV/Å³ 为单位，顺序是 xx、yy、zz、yz、xz、xy。MDAPY 把应力存为 (3, 3) 数组，以 GPa 为单位。两者都以拉伸为正。如果体系同时有 `stress` 和 `virial`，`to_ase` 使用 `stress`。`from_ase` 总是返回 `stress`，从不返回 `virial`。

**计算器的结果。** 只有当计算器的能量、力和应力属于当前的这些原子时，`from_ase` 才会读取，判断方法和 ASE 自己的一样。如果计算之后原子移动过，或者几个 `Atoms` 共用一个计算器，而它最后算的是别的原子，这些结果就会略去。转换之前请重新计算，例如调用 `atoms.get_forces()`。如果计算器同时给出力和 `free_energy`，就用后者作为 `energy`，因为力是它的导数。

**磁矩。** `from_ase` 给出 `magmoms` 列，形状为 (N, 3)，以玻尔磁子为单位，供 MDAPY 的[磁性模型](../../simulation/potentials/mirap.md)读取。它先取计算器的磁矩，没有时取原子的 `magmoms` 数组，再没有时取初始磁矩。只有一个数的磁矩沿 z 方向。

**没有晶胞的原子。** `from_ase` 把没有晶胞的原子放进一个包围它们的非周期性盒子。如果只有部分晶胞矢量为零，例如垂直于平板模型的那个，盒子在那个方向就取一个跨过所有原子的矢量，两侧各多留 1 Å。

字符串列（例如 `type_label`）和拓扑不会转换。

## 错误 { #errors }

遇到下面的情况，`from_ase` 会抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)：

- 原子有 `FixAtoms` 和 `FixCartesian` 以外的约束；
- 原子沿某个长度为零的晶胞矢量是周期性的；
- 一个晶胞矢量为零，而另外两个平行。

## 另见 { #see-also }

- [ase.Atoms](https://wiki.fysik.dtu.dk/ase/ase/atoms.html) 对象。

<!-- translated from abc6a4ba9f5f -->
