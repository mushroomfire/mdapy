<!-- needs: pymatgen.core -->
# pymatgen

`to_pymatgen` 把 `System` 转换成 pymatgen 的 `Structure`，`from_pymatgen` 把 `Structure` 或 `Molecule` 转换成 `System`。两者都在 `mdapy.interop` 中。这样就可以使用 pymatgen 的对称性分析、结构匹配和材料数据库。

```python
from pymatgen.core import Lattice, Structure
from mdapy.interop import from_pymatgen, to_pymatgen

nacl = Structure.from_spacegroup(
    "Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
)
system = from_pymatgen(nacl)  # 8 个原子
structure = to_pymatgen(system)
structure.get_space_group_info()  # ('Fm-3m', 225)
```

两个函数都需要 pymatgen，可以用 `pip install pymatgen` 安装。如果只处理结构，较小的 `pymatgen-core` 包就够了。

## 参数 { #parameters }

| 函数 | 参数 | 返回 |
|---|---|---|
| `to_pymatgen(system)` | 带 `element` 列的 `System` | 一个新的 `Structure` |
| `from_pymatgen(structure)` | 一个 `Structure` 或 `Molecule` | 一个新的 `System` |

结果是新的对象，修改它不会改变原来的对象。

## 结果 { #results }

| System | pymatgen |
|---|---|
| `box.matrix`、`box.pbc` | 晶格和它的周期性 |
| `positions` | 笛卡尔坐标，从盒子的原点量起 |
| `element` | 物种（species）；`from_pymatgen` 保留元素，丢掉氧化态 |
| `velocities`（Å/ps） | 位点属性 `velocities`（Å/fs，与 POSCAR 文件相同） |
| `movable` | 位点属性 `selective_dynamics`，它沿晶格矢量计，和 [POSCAR 文件](../../reference/formats/poscar.md#reading)一样 |
| 其他数值列 | 同名的位点属性 |
| `info` | 结构的属性（properties） |

**原点。** pymatgen 的晶格没有原点。因此，`to_pymatgen` 平移所有原子，使盒子的原点移到零点；`from_pymatgen` 返回的盒子，原点就在零点。

**分子。** `Molecule` 会得到一个包围它的非周期性盒子。

**磁矩。** `from_pymatgen` 给出 `magmoms` 列，形状为 (N, 3)，以玻尔磁子为单位，供 MDAPY 的[磁性模型](../../simulation/potentials/mirap.md)读取。它取位点属性 `magmom`，没有时取物种的自旋，没有自旋的物种为 0。只有一个数的磁矩沿 z 方向。

**同位素。** 氘和氚变成元素 H，它们的质量保留在 `mass` 列中。

字符串列和拓扑不会转换。如果某些位点没有某个位点属性的值，`from_pymatgen` 会略去这个属性，并给出警告。

为供 MDAPY 的[磁性模型](../../simulation/potentials/mirap.md)使用，`from_pymatgen` 给出 `magmoms` 列，(N, 3)，单位为玻尔磁子：取自位点属性 `magmom`，没有它时取自 species 的自旋，没有自旋的 species 为 0；单个数值的磁矩沿 z 方向。含氘或氚时（其元素为 H），`mass` 列保留它们的质量。某些位点没有值的位点属性会被略去，并给出警告。

## 错误 { #errors }

如果体系没有 `element` 列，`to_pymatgen` 会抛出 [`MissingProperty`](../../reference/api/utilities.md#mdapy.errors.MissingProperty)。如果结构是无序的，也就是说某个位点由几种元素共享，或者只是部分占据，`from_pymatgen` 会抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)。

## 另见 { #see-also }

- pymatgen 的 [Structure](https://pymatgen.org/pymatgen.core.html#pymatgen.core.structure.Structure)。

<!-- translated from 990256c0cd1a -->
