<!-- needs: pymatgen.core -->
# pymatgen

`mdapy.interop.to_pymatgen` 和 `from_pymatgen` 在 `System` 与 pymatgen `Structure` 之间相互转换，用于 pymatgen 的对称性分析、结构匹配和材料数据库。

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

两者都需要 pymatgen（`pip install pymatgen`，只需结构时用 `pymatgen-core`）。

## 参数 { #parameters }

| 函数 | 参数 | 返回 |
|---|---|---|
| `to_pymatgen(system)` | 带 `element` 列的 `System` | 一个新的 `Structure` |
| `from_pymatgen(structure)` | 一个 `Structure` 或 `Molecule` | 一个新的 `System` |

## 结果 { #results }

| System | pymatgen |
|---|---|
| `box.matrix`、`box.pbc` | lattice 及其周期性 |
| `positions` | 笛卡尔坐标，自盒子原点起 |
| `element` | species |
| `velocities` (Å/ps) | 位点属性 `velocities`（Å/fs，同 POSCAR 文件） |
| `movable` | 位点属性 `selective_dynamics`，与 [POSCAR 文件](../../reference/formats/poscar.md#reading)一样沿晶格矢量 |
| 其他数值列 | 同名位点属性 |
| `info` | properties |

pymatgen 的晶格没有原点：`to_pymatgen` 把各原子坐标减去原点，`from_pymatgen` 给出位于原点的盒子。`Molecule` 得到一个包围它的非周期盒子。字符串列和拓扑不转换。

为供 MDAPY 的[磁性模型](../../simulation/potentials/mirap.md)使用，`from_pymatgen` 给出 `magmoms` 列，(N, 3)，单位为玻尔磁子：取自位点属性 `magmom`，没有它时取自 species 的自旋，没有自旋的 species 为 0；单个数值的磁矩沿 z 方向。含氘或氚时（其元素为 H），`mass` 列保留它们的质量。某些位点没有值的位点属性会被略去，并给出警告。

## 错误 { #errors }

没有 `element` 列时，`to_pymatgen` 抛出 [`MissingProperty`](../../reference/api/utilities.md#mdapy.errors.MissingProperty)；对含多于一种元素的无序位点，`from_pymatgen` 抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)。

## 另见 { #see-also }

- pymatgen 的 [Structure](https://pymatgen.org/pymatgen.core.html#pymatgen.core.structure.Structure)。

<!-- translated from de7d8960f01c -->
