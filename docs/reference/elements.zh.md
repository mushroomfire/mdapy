# 元素

`mdapy.elements` 保存 MDAPY 中处处使用的化学符号、标准原子量和半径。原子量取自 IUPAC（[Meija et al. (2016)](references.md#meija2016)）；没有稳定同位素的元素取其寿命最长同位素的质量。共价半径取自 [Cordero et al. (2008)](references.md#cordero2008)，其中碳取 sp³，锰、铁和钴取低自旋；范德华半径取自 [Alvarez (2013)](references.md#alvarez2013)。

```python
from mdapy import elements

elements.atomic_numbers(["Cu", "Ni"])  # array([29, 28])
elements.atomic_masses(["Cu", "Ni"])  # array([63.546 , 58.6934])
elements.element_from_mass(26.98)  # 'Al'
```

## 内容 { #contents }

| 名称 | 含义 |
|---|---|
| `SYMBOLS` | 118 个化学符号，以原子序数为索引。索引 0 是 `"X"`，即未知元素。 |
| `ATOMIC_MASSES` | 以 amu 表示的标准原子量，以原子序数为索引。只读。 |
| `ELEMENT_DTYPE` | `element` 列的 polars 类型。 |
| `atomic_numbers(symbols)` | 化学符号的原子序数。 |
| `atomic_masses(elements)` | 符号或原子序数的原子量。 |
| `COVALENT_RADII`, `VDW_RADII` | 以 Å 表示的共价半径和范德华半径，以原子序数为索引；没有数据处为 NaN。只读。 |
| `covalent_radii(elements)`, `vdw_radii(elements)` | 符号或原子序数的半径；没有半径的元素引发 `InvalidParameter`。 |
| `element_from_mass(mass, *, tolerance=0.01, candidates=None)` | 原子量与给定质量匹配的元素。 |

## `element` 列 { #the-element-column }

每个原子的化学符号以 polars 类型 `ELEMENT_DTYPE` 存储，它是按原子序数排列的 `SYMBOLS` 的枚举类型。每个原子占一个字节，建列时检查符号，每个值的底层整数就是其原子序数：

```python
import polars as pl

s = pl.Series(["Cu", "Ni"], dtype=elements.ELEMENT_DTYPE)
s.to_physical()  # [29, 28]
```

## 由质量识别元素 { #identifying-elements-from-masses }

有些文件（如 LAMMPS data 文件）给出质量而没有化学符号。`element_from_mass` 返回原子量与该质量相差在 `tolerance`（默认 0.01 amu）以内的元素；当没有元素或有多个元素匹配时引发 [`InvalidParameter`](api/utilities.md#mdapy.errors.InvalidParameter)。

默认只考虑有标准原子量的元素：至少有一种稳定同位素者，即 H 到 Bi（Tc 和 Pm 除外），以及 Th、Pa 和 U。它们之中任意两个的原子量之差都大于 0.02 amu，因此匹配是唯一的。其他放射性元素必须列在 `candidates` 中，因为它们的原子量可能与另一元素几乎相等：²⁰⁹Po 与 Bi 相差 0.002 amu，²⁴⁷Cm 与 ²⁴⁷Bk 相差 0.00004 amu。

<!-- translated from de6860e6ce09 -->
