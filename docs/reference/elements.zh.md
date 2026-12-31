# 元素

模块 `mdapy.elements` 包含各元素的化学符号、标准原子量、半径和散射数据，MDAPY 的所有功能都使用这些数据。你可以在自己的脚本中查询它们，也可以由质量找出对应的元素。

```python
from mdapy import elements

elements.atomic_numbers(["Cu", "Ni"])  # array([29, 28])
elements.atomic_masses(["Cu", "Ni"])  # array([63.546 , 58.6934])
elements.element_from_mass(26.98)  # 'Al'
```

## 内容 { #contents }

| 名称 | 含义 |
|---|---|
| `SYMBOLS` | 118 个化学符号，以原子序数为索引。索引 0 是 `"X"`，表示未知元素 |
| `ATOMIC_MASSES` | 标准原子量，单位 amu，以原子序数为索引。`"X"` 的值为 0。只读 |
| `COVALENT_RADII`、`VDW_RADII` | 共价半径和范德华半径，单位 Å，以原子序数为索引，没有数据的元素为 NaN。只读 |
| `ELEMENT_DTYPE` | `element` 列的 polars 类型 |
| `atomic_numbers(symbols)` | 化学符号对应的原子序数 |
| `atomic_masses(elements)` | 化学符号或原子序数对应的原子量，单位 amu |
| `covalent_radii(elements)`、`vdw_radii(elements)` | 化学符号或原子序数对应的半径，单位 Å |
| `element_from_mass(mass, *, tolerance=0.01, candidates=None)` | 原子量与给定质量（amu）相符的元素 |
| `xray_form_factors(elements, q)` | H 到 Cf 的 X 射线形状因子，单位为电子数，散射矢量 `q` 从 0 到 75.40 1/Å |
| `electron_form_factors(elements, q, *, parametrization="peng")` | 电子形状因子，单位 Å，散射矢量 `q` = 2π/d。`"peng"` 含 H 到 Cf，`q` 从 0 到 25.13 1/Å（[Peng 等 1996](references.md#peng1996)）；`"lobato"` 含 H 到 Og，`q` 不限（[Lobato 等 2026](references.md#lobato2026)） |
| `neutron_scattering_lengths(elements, mass_numbers=None)` | 天然元素或同位素的中子相干散射长度，单位 fm |

化学符号区分大小写：`"Cu"` 是铜，`"CU"` 则会抛出 [`InvalidParameter`](api/utilities.md#mdapy.errors.InvalidParameter)。如果某个元素没有所需的数据，例如 `"X"` 的质量或表中没有的半径，这些函数也会抛出同样的错误。

这些数据的来源如下：

- **原子量：** IUPAC（[Meija 等 (2016)](references.md#meija2016)）。没有标准原子量的元素，取寿命最长的同位素的质量。
- **共价半径：** [Cordero 等 (2008)](references.md#cordero2008)，其中碳取 sp³ 的值，锰、铁和钴取低自旋的值。
- **范德华半径：** [Alvarez (2013)](references.md#alvarez2013)。
- **X 射线形状因子：** [Waasmaier 和 Kirfel (1995)](references.md#waasmaier1995)。
- **电子形状因子：** [Peng 等 (1996)](references.md#peng1996)。
- **中子散射长度：** [Rauch 和 Waschkowski (2003)](references.md#rauch2003)。

## `element` 列 { #the-element-column }

体系把原子的化学符号存放在 `element` 列中，这一列的 polars 类型是 `ELEMENT_DTYPE`，也就是把 `SYMBOLS` 按原子序数排列的枚举类型。每个原子只占一个字节，不存在的符号无法写入，而每个值对应的整数就是原子序数：

```python
import polars as pl

s = pl.Series(["Cu", "Ni"], dtype=elements.ELEMENT_DTYPE)
s.to_physical()  # [29, 28]
```

## 由质量识别元素 { #identifying-elements-from-masses }

有些文件（如 LAMMPS data 文件）只有质量，没有化学符号。`element_from_mass` 返回原子量与该质量相差不超过 `tolerance`（默认 0.01 amu）的元素。如果没有元素符合，或者不止一个元素符合，就会抛出 [`InvalidParameter`](api/utilities.md#mdapy.errors.InvalidParameter)。

默认只考虑有标准原子量的元素，即 H 到 Bi（Tc 和 Pm 除外）以及 Th、Pa 和 U。其中任意两个元素的原子量至少相差 0.13 amu，因此结果是唯一的。其他放射性元素必须在 `candidates` 中列出，因为它们的质量可能与另一元素几乎相等，例如 ²⁰⁹Po 与 Bi 只差 0.002 amu，²⁴⁷Cm 与 ²⁴⁷Bk 只差 0.00004 amu。

<!-- translated from 8ca5b659d664 -->
