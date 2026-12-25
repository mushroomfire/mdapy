# 能带与态密度

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

能带描述晶体中的电子在每个波矢处可以有哪些能量，态密度则统计每个能量处有多少个态。MDAPY 只需一次自洽计算就能得到两者。先用 [`electronic_structure(system, dft)`](electronic-structure.md) 做这次计算，它返回一个 `ElectronicStructure`，下文称为 `structure`。用它的 `energies` 方法计算任意波矢处的能带，用 `band_structure` 计算沿布里渊区中一条路径的能带，用 `dos` 计算态密度。下面的例子画出硅的能带和态密度：

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell
from mdapy.visualization import plot

silicon = primitive_cell(build_crystal("diamond", 5.431, elements="Si"))
structure = electronic_structure(silicon, DFT(500.0, kspacing=0.2, smearing="fixed"))
structure.energies([0.5, 0.5, 0.5])  # X 处相对费米能级的 eV
bands = structure.band_structure("fcc", bands=8)  # Γ–X–U|K–Γ–L–W–X
dos = structure.dos(14, bands=8)  # 晶胞每 eV 的态数，14 × 14 × 14 个波矢

with plot.style():
    fig, (left, right) = plot.figure(
        "single", ncols=2, sharey=True, width_ratios=[3, 1]
    )
    plot.electronic_bands(bands, ax=left)
    plot.electronic_dos(dos, ax=right)
    plot.save(fig, "images/electronic-silicon", formats=("png",))
```

![硅的电子结构](images/electronic-silicon.png)

*用 PBE 计算的硅沿 Γ–X–U|K–Γ–L–W–X 的能带，右侧是态密度。*

[电子结构](electronic-structure.md)中有铝和铁的同类结果，以及考虑自旋轨道耦合的钨的能带。

## 能带 { #band-structures }

`path` 的用法与[声子](../properties/phonons.md)相同，有三种写法：

- `"auto"`：用 [seekpath](https://seekpath.readthedocs.io) 根据晶体的对称性确定标准路径，适用于任何晶体。
- `"sc"`、`"fcc"`、`"bcc"` 或 `"hexagonal"`：使用这种晶格的标准路径。晶体的取向必须与 `build_crystal` 建出的一致，晶胞是不是原胞都可以。
- 由若干段组成的列表：自己指定路径，例如 `[[("Γ", (0, 0, 0)), ("X", (0.5, 0.5, 0.5))], ...]`，每个波矢以你所用晶胞的倒格矢为单位。

如果从文献的表格中抄录路径，要特别小心，因为这些数值与晶胞的取法有关。在 `primitive_cell` 得到的 fcc 原胞中，X 点是 (0.5, 0.5, 0.5)，而不是教科书中的 (0.5, 0, 0.5)，因为教科书使用另一组基矢。`points` 是每条线段上的波矢数，包括两个端点。

| 属性 | 类型 | 含义 |
|---|---|---|
| `k` | (P, 3) float64 | 波矢 |
| `distances` | (P,) float64 | 沿路径的距离，单位 1/Å |
| `energies` | (S, P, B) float64 | 相对于 `fermi` 的能量，单位 eV，在每个波矢处按升序排列 |
| `fermi` | float64 | 费米能级，单位 eV；`energies + fermi` 就是本征值 |
| `labels` | (float64, str) 的元组 | 每个特殊点的距离和标签；路径跳跃处的两个标签合在一起，例如 `"U\|K"` |

## 态密度 { #densities-of-states }

`dos` 先在一个经过 Γ 点的波矢网格上计算能量，再由这些能量得到态密度。它默认使用线性四面体方法；如果设置了 `sigma`，就把每个态换成以此为宽度的高斯函数，单位 eV。

**网格。** `mesh` 是沿每个倒格矢的波矢数。默认取相邻波矢间距不超过 0.15 1/Å（含 2π）的最小网格。这个网格由倒格矢的长度决定，因而与晶胞的取法有关。例如，基矢两两夹角为 60° 的硅原胞使用 14 × 14 × 14，而上面 `primitive_cell` 得到的原胞夹角为 90° 和 120°，使用 16 × 14 × 14。前一种网格在对称操作下与自身重合，这样的网格需要计算的波矢最少。

**对称性。** 如果几个波矢由自洽计算所用的对称操作相联系，MDAPY 只求解其中一个。k 和 −k 也只求解一个，因为即使晶体没有任何对称性，两者的能量也相同。非共线磁矩，以及考虑自旋轨道耦合时的任何磁矩，属于例外，因为它们破坏了时间反演对称性。这时 MDAPY 使用磁群：群中的操作把 k 变为 R^T k，与时间反演结合的操作则把 k 变为 −R^T k。如果没有对称性，k 和 −k 都要求解。

**能量。** `energies` 指定在哪些能量处计算态密度。默认取 1001 个能量，从最低能带以下 0.5 eV（再加 3 倍 `sigma`）开始，到最高能带的最低能量为止。再往上，还会有更高能带的态没有计算在内。

| 属性 | 类型 | 含义 |
|---|---|---|
| `energies` | (F,) float64 | 相对于 `fermi` 的能量，单位 eV |
| `dos` | (S, F) float64 | 整个晶胞每 eV 的态数；共线自旋时先自旋向上、后自旋向下，否则为两种自旋之和 |
| `fermi` | float64 | 自洽计算的费米能级，单位 eV |
| `mesh` | (3,) int32 | 沿每个倒格矢的波矢数 |

把态密度积分到费米能级，就得到晶胞中的电子数，准确程度取决于网格。含两个原子的硅晶胞应得到 8。这里的费米能级来自自洽计算，用的是自洽计算自己的网格和展宽。因此，换用更密的网格计算态密度时，费米能级附近的态会有细微的移动。

如果要让两者严格一致，就在计算器中设置 `smearing="gaussian"`，并让 `dos` 使用同样的网格和宽度为 $\sigma_\text{SCF}/\sqrt 2$ 的高斯函数。这时态密度的积分严格等于电子数；有自旋时，两种自旋的积分之差就是磁化强度。

画图时使用 [`mdapy.visualization.plot`](../analysis/visualization/plots.md) 中的 `plot.electronic_bands(bands, ax=None, color=None)` 和 `plot.electronic_dos(dos, ax=None)`。态密度图的能量轴朝上，可以与能带图并排放置。

## 有限温度下的电子 { #electrons-at-a-temperature }

在金属中，热会把电子从费米能级以下激发到费米能级以上。这会影响晶体的自由能、熵和热容，费米能级处的态密度越高，影响越大。`thermal` 计算每个温度下这些贡献的每原子值，以及使电子数保持不变的化学势。它使用自洽计算得到的态密度，并假定态密度不随温度变化。[准谐近似](../properties/quasi-harmonic.md)可以在每个体积下把这部分加到振动自由能上。

<!-- skip-test -->
```python
import numpy as np

from mdapy import units

aluminium = primitive_cell(build_crystal("fcc", 4.04, elements="Al"))
dft = DFT(500.0, kspacing=0.2, smearing="marzari-vanderbilt", sigma=0.1)
hot = electronic_structure(aluminium, dft).thermal(np.arange(0, 3001, 250))
hot.free_energy  # eV/原子：750 K 时 -0.0028，3000 K 时 -0.044
hot.heat_capacity / units.BOLTZMANN  # 每原子的 Boltzmann 常数个数：1500 K 时 0.17
```

`thermal` 在经过 Γ 点的网格上使用线性四面体方法，`mesh` 是沿每个倒格矢的波矢数。默认取相邻波矢间距不超过 0.05 1/Å 的最小网格。它比 `dos` 的网格更密，因为费米面上的积分误差只随间距的平方减小。能带还必须达到最高温度下化学势以上 20 kT 处，那里的占据数为 e<sup>−20</sup>。如果达不到，`thermal` 会增加能带数再试，总共最多六次。

| 属性 | 类型 | 含义 |
|---|---|---|
| `temperatures` | (T,) float64 | 温度，单位 K |
| `free_energy` | (T,) float64 | 激发电子的自由能，单位 eV/原子，0 K 时为 0 |
| `energy` | (T,) float64 | 激发电子的能量，单位 eV/原子，0 K 时为 0 |
| `entropy` | (T,) float64 | 每原子的熵，单位 eV/K |
| `heat_capacity` | (T,) float64 | 每原子的定容热容，单位 eV/K |
| `chemical_potential` | (T,) float64 | 电子的化学势，单位 eV，相对于 `fermi` |

## 定义 { #definition }

晶胞的态密度为

$$
g_s(E) = \frac{2}{S}\,\frac{1}{K}\sum_{\mathbf k, n} \delta(E - \varepsilon_{n s}(\mathbf k)),
$$

其中 $\varepsilon_{ns}(\mathbf k)$ 是自旋 $s$ 的第 $n$ 条能带在波矢 $\mathbf k$ 处的能量，$K$ 是网格的波矢数，$S$ 是自旋数，$\delta$ 是狄拉克 δ 函数。不考虑自旋时每个态容纳两个电子。旋量态只容纳一个电子，这时 $2/S$ 换成 1。

线性四面体方法沿最短的体对角线把网格的每个小格分成六个四面体，在四面体内部对能量做线性插值，从而把每个 δ 函数分布到四面体各顶点的能量之间（[Lehmann 和 Taut (1972)](../reference/references.md#lehmann1972)、[Blöchl 等 (1994)](../reference/references.md#blochl1994)，不使用后一篇论文中的修正）。设置 `sigma` 时，每个 δ 函数换成高斯函数 $\exp(-(E - \varepsilon)^2/2\sigma^2)/(\sigma\sqrt{2\pi})$；Quantum ESPRESSO 的 `degauss` 等于 $\sqrt 2\,\sigma$。

热学性质由对自旋求和的态密度 $g(E)$ 得到，并假定它不随温度变化。这就是密度固定时的 Mermin 自由能（[Mermin (1965)](../reference/references.md#mermin1965)）。占据数为 $f(E) = 1/(e^{(E - \mu)/kT} + 1)$，化学势 $\mu(T)$ 使电子数保持不变，即 $\int g f\, dE = \int_{-\infty}^{E_F} g\, dE$。于是

$$
U = \int g E f\, dE - \int_{-\infty}^{E_F} g E\, dE, \qquad
S = -k \int g \left[f \ln f + (1 - f) \ln (1 - f)\right] dE, \qquad
F = U - TS, \qquad C_V = \frac{dU}{dT},
$$

MDAPY 用梯形法计算这些积分，范围是 $E_F$ 和 $\mu$ 两侧各 20 $kT$。积分步长为 $kT$ 的百分之一，且不超过 1 meV。态密度每隔 2 meV 计算一个点，点与点之间用插值。

<!-- translated from 4a425b7990f8 -->
