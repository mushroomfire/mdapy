# 能带与态密度

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

`energies` 给出晶体在任意波矢处的能带，`band_structure` 给出沿其布里渊区路径的能带，`dos` 给出其态密度，它们都来自一次自洽场得到的势场，无需为每个波矢重新做自洽场。它们都是 `ElectronicStructure` 的方法，后者是 [`electronic_structure(system, dft)`](electronic-structure.md) 的结果，该函数运行一次自洽场；下面的 `structure` 就是这样一个对象。硅的能带和态密度：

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

*用 PBE 计算的硅沿 Γ–X–U|K–Γ–L–W–X 的能带，旁边是态密度。* [电子结构](electronic-structure.md)展示了铝、铁以及带自旋轨道耦合的钨的能带和态密度。

## 能带结构 { #band-structures }

`path` 与[声子](../properties/phonons.md)的相同：`"auto"` 表示由 [seekpath](https://seekpath.readthedocs.io) 根据对称性为任意晶体给出的标准路径；`"sc"`、`"fcc"`、`"bcc"` 或 `"hexagonal"` 表示 `build_crystal` 所给取向下相应晶格的路径；也可以手动给出路径的各段 `[[("Γ", (0, 0, 0)), ("X", (0.5, 0.5, 0.5))], ...]`，每个波矢以所给晶胞的倒格矢表示。这些坐标依赖于晶胞：在 `primitive_cell` 给出的 fcc 晶格原胞中，X 是 (0.5, 0.5, 0.5)，而不是教科书中的 (0.5, 0, 0.5)（教科书的原胞基矢不同），因此从表格中抄来的路径可能是错的；命名路径对 `build_crystal` 所给取向的任何晶胞都正确，无论是否原胞。`points` 是每段线上的波矢数，含两个端点。

| 属性 | 类型 | 含义 |
|---|---|---|
| `k` | (P, 3) float64 | 波矢 |
| `distances` | (P,) float64 | 它们沿路径的距离，单位 1/Å |
| `energies` | (S, P, B) float64 | 能量（eV），相对于 `fermi`，每个波矢处升序排列 |
| `fermi` | float64 | 费米能级（eV）；`energies + fermi` 为本征值 |
| `labels` | (float64, str) 的元组 | 每个特殊点的距离和标签；路径断开处两个标签合并，如 `"U\|K"` |

## 态密度 { #densities-of-states }

在沿每个倒格矢取 `mesh` 个波矢、过 Γ 点的网格上计算能量，用线性四面体方法由此得到态密度，或对每个态用宽度为 `sigma` eV 的 Gauss 展宽。默认网格是使每个倒格矢方向上相邻点间距不超过 0.15 1/Å（含 2π）的最小网格。它取决于倒格矢的长度，因而取决于晶胞的选取：对基矢两两夹角 60° 的硅原胞是 14 × 14 × 14，对上面 `primitive_cell` 给出的原胞（基矢夹角为 90° 和 120°）是 16 × 14 × 14。像第一种那样被对称性映射到自身的网格，需要求解的波矢最少。由自洽场的对称操作联系起来的每组波矢只求解一个，k 和 −k 能量相同，也只解一个；不用对称性时只利用 k 与 −k 的等价。磁化旋量破坏时间反演对称性：它们的波矢组是磁群的组，k 与 R^T k 由一个操作联系，与 −R^T k 由与时间反演结合的操作联系；不用对称性时 k 和 −k 都要求解。`energies` 是给出态密度的能量点，默认为 1001 个点，从最低能带下方 0.5 eV（再加 3 `sigma`）到最高能带的最低能量处：再往上，更高能带的态就缺失了。

| 属性 | 类型 | 含义 |
|---|---|---|
| `energies` | (F,) float64 | 能量（eV），相对于 `fermi` |
| `dos` | (S, F) float64 | 晶胞每 eV 的态数；共线自旋时先向上后向下，否则两种自旋合在一起 |
| `fermi` | float64 | 自洽场的费米能级（eV） |
| `mesh` | (3,) int32 | 沿每个倒格矢的波矢数 |

费米能级以下的态密度容纳晶胞的电子，精度取决于网格：硅的两个原子对应 8 个电子，其带隙内是空的。费米能级是自洽场在自己的网格和展宽下得到的；用于态密度的更密网格使费米能级附近的态分布略有不同。在自洽场的网格上、用 `smearing="gaussian"` 时，宽度为 $\sigma_\text{SCF}/\sqrt 2$ 的 Gauss 展宽恰好重现其占据数：态密度积分到费米能级即电子数，有自旋时两种自旋之差即磁化强度。

[`mdapy.visualization.plot`](../analysis/visualization/plots.md) 的 `plot.electronic_bands(bands, ax=None, color=None)` 和 `plot.electronic_dos(dos, ax=None)` 绘制它们，态密度图的能量轴向上，便于放在能带旁边。

## 有限温度下的电子 { #electrons-at-a-temperature }

在金属中，热运动把电子从费米能级以下激发到以上，增加晶体的自由能、熵和热容，费米能级处态密度越高影响越大。`thermal` 由自洽场的态密度（温度不改变它）给出每个温度下每原子的这些量，化学势保持电子数不变；[准谐近似](../properties/quasi-harmonic.md)把它们加到每个体积下的振动贡献上：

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

态密度用线性四面体方法得到，网格过 Γ 点，沿每个倒格矢取 `mesh` 个波矢，默认取使相邻点间距不超过 0.05 1/Å 的最少个数：比 `dos` 的网格更密，因为费米面上的积分只按间距的平方收敛。能带必须在最高温度下达到化学势以上 20 kT，那里占据数为 e<sup>−20</sup>；当自洽场的能带达不到时，`thermal` 每次多解一半能带，按需重复，最多六次。

| 属性 | 类型 | 含义 |
|---|---|---|
| `temperatures` | (T,) float64 | 温度（K） |
| `free_energy` | (T,) float64 | 激发电子的自由能，eV/原子，0 K 时为 0 |
| `energy` | (T,) float64 | 其能量，eV/原子，0 K 时为 0 |
| `entropy` | (T,) float64 | 其熵，eV/K 每原子 |
| `heat_capacity` | (T,) float64 | 其定容热容，eV/K 每原子 |
| `chemical_potential` | (T,) float64 | 电子化学势（eV），相对于 `fermi` |

## 定义 { #definition }

晶胞的态密度为

$$
g_s(E) = \frac{2}{S}\,\frac{1}{K}\sum_{\mathbf k, n} \delta(E - \varepsilon_{n s}(\mathbf k)),
$$

其中 $\varepsilon_{ns}(\mathbf k)$ 是自旋 $s$ 的能带 $n$ 在含 $K$ 个波矢的网格中波矢 $\mathbf k$ 处的能量，$S$ 是自旋数（无自旋时每个态容纳两个电子；旋量的态容纳一个，此时 $2/S$ 取 1），$\delta$ 是 Dirac delta 函数。线性四面体方法把网格的每个小格沿最短体对角线分成六个四面体，四面体内能量由顶点能量线性插值，每个 delta 函数按此分摊到顶点能量之间（[Lehmann and Taut (1972)](../reference/references.md#lehmann1972)，[Blöchl et al. (1994)](../reference/references.md#blochl1994)，不含后者的修正）。给出 `sigma` 时，每个 delta 函数是 Gauss 函数 $\exp(-(E - \varepsilon)^2/2\sigma^2)/(\sigma\sqrt{2\pi})$；Quantum ESPRESSO 的 `degauss` 为 $\sqrt 2\,\sigma$。

电子的热力学性质是对两种自旋求和、且不随温度改变的态密度 $g(E)$ 的性质，等同于固定密度下 Mermin 自由能的做法（[Mermin (1965)](../reference/references.md#mermin1965)）。占据数为 $f(E) = 1/(e^{(E - \mu)/kT} + 1)$，化学势 $\mu(T)$ 使电子数保持不变，即 $\int g f\, dE = \int_{-\infty}^{E_F} g\, dE$，而

$$
U = \int g E f\, dE - \int_{-\infty}^{E_F} g E\, dE, \qquad
S = -k \int g \left[f \ln f + (1 - f) \ln (1 - f)\right] dE, \qquad
F = U - TS, \qquad C_V = \frac{dU}{dT},
$$

积分用梯形公式，步长为 $kT$ 的百分之一且不超过 1 meV，范围在 $E_F$ 和 $\mu$ 的 20 $kT$ 以内，态密度由间距 2 meV 的各点插值得到。

<!-- translated from 4f6fae4e53de -->
