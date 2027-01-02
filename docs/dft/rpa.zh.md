# 精确交换与 RPA 能量 { #exact-exchange-and-rpa-energies }

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#exact-exchange-and-rpa-energies)</p>

LDA 和 GGA 泛函由每一点的密度计算交换和关联。它们不包含相距较远的电子之间的吸引，而层状材料的层与层之间、惰性气体的原子之间正是靠这种吸引结合的；PBE 给出的晶格常数也大多偏长约 1 %。`rpa` 改由能带计算这两部分：交换是精确的，关联采用无规相近似（RPA），其中包含这种长程吸引。它比 PBE 昂贵得多，适合小晶胞，用来检验更便宜的泛函，或在它们失效时给出更好的能量。

下面的例子用七个体积下的能量计算硅的晶格常数：

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell

lattice = 5.45 * np.linspace(0.97, 1.03, 7)  # Å
dft = DFT(500.0, kpoints=(8, 8, 8), smearing="fixed")
results = []
for a in lattice:
    silicon = primitive_cell(build_crystal("diamond", a, elements="Si"))
    results.append(electronic_structure(silicon, dft).rpa(mesh=4))

energies = np.array([r.energy for r in results])  # 每个晶胞的能量，eV
# a^-2 的三次多项式的极小值，即 Birch 和 Murnaghan 的形式
x = lattice**-2.0
curve = np.polynomial.Polynomial.fit(x, energies, 3)
minima = curve.deriv().roots().real
x0 = minima[curve.deriv(2)(minima) > 0][0]
x0**-0.5  # 5.405 Å
```

![硅的能量随晶格常数的变化](images/rpa-silicon.png)

*硅的能量，分别采用 PBE、仅用精确交换、精确交换加 RPA 关联，各自以其最小值为零点。虚线：扣除零点运动影响后的实验晶格常数。在一块 V100 上，七个体积共需 2 分钟。*

`rpa` 是 [`electronic_structure(system, dft)`](electronic-structure.md) 返回的 `ElectronicStructure` 的方法。密度和能带仍是自洽计算的结果，例子中为 PBE；只有能量被替换。这种做法常写作 (EXX+RPA)@PBE。

## 能量的用途 { #what-the-energies-are-good-for }

这些能量适合用来比较原子相同的晶体：晶格常数和体模量、各相的能量高低、层间距离、小晶胞中缺陷的能量。MDAPY 还不能用 RPA 计算单个原子，因此不给出结合能。

四种晶体的晶格常数如下，单位 Å。文献值取自 [Harl、Schimka 和 Kresse（2010）](../reference/references.md#harl2010)，他们使用 PAW，并包含价电子与芯电子之间的精确交换；实验值扣除了零点运动的影响，也由他们给出。对铝而言，仅用精确交换时，网格从 6 增加到 10，晶格常数仍减小 0.01 Å，所以没有列出：

| | PBE | 仅精确交换 | 文献 | 加 RPA | 文献 | 实验 |
|---|---:|---:|---:|---:|---:|---:|
| C | 3.573 | 3.545 | 3.540 | **3.573** | 3.572 | 3.553 |
| Si | 5.469 | 5.462 | 5.482 | **5.405** | 5.432 | 5.421 |
| LiF | 4.061 | 4.006 | 3.991 | **3.998** | 3.998 | 3.972 |
| Al | 4.036 | – | 4.104 | **4.002** | 4.037 | 4.018 |
| Al，含 2s2p | 4.043 | – | – | **4.034** | 4.033 | 4.018 |

最后一行的网格为 6，把铝的 2s 和 2p 电子也当作价电子，即 11 个电子而不是 3 个。这时晶格常数与文献一致；没有它们则短 0.9 %。所以这个差别来自赝势中缺少的态，而不是方法本身：赝势和设置相同时，[能量与 ABINIT 一致](verification.md#exact-exchange-and-rpa-energies)。硅比文献值短 0.5 %。它的芯层也有 2s 和 2p 态，原因可能相同，但没有验证。见[芯电子](#core-electrons)。

RPA 不给出原子受力和应力。请用自洽计算的泛函弛豫原子，再比较几个体积或距离的能量。

## 参数 { #parameters }

`rpa(mesh=None, *, exchange_mesh=None, cutoff=None, frequencies=16)`

| 参数 | 默认值 | 含义 |
|---|---|---|
| `mesh` | 自洽计算的网格 | 沿各倒格矢的波矢数，一个数或三个数。网格总是包含 Γ |
| `exchange_mesh` | `mesh` 的两倍 | 绝缘体计算精确交换所用的波矢数；精确交换收敛较慢，但花费很小。金属的两部分都用 `mesh`，不接受此参数 |
| `cutoff` | `encut` 的一半 | 响应函数的平面波的最大动能，单位 eV，最多为 `encut` 的三分之二 |
| `frequencies` | 16 | 虚频率的个数 |

**网格**决定大部分误差。对绝缘体，晶胞含两个原子时，4 × 4 × 4 个波矢对晶格常数已经足够：硅改用 6 × 6 × 6 后变化不到 0.001 Å，虽然能量变化了 0.06 eV。所以要比较的能量必须使用相同的网格。金属需要更密的网格。对铝，每个方向取 6 和 10 分别得到 4.001 和 4.002 Å，两者的能量相差 9 meV。

**截断。** 关联能随 `cutoff` 收敛得很慢。因此 MDAPY 用 `cutoff` 的 65 % 到 100 % 之间的八个截断分别计算，再取极限。`error` 是只用其中较高的一半截断时极限值的变化量。要进一步检验，请提高 `encut`，`cutoff` 的默认值也会随之提高。

**频率。** 对这里测试过的所有晶体，默认值都足够。半金属和带隙远小于 0.1 eV 的半导体可能需要更多。

**展宽。** 金属请用 `"fermi-dirac"` 或 `"gaussian"`，并取较小的 `sigma`。有展宽时，`energy` 是外推到无展宽的能量，而 `DFT` 给出的是电子的自由能。两者相差 `entropy_term` 的一半：与 `DFT` 的自由能对应的是 `energy + entropy_term / 2`。绝缘体采用 `smearing="fixed"` 时两者没有差别。外推减小了结果对 `sigma` 的依赖。展宽从 0.05 增到 0.3 eV 时，铝的晶格常数外推后变化 0.003 Å，不外推则变化 0.010 Å。

## 结果 { #results }

`rpa` 返回 `RPAEnergy`。能量的单位是 eV，对应一个晶胞：

| 属性 | 类型 | 含义 |
|---|---|---|
| `energy` | float64 | 采用精确交换和 RPA 关联的能量，[外推到无展宽](#parameters) |
| `error` | float64 | 响应的截断给 `correlation` 带来的不确定度，不包含网格和 `encut` 的误差 |
| `exchange` | float64 | 价电子的精确交换能 |
| `correlation` | float64 | 价电子的关联能。对金属，它包含交换和关联两者的长波部分 |
| `semilocal` | float64 | 被这两部分替换的泛函交换关联能 |
| `entropy_term` | float64 | 自洽计算中电子的 −TS，`smearing="fixed"` 时为零 |
| `cutoffs`、`correlations` | (8,) float64 | 各个截断（eV）和对应的关联能 |
| `frequencies` | (F,) float64 | 虚频率，eV |
| `dielectric` | (F, 3, 3) float64 | 各频率下由能带间跃迁得到的介电张量，包含局域场 |
| `plasma_frequency` | (3, 3) float64 | 自由电子等离子体频率的平方，eV²；绝缘体为零 |
| `mesh`、`exchange_mesh` | (3,) int32 | 使用的网格 |
| `bands` | int32 | 能带数，等于平面波数 |

`energy - correlation` 是仅用精确交换时的能量。

## 芯电子 { #core-electrons }

赝势只包含价电子，所以精确交换和 RPA 只作用于价电子。泛函对价电子与芯电子重叠部分给出的能量保持不变。如果元素的满壳层离价电子较近，这样做就不够准确。对铝而言，改用包含 2s 和 2p 态的赝势，RPA 的晶格常数增大 0.033 Å，而 PBE 只增大 0.007 Å。所以对第三周期元素和其他有这类壳层的元素，请与包含这些半芯态的赝势比较，例如 SG15 的 `Al_ONCV_PBE-1.0.upf`，用 `pseudopotentials` 指定。

包含这些态的计算代价很高。11 个电子的铝需要 1600 eV 的 `encut`，网格为 6 时在一块 V100 上每个体积约需 20 分钟，而 3 个电子用 500 eV 只需 10 s。它们的关联能对截断没有收敛：`error` 为 0.19 eV。只要所有体积的 `encut` 和 `cutoff` 以 eV 计都相同，这个误差就几乎不随体积变化，这里只变化 1 meV。不要让它们随体积缩放。

## 花费 { #cost }

`rpa` 计算的能带数与平面波数相同。时间随原子数的四次方增长，并大致正比于 `mesh` 的波矢数与对称性约化后波矢数的乘积。在一块 V100 上，`encut` 为 500 eV 时，硅用每个方向 4 个波矢约需 20 s，用 6 个需要 2 分钟；LiF 用 1250 eV 和 4 个波矢需要 1 分钟；铝用 500 eV 和 10 个波矢需要 2 分钟。

计算器带有 [`comm`](gpus.md#many-gpus) 时，各进程分担波矢和频率。如果晶胞放不进 GPU 的显存，`rpa` 会在开始之前报错，并给出需要的显存。

## 适用范围 { #what-it-works-with }

`rpa` 适用于绝缘体和金属，不考虑自旋或采用共线自旋，使用模守恒赝势和 LDA 或 GGA 泛函。以下情况尚不支持，会在计算之前抛出 `InvalidParameter`：

- 超软赝势和 PAW 数据集；
- 旋量，即非共线的 `magmoms`、`spin_orbit` 或 `spin_spiral`；
- r2SCAN、HSE06、DFT+U（`hubbard`）和 `electron_temperature`；
- `constrain_moments`、`total_magnetization`、`excitation`、`charge` 和 `dipole_correction`。

## 错误 { #errors }

| 异常 | 何时出现 |
|---|---|
| `InvalidParameter` | `mesh`、`exchange_mesh`、`cutoff` 或 `frequencies` 不是正数；`cutoff` 超过 `encut` 的三分之二 |
| `InvalidParameter` | 对金属使用 `exchange_mesh`，或采用 Methfessel-Paxton 或 Marzari-Vanderbilt 展宽，它们的占据数随能量时升时降 |
| `InvalidParameter` | `smearing="fixed"`，而能带在 `mesh` 上没有带隙 |
| `InvalidParameter` | [不支持](#what-it-works-with)的设置，或晶胞放不进显存 |

## 定义 { #definition }

采用 hartree 原子单位。$\Omega$ 为晶胞体积，$N_k$ 为波矢数，$f$ 为能带的占据数，取值 0 到 1。不考虑自旋时，记

$$
\rho_{nn'}(\mathbf G) = \langle n\mathbf k | e^{-i(\mathbf q + \mathbf G)\cdot\mathbf r} |
n'\,\mathbf k + \mathbf q\rangle ,
\qquad
\Delta = \varepsilon_{n'\mathbf k + \mathbf q} - \varepsilon_{n\mathbf k} ,
$$

独立电子在虚频率 $i\omega$ 下的响应，两边各乘以库仑相互作用的平方根，为

$$
X_{\mathbf G\mathbf G'}(\mathbf q, i\omega) = \frac{4}{N_k\Omega} \sum_{\mathbf k nn'} f_{n\mathbf k}
\frac{\Delta}{\Delta^2 + \omega^2}\,
\frac{4\pi\,\rho_{nn'}(\mathbf G)\,\rho^*_{nn'}(\mathbf G')}{|\mathbf q + \mathbf G|\,|\mathbf q + \mathbf G'|} .
$$

晶胞的关联能和交换能为

$$
E_c = \frac{1}{N_k}\sum_{\mathbf q} \int_0^\infty \frac{d\omega}{2\pi}
\left[\ln\det(1 + X) - \mathrm{tr}\, X\right] ,
\qquad
E_x = -\frac{1}{N_k^2\,\Omega}\sum_{\mathbf q\mathbf k} \sum_{nn'} \min(f_{n\mathbf k}, f_{n'\mathbf k + \mathbf q})
\sum_{\mathbf G} \frac{4\pi}{|\mathbf q + \mathbf G|^2}\, |\rho_{nn'}(\mathbf G)|^2 ,
$$

总能量为 $E - E_{xc}[n] + E_x + E_c$，其中 $E$ 是自洽计算的能量，$n$ 是价电子密度（[Harl、Schimka 和 Kresse 2010](../reference/references.md#harl2010)）。考虑自旋时，两个自旋各自求和，系数减半。

**部分占据的能带。** 金属中有些占据数介于 0 和 1 之间。这时交换采用两个占据数中较小的一个，即 $\min(f, f')$，而不是它们的乘积。这是 Harl、Schimka 和 Kresse 的式 (12) 对频率积分后剩下的部分，也是与上面的关联公式相配的交换。他们发现，若用乘积，能量会强烈依赖展宽，能量随体积的曲线还会出现跳变。对展宽为 0.15 eV 的铝，乘积使能量升高 52 到 63 meV，晶格常数增大 0.012 Å。

**长波极限。** 在 $\mathbf q = 0$ 处库仑相互作用发散。

- *绝缘体。* 交换采用截断的库仑相互作用，截断半径是体积等于全部 $N_k$ 个晶胞的球的半径（[Spencer 和 Alavi 2008](../reference/references.md#spencer2008)）。$\mathbf q = 0$ 处的关联由介电张量得到，并对 $\mathbf q$ 的方向取平均。
- *金属。* 交换和关联的发散在相加时抵消，剩下的是电子等离子体频率的一半。MDAPY 由求和规则得到自由电子的强度：用能带对波矢的二阶导数，减去能带间跃迁所占的部分。这样，能带穿过费米能级时，两者之和不会跳变。

**截断的极限。** 截断为 $E$ 时，损失的关联能按 $E^{-3/2}$ 减小。MDAPY 拟合直线时不用这个幂，而用略去的平面波的 $|\mathbf q + \mathbf G|^{-6}$ 之和；它的极限相同，并按晶体中平面波的真实数目计数。截断的最后五分之一采用平滑的窗函数，消除平面波数目的阶梯状跳变。

**频率**取 $\omega = s\,x/(1 - x)$，其中 $x$ 是 Gauss-Legendre 点。对绝缘体，$s$ 取使能量介于带隙和最大能带能量差之间的跃迁误差最小的值。

<!-- translated from 87e8caa911d8 -->
