# 磁各向异性

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · 与 Quantum ESPRESSO 力定理（`lforcet`）的比较见[下文](#how-the-results-compare-with-quantum-espresso)</p>

`ElectronicStructure.magnetic_anisotropy(directions)` 用力定理给出磁各向异性能：当磁体的磁化从晶体的一个方向转到另一个方向时，其能量经由自旋轨道耦合如何变化。[电子结构](electronic-structure.md)先做一次自洽场，采用共线自旋、不含自旋轨道耦合；对每个方向，把各点的磁化强度转到沿该方向，加入自旋轨道耦合，再在该势场中做一遍能带计算得到带能。带能之差就是各向异性能，代价是每个方向只做一遍能带计算，而不是为每个方向做带自旋轨道耦合的自洽场。

<!-- skip-test -->
```python
import numpy as np

import mdapy
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.visualization import plot

# 含两个原子的四方胞中的 L1_0 FePt
a, c = 3.85 / np.sqrt(2.0), 3.71  # Å
fept = mdapy.System(np.array([[0.0, 0.0, 0.0], [a / 2, a / 2, c / 2]]),
                    mdapy.Box(np.diag([a, a, c])), elements=["Fe", "Pt"])  # fmt: skip
dft = DFT(1200.0, kpoints=(12, 12, 9), smearing="marzari-vanderbilt", sigma=0.1,
          magmoms={"Fe": 3.0, "Pt": 0.4}, pseudopotentials="pd-fr")  # fmt: skip
structure = electronic_structure(fept, dft)  # 共线自旋，无自旋轨道耦合

theta = np.radians(np.arange(0.0, 91.0, 10.0))  # 从 c 向 a
directions = np.column_stack([np.sin(theta), np.zeros_like(theta), np.cos(theta)])
mae = structure.magnetic_anisotropy(directions, mesh=(20, 20, 15))
anisotropy = mae.energies[-1]  # 每晶胞 eV，沿 a 减沿 c

with plot.style():
    fig, ax = plot.figure("single")
    fine = np.radians(np.linspace(0.0, 90.0, 181))
    ax.plot(np.degrees(fine), 1e3 * anisotropy * np.sin(fine) ** 2, color="0.65")
    ax.plot(np.degrees(theta), 1e3 * mae.energies, "o")
    ax.set_xlabel("angle from c (degrees)")
    ax.set_ylabel("energy (meV per cell)")
    plot.save(fig, "images/magnetic-anisotropy-fept", formats=("png",))
```

![FePt 的磁各向异性](images/magnetic-anisotropy-fept.png)

*PBE 下 L1<sub>0</sub> FePt 的磁化方向从 c 转向 a 时的能带自由能（相对沿 c 的值），波矢网格 20 × 20 × 15，灰色曲线是过最后一个点的 K sin²θ。c 是易轴。*

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `directions` | (D, 3) float64 或 (3,) float64 | | 磁化方向，Cartesian 坐标，长度任意但不为零；能量相对第一个方向 |
| `mesh` | int32 或 (3,) int32 | 自洽场的网格 | 沿每个倒格矢的波矢数，过 Γ 点的网格 |

自洽场就是电子结构的自洽场，所用计算器带数值形式的 `magmoms`（共线自旋）和全相对论赝势（如 PseudoDojo 的 FR 赝势集），不设 `spin_orbit`：自洽场取它们的标量相对论平均（与 Quantum ESPRESSO 用这类文件并设 `lspinorb = .false.` 时相同），每个方向则取其 l 和 j 的投影子，如同 `spin_orbit=True`。此后它的密度保持固定。对每个方向，自洽场的电荷在各点保持不变，磁化强度（向上减向下）转到沿该方向，同 Quantum ESPRESSO 的 `lforcet`；原子磁矩随之转动，波矢取网格中该方向的磁群无法联系起来的那些。单遍计算中每条能带收敛到残差范数 1e-6 hartree；旋量能带数是计算器 `bands` 的两倍，默认则按其电子数的旋量所需确定。展宽用计算器的展宽。

各向异性能取决于磁矩，而 PseudoDojo 的铁赝势[磁矩偏大](functionals.md#iron-with-moments)。

各向异性能为每原子微电子伏到毫电子伏量级，是数十到数百电子伏带能之差：需要密的网格，比自洽场的网格更密，最好一起检查网格、展宽及其宽度的收敛性。

## 结果 { #results }

`magnetic_anisotropy` 返回一个 `MagneticAnisotropy`，其数组是只读的：

| 名称 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `directions` | (D, 3) float64 | | 各方向，单位矢量 |
| `energies` | (D,) float64 | 每晶胞 eV | 各方向的能带自由能减第一个方向的能带自由能 |
| `band_energies` | (D,) float64 | 每晶胞 eV | 各方向上占据数乘能带能量之和，即 Quantum ESPRESSO 的 `eband` |
| `fermi` | (D,) float64 | eV | 各方向的费米能级 |
| `kpoints` | (D,) int32 | | 各方向求解的波矢数 |
| `mesh` | (3,) int32 | | 沿每个倒格矢的波矢数 |

相反方向由时间反演对称性给出相同能量，被晶体操作互相转换的方向（如四方晶体的 [100] 和 [010]）也是如此。

## 错误 { #errors }

遇到以下情况 `magnetic_anisotropy` 抛出 `InvalidParameter`：方向形状不是 (D, 3) 或 (3,)、非有限值或长度为零，网格不是一个或三个正整数；自洽场没有共线自旋（无自旋、非共线自旋或带自旋轨道耦合）、没有全相对论赝势、超软和 PAW 赝势（Quantum ESPRESSO 的力定理同样不支持；应改为对每个方向分别做带 `spin_orbit=True`、磁化沿该方向的自洽场，再作比较）、DFT+U、HSE06 和 r2SCAN。当某条能带不收敛时抛出 `CalculationFailed`。

## 定义 { #definition }

力定理（[Weinert et al. (1985)](../reference/references.md#weinert1985)，[Daalderop et al. (1990)](../reference/references.md#daalderop1990)）把磁化两个方向 $\hat{\mathbf u}$ 的总能量差，在密度变化的一阶上，取为同一密度势场中带能之差：

$$
E(\hat{\mathbf u}) - E(\hat{\mathbf u}_0) = \sum_{n\mathbf k} w_{\mathbf k}
f_{n\mathbf k}(\hat{\mathbf u})\, \varepsilon_{n\mathbf k}(\hat{\mathbf u})
- TS(\hat{\mathbf u}) - \bigl[\hat{\mathbf u}_0\bigr],
$$

其中 $\varepsilon_{n\mathbf k}(\hat{\mathbf u})$ 是在共线自洽场的电荷 $n(\mathbf r)$ 和磁化强度 $m(\mathbf r)\,\hat{\mathbf u}$（$m = n_\uparrow - n_\downarrow$）的势场中、带自旋轨道耦合的 Hamilton 量的旋量能量，$w_{\mathbf k}$ 是波矢权重，$f_{n\mathbf k}$ 是展宽的占据数（费米能级取该方向的值，使晶胞电子数正确），$-TS$ 是展宽项，无展宽时为零。仅依赖密度的能量项在差值中抵消。

单轴晶体到四阶为 $E(\theta) - E(0) = K_1 \sin^2\theta + K_2 \sin^4\theta$，$\theta$ 是与轴的夹角；$K_1 > 0$ 时该轴是易轴。

## 与 Quantum ESPRESSO 的结果比较 { #how-the-results-compare-with-quantum-espresso }

测试中每次都用相同输入运行 Quantum ESPRESSO 7.6：铁的四方晶格，2.83 × 2.83 × 3.113 Å 晶胞中一个原子，PseudoDojo 的铁全相对论文件，LDA（`input_dft = 'sla+pw'`），截断能 20 hartree，4 × 4 × 4 网格，0.01 hartree 的 Gauss 展宽，以及相同的 FFT 网格。`pw.x` 用同一文件（取平均）以 `nspin = 2` 计算共线自洽场，然后对每个方向用 `noncolin`、`lspinorb`、`lforcet`、`angle1`、`angle2` 并使每条能带收敛（`diago_full_acc`）计算，每次都从共线自洽场文件夹的全新副本出发（`lforcet` 会把转动后的密度写回其中）。

- **共线自洽场。** 能量相差在 2e-8 hartree 以内，费米能级相差在 3e-8 hartree 以内。
- **各方向。** [001]、[100]、[110] 和 [101]，每个 18 到 30 个波矢，与 `pw.x` 求解的数目相同：带能相差在 1.1e-7 hartree 以内，费米能级相差在 1.2e-8 hartree 以内，这是两个如此接近的自洽场本身的差别；各方向之间带能差最大 1e-5 hartree，两个程序相差在 2e-11 hartree 以内，费米能级差相差在 4e-12 hartree 以内。

<!-- translated from fd310fd99c91 -->
