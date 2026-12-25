# 磁各向异性

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · 与 Quantum ESPRESSO 力定理（`lforcet`）的比较见[下文](#how-the-results-compare-with-quantum-espresso)</p>

磁体的能量与磁化方向在晶体中的取向有关。这种磁各向异性来自自旋轨道耦合，并决定易轴的方向。`magnetic_anisotropy` 计算磁化沿指定的各个方向时的能量。它是 `ElectronicStructure` 的方法，这个对象由 [`electronic_structure(system, dft)`](electronic-structure.md) 返回。

这个方法使用力定理，所以不必为每个方向各做一次带自旋轨道耦合的自洽计算：

1. `electronic_structure` 做一次自洽计算，采用共线自旋，不含自旋轨道耦合。
2. 对每个方向，MDAPY 把每一点的磁化强度都转到这个方向，加入自旋轨道耦合，在这个势场中求解一次能带。
3. 这些能带的能量之差就是各向异性能。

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

*用 PBE 计算的 L1<sub>0</sub> FePt 的能带自由能，磁化从 c 转向 a，以沿 c 时的能量为零点。网格为 20 × 20 × 15 个波矢。灰色曲线是经过最后一个点的 K sin²θ。沿 c 时能量最低，所以 c 是易轴。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `directions` | (D, 3) float64 或 (3,) float64 | | 磁化方向，直角坐标，长度任意但不能为零。能量以第一个方向为零点 |
| `mesh` | int32 或 (3,) int32 | 与自洽计算相同 | 沿每个倒格矢的波矢数，网格经过 Γ 点 |

**计算器** 的 `magmoms` 要用数值设置，也就是采用共线自旋；赝势要用全相对论的，例如 PseudoDojo 的 FR 赝势。不要设置 `spin_orbit`。这样，自洽计算使用这些赝势的标量相对论平均，与 Quantum ESPRESSO 用这类文件并设 `lspinorb = .false.` 时相同。每个方向的能带则使用这些赝势按 l 和 j 区分的投影子，与 `spin_orbit=True` 时相同。

**收敛。** 各向异性能是每原子微电子伏到毫电子伏的量级，却是几十到几百电子伏的能带能量之差。因此需要很密的网格，比自洽计算的更密。网格、展宽方法和展宽宽度的收敛要一起检查。

**磁矩。** 各向异性能与磁矩的大小有关，而 PseudoDojo 的铁赝势[磁矩偏大](functionals.md#iron-with-moments)。

## 结果 { #results }

`magnetic_anisotropy` 返回一个 `MagneticAnisotropy`，其中的数组是只读的：

| 名称 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `directions` | (D, 3) float64 | | 各个方向的单位矢量 |
| `energies` | (D,) float64 | eV/晶胞 | 各方向的能带自由能减去第一个方向的能带自由能 |
| `band_energies` | (D,) float64 | eV/晶胞 | 各方向上，能带能量乘以占据数后求和，即 Quantum ESPRESSO 的 `eband` |
| `fermi` | (D,) float64 | eV | 各方向的费米能级 |
| `kpoints` | (D,) int32 | | 各方向求解的波矢数 |
| `mesh` | (3,) int32 | | 沿每个倒格矢的波矢数 |

由于时间反演对称性，相反的两个方向能量相同。能由晶体的对称操作互相变换的方向，能量也相同，例如四方晶体的 [100] 和 [010]。

## 能带的计算方法 { #how-the-bands-are-computed }

自洽计算得到的密度保持不变。在每一点，电荷不变，磁化强度（自旋向上减自旋向下）转到指定的方向，与 Quantum ESPRESSO 的 `lforcet` 相同。各原子的磁矩也随之转动。

网格中有些波矢可以由这个方向的磁群互相联系，MDAPY 只求解其中互不相关的波矢。每条能带都收敛到残差范数 1e-6 hartree。旋量能带数是自洽计算中每种自旋能带数的两倍。展宽与计算器的相同。

## 错误 { #errors }

遇到以下情况，`magnetic_anisotropy` 抛出 `InvalidParameter`：

- `directions` 的形状不是 (D, 3) 或 (3,)，或者有方向不是有限值或长度为零；
- `mesh` 不是一个或三个正整数；
- 自洽计算没有采用共线自旋，即没有自旋，或者用了非共线自旋或自旋轨道耦合；
- 没有一个赝势是全相对论的；
- 计算器使用了 DFT+U、HSE06、r2SCAN、`total_magnetization` 或 `constrain_moments`；
- 有赝势是超软或 PAW 的。Quantum ESPRESSO 的力定理也不支持这两种。这时可以改为对每个方向做一次 `spin_orbit=True` 的自洽计算，让磁化沿这个方向，再比较能量。

如果有能带不收敛，则抛出 `CalculationFailed`。

## 定义 { #definition }

根据力定理（[Weinert et al. 1985](../reference/references.md#weinert1985)，[Daalderop et al. 1990](../reference/references.md#daalderop1990)），磁化沿两个方向 $\hat{\mathbf u}$ 的总能量之差，准确到密度变化的一阶，等于在同一个固定密度的势场中能带能量之差：

$$
E(\hat{\mathbf u}) - E(\hat{\mathbf u}_0) = \sum_{n\mathbf k} w_{\mathbf k}
f_{n\mathbf k}(\hat{\mathbf u})\, \varepsilon_{n\mathbf k}(\hat{\mathbf u})
- TS(\hat{\mathbf u}) - \bigl[\hat{\mathbf u}_0\bigr].
$$

其中 $\varepsilon_{n\mathbf k}(\hat{\mathbf u})$ 是旋量态的能量。它们的 Hamilton 量包含自旋轨道耦合，以及电荷 $n(\mathbf r)$ 和磁化强度 $m(\mathbf r)\,\hat{\mathbf u}$ 产生的势，$m = n_\uparrow - n_\downarrow$ 来自共线计算。$w_{\mathbf k}$ 是波矢的权重。$f_{n\mathbf k}$ 是展宽后的占据数，每个方向有自己的费米能级，使晶胞的电子数保持不变。$-TS$ 是展宽项，没有展宽时为零。能量中只依赖于密度的各项在相减时抵消。

对单轴晶体，准确到四阶有 $E(\theta) - E(0) = K_1 \sin^2\theta + K_2 \sin^4\theta$，其中 $\theta$ 是与轴的夹角。$K_1 > 0$ 时，这个轴是易轴。

## 与 Quantum ESPRESSO 的结果比较 { #how-the-results-compare-with-quantum-espresso }

测试每次都用相同的输入运行 Quantum ESPRESSO 7.6。体系是铁的四方晶格，晶胞为 2.83 × 2.83 × 3.113 Å，含一个原子。两个程序都使用 PseudoDojo 的全相对论铁赝势、LDA（`input_dft = 'sla+pw'`）、20 hartree 的截断能、4 × 4 × 4 的网格、0.01 hartree 的 Gauss 展宽和相同的 FFT 网格。

`pw.x` 先用 `nspin = 2` 和同一个赝势文件的平均计算共线密度，再用 `noncolin`、`lspinorb`、`lforcet`、`angle1` 和 `angle2` 计算每个方向，并让每条能带都收敛（`diago_full_acc`）。`lforcet` 会把转动后的密度写回共线计算的文件夹，所以每个方向都从这个文件夹的一份新副本开始。

- **共线计算。** 能量相差不超过 2e-8 hartree，费米能级相差不超过 3e-8 hartree。
- **各个方向。** 测试比较 [001]、[100]、[110] 和 [101]，每个方向 18 到 30 个波矢，与 `pw.x` 求解的数目相同。能带能量相差不超过 1.1e-7 hartree，费米能级相差不超过 1.2e-8 hartree。这些偏差来自两个共线密度之间的微小差别。
- **方向之间的差值。** 不同方向的能带能量最多相差 1e-5 hartree，两个程序得到的这些差值相差不超过 2e-11 hartree。费米能级的差值相差不超过 4e-12 hartree。

<!-- translated from 4b91ccac7b23 -->
