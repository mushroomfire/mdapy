# 截断能、k 点及其误差 { #cutoffs-k-points-and-their-errors }

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

[DFT](dft.md) 的结果取决于平面波截断能 `encut`、k 点网格（`kspacing` 或 `kpoints`），对金属还取决于展宽 `sigma`。逐一增大它们（展宽则减小），直到所关心的量不再变化：能量差和力远早于总能量收敛，应力和磁各向异性的要求比能量更高。剩下的误差中有两种 MDAPY 自己估计：有限截断能带来的 Pulay 应力和网格误差。

## 收敛截断能与网格 { #converging-the-cutoff-and-the-mesh }

每次只增大一个，另一个固定在较高的值，把每个结果与最高值的结果比较：每原子能量、力的最大差别和压强。硅的一个原子偏离格点，使力不为零：

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.visualization import plot

silicon = build_crystal("diamond", 5.431, elements="Si")  # 8 个原子
positions = silicon["positions"].copy()
positions[0] += 0.05  # Å
cell = silicon.with_columns(positions=positions)


def compute(encut, kspacing):
    dft = DFT(encut, kspacing=kspacing, smearing="fixed")
    result = dft.compute(cell, ("energy", "forces", "virial"))
    pressure = -np.trace(result.stress) / 3  # GPa
    return result.energy / len(cell), result.forces, pressure


def errors(results, best):
    return (
        [abs(e - best[0]) * 1000 for e, _, _ in results],  # meV 每原子
        [np.abs(f - best[1]).max() * 1000 for _, f, _ in results],  # meV/Å
        [abs(p - best[2]) for _, _, p in results],  # GPa
    )


cutoffs = [250.0, 300.0, 350.0, 400.0, 450.0, 500.0]
by_cutoff = errors([compute(e, 0.15) for e in cutoffs], compute(800.0, 0.15))
spacings = [0.6, 0.45, 0.3, 0.25, 0.2]
by_mesh = errors([compute(500.0, k) for k in spacings], compute(500.0, 0.1))

with plot.style():
    fig, (left, right) = plot.figure("double", 60, ncols=2, sharey=True)
    for name, values in zip(
        ("energy (meV/atom)", "force (meV/Å)", "pressure (GPa)"), by_cutoff
    ):
        left.semilogy(cutoffs, values, "o-", label=name)
    for values in by_mesh:
        right.semilogy(spacings, values, "o-")
    left.set_xlabel("encut (eV)")
    right.set_xlabel("kspacing (1/Å)")
    right.invert_xaxis()
    left.set_ylabel("Difference from the converged value")
    left.legend()
    plot.save(fig, "images/dft-convergence", formats=("png",))
```

![硅的能量、力和压强随截断能和网格间距的变化](images/dft-convergence.png)

*八原子硅，PseudoDojo 模守恒文件，在 NVIDIA RTX A2000 上。能量要求最高：从 450 eV、间距 0.25 1/Å 起在 1 meV/原子以内；力的最大差别从 350 eV、0.25 1/Å 起在 1 meV/Å 以内；压强从 350 eV、0.3 1/Å 起在 0.1 GPa 以内。*

训练集取的截断能和网格，应使能量误差在约 1 meV/原子以内、力误差在 10 meV/Å 左右；弹性常数和弛豫晶胞需要压强精确到约 0.1 GPa，这需要更高的截断能，或用下面的 Pulay 应力修正。金属比硅需要更密的网格，展宽 `sigma` 越小越密。

### 金属的弹性常数 { #elastic-constants-of-a-metal }

弹性常数要求的网格最密，因为应变会使能带穿过费米能级。fcc 铝在 PBE、400 eV 下的值（GPa）：

| `smearing`, `sigma` (eV) | `kspacing` (1/Å) | 立方晶胞的网格 | C11 | C12 | C44 |
|---|---|---|---|---|---|
| 默认：高斯，0.1 | 0.25 | 7 × 7 × 7 | 51 | 89 | 19 |
| Marzari-Vanderbilt，0.25 | 0.3 | 6 × 6 × 6 | 145 | 45 | −6 |
| Marzari-Vanderbilt，0.25 | 0.1 | 16 × 16 × 16 | 140 | 49 | 29 |
| Marzari-Vanderbilt，0.25 | 0.065 | 24 × 24 × 24 | 120 | 58 | 33 |
| Marzari-Vanderbilt，0.5 | 0.065 | 24 × 24 × 24 | 117 | 60 | 36 |

**默认设置给出的铝是不稳定的**（C11 低于 C12），第二行给出的铝 C44 为负。两者都不是方法的错误：Quantum ESPRESSO 在相同网格上给出相同的常数。金属的 `kspacing` 应按弹性常数而不是能量来收敛。

`kspacing` 对每个晶胞把点数向上取整，因此稍长或稍短的晶胞可能取不同的网格。[弹性常数](../properties/elastic-constants.md)和[准谐](../properties/quasi-harmonic.md)性质在其小应变范围内保持网格不变；自己拟合几个体积时，请给 `kpoints`。

## 力与密度网格 { #forces-and-the-grid-of-the-density }

能量略依赖于原子在密度网格格点之间的位置，力同样带有这一误差。对低 `encut` 下配硬赝势的轻原子，以及外层电子伸入真空的带电分子和离子，它最大。原子上的平均力（在精确的场中为零）能反映它：MDAPY 从力中扣除它并保存在 `last["net_force"]`（eV/Å）中。单个力中剩下的误差可能比它略大，因此当净力相对所需的力并不小时，需要更高的 `encut` 或更密的网格，即 `ecutrho` 高于默认的四倍 `encut`。把原子互相变换的对称性（如二聚体的反演）会在扣除之前就消去净力：这时 `net_force` 为零，不反映误差，而 `symmetry=False` 能反映。

对部分芯电荷很紧凑的模守恒文件（如氧的），低 `encut` 时，取其四倍的密度截断能还会截掉这个芯的一部分：在只有真空的地方它在零附近振荡。PseudoDojo 文件在离核 3 到 8 bohr 处残留的最大值：

| 文件 | `encut` (eV) | `ecutrho` 4 `encut` | 8 `encut` | 12 `encut` |
|---|---|---|---|---|
| O | 544 | 5e-3 e/Å³ | 9e-6 | 6e-9 |
| O | 1088 | 9e-6 | | |
| C | 544 | 2e-7 | | |
| Fe | 1088 | 4e-8 | | |

对含真空的晶胞，带梯度修正时四倍 `encut` 就太粗了。5.5 × 5.7 × 6.5 Å 盒子中的三重态 O₂，PBE、544 eV，列出能量相对 16 倍 `encut` 结果的差，以及沿键的力（16 倍时该力为 −0.7150 eV/Å）：

| `ecutrho` | 能量 (meV) | 力 (eV/Å) | 随在网格上位置的变化 |
|---|---|---|---|
| 4 `encut` | −175 | −0.648 | 3 meV，0.03 eV/Å |
| 6 `encut` | −0.09 | −0.713 | 0.01 meV，4e-4 eV/Å |
| 8 `encut` | −0.15 | −0.721 | 0.02 meV，2e-4 eV/Å |
| 12 `encut` | −0.02 | −0.715 | 4e-3 meV，2e-5 eV/Å |

在低 `encut` 下，含这类原子的分子和表面以及[它们的声子](dfpt.md#molecules-and-surfaces)，`ecutrho` 取 `encut` 的八倍。对带电分子：

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# molecule：周期性晶胞中 O2 的 System
for factor in (4, 8):
    dft = DFT(680.0, ecutrho=factor * 680.0, kpoints=(1, 1, 1), charge=-1.0,
              total_magnetization=3.0, magmoms=[1.5, 1.5], smearing="gaussian")  # fmt: skip
    dft.compute(molecule)
    print(factor, dft.last["net_force"])
```

在 5.8 × 4.8 × 5.0 Å 晶胞中的 O₂⁻，沿分子的净力从四倍 `encut`（680 eV）时的 24 meV/Å 降到八倍时的 0.4 meV/Å。在第一种网格上，力与能量斜率相差达 40 meV/Å，PBE 和 HSE06 都如此；在第二种网格上，或用 1225 eV 的 `encut`（氧的常用值）时，相差小于 0.5 meV/Å。

## Pulay 应力 { #the-pulay-stress }

应变晶胞在给出维里的导数中保持其球内的平面波。固定截断能时，应变 ε 下的晶胞实际包含的是按同样方式应变的截断能对应的平面波：膨胀会放进更多平面波，能量随之下降。因此固定截断能下能量的压强（对同样方式计算的几个体积取 −dE/dV）等于维里压强减去

$$
\frac{2}{3V}\frac{\partial E}{\partial \ln E_\text{cut}},
$$

这就是不完备基组的 Pulay 应力（[Francis and Payne (1990)](../reference/references.md#francis1990)），其中 $V$ 为体积，$E_\text{cut}$ 即 `encut`；它随截断能收敛而消失，而能量随截断能下降，所以不含该项的维里偏低，用这种维里弛豫出的晶胞偏小。给 `basis_correction=True` 时，每次带维里的计算从其密度出发再做两个自洽场，平面波和密度的截断能分别提高和降低 $e^{0.025}$ 倍，两者都用较高者所需的网格，由两者能量之差取导数，再把 $-\frac{2}{3}\,\partial E/\partial \ln E_\text{cut}$ 加到维里的对角元上。它们比第一个场步数少，整个计算耗时为原来的两倍半到三倍。该导数几乎不随结构变化：对一套标注，估计一次后作为数值给出（单位 eV/原子），就不再有额外开销：

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# cell：晶体的 System，沿 a、b、c 周期性

dft = DFT(250.0, basis_correction=True)
dft.compute(cell, ("energy", "forces", "virial"))
derivative = dft.last["basis_derivative"]  # eV 每原子
labels = DFT(250.0, basis_correction=derivative)  # 同样的修正，不再做额外的场
```

`last["basis_correction"]` 保存加上的 (3, 3) 维里，单位 eV。250 eV 下的硅远低于其 PseudoDojo 赝势所需的截断能，Pulay 应力为 0.7 GPa：该截断能下九个体积的能量给出的压强为 2.07 GPa，这些能量与 Quantum ESPRESSO 的相等到 1e-6 eV；不加修正的维里给出 1.34 GPa，加修正后为 2.03 GPa。硅、铝、铜、金刚石和铁中，修正后的压强与能量给出的相差在约 0.1 GPa 以内，600 eV 下的钨（Pulay 应力 16 GPa）在 0.3 GPa 以内；在 k 点少的小晶胞中它的把握较低，因为单个平面波的进出会反映在能量里。力不需要修正：平面波不随原子移动。

## 网格误差 { #the-error-of-the-mesh }

自洽场的能量依赖其波矢网格，对金属尤其是通过带自由能。`mesh_error` 在该场的势下计算：把网格沿每个倒格矢加密 `fold` 倍时，能量改变多少。做法是在两个网格上各做一次能带计算，遍历晶体对称性剩下的波矢。耗时相当于较密网格上场的几步。

它支持除 HSE06 外的所有泛函、各种赝势、自旋、自旋轨道耦合、DFT+U 和偶极修正，不支持固定总磁矩、约束磁矩或激发态。

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell

aluminium = primitive_cell(build_crystal("fcc", 4.05, elements="Al"))
dft = DFT(544.0, kpoints=(8, 8, 8), smearing="gaussian", sigma=0.2)
structure = electronic_structure(aluminium, dft)
error = structure.mesh_error()  # 16 × 16 × 16 的网格对照 8 的网格
error.correction  # -0.009524 eV/atom
```

| 属性 | 类型 | 含义 |
|---|---|---|
| `correction` | float64 | 为得到 `denser` 网格的结果而应加到场能量上的值，eV/原子 |
| `mesh` | (3,) int32 | 场的网格沿各倒格矢的波矢数 |
| `denser` | (3,) int32 | 较密网格的波矢数 |

!!! warning "势保持固定"
    较密网格上场的密度是另一个密度，它给能量带来的、关于密度变化二阶的那部分不在修正中。铝中它最多 0.02 meV/原子。在粗网格的磁体中它可以和修正本身一样大：超软赝势的铁在 544 eV 下

    | 网格 | 修正 | 两次自洽场 |
    |---|---|---|
    | 4 到 8 | 57.9 meV/atom | 40.3 meV/atom |
    | 8 到 16 | −42.8 meV/atom | −43.8 meV/atom |

    当它要紧时，在较密网格上做自洽场：这就是检验办法，开销是 `mesh_error` 的两到五倍。

`uncertainty`、`corrections` 和 `ranks` 描述的是 2.4 之前 `mesh_error` 使用的能带模型，它们已弃用，将在 2.6 中移除。

### 定义 { #definition }

`mesh_error` 的修正是 $F(m D) - F(D)$，即带自由能

$$
F(X) = \frac{2}{S} \sum_{s,\,\mathbf k \in X} w_{\mathbf k} \sum_n f_{n s}(\mathbf k)\,
\varepsilon_{n s}(\mathbf k) - TS
$$

在较密网格 $mD$ 与场的网格 $D$ 上的差，每原子；两者各自填充到自己的费米能级，能带 $\varepsilon$ 在场的势下求解，每个波矢用自己的平面波。无自旋时 $S$ 为 1，有自旋时为 2；旋量能带容纳一个电子。势固定时，总能量的变化在密度变化的一阶上就是 $F$ 的变化。对[电子温度泛函](functionals.md#free-energies-for-hot-electrons)同样成立，因为两个网格处于同一温度。从 3 eV 起 $F$ 包含[能带之上的电子](hot-electrons.md#electrons-above-the-bands)的自由气体，场的能量也是如此。

<!-- translated from 0e7ba9676d8d -->
