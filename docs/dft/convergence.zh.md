# 截断能、k 点及其误差

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

[DFT](dft.md) 结果的数值精度取决于平面波的截断能（`encut`）、k 点网格（`kspacing` 或 `kpoints`），对金属还取决于展宽的大小（`sigma`）。检查精度的方法是提高截断能、加密网格或减小展宽，直到你需要的量不再变化。要做到什么程度，取决于是什么量。能量差和力远比总能量收敛得早，而应力和磁各向异性的要求比能量更高。

剩余的误差中，有两项 MDAPY 可以自己估算：截断能有限引起的 [Pulay 应力](#the-pulay-stress)，以及[网格的误差](#the-error-of-the-mesh)。

## 收敛截断能和网格 { #converging-the-cutoff-and-the-mesh }

每次只改变截断能或网格中的一个，另一个保持在较高的值。把每个结果与最高设置的结果比较：每原子能量、力的最大差别和压强。下面的例子对硅做这样的测试，其中一个原子偏离了平衡位置，使力不为零：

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

*八个硅原子的能量、力和压强的误差，左图随截断能变化，右图随 k 点间距变化。计算使用 PseudoDojo 的模守恒赝势，在 NVIDIA RTX A2000 上完成。能量的要求最高：从 450 eV 和间距 0.25 1/Å 起，误差在 1 meV/原子以内。力从 350 eV 和 0.25 1/Å 起误差在 1 meV/Å 以内，压强从 350 eV 和 0.3 1/Å 起误差在 0.1 GPa 以内。*

计算训练集时，选择的截断能和网格应使能量误差在 1 meV/原子左右以内，力的误差在 10 meV/Å 左右以内。弹性常数和晶胞弛豫要求压强误差在 0.1 GPa 左右以内，这需要更高的截断能，或者对 [Pulay 应力](#the-pulay-stress)做修正。金属需要比硅更密的网格，而且展宽 `sigma` 越小，网格必须越密。

### 金属的弹性常数 { #elastic-constants-of-a-metal }

金属的弹性常数对网格的要求最高，因为应变会使能带越过费米能级。下表以 fcc 铝为例，使用 PBE 和 400 eV，弹性常数的单位是 GPa：

| `smearing`、`sigma` (eV) | `kspacing` (1/Å) | 立方晶胞的网格 | C11 | C12 | C44 |
|---|---|---|---|---|---|
| 默认设置：高斯展宽，0.1 | 0.25 | 7 × 7 × 7 | 51 | 89 | 19 |
| Marzari-Vanderbilt，0.25 | 0.3 | 6 × 6 × 6 | 145 | 45 | −6 |
| Marzari-Vanderbilt，0.25 | 0.1 | 16 × 16 × 16 | 140 | 49 | 29 |
| Marzari-Vanderbilt，0.25 | 0.065 | 24 × 24 × 24 | 120 | 58 | 33 |
| Marzari-Vanderbilt，0.5 | 0.065 | 24 × 24 × 24 | 117 | 60 | 36 |

**用默认设置计算，铝在力学上是不稳定的**，因为 C11 小于 C12。第二行同样不稳定，C44 为负。这不是方法的问题：在相同的网格上，Quantum ESPRESSO 得到相同的弹性常数。所以应当针对弹性常数本身来收敛 `kspacing`，而不是针对能量。

比较不同大小的晶胞时，还要注意一点。`kspacing` 对每个晶胞都把 k 点数向上取整，因此稍长或稍短的晶胞可能得到另一个网格。[弹性常数](../properties/elastic-constants.md)和[准谐近似](../properties/quasi-harmonic.md)的计算会在各个小应变之间保持网格不变。如果你自己用几个体积的能量做拟合，就改用 `kpoints`。

## 力与密度网格 { #forces-and-the-grid-of-the-density }

密度存储在网格上，能量会略微受到原子相对于格点位置的影响，力也带有同样的误差。`encut` 较低而赝势较硬的轻原子，这个误差最大；带电的分子和离子也是如此，因为它们的外层电子延伸到真空中。

所有原子受力的平均值能反映误差的大小，因为在精确的计算中它应当为零。MDAPY 从力中减去这个平均值，并把它存入 `last["net_force"]`（eV/Å）。单个原子的力上剩下的误差可能比它稍大。如果与你需要的精度相比，这个平均力不够小，就提高 `encut`，或者把 `ecutrho` 设得高于默认值，使网格更密。默认值是 `encut` 的四倍，使用超软或 PAW 赝势时为八倍。

如果对称操作把原子相互对应起来，例如双原子分子的反演，平均力在测量之前就已经抵消。这时 `net_force` 为零，不能说明误差的大小。设置 `symmetry=False` 才能看到。

使用更密的网格还有另一个原因。有些模守恒赝势（例如氧的）带有很集中的部分芯电荷。`encut` 较低时，如果密度截断能只有 `encut` 的四倍，芯电荷的高频部分就会被截掉，在本应是真空的地方，密度会在零附近振荡。下表是 PseudoDojo 的几个赝势在距原子核 3 到 8 bohr 之间残留的最大值：

| 文件 | `encut` (eV) | `ecutrho` 4 `encut` | 8 `encut` | 12 `encut` |
|---|---|---|---|---|
| O | 544 | 5e-3 e/Å³ | 9e-6 | 6e-9 |
| O | 1088 | 9e-6 | | |
| C | 544 | 2e-7 | | |
| Fe | 1088 | 4e-8 | | |

对 PBE 这样的梯度修正泛函来说，如果晶胞中有真空，这时四倍 `encut` 就太粗了。下表以 5.5 × 5.7 × 6.5 Å 盒子中的三重态 O₂ 为例，使用 PBE 和 544 eV。能量以 16 倍 `encut` 时的值为零点。力是沿键方向的分量，在 16 倍 `encut` 时为 −0.7150 eV/Å：

| `ecutrho` | 能量 (meV) | 力 (eV/Å) | 分子在网格上移动时的变化 |
|---|---|---|---|
| 4 `encut` | −175 | −0.648 | 3 meV，0.03 eV/Å |
| 6 `encut` | −0.09 | −0.713 | 0.01 meV，4e-4 eV/Å |
| 8 `encut` | −0.15 | −0.721 | 0.02 meV，2e-4 eV/Å |
| 12 `encut` | −0.02 | −0.715 | 4e-3 meV，2e-5 eV/Å |

因此，如果分子或表面含有这类原子而 `encut` 又较低，就把 `ecutrho` 设为 `encut` 的八倍，计算[它们的声子](dfpt.md#molecules-and-surfaces)时也是如此。对带电分子，请比较两种设置下的平均力：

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

这个例子把 O₂⁻ 固定在四重态。它的基态是二重态，要计算基态就设置 `total_magnetization=1.0`。

对 5.8 × 4.8 × 5.0 Å 晶胞中的 O₂⁻，密度截断能为四倍 `encut`（680 eV）时，沿分子方向的平均力为 24 meV/Å，八倍时降到 0.4 meV/Å。我们还把力与能量的斜率做了比较。在第一种网格上，力的误差最大达到 40 meV/Å，PBE 和 HSE06 都是如此。在第二种网格上，或者把 `encut` 提高到氧常用的 1225 eV，误差不到 0.5 meV/Å。

## Pulay 应力 { #the-pulay-stress }

如果截断能没有收敛，由维里得到的压强与由能量对体积的斜率得到的压强就不相同，原因在于平面波的数量。维里是固定这组平面波时能量的导数。而如果用同样的截断能计算一个更大的晶胞，截断能以下就能容纳更多平面波，能量会因此再低一点。所以，由固定截断能的能量得到的压强 −dE/dV，等于维里的压强减去

$$
\frac{2}{3V}\frac{\partial E}{\partial \ln E_\text{cut}},
$$

其中 $V$ 是体积，$E_\text{cut}$ 是截断能 `encut`。这一项就是基组不完备引起的 Pulay 应力（[Francis 和 Payne (1990)](../reference/references.md#francis1990)），截断能收敛时消失。能量随截断能升高而降低，所以未修正的压强偏低，用它弛豫得到的晶胞偏小。

设置 `basis_correction=True` 可以修正这一项。每次计算维里时，MDAPY 会从已得到的密度出发再做两次自洽计算，平面波和密度的截断能一次同时乘以、一次同时除以 $e^{0.025}$，两次都使用较高截断能所需的网格。由两次能量之差得到这个导数后，MDAPY 把 $-\frac{2}{3}\,\partial E/\partial \ln E_\text{cut}$ 加到维里的对角元上。这两次额外计算的步数比第一次少，但总时间仍是原来的两倍半到三倍。

这个导数受结构的影响很小。计算一批标签时，只需估算一次，然后以数值形式传入，单位 eV/原子，这样不增加任何开销：

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# cell：晶体的 System，沿 a、b、c 都是周期性的

dft = DFT(250.0, basis_correction=True)
dft.compute(cell, ("energy", "forces", "virial"))
derivative = dft.last["basis_derivative"]  # eV 每原子
labels = DFT(250.0, basis_correction=derivative)  # 同样的修正，不再做额外的自洽计算
```

`last["basis_correction"]` 是加上去的 (3, 3) 维里，单位 eV。

以 250 eV 的硅为例。这个截断能远低于硅的 PseudoDojo 赝势所需的值，Pulay 应力为 0.7 GPa。由这个截断能下九个体积的能量（与 Quantum ESPRESSO 相差不超过 1e-6 eV）得到的压强是 2.07 GPa。由维里得到的压强，未修正时为 1.34 GPa，修正后为 2.03 GPa。

对硅、铝、铜、金刚石和铁，修正后的压强与由能量得到的压强相差约 0.1 GPa 以内。对 600 eV 的钨，Pulay 应力为 16 GPa，两者相差 0.3 GPa 以内。如果晶胞小而 k 点少，修正就不那么可靠，因为这时能量会随个别平面波进出基组而跳动。力不需要修正，因为平面波不随原子移动。

## 网格的误差 { #the-error-of-the-mesh }

`mesh_error` 估算换用更密的 k 点网格后能量会改变多少，不需要再做一次自洽计算。金属的网格误差大部分来自能带自由能，即对占据能带（计入展宽）的求和。`mesh_error` 在已完成计算的势中计算这一项，一次用原来的网格，一次用沿每个倒格矢加密 `fold` 倍的网格。它只求解对称性约化后剩下的波矢，所需时间大约相当于密网格上自洽计算的几步。

除 HSE06 外，它适用于所有泛函，也适用于各种赝势、自旋、自旋轨道耦合、DFT+U 和偶极修正。它不适用于固定总磁矩、约束磁矩和激发态。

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
| `correction` | float64 | 把它加到计算的能量上，就得到 `denser` 网格上的能量，单位 eV/原子 |
| `mesh` | (3,) int32 | 原来的计算沿每个倒格矢的 k 点数 |
| `denser` | (3,) int32 | 更密的网格沿每个倒格矢的 k 点数 |

!!! warning "势保持不变"
    换用更密的网格时，密度其实也会改变。由此引起的能量变化是密度变化的二阶小量，修正中不包含这一部分。对铝来说，这部分最多 0.02 meV/原子。对粗网格上的磁性材料，它可能与修正本身一样大。下面以 544 eV、使用超软赝势的铁为例，与两次自洽计算之差比较：

    | 网格 | `mesh_error` | 两次计算 |
    |---|---|---|
    | 4 到 8 | 57.9 meV/原子 | 40.3 meV/原子 |
    | 8 到 16 | −42.8 meV/原子 | −43.8 meV/原子 |

    如果这一差别对你很重要，就在更密的网格上做自洽计算。这才是真正的检验，耗时是 `mesh_error` 的两到五倍。

属性 `uncertainty`、`corrections` 和 `ranks` 已弃用，将在 2.6 中移除。它们描述的是 2.4 之前 `mesh_error` 使用的能带模型。

### 定义 { #definition }

`mesh_error` 的修正是 $F(m D) - F(D)$，即每个原子的能带自由能

$$
F(X) = \frac{2}{S} \sum_{s,\,\mathbf k \in X} w_{\mathbf k} \sum_n f_{n s}(\mathbf k)\,
\varepsilon_{n s}(\mathbf k) - TS
$$

在两个网格上的差，其中 $D$ 是原来计算的网格，$mD$ 是更密的网格。能带 $\varepsilon$ 在原来计算的势中求得，每个波矢使用自己的平面波，每个网格按自己的费米能级填充。$S$ 在不考虑自旋时为 1，考虑自旋时为 2；旋量的一条能带容纳一个电子。在密度变化的一阶近似下，总能量的变化等于 $F$ 的变化。使用依赖[电子温度](functionals.md#free-energies-for-hot-electrons)的泛函时，这一点仍然成立，因为两个网格的温度相同。电子温度达到 3 eV 后，$F$ 还包含[能带以上电子](hot-electrons.md#electrons-above-the-bands)的自由电子气部分，与原来计算的能量一致。

<!-- translated from 32fc03648e69 -->
