# EAM

```python
from mdapy.calculators import EAM

# 或从文件读取：EAM("CuNi.eam.alloy")、EAM("CuZr.eam.fs")、EAM("Cu_u3.eam")
potential = EAM.zhou(["Cu", "Ni"])
potential.elements, potential.cutoff
potential.write("CuNi.eam.alloy")
```

由该势函数得到的 fcc 铜和镍每原子能量随晶格参数的变化：

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.visualization import plot

lattice = np.linspace(3.2, 4.4, 61)
with plot.style():
    fig, ax = plot.figure("single")
    for element in potential.elements:
        cells = [build_crystal("fcc", a, elements=element) for a in lattice]
        energy = [potential.compute(cell, ("energy",)).energy / 4 for cell in cells]
        ax.plot(lattice, energy, label=element)
    ax.set_xlabel("Lattice parameter (Å)")
    ax.set_ylabel("Energy (eV/atom)")
    ax.legend()
    plot.save(fig, "images/eam", formats=("png",))
```

![铜和镍的结合能曲线](images/eam.png)

*极小值对应该势函数的晶格参数和内聚能，接近实测值 3.615 Å 和 3.52 Å；极小值处的曲率给出体模量。*

`EAM(path)` 读取 LAMMPS 的 `eam/alloy`（setfl）或 `eam/fs`（Finnis–Sinclair）格式的嵌入原子法势函数，或 `pair_style eam` 的 funcfl 文件，并计算全部性质。两种 setfl 格式的行结构相同，但 `eam/fs` 文件包含更多数值，可据此区分：见 [Finnis–Sinclair 势](#finnissinclair-potentials)。funcfl 文件在 setfl 文件写元素名的位置是数字：见 [Funcfl 文件](#funcfl-files)。`EAM(path, *, device="cpu", precision=None)` 在 CPU 上计算，或在 `device="cuda"` 时在 NVIDIA GPU 上以混合精度或双精度计算：见[在 GPU 上](../gpu.md)。

| 属性 | 类型 | 含义 |
|---|---|---|
| `path` | str、str 元组或 `None` | 势函数文件、funcfl 文件；对构建出的势函数为 `None` |
| `elements` | str 元组或 `None` | 势函数的元素，按文件中的顺序；平均原子势为 `None` |
| `masses` | (n,) float64 | 各元素的质量（amu）；平均原子势为平均原子的质量 |
| `cutoff` | float64 | 截断半径，单位 Å |
| `device`、`precision` | str | 计算位置和精度，`"cpu"` 和 `"double"`，或 `"cuda"` 和 `"mixed"` 或 `"double"` |

| 方法 | 返回值 |
|---|---|
| `compute(system, properties, *, neighbors=None, progress=None, cancel=None)` | 同所有计算器，并支持[并行](../../structures/parallelism.md#progress-and-cancellation)中的 `progress=` 和 `cancel=` |
| `write(path)` | 把势函数写成 `eam/alloy` 文件，Finnis–Sinclair 势则写成 `eam/fs` 文件；LAMMPS 能读取它，重新读入得到相同的表 |
| `EAM.zhou(elements, *, nr=2000, nrho=2000, device="cpu", precision=None)` | 这些元素的 Zhou、Johnson 和 Wadley 势函数 |
| `average(fractions)` | 由这些元素组成的合金的平均原子势，要求势函数为 `eam/alloy` 形式，在与本势函数相同的设备上计算；见[平均原子](#average-atom) |

原子需要有 `element` 列；出现势函数中没有的元素时抛出 `InvalidParameter`，格式错误的文件抛出 [`FileFormatError`](../../reference/api/utilities.md#mdapy.errors.FileFormatError)，并指明出错的行。文件中可以有不是元素的物种名，例如平均原子的 `A`；写出势函数时会保留它们，但体系中没有原子属于这类物种。

原子 $i$ 的能量为

$$
E_i = F_{s_i}\Big(\sum_j \rho_{s_j s_i}(r_{ij})\Big) + \frac{1}{2}\sum_j \phi_{s_i s_j}(r_{ij}),
$$

其中求和遍历截断半径内原子 $i$ 的近邻 $j$，距离为 $r_{ij}$；$F$ 为嵌入能，$\rho_{ab}$ 是物种 $a$ 的原子给物种 $b$ 的原子的电子密度，$\phi$ 是两个原子的物种 $s_i$ 和 $s_j$ 的对势；这些函数按 LAMMPS `pair_style eam/alloy` 和 `eam/fs` 的方式由文件中的表插值得到。在 `eam/alloy` 中密度只取决于给出它的物种，$\rho_{ab} = \rho_a$。每对原子的维里由两个原子平分，与 LAMMPS 的分配方式相同。对 [Green–Kubo](../../properties/green-kubo.md) 和 [HNEMD](../../properties/hnemd.md) 热导率的热流，每个原子的维里改用其他原子能量对其位置的导数所给出的维里（[Fan et al. (2015)](../../reference/references.md#fan2015)）：把对力平分得不到 EAM 的热流，会使铜的热导率偏高约十分之一；两者之和相同。

!!! quote "请引用"
    [Daw and Baskes (1984)](../../reference/references.md#daw1984)，以及所用势函数的论文。

## Zhou、Johnson 和 Wadley 的势函数 { #potentials-of-zhou-johnson-and-wadley }

<!-- skip-test -->
```python
potential = EAM.zhou(["Cu", "Ni", "Al"])
potential.write("CuNiAl.eam.alloy")
```

`EAM.zhou` 为 Cu、Ag、Au、Ni、Pd、Pt、Al、Pb、Fe、Mo、Ta、W、Mg、Co、Ti、Zr 和 Cr 中的任意元素构建势函数，所用的表与 LAMMPS 的数据库工具（`tools/eam_database`）写出的相同：参数来自 [Zhou et al. (2004)](../../reference/references.md#zhou2004)，Cr 的参数来自 [Lin et al. (2008)](../../reference/references.md#lin2008)，两种元素之间的对势按他们的混合规则得到，

$$
\phi_{ab}(r) = \frac{1}{2}\left(\frac{\rho_b(r)}{\rho_a(r)}\phi_{aa}(r)
+ \frac{\rho_a(r)}{\rho_b(r)}\phi_{bb}(r)\right).
$$

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `elements` | str 序列 | | | 元素，按文件中的顺序 |
| `nr` | int32 | 2000 | | 距离表的点数，直到截断半径：即最大的 fcc 晶格常数 $\sqrt 2\, r_e$ 的 $\sqrt{10}/2$ 倍，其中 $r_e$ 是 Zhou 参数中某元素的最近邻距离 |
| `nrho` | int32 | 2000 | | 嵌入能表在密度上的点数 |
| `device`、`precision` | str | `"cpu"`、`None` | | 同 `EAM` |

参数是对纯金属拟合的；元素间的对势来自上面的规则，而不是对合金的拟合。合金的形成能甚至可能连符号都是错的：Al<sub>3</sub>Zr（L1<sub>2</sub>）算出为每原子 +0.09 eV，而用密度泛函理论数据训练的 MIRAP 模型给出 −0.47。用于合金之前请先检验。元素未知或重复时抛出 `InvalidParameter`。

!!! warning "截断半径落在一个近邻壳层上"
    截断半径为 fcc 晶格常数的 $\sqrt{10}/2$ 倍，正是 fcc 中第五近邻的距离。在单一元素的弛豫 fcc 晶体中，第五近邻位于截断半径之外不到 $10^{-4}$ Å 处，约 $10^{-5}$ 以上的应变就会使其中一些进入截断范围：应力发生跳变，由小应变得到的量取决于应变的大小。用 [`elastic_constants`](../../properties/elastic-constants.md) 计算弛豫铜的弹性常数 $C_{11}$，默认 `strain=1e-3` 时为 168.6 GPa，取 1e-4 时为 158.8 GPa，取 1e-6 时为 169.7 GPa，后者使第五近邻保持原状。用相同表的 LAMMPS 结果也一样。在截断处光滑地趋于零的势函数（例如 [NEP](nep.md)）没有这个问题。

!!! quote "请引用"
    [Zhou et al. (2004)](../../reference/references.md#zhou2004)；含 Cr 时还需引用 [Lin et al. (2008)](../../reference/references.md#lin2008)。

## Finnis–Sinclair 势 { #finnissinclair-potentials }

<!-- skip-test -->
```python
potential = EAM("CuZr_mm.eam.fs")  # 在 LAMMPS 中是 pair_style eam/fs
potential.write("CuZr.eam.fs")
```

在 `eam/fs` 文件中，每种元素给每种元素各自的密度，$\rho_{ab} \ne \rho_{ac}$，例如 Mendelev、Ackland 及合作者为 Cu–Zr、Al–Fe 和 Fe–P 等合金建立的势函数。每种元素的嵌入能之后是它按元素顺序给各元素的密度；对势部分与 `eam/alloy` 相同。能量、力和维里与 LAMMPS `pair_style eam/fs` 一致，`write` 以同样的格式写回文件。只含一种元素的文件，或各元素给所有元素相同密度的文件，是以另一种格式写出的 `eam/alloy` 势函数，会按后者读取。

!!! quote "请引用"
    [Finnis and Sinclair (1984)](../../reference/references.md#finnis1984)，以及所用势函数的论文。

## Funcfl 文件 { #funcfl-files }

<!-- skip-test -->
```python
copper = EAM("Cu_u3.eam")  # pair_style eam，pair_coeff 1 1 Cu_u3.eam
alloy = EAM(["Cu_u3.eam", "Ni_u3.eam"])  # pair_coeff 1 1 Cu_u3.eam、2 2 Ni_u3.eam
alloy.write("CuNi_u3.eam.alloy")
```

LAMMPS `pair_style eam` 的 funcfl 文件（DYNAMO 的格式）只含一种元素：一行注释，原子序数、质量、晶格常数和晶格类型，网格，然后是嵌入能 $F(\rho)$、有效电荷 $Z(r)$ 和电子密度 $\rho(r)$；[Foiles et al. (1986)](../../reference/references.md#foiles1986) 的势函数（例如 `Cu_u3.eam`）就是这种文件。`EAM` 接受一个文件，或几个不同元素的文件，并按 LAMMPS 的方式建表：每个函数用四点 Lagrange 多项式插值到由各文件中最大步长和范围确定的网格上，截断半径取其中最大者，两种元素的对势由它们的电荷得到，

$$
\phi_{ab}(r) = \frac{27.2 \times 0.529\; Z_a(r)\, Z_b(r)}{r},
$$

其中每 hartree 取 27.2 eV，每 bohr 取 0.529 Å。能量、力和维里与 LAMMPS `pair_style eam` 按类型顺序给出这些文件时一致，在嵌入能表范围之外也一致（LAMMPS 从表末端之后一个步长处起做线性外推）。`write` 把这些表写成 `eam/alloy` 文件，在嵌入能表末端以内 LAMMPS 计算结果相同。元素重复，或 funcfl 文件与 setfl 文件混用时抛出 `InvalidParameter`。

!!! quote "请引用"
    [Daw and Baskes (1984)](../../reference/references.md#daw1984)，以及所用势函数的论文，例如 [Foiles et al. (1986)](../../reference/references.md#foiles1986)。

## 平均原子 { #average-atom }

<!-- skip-test -->
```python
average = potential.average({"Cu": 0.4, "Ni": 0.4, "Al": 0.2})
average.compute(system)  # 每个原子都是平均原子
average.write("CuNiAl.average.eam.alloy")  # Cu、Ni、Al 和平均原子 A
```

`average(fractions)` 返回 [Varvenne et al. (2016)](../../reference/references.md#varvenne2016) 的随机合金平均原子势。它要求 `eam/alloy` 形式的势函数，即原子给出的密度只取决于它自身的元素：从 `eam/alloy` 文件读入的势函数、由 funcfl 文件混合成的合金、`EAM.zhou`，或各元素给所有元素相同密度的 `eam/fs` 文件。各元素给每种元素各自密度的 Finnis–Sinclair 势会抛出 `InvalidParameter`：平均原子对它给出密度的每种元素都需要一个单独的密度。

设 $c_a$ 为元素 $a$ 的比例，平均原子 $A$ 的嵌入能为 $F_A$，它给出的密度为 $\rho_A$，它与元素 $b$ 的原子间对势为 $\phi_{Ab}$，与另一个平均原子间对势为 $\phi_{AA}$：

$$
F_A = \sum_a c_a F_a, \qquad \rho_A = \sum_a c_a \rho_a, \qquad
\phi_{Ab} = \sum_a c_a \phi_{ab}, \qquad
\phi_{AA} = \sum_{a,b} c_a c_b \phi_{ab},
$$

求和遍历势函数中的元素，$F_a$、$\rho_a$ 和 $\phi_{ab}$ 是这些元素的函数。

`fractions` 是从元素到比例的映射，或按 `elements` 顺序给出的比例；未给出的元素比例为零，比例之和为 1。在 MDAPY 中，体系中的每个原子不论元素都是平均原子。写出的文件包含势函数的各元素，并在最后包含名为 `A` 的平均原子，使 LAMMPS 能把它们混用，例如用 `pair_coeff * * CuNiAl.average.eam.alloy A Cu` 表示平均合金中的 Cu 溶质。比例无效时抛出 `InvalidParameter`。

!!! quote "请引用"
    [Varvenne et al. (2016)](../../reference/references.md#varvenne2016)，以及被平均的势函数的论文。

<!-- translated from 5b9785109943 -->
