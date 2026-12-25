# EAM

嵌入原子法（embedded atom method，EAM）是用于金属和合金的势函数，计算很快。`EAM(path)` 读取 LAMMPS 的势函数文件；`EAM.zhou` 不需要文件，就能构建 17 种金属及其合金的势函数：

```python
from mdapy.calculators import EAM

# 或从文件读取：EAM("CuNi.eam.alloy")、EAM("CuZr.eam.fs")、EAM("Cu_u3.eam")
potential = EAM.zhou(["Cu", "Ni"])
potential.elements, potential.cutoff
potential.write("CuNi.eam.alloy")
```

下面的例子改变晶格常数，计算 fcc 铜和镍的能量：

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

![铜和镍的能量随晶格常数的变化](images/eam.png)

*用 Zhou et al. 的势函数计算的 fcc 铜和镍，每个原子的能量随晶格常数的变化。*

每条曲线的极小值，对应这个势函数的晶格常数和内聚能。晶格常数与测量值接近，铜的测量值是 3.615 Å，镍是 3.52 Å。极小值处的曲率决定体模量。

## 文件和参数 { #files-and-parameters }

`EAM(path, *, device="cpu", precision=None)` 根据文件的内容识别格式：

- **`eam/alloy`** 文件（setfl），以及 [Finnis–Sinclair 势](#finnissinclair-potentials)的 **`eam/fs`** 文件。两者每行的形式相同，但 `eam/fs` 文件中的数更多。
- `pair_style eam` 的 **funcfl** 文件，每个文件只有一种元素。另外两种格式写元素名的地方，它写的是数字。计算合金时，可以传入几个这样的文件（见 [Funcfl 文件](#funcfl-files)）。

设 `device="cuda"` 后，势函数在 [GPU](../gpu.md) 上计算，默认用 `"mixed"` 精度，也可以用 `"double"`。

| 属性 | 类型 | 含义 |
|---|---|---|
| `path` | str、str 元组或 `None` | 势函数文件；用几个 funcfl 文件时是一个元组；不是从文件读取的势函数为 `None` |
| `elements` | str 元组或 `None` | 势函数的元素，按文件中的顺序；平均原子势为 `None` |
| `masses` | (n,) float64 | 各元素的质量（amu）；平均原子势则是平均原子的质量 |
| `cutoff` | float64 | 截断半径（Å） |
| `device`、`precision` | str | 在哪里计算，用什么精度：`"cpu"` 和 `"double"`，或者 `"cuda"` 和 `"mixed"` 或 `"double"` |

| 方法 | 返回值 |
|---|---|
| `compute(system, properties, *, neighbors=None, progress=None, cancel=None)` | 与[其他计算器](calculators.md#results)相同的结果。`progress` 和 `cancel` 的用法见[并行](../../structures/parallelism.md#progress-and-cancellation) |
| `write(path)` | 把势函数写成 `eam/alloy` 文件，Finnis–Sinclair 势则写成 `eam/fs` 文件。LAMMPS 能读取这个文件，用 `EAM` 重新读入，得到的表也相同 |
| `EAM.zhou(elements, *, nr=2000, nrho=2000, device="cpu", precision=None)` | 这些元素的 [Zhou、Johnson 和 Wadley 势函数](#potentials-of-zhou-johnson-and-wadley) |
| `average(fractions)` | 合金的[平均原子势](#average-atom)，在同一设备上计算。原来的势函数要是 `eam/alloy` 形式 |

文件中的物种也可以不是元素，例如平均原子的 `A`。写出势函数时会保留它们，但体系中的原子不能属于这样的物种。

## 能量 { #the-energy }

原子 $i$ 的能量为

$$
E_i = F_{s_i}\Big(\sum_j \rho_{s_j s_i}(r_{ij})\Big) + \frac{1}{2}\sum_j \phi_{s_i s_j}(r_{ij}),
$$

两个求和都包括截断半径以内的所有近邻 $j$，距离为 $r_{ij}$，$s_i$ 是原子 $i$ 的物种。函数 $\rho_{ab}$ 是物种 $a$ 的原子在物种 $b$ 的原子处贡献的电子密度。嵌入能 $F$ 是一个原子处在近邻总密度中的能量，$\phi$ 是两个物种之间的对势。在 `eam/alloy` 中，密度只取决于贡献它的物种，所以 $\rho_{ab} = \rho_a$。所有函数都由文件中的表插值得到，方法与 LAMMPS 的 `pair_style eam/alloy` 和 `eam/fs` 相同。

**原子的维里。** 每个原子对的维里平分给两个原子，与 LAMMPS 相同。但是 [Green–Kubo](../../properties/green-kubo.md) 和 [HNEMD](../../properties/hnemd.md) 的热流不能用这样的维里计算，否则铜的热导率会偏高约十分之一。所以计算热流时，MDAPY 改用另一种维里：每个原子的维里，由其他原子的能量对它的位置的导数得到（[Fan et al. (2015)](../../reference/references.md#fan2015)）。两种情况下总维里相同。

!!! quote "请引用"
    [Daw and Baskes (1984)](../../reference/references.md#daw1984)，以及所用势函数的论文。

## Zhou、Johnson 和 Wadley 的势函数 { #potentials-of-zhou-johnson-and-wadley }

<!-- skip-test -->
```python
potential = EAM.zhou(["Cu", "Ni", "Al"])
potential.write("CuNiAl.eam.alloy")
```

`EAM.zhou` 可以为 Cu、Ag、Au、Ni、Pd、Pt、Al、Pb、Fe、Mo、Ta、W、Mg、Co、Ti、Zr 和 Cr 的任意组合构建势函数。所用的表与 LAMMPS 的工具 `tools/eam_database` 写出的相同。参数来自 [Zhou et al. (2004)](../../reference/references.md#zhou2004)，其中 Cr 的参数来自 [Lin et al. (2008)](../../reference/references.md#lin2008)。两种不同元素之间的对势，由纯元素的对势按下面的规则得到：

$$
\phi_{ab}(r) = \frac{1}{2}\left(\frac{\rho_b(r)}{\rho_a(r)}\phi_{aa}(r)
+ \frac{\rho_a(r)}{\rho_b(r)}\phi_{bb}(r)\right).
$$

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `elements` | str 序列 | | | 元素，势函数中的元素按这个顺序排列 |
| `nr` | int32 | 2000 | | 以距离为自变量的表有多少个点。这些表到截断半径为止，截断半径是最大的 fcc 晶格常数 $\sqrt 2\, r_e$ 的 $\sqrt{10}/2$ 倍，其中 $r_e$ 是 Zhou 的参数中某种元素的最近邻距离 |
| `nrho` | int32 | 2000 | | 以密度为自变量的嵌入能表有多少个点 |
| `device`、`precision` | str | `"cpu"`、`None` | | 同 `EAM` |

!!! warning "用于合金之前要先检验"
    这些参数只对纯金属拟合过，不同元素之间的对势来自上面的规则，不是对合金拟合得到的。所以合金的形成能可能是错的，甚至符号都不对。例如 Al<sub>3</sub>Zr（L1<sub>2</sub>），用这个势函数计算是每个原子 +0.09 eV，而用密度泛函理论数据训练的 MIRAP 模型得到 −0.47 eV。

!!! warning "截断半径正好落在一个近邻壳层上"
    截断半径是 fcc 晶格常数的 $\sqrt{10}/2$ 倍，这也是 fcc 中第五近邻的距离。在弛豫后的单质 fcc 晶体中，这些近邻在截断半径之外不到 $10^{-4}$ Å 的地方，约 $10^{-5}$ 以上的应变就会让其中一些进入截断半径以内。这时应力会跳变，所以由小应变得到的结果与应变的大小有关。

    例如，用 [`elastic_constants`](../../properties/elastic-constants.md) 计算弛豫后的铜，弹性常数 $C_{11}$ 在默认的 `strain=1e-3` 下是 168.6 GPa，应变为 1e-4 时却是 158.8 GPa。应变为 1e-6 时是 169.7 GPa，因为这时第五近邻仍在截断半径之外。LAMMPS 用同样的表，也是这样。在截断半径处平滑地趋于零的势函数没有这个问题，例如 [NEP](nep.md)。

!!! quote "请引用"
    [Zhou et al. (2004)](../../reference/references.md#zhou2004)；含 Cr 时还要引用 [Lin et al. (2008)](../../reference/references.md#lin2008)。

## Finnis–Sinclair 势 { #finnissinclair-potentials }

<!-- skip-test -->
```python
potential = EAM("CuZr_mm.eam.fs")  # 在 LAMMPS 中是 pair_style eam/fs
potential.write("CuZr.eam.fs")
```

在 Finnis–Sinclair 势中，一个原子贡献的密度，还与接受密度的原子是哪种元素有关，所以 $\rho_{ab} \ne \rho_{ac}$。Mendelev、Ackland 及其合作者为 Cu–Zr、Al–Fe 和 Fe–P 等合金建立的许多势函数都是这种形式。它们以 `eam/fs` 文件发布，MDAPY 算出的能量、力和维里与 LAMMPS 的 `pair_style eam/fs` 相同。`write` 会保持这种格式。

在文件中，每种元素的嵌入能后面，按元素的顺序列出它在各种元素处贡献的密度。再往后是对势，与 `eam/alloy` 一样。如果文件只有一种元素，或者每种元素在所有元素处贡献的密度都相同，这个势函数实际上就是 `eam/alloy` 形式，`EAM` 也按这种形式处理。

!!! quote "请引用"
    [Finnis and Sinclair (1984)](../../reference/references.md#finnis1984)，以及所用势函数的论文。

## Funcfl 文件 { #funcfl-files }

<!-- skip-test -->
```python
copper = EAM("Cu_u3.eam")  # pair_style eam，pair_coeff 1 1 Cu_u3.eam
alloy = EAM(["Cu_u3.eam", "Ni_u3.eam"])  # pair_coeff 1 1 Cu_u3.eam、2 2 Ni_u3.eam
alloy.write("CuNi_u3.eam.alloy")
```

funcfl 是 DYNAMO 程序的格式，一个文件描述一种元素，用于 LAMMPS 的 `pair_style eam`。[Foiles et al. (1986)](../../reference/references.md#foiles1986) 的势函数就是这种格式，例如 `Cu_u3.eam`。文件中依次是一行注释，原子序数、质量、晶格常数和晶格，网格，然后是嵌入能 $F(\rho)$、有效电荷 $Z(r)$ 和电子密度 $\rho(r)$。

`EAM` 可以读取一个文件，也可以读取几个不同元素的文件，建表的方法与 LAMMPS 相同。它用四点 Lagrange 多项式，把每个函数插值到一个共同的网格上。网格的步长和范围取各个文件中最大的，截断半径也取最大的。两种元素之间的对势由它们的电荷得到，

$$
\phi_{ab}(r) = \frac{27.2 \times 0.529\; Z_a(r)\, Z_b(r)}{r},
$$

其中 27.2 是 1 hartree 对应的 eV 数，0.529 是 1 bohr 对应的 Å 数。

如果 LAMMPS 的 `pair_style eam` 按原子类型的顺序使用这些文件，算出的能量、力和维里与 MDAPY 相同。密度超出嵌入能的表时也相同，这时 LAMMPS 从表的末端再过一个步长处开始，把能量线性地延续下去。

`write` 把这些表写成 `eam/alloy` 文件。只要密度不超出嵌入能的表，LAMMPS 用这个文件得到的结果就相同。

!!! quote "请引用"
    [Daw and Baskes (1984)](../../reference/references.md#daw1984)，以及所用势函数的论文，例如 [Foiles et al. (1986)](../../reference/references.md#foiles1986)。

## 平均原子 { #average-atom }

在随机合金中，每个原子的近邻都不同。[Varvenne et al. (2016)](../../reference/references.md#varvenne2016) 的平均原子势把所有原子都换成同一种原子，它具有合金的平均性质。这样就可以像处理纯金属一样处理合金。

<!-- skip-test -->
```python
average = potential.average({"Cu": 0.4, "Ni": 0.4, "Al": 0.2})
average.compute(system)  # 每个原子都是平均原子
average.write("CuNiAl.average.eam.alloy")  # Cu、Ni、Al 和平均原子 A
```

`fractions` 是从元素到比例的映射，也可以是按 `elements` 的顺序排列的一组比例。比例之和必须为 1，映射中没有写的元素，比例为 0。这样得到的势函数在 MDAPY 中把体系的每个原子都当作平均原子，不管它是什么元素。

设元素 $a$ 的比例为 $c_a$。平均原子 $A$ 的嵌入能是 $F_A$，它贡献的密度是 $\rho_A$，它与元素 $b$ 的原子之间的对势是 $\phi_{Ab}$，与另一个平均原子之间的对势是 $\phi_{AA}$：

$$
F_A = \sum_a c_a F_a, \qquad \rho_A = \sum_a c_a \rho_a, \qquad
\phi_{Ab} = \sum_a c_a \phi_{ab}, \qquad
\phi_{AA} = \sum_{a,b} c_a c_b \phi_{ab}.
$$

求和包括势函数的所有元素，$F_a$、$\rho_a$ 和 $\phi_{ab}$ 是这些元素的函数。

**哪些势函数可以取平均。** 一个原子贡献的密度，必须只取决于它自己的元素。`eam/alloy` 文件、由几个 funcfl 文件组成的合金和 `EAM.zhou` 都是这样，每种元素在所有元素处贡献相同密度的 `eam/fs` 文件也是这样。真正的 Finnis–Sinclair 势不行，因为接受密度的元素不同，平均原子贡献的密度也要不同。

**在 LAMMPS 中使用。** `write` 写出的文件包含势函数的各个元素，最后是名为 `A` 的平均原子，所以 LAMMPS 可以把它们混合使用。例如 `pair_coeff * * CuNiAl.average.eam.alloy A Cu` 描述平均合金中的 Cu 溶质。

!!! quote "请引用"
    [Varvenne et al. (2016)](../../reference/references.md#varvenne2016)，以及用来取平均的势函数的论文。

## 错误 { #errors }

文件格式不对时，抛出 [`FileFormatError`](../../reference/api/utilities.md#mdapy.errors.FileFormatError)，并指出是哪一行。下面几种情况抛出 `InvalidParameter`：

- `EAM`：传入了几个文件，但它们不全是 funcfl 文件，或者有两个 funcfl 文件是同一种元素；
- `EAM.zhou`：元素未知或重复，或者表的点数少于 5；
- `average`：比例无效，势函数中没有某种元素，势函数是 Finnis–Sinclair 势，或者已经取过平均；
- `compute`：体系中有势函数不包含的元素。

体系没有 `element` 列时，`compute` 抛出 `MissingProperty`。平均原子势不需要这一列。

<!-- translated from 82d712bf98b6 -->
