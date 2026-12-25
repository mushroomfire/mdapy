# 带电缺陷

`finite_size_correction` 修正带电点缺陷能量的晶胞尺寸效应，`defect_formation_energy` 给出它随费米能级变化的形成能，`charge_transition_levels` 给出一个电荷态让位于另一个电荷态的能级。它们接受 [DFT](../dft/charged-cells.md) 或任何其他程序的能量和势；金属中的空位不需要这些（见[缺陷能量](defect-energies.md)）。

多一个电子的金刚石空位，取 64 个位置的立方晶胞。DFT 给出完美晶体和含缺陷晶胞的能量及其各原子处的静电势，两者设置相同。修正需要这些量和介电常数，后者为 5.79，由原胞用 12 × 12 × 12 个波矢经 [`dielectric`](../dft/dielectric.md) 得到：

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.io import read, write
from mdapy.properties.electronic import electronic_structure

crystal = build_crystal("diamond", 3.567, elements="C", repeat=(2, 2, 2))
vacancy = read("relaxed.xyz")  # 其 63 个原子已在该电荷下弛豫
near = np.linalg.norm(vacancy["positions"] - 3.567, axis=1) < 2.0  # 空位周围的四个原子


def ground(name, system, **options):
    dft = DFT(700.0, kpoints=(2, 2, 2), sigma=0.02, **options)
    structure = electronic_structure(system, dft)
    potential = structure.electrostatic_potential().at(system["positions"])
    dft.save(f"{name}.npz")  # 能量和能带
    energy = float(np.load(f"{name}.npz")["energy"])
    system = system.with_columns(potential=potential).with_info(energy=energy)
    write(f"{name}.xyz", system)


ground("crystal", crystal)
quartet = dict(magmoms=np.where(near, 0.75, 0.0), total_magnetization=3)
ground("vacancy-1", vacancy, charge=-1, **quartet)
```

用这些文件 [`crystal.xyz`](charged-defects/crystal.xyz) 和 [`vacancy-1.xyz`](charged-defects/vacancy-1.xyz)，在任何计算机上：

<!-- files: charged-defects -->
```python
from mdapy.io import read
from mdapy.properties.defects import finite_size_correction
from mdapy.visualization import plot

crystal, vacancy = read("crystal.xyz"), read("vacancy-1.xyz")
correction = finite_size_correction(
    crystal, vacancy, -1, 5.79, crystal["potential"], vacancy["potential"]
)
correction.point_charge, correction.alignment  # 0.495 和 0.261 eV
correction.energy  # 0.755 eV，加到该晶胞的能量上
correction.scatter, correction.localization  # 0.024 eV 和 0.72

with plot.style():
    fig, ax = plot.figure("single")
    plot.site_potentials(correction, ax=ax)
    plot.save(fig, "images/charged-defects-potential", formats=("png",))
```

![金刚石负电荷空位周围的势](images/charged-defects-potential.png){ width="60%" }

*空位周围各原子处电子的势能减去完美晶体中的值；点电荷在介电介质中的同一量；以及两者之差。虚线以外，该差值在其平均值（实线）附近散布，该平均值使两个晶胞对齐。*

其他电荷态 [`vacancy+1.xyz`](charged-defects/vacancy+1.xyz)、[`vacancy+0.xyz`](charged-defects/vacancy+0.xyz) 和 [`vacancy-2.xyz`](charged-defects/vacancy-2.xyz) 的得到方式相同，各自在其电荷和自旋下弛豫。有了所有电荷态的能量和修正、晶体的价带顶和带隙，以及被取走原子的化学势（即金刚石的化学势）：

```python
from mdapy.properties.defects import charge_transition_levels, defect_formation_energy

vbm, gap = 13.38, 4.18  # eV，原胞的值
energy = crystal.info["energy"]
states = []
for charge in (1, 0, -1, -2):
    cell = read(f"vacancy{charge:+d}.xyz")
    correction = finite_size_correction(
        crystal, cell, charge, 5.79, crystal["potential"], cell["potential"]
    )
    states.append(
        defect_formation_energy(
            crystal, cell, energy, cell.info["energy"], {"C": energy / 64},
            vbm=vbm, correction=correction,
        )
    )  # fmt: skip
levels = charge_transition_levels(states, gap)
levels.level(1, 0), levels.level(0, -1), levels.level(-1, -2)  # 0.81、1.78 和 3.77 eV
states[2].energy, states[2].at(2.0)  # V⁻ 的 8.26 和 6.26 eV

with plot.style():
    fig, ax = plot.figure("single")
    plot.formation_energies(levels, ax=ax)
    plot.save(fig, "images/charged-defects-levels", formats=("png",))
```

![金刚石空位的形成能](images/charged-defects-levels.png){ width="60%" }

*金刚石空位各电荷态的形成能随费米能级的变化，从 PBE 的价带到导带：随费米能级升高，依次为 V⁺、V⁰、V⁻ 和 V²⁻。*

这个示例不是收敛的结果：原子只用 Γ 点弛豫，在 2 × 2 × 2 下还残留高达 0.6 eV/Å 的力；V⁰ 是有两个未配对电子的态；没有未配对电子的态单独弛豫后，在 PBE 中高 0.23 eV。

## 需要给出什么 { #what-to-give }

**介电常数。** 一个数或 (3, 3) 张量。在原子发生弛豫的缺陷周围，离子和电子一样屏蔽电荷：应取静态张量，即 [`dielectric`](../dft/dielectric.md) 给出的电子部分加上离子部分。在金刚石和硅中，原子没有 Born 有效电荷，离子部分为零；在氧化物和氮化物中，离子部分可能更大。当原子固定在完美晶体的位置上时只有电子起屏蔽作用：只取电子部分，例如得到或失去一个电荷的中性缺陷的垂直跃迁。从带电态出发的垂直跃迁受两者屏蔽：原有电荷由离子和电子屏蔽，电荷的变化由电子屏蔽，需要专门的修正（[Gake et al. 2020](../reference/references.md#gake2020)），这里没有提供。

**势。** 两个晶胞中各原子处电子的静电势能（eV），不含交换关联，由同一程序和设置得到。`electrostatic_potential().at(positions)` 用 0.5 Å 的 Gauss 函数在各原子周围对 DFT 的静电势取平均，任何类型的赝势均可。给出正电荷势的程序需要取相反符号。

**价带顶。** 与上述势处于同一能量基准。能带整条占满时，完美晶体的 `fermi` 是其 k 点网格上的最高占据能级，只有当网格包含价带顶的波矢时它才是价带顶：对金刚石和大多数半导体是 Γ，DFT 的每个网格都包含它。否则应沿路径取能带 `bands = structure.band_structure("auto")`，晶胞中有 n 个电子且无自旋时取 `bands.energies[0, :, n // 2 - 1].max() + bands.fermi`。价带顶的误差乘以电荷后进入形成能。当截断能恰好略高于某一平面波壳层的能量时，沿路径的能带有其自身的小误差：该壳层会在相邻 k 点之间移出基组；在 700 eV 下，金刚石沿路径的最大值比 Γ 高 6 meV，在 720 eV 下它就是 Γ 本身。

**能量。** 按计算所得，晶胞、截断能、k 点和泛函相同。化学势处于同一能量基准，例如某元素晶体的每原子能量。

## 参数 { #parameters }

| 函数 | 参数 |
|---|---|
| `finite_size_correction(perfect, defect, charge, epsilon, perfect_potential, defect_potential, *, position=None)` | 完美晶体和含缺陷晶胞，为同一盒子中带 `element` 的 `System`；以 e 为单位的电荷 `charge`，移走电子时为正；介电常数或张量；两个晶胞中各原子处电子的势能（eV）；缺陷位置 `position`（Å），默认为所找到的空位、间隙原子和异种元素原子的中心 |
| `defect_formation_energy(perfect, defect, perfect_energy, defect_energy, chemical_potentials, *, vbm=None, correction=None)` | 两个晶胞，用于统计原子数；它们的能量（eV）；交换的各元素化学势（eV）组成的 dict；价带顶（eV）；`FiniteSizeResult`，其中保存电荷，中性缺陷不给 |
| `charge_transition_levels(states, gap)` | 各电荷的 `DefectFormationResult`，同一电荷可有多个，如其各自旋态，取其中最低者；带隙（eV） |
| `band_filling(eigenvalues, occupations, weights, vbm, cbm, *, shift=0.0)` | 含缺陷晶胞的能带，即[基态文件](../dft/logs.md#the-ground-state-in-a-file)所保存的数据；完美晶体的带边（eV）；`FiniteSizeResult` 的 `shift` |

## 结果 { #results }

| 属性 | 类型 | 含义 |
|---|---|---|
| **`FiniteSizeResult`** | | |
| `energy` | float64 | 修正值（eV），`point_charge + alignment` |
| `point_charge`, `alignment` | float64 | 它的两部分（eV） |
| `shift` | float64 | 晶体的能带在缺陷晶胞中高出多少（eV）；对齐项等于电荷乘以它 |
| `scatter` | float64 | 远离缺陷的原子上该差值的标准差（eV） |
| `localization` | float64 | 晶胞所呈现出的点电荷势的比例（[见下文](#when-it-holds)） |
| `charge`, `epsilon`, `position`, `radius` | | 电荷、(3, 3) 张量、缺陷位置，以及半径（Å），超出它的原子位置算作远处 |
| `atoms`, `sites` | (M,) int64 | 保持在晶体格点上的原子，以及对应的格点 |
| `distance`, `difference`, `model`, `far` | (M,) float64，`far` 为 bool | 其中每个原子：到缺陷的距离（Å）、势减去晶体的势、点电荷的势（eV），以及是否为远处 |
| **`DefectFormationResult`** | | |
| `energy`, `at(fermi)` | float64 | 费米能级在价带顶时的形成能（eV），以及在其上方 `fermi` eV 时的形成能 |
| `defect`, `perfect`, `chemical`, `reference`, `point_charge`, `alignment` | float64 | 它的各部分（eV）：`defect - perfect + chemical + reference + point_charge + alignment` |
| `charge`, `added` | | 电荷，以及各元素增加（+）或移除（−）的原子数 |
| **`TransitionLevelsResult`** | | |
| `charges`, `energies`, `states` | (Q,) | 各电荷、其在价带顶处的最低形成能，以及所给状态中哪一个具有该能量 |
| `levels`, `level(q1, q2)` | (Q, Q) float64 | 两个电荷之间的能级，以价带顶以上的 eV 计 |
| `stable`, `transitions` | (T + 1,)、(T,) float64 | 费米能级升高时在带隙中稳定的电荷，以及它们之间的能级 |
| `energy(fermi)` | float64 | `fermi` 处的最低形成能 |
| **`BandFillingResult`** | | |
| `electrons`, `holes` | float64 | 晶胞中位于导带底以上的电子数和价带顶以下的空穴数 |

## 用于训练集 { #for-a-training-set }

势函数最好用计算所得的能量训练：修正属于晶胞，而不属于其原子位置，力也不需要修正。每个构型可以保存各部分，在比较形成能时再加上：`point_charge`，同一晶胞中同一电荷的每个构型都相同；`alignment`，连同 `scatter`；以及同一晶胞中完美晶体的价带顶，它与电荷相乘后计入。它们是普通的数，因此 `System.info` 或文件的注释行可以保存它们。

## 何时成立 { #when-it-holds }

电荷必须限制在晶胞之内，且其周围晶体的响应须符合其介电张量。有两个数可以说明：

- `scatter` 是远处的势减去点电荷的势和平均值之后剩下的部分。对齐项的确定精度约为电荷乘以它再除以远处原子数的平方根，此外还受这些原子的选取所带来的变化影响。
- `localization` 是在 `radius` 一半以外的原子上，势相对于点电荷势的斜率：晶胞能容纳的电荷接近 1，遍布整个晶胞的电荷为 0。宽度为半径一半的 Gauss 电荷给出约 0.5，其修正后能量的误差小于 q²/(εR) 的 2 %；宽度为半径 0.8 倍的给出 0.07，该值低于 0.1 时修正会发出警告。在小晶胞中，中性缺陷的势会按电荷的符号叠加到该斜率上：上面 64 个位置的空位作为 V⁻ 给出 0.72，作为 V⁺ 给出 0.20。两者的势减去 V⁰ 的势后彼此镜像对称，相差在 0.02 eV 以内：两者都容纳得下其电荷。

剩余误差取决于晶胞和 k 点（见[验证](../dft/verification.md#charged-defects)）。在金刚石中，未弛豫且带一个电荷时，64 和 216 个位置的修正能量在各自的 k 点收敛后，对 V⁻ 相差 0.001 eV 以内，对 N⁺ 相差 0.02 eV 以内。把 0.02 eV 视为 64 个位置时的精度：对 V⁻，这一大小的误差部分抵消。只用 Γ 点时，V⁻ 在 64 个位置中偏差 0.6 eV，在 216 个位置中偏差 0.08 eV。应先使较小晶胞的 k 点收敛，然后再比较不同晶胞。部分占据的能级在小晶胞中是一条能带，其电子在其中获得的能量与电荷无关：中性空位在同样两个晶胞之间变化 0.10 eV，而修正并不触及这一部分。

导带中的电子或价带中的空穴不是缺陷的电荷，这类修正都无法把它的能量变成局域态的能量。`band_filling` 统计它们（带边按 `shift` 移动）并发出警告；能带填充（[Lany and Zunger 2008](../reference/references.md#lany2008)）不做修正：

<!-- skip-test -->
```python
from mdapy.properties.defects import band_filling

state = np.load("vacancy-1.npz")
filling = band_filling(
    state["eigenvalues"], state["occupations"], state["weights"], vbm, vbm + gap,
    shift=correction.shift,
)  # fmt: skip
filling.electrons, filling.holes  # 0.0 和 0.0：V⁻ 的能级位于带隙中
```

该修正针对各个方向都是晶体的体系。真空中的平板模型、纳米线或分子会被拒绝，因为其电荷周围的介质不是单一的电介质。在张量远非各向同性的晶体中，紧凑的电荷在介质中并不呈球形，部分误差会保留：在用 Gauss 电荷、介电常数为 3.2 到 7.5 的测试中，1.1 eV 中误差 0.02 eV。带电晶胞的应力不做修正（见[带电晶胞](../dft/charged-cells.md#forces-and-stress)）。

## 错误 { #errors }

`finite_size_correction` 在下列情况抛出 `InvalidParameter`：两个晶胞盒子不同或晶体不同；晶体不是周期性的，或有 6 Å 厚的无原子层；张量不对称或小于 1；势的个数不对；`radius` 以外没有原子；以及未给出位置且无法找到位置：只移动原子的缺陷（如俘获电荷），或多处格点不同。`defect_formation_energy` 在缺少某个交换元素的化学势、或带电荷而未给 `vbm` 时抛出该异常；`charge_transition_levels` 在没有状态、各状态的原子不同、或带隙不为正时抛出它。晶胞没有 `element` 时抛出 `MissingProperty`。

## 定义 { #definition }

电荷为 $q$ 的缺陷的形成能为

$$
E_f = E_\text{defect} - E_\text{perfect} - \sum_i n_i \mu_i
+ q\,(E_\text{VBM} + E_F) + E_\text{corr},
$$

$n_i$ 为增加的元素 $i$ 的原子数，$\mu_i$ 为其化学势，$E_F$ 为价带顶以上的费米能级。两个电荷在 $\varepsilon(q/q') = [E_f(q) - E_f(q')]/(q' - q)$ 处同样稳定，其中能量取 $E_F = 0$ 时的值。

该修正是 [Kumagai and Oba (2014)](../reference/references.md#kumagai2014) 的方法，他们把 [Freysoldt et al. (2009)](../reference/references.md#freysoldt2009) 的方法推广到张量和原子处的势。设 $v(\mathbf r)$ 为单位点电荷（每个体积为 $\Omega$ 的晶胞中一个）在介电张量 $\epsilon$ 的介质中的势，带有使其呈电中性的背景电荷，平均值为零，

$$
v(\mathbf r) = \sum_{\mathbf R} \frac{\operatorname{erfc}(\gamma s_{\mathbf R})}
{\sqrt{\det\epsilon}\; s_{\mathbf R}}
+ \frac{4\pi}{\Omega} \sum_{\mathbf G \neq 0}
\frac{e^{-\mathbf G \epsilon \mathbf G / 4\gamma^2}}{\mathbf G \epsilon \mathbf G}\,
e^{i \mathbf G \cdot \mathbf r} - \frac{\pi}{\Omega \gamma^2},
\qquad s_{\mathbf R}^2 = (\mathbf r + \mathbf R)\, \epsilon^{-1} (\mathbf r + \mathbf R),
$$

对任意 $\gamma$ 成立，$v_M$ 为同一量在某个电荷处去掉其自身项后的值，则两部分为

$$
E_\text{corr} = -\tfrac12 q^2 v_M + q\, \big\langle U_\text{defect}(\mathbf r_i)
- U_\text{perfect}(\mathbf r_i) + q\, v(\mathbf r_i) \big\rangle_\text{far},
$$

$U$ 为电子的势能，$-q v$ 是点电荷产生的电子势能。在边长为 $L$ 的立方体和各向同性介质中，第一部分为 $\alpha q^2 / (2 \epsilon L)$，$\alpha = 2.8373$。第二部分包含点电荷以外的内容：势在晶胞上的平均值为零，因此缺陷附近的短程部分会使其余部分整体移动，而背景电荷与之相互作用。远离缺陷的原子是指与盒子 Wigner–Seitz 胞相切的球之外的原子，该球的半径 `radius` 为两个镜像间最短矢量的一半；按原子的格点位置判定，这样弛豫和其他电荷态保留相同的原子，位于球面上的格点不算在内。

带电晶胞的能量、价带顶和势都随势的零点移动，只有上述总和不变：缺陷晶胞的势加上常数 $c$，其能量改变 $-qc$，对齐项改变 $+qc$。

!!! quote "请引用"

    修正引用 [Kumagai and Oba (2014)](../reference/references.md#kumagai2014) 和 [Freysoldt et al. (2009)](../reference/references.md#freysoldt2009)；[Komsa et al. (2012)](../reference/references.md#komsa2012) 和 [Freysoldt et al. (2011)](../reference/references.md#freysoldt2011) 对这类方案作了说明和比较。

<!-- translated from 48b43a011c7a -->
