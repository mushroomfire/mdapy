# 带电缺陷

下面的函数由含带电点缺陷的晶胞的能量，得到形成能和电荷跃迁能级：

- `finite_size_correction` 修正晶胞有限尺寸对带电缺陷能量的影响。
- `defect_formation_energy` 给出形成能随费米能级的变化。
- `charge_transition_levels` 求出缺陷的稳定电荷在哪些费米能级处改变。

能量和电势可以来自 MDAPY 的 [DFT](../dft/charged-cells.md)，也可以来自任何其他程序。金属中的空位不需要这种修正，见[缺陷能量](defect-energies.md)。

示例是金刚石中多一个电子的空位，使用 64 个格位的立方晶胞。DFT 对完美晶体和含缺陷的晶胞用相同的设置计算能量和各原子处的静电势：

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

其余部分可以在任何计算机上由它写出的两个文件 [`crystal.xyz`](charged-defects/crystal.xyz) 和 [`vacancy-1.xyz`](charged-defects/vacancy-1.xyz) 运行。修正还需要介电常数。这里它为 5.79，由 [`dielectric`](../dft/dielectric.md) 对原胞用 12 × 12 × 12 个 k 点得到：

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

![金刚石中负电空位周围各原子处的势随到空位距离的变化](images/charged-defects-potential.png){ width="60%" }

*空位周围各原子处电子的势能减去完美晶体中的值（蓝色），介电介质中点电荷的相应值（橙色），以及两者之差（绿色）。在虚线以外，差值围绕其平均值（黑线）波动。这个平均值就是两个晶胞的势相互错开的量。*

其他电荷态来自文件 [`vacancy+1.xyz`](charged-defects/vacancy+1.xyz)、[`vacancy+0.xyz`](charged-defects/vacancy+0.xyz) 和 [`vacancy-2.xyz`](charged-defects/vacancy-2.xyz)，每个都在自己的电荷和自旋下弛豫。计算形成能还需要晶体的价带顶和带隙，以及被移走原子的化学势，这里取金刚石的化学势：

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

![金刚石中空位的形成能随费米能级的变化](images/charged-defects-levels.png){ width="60%" }

*金刚石中各电荷态空位的形成能，费米能级从 PBE 的价带顶到导带底。随着费米能级升高，稳定的电荷态从 V⁺ 依次变为 V⁰、V⁻ 和 V²⁻。*

这些数值没有收敛。原子只用 Γ 点弛豫，换用 2 × 2 × 2 个 k 点时仍有最大 0.6 eV/Å 的力。V⁰ 按两个未配对电子计算。没有未配对电子并单独弛豫时，它在 PBE 中的能量高 0.23 eV。

## 需要给出什么 { #what-to-give }

**介电常数**是一个数或 (3, 3) 张量。应该用哪一个，取决于原子能否弛豫：

- 在原子已弛豫的缺陷周围，离子和电子都屏蔽电荷。请使用静态张量，即两部分之和。[`dielectric`](../dft/dielectric.md) 给出电子的部分。在金刚石和硅中，原子没有 Born 有效电荷，离子的部分为零。在氧化物和氮化物中，离子的部分可能更大。
- 原子固定在完美晶体的格位上时，只有电子屏蔽，请只用电子的部分。中性缺陷得到或失去一个电荷的垂直跃迁也是如此。
- 从带电态出发的垂直跃迁由两者共同屏蔽：原有的电荷由离子和电子屏蔽，电荷的变化只由电子屏蔽。它需要专门的修正（[Gake 等 2020](../reference/references.md#gake2020)），MDAPY 没有这种修正。

**势**是每个原子处电子的静电势能，单位 eV，不含交换和关联。两个晶胞要用同一程序和相同设置计算。在 MDAPY 中，`electrostatic_potential().at(positions)` 用 0.5 Å 的高斯函数对每个原子周围的势取平均，适用于任何类型的赝势。如果其他程序给出的是正电荷的势，请改变符号。

**价带顶**必须与这些势使用同一能量标度。所有能带都全满或全空时，完美晶体的 `fermi` 是其 k 点网格上的最高占据能级。只有网格包含价带顶所在的 k 点时，它才是价带顶。对金刚石和大多数半导体，这个 k 点是 Γ，DFT 的每个网格都包含它。否则，请沿路径计算能带，`bands = structure.band_structure("auto")`。晶胞中有 n 个电子且不计自旋时，价带顶为 `bands.energies[0, :, n // 2 - 1].max() + bands.fermi`。价带顶的误差乘以电荷后进入形成能。

如果截断能刚好高于某一壳层平面波的能量，沿路径的能带会有自己的小误差，因为从一个 k 点到下一个 k 点时，这个壳层会从基组中消失。在 700 eV 的金刚石中，沿路径的最高点比 Γ 处高 6 meV。在 720 eV 时，最高点就在 Γ。

**能量**就是计算得到的能量，所用的晶胞、截断能、k 点和泛函都相同。化学势也要用同一标度，例如某元素晶体中每个原子的能量。对于化合物，可以用 [`phase_stability`](phase-stability.md) 求出它稳定时的化学势。

## 参数 { #parameters }

| 函数 | 参数 |
|---|---|
| `finite_size_correction(perfect, defect, charge, epsilon, perfect_potential, defect_potential, *, position=None)` | `perfect` 和 `defect` 是完美晶体和含缺陷的晶胞，为盒子相同、带有 `element` 列的 `System`。`charge` 以 e 为单位，移走电子时为正。`epsilon` 是介电常数或介电张量。两个势是每个原子处电子的势能，单位 eV。`position` 是缺陷的位置，单位 Å，默认为找到的空位、间隙原子和外来原子的中心 |
| `defect_formation_energy(perfect, defect, perfect_energy, defect_energy, chemical_potentials, *, vbm=None, correction=None)` | `perfect` 和 `defect` 是两个晶胞，函数统计其中的原子。它们的能量单位为 eV。`chemical_potentials` 是字典，给出每种增加或移走的元素的化学势，单位 eV。`vbm` 是价带顶，单位 eV。`correction` 是 `FiniteSizeResult`，其中也包含电荷。对中性缺陷不必给出 |
| `charge_transition_levels(states, gap)` | `states` 是所有电荷的 `DefectFormationResult`。同一电荷有几个态（例如自旋不同）时，取能量最低的一个。`gap` 是带隙，单位 eV |
| `band_filling(eigenvalues, occupations, weights, vbm, cbm, *, shift=0.0)` | 前三个是含缺陷晶胞的能带数据，与[基态文件](../dft/logs.md#the-ground-state-in-a-file)中保存的相同。`vbm` 和 `cbm` 是完美晶体的价带顶和导带底，单位 eV。`shift` 是 `FiniteSizeResult` 的同名属性 |

## 结果 { #results }

| 属性 | 类型 | 含义 |
|---|---|---|
| **`FiniteSizeResult`** | | |
| `energy` | float64 | 修正量 `point_charge + alignment`，单位 eV，应加到晶胞的能量上 |
| `point_charge`、`alignment` | float64 | 修正量的两部分，单位 eV |
| `shift` | float64 | 含缺陷的晶胞中，晶体的能带升高了多少，单位 eV。对齐项等于电荷乘以这个量 |
| `scatter` | float64 | 远离缺陷的原子处差值的标准差，单位 eV |
| `localization` | float64 | 晶胞在多大程度上显示出点电荷的势，见[下文](#when-it-holds) |
| `charge`、`epsilon`、`position`、`radius` | | 电荷、(3, 3) 张量、缺陷的位置，以及一个距离，单位 Å：原子的格位超过这个距离就算作远离缺陷 |
| `atoms`、`sites` | (M,) int64 | 仍占据晶体格位的原子，以及这些格位 |
| `distance`、`difference`、`model`、`far` | (M,) float64，`far` 为 bool | 对其中每个原子：到缺陷的距离，单位 Å；该处的势减去晶体中的势，单位 eV；该处点电荷的势，单位 eV；以及是否远离缺陷 |
| **`DefectFormationResult`** | | |
| `energy`、`at(fermi)` | float64 | 费米能级位于价带顶时的形成能，以及位于价带顶以上 `fermi` eV 时的形成能，单位 eV |
| `defect`、`perfect`、`chemical`、`reference`、`point_charge`、`alignment` | float64 | 形成能的各部分，单位 eV：`defect - perfect + chemical + reference + point_charge + alignment` |
| `charge`、`added` | | 电荷，以及每种元素增加（+）或移走（−）了多少原子 |
| **`TransitionLevelsResult`** | | |
| `charges`、`energies`、`states` | (Q,) | 每个电荷、费米能级位于价带顶时该电荷的最低形成能，以及具有该形成能的态的序号 |
| `levels`、`level(q1, q2)` | (Q, Q) float64 | 两个电荷之间的跃迁能级，单位 eV，从价带顶算起 |
| `stable`、`transitions` | (T + 1,)、(T,) float64 | 费米能级在带隙中升高时依次稳定的电荷，以及电荷改变处的能级 |
| `energy(fermi)` | float64 | 费米能级在价带顶以上 `fermi` eV 时的最低形成能 |
| **`BandFillingResult`** | | |
| `electrons`、`holes` | float64 | 晶胞中高于导带底的电子数和低于价带顶的空穴数。带隙内 0.1 eV 以内的态也计入 |

## 何时成立 { #when-it-holds }

这种修正假设电荷留在缺陷附近，并且周围的晶体像具有给定介电张量的介质一样响应。有两个数可以说明这是否成立。

**`scatter`** 是远离缺陷处的势减去点电荷的势和平均值以后剩下的部分。对齐项的不确定度约为电荷乘以 `scatter`，再除以远处原子数的平方根。远处原子的选取还会增加不确定度。

**`localization`** 是在 `radius` 的一半以外的原子处，势对点电荷势的斜率。电荷留在缺陷处时它接近 1，电荷分散到整个晶胞时它为 0。低于 0.1 时函数发出警告。下面两个例子说明这些数值的含义：

- 宽度为 `radius` 一半的高斯电荷给出约 0.5，修正后能量的误差小于 q²/(εR) 的 2 %，其中 R 是 `radius`。宽度为 `radius` 的 0.8 倍时，斜率为 0.07。
- 在小晶胞中，中性缺陷的势也对斜率有贡献，符号随电荷而变。上面的空位在 V⁻ 时为 0.72，在 V⁺ 时为 0.20。减去 V⁰ 的势以后，V⁺ 和 V⁻ 的势在 0.02 eV 以内互为镜像，因此两者的电荷都留在缺陷处。

**晶胞和 k 点。** 修正后的能量仍然依赖于两者（[验证](../dft/verification.md#charged-defects)）。对原子未弛豫、带一个电荷的金刚石，每个晶胞的 k 点都收敛后，64 个和 216 个格位的能量对 V⁻ 相差不超过 0.001 eV，对 N⁺ 相差不超过 0.02 eV。较小的差别部分来自误差相互抵消，因此请把 0.02 eV 当作 64 个格位的精度。只用 Γ 点时，V⁻ 的能量在 64 个格位时误差为 0.6 eV，在 216 个格位时为 0.08 eV。请先使较小晶胞的 k 点收敛，再比较不同的晶胞。

**部分占据的能级。** 在小晶胞中，这样的能级会形成能带，其中的电子因此能量降低。这与电荷无关，修正不能消除它。由于这个原因，中性空位的能量在上述两个晶胞之间相差 0.10 eV。

**能带中的载流子。** 导带中的电子或价带中的空穴不属于缺陷。这类修正都不能把它的能量变成局域态的能量。`band_filling` 统计这样的载流子，其中能带边按 `shift` 移动，超过 0.01 时发出警告。它不修正能带填充对能量的影响（[Lany 和 Zunger 2008](../reference/references.md#lany2008)）：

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

**平板模型和各向异性晶体。** 这种修正适用于充满盒子的晶体。真空中的平板、线和分子会被拒绝，因为这时电荷周围不是均匀介质。在强各向异性的晶体中，会残留一部分误差。用高斯电荷和 3.2 到 7.5 的介电常数检验时，1.1 eV 中残留 0.02 eV。

**应力。** 带电晶胞的应力没有修正，见[带电晶胞](../dft/charged-cells.md#forces-and-stress)。

## 用于训练集 { #for-a-training-set }

请用计算得到的原始能量训练势函数。计算得到的力是这些能量的导数，而不是修正后能量的导数。修正的两部分性质不同。同一晶胞、同一电荷的所有构型，`point_charge` 都相同。`alignment` 取决于缺陷及其电荷，对上面的 V⁺ 为 −0.52 eV，对 V⁻ 为 +0.26 eV，并且原子移动时会略有变化。

为了以后比较形成能，请随每个构型保存 `point_charge`、`alignment` 及其 `scatter`，以及同一晶胞中完美晶体的价带顶。它们都是普通的数，可以保存在 `System.info` 或文件的注释行中。

## 错误 { #errors }

以下情况 `finite_size_correction` 抛出 `InvalidParameter`：

- 两个晶胞的盒子不同，或不是同一种晶体；
- 晶体不是各方向都周期，或有厚度超过 6 Å 的空层；
- 介电张量不对称，或有小于 1 的本征值；
- 某个势不是每个原子一个有限值；
- 没有原子位于 `radius` 以外；
- 没有给出 `position`，也无法找到它。缺陷只使原子移动（例如被俘获的电荷），或两个晶胞在几个相距较远的地方都不同时，会出现这种情况。

增加或移走的元素缺少化学势，或带电缺陷没有 `vbm`，或某个能量不是有限值时，`defect_formation_energy` 抛出该异常。没有态，或各个态的原子不同，或带隙不为正时，`charge_transition_levels` 抛出该异常。数组的形状不匹配，或 `cbm` 不高于 `vbm` 时，`band_filling` 抛出该异常。晶胞没有 `element` 列时抛出 `MissingProperty`。

## 定义 { #definition }

电荷为 $q$ 的缺陷的形成能为

$$
E_f = E_\text{defect} - E_\text{perfect} - \sum_i n_i \mu_i
+ q\,(E_\text{VBM} + E_F) + E_\text{corr},
$$

其中 $n_i$ 是增加的元素 $i$ 的原子数，$\mu_i$ 是其化学势，$E_F$ 是从价带顶算起的费米能级。两个电荷 $q$ 和 $q'$ 在能级 $\varepsilon(q/q') = [E_f(q) - E_f(q')]/(q' - q)$ 处同样稳定，其中两个能量都取 $E_F = 0$ 时的值。

修正 $E_\text{corr}$ 采用 [Kumagai 和 Oba (2014)](../reference/references.md#kumagai2014) 的方法。他们把 [Freysoldt 等 (2009)](../reference/references.md#freysoldt2009) 的方法推广到介电张量和原子处的势。它使用单位点电荷的势 $v(\mathbf r)$：在介电张量为 $\epsilon$ 的介质中，每个体积为 $\Omega$ 的晶胞有一个单位点电荷，均匀背景使晶胞呈中性，$v$ 的平均值为零。在高斯单位制中，它为

$$
v(\mathbf r) = \sum_{\mathbf R} \frac{\operatorname{erfc}(\gamma s_{\mathbf R})}
{\sqrt{\det\epsilon}\; s_{\mathbf R}}
+ \frac{4\pi}{\Omega} \sum_{\mathbf G \neq 0}
\frac{e^{-\mathbf G \epsilon \mathbf G / 4\gamma^2}}{\mathbf G \epsilon \mathbf G}\,
e^{i \mathbf G \cdot \mathbf r} - \frac{\pi}{\Omega \gamma^2},
\qquad s_{\mathbf R}^2 = (\mathbf r + \mathbf R)\, \epsilon^{-1} (\mathbf r + \mathbf R).
$$

求和遍及晶格矢量 $\mathbf R$ 和倒格矢 $\mathbf G$，结果不依赖于 $\gamma$。设 $v_M$ 是点电荷处的同一个势，但不含该点电荷自身的贡献，则修正为

$$
E_\text{corr} = -\tfrac12 q^2 v_M + q\, \big\langle U_\text{defect}(\mathbf r_i)
- U_\text{perfect}(\mathbf r_i) + q\, v(\mathbf r_i) \big\rangle_\text{far},
$$

其中 $U$ 是电子的势能，$-q v$ 是其中来自点电荷的部分。

**第一部分**是点电荷及其背景的能量。对边长为 $L$ 的立方体和各向同性介质，它等于 $\alpha q^2 / (2 \epsilon L)$，其中 $\alpha = 2.8373$。

**第二部分**计入缺陷与点电荷的差别。势在晶胞中的平均值总是零，因此缺陷附近的短程部分会使其他各处的势移动，而背景与这个移动相互作用。

**远处的原子**是格位在某个球以外的原子。这个球以缺陷为中心，是盒子的 Wigner–Seitz 胞所能容纳的最大的球，半径为两个镜像之间最短距离的一半。因为是由格位而不是由原子的位置决定，弛豫或改变电荷都不会改变计入哪些原子。格位恰好在球面上的不算远处的原子。

**势的零点**在周期性晶胞中是任意的。带电晶胞的能量、价带顶和势都依赖于它，但上面的总和不依赖于它。给含缺陷晶胞的势加上常数 $c$，它的能量改变 $-qc$，对齐项改变 $+qc$。

!!! quote "请引用"

    修正请引用 [Kumagai 和 Oba (2014)](../reference/references.md#kumagai2014) 和 [Freysoldt 等 (2009)](../reference/references.md#freysoldt2009)。[Komsa 等 (2012)](../reference/references.md#komsa2012) 和 [Freysoldt 等 (2011)](../reference/references.md#freysoldt2011) 解释并比较了这类方法。

<!-- translated from 0ecf4f5b8285 -->
