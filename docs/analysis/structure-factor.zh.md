# 结构因子 { #structure-factor }

`StructureFactor` 给出周期体系的静态结构因子 S(q) 以及每对元素的偏因子，通过对波矢的精确求和，或者（大体系）由径向分布函数得到。

```python
import numpy as np
from mdapy.analysis import StructureFactor
from mdapy.build import build_crystal, random_alloy

# 在 4 x 4 x 4 个立方晶胞的无序 fcc 晶格上的随机 Cu-Ni 合金
crystal = build_crystal("fcc", 3.6, elements="Cu", repeat=(4, 4, 4))
shake = np.random.default_rng(0).normal(0, 0.1, (len(crystal), 3))
disordered = crystal.with_columns(positions=crystal["positions"] + shake)
system = random_alloy(disordered, {"Cu": 0.5, "Ni": 0.5}, seed=0)

direct = StructureFactor(q_max=6.0, bins=60).compute(system)
direct.q, direct.s  # 分箱中心（1/Å）和 S(q)
direct.faber_ziman["Ni", "Cu"]  # 一个 Faber-Ziman 偏因子
debye = StructureFactor(q_max=6.0, bins=60, method="debye", cutoff=7.2).compute(system)
```

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    plot.structure_factor(direct, ax=ax)
    plot.save(fig, "images/structure-factor", formats=("png",))
```

![结构因子](images/structure-factor.png)

*该无序合金在 fcc 的 (111)、(200)、(220) 和 (311) 反射处散射，$q = 2\pi\sqrt{h^2+k^2+l^2}/a$ = 3.02、3.49、4.94 和 5.79 Å⁻¹，其中 $(hkl)$ 是反射的 Miller 指数，$a$ 是晶格常数；在它们之间 $S(q)$ 保持在零附近。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `q_max` | float64 | | 1/Å | 最大的 $\lvert \mathbf q \rvert$ |
| `bins` | int32 | 200 | | 从 0 到 `q_max` 的等宽分箱数 |
| `method` | str | `"direct"` | | `"direct"`，对与盒子相容的波矢求和；或 `"debye"`，对径向分布函数做变换 |
| `cutoff` | float64 | `None` | Å | Debye 方法中径向分布函数的最大距离；默认为最长晶格矢量长度的一半 |
| `weight` | str | `None` | | 直接法中每个原子的权重所在的列（每原子一个值）、某个分量或对各列的表达式：原子的磁矩给出磁结构因子（[见下文](#weighted-by-a-property-of-the-atoms)）；默认每个原子权重为 1 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 接收[所有分析](index.md#parameters)都有的参数；盒子必须在各方向周期。用 Debye 方法时，给定的近邻列表必须达到 `cutoff`。偏因子需要 `element` 列。

直接法的代价是波矢数（体积 $V$ 的盒子约为 $q_\text{max}^3 V / (12\pi^2)$）乘以原子数。Debye 方法的代价是到 `cutoff` 为止的一次径向分布函数，对大体系可以取远小于盒子一半的值。

## 结果 { #results }

返回 `StructureFactorResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `q` | (bins,) float64 | 分箱中心（1/Å） |
| `edges` | (bins + 1,) float64 | 分箱边界（1/Å） |
| `s` | (bins,) float64 | S(q)；直接法中没有波矢的分箱为 NaN |
| `vectors` | (bins,) int64 or `None` | 直接法中每个分箱的波矢数，每对 $\pm\mathbf q$ 计一个 |
| `partial` | dict of (str, str) to (bins,) float64 | 每对元素 `(a, b)`（按原子序数 `a` 不在 `b` 之后）的 $S_{ab}(q)$ |
| `faber_ziman` | dict of (str, str) to (bins,) float64 | $A_{ab}(q)$，键同 `partial`；给 `weight` 时为空 |
| `method` | str | `"direct"` 或 `"debye"` |
| `pair(a, b)` | (bins,) float64 | $S_{ab}(q)$，`a`、`b` 顺序任意 |

## 错误 { #errors }

`q_max` 不为正、分箱少于一个、方法未知、`cutoff` 不为正或在直接法中给出，以及 Debye 方法带 `weight` 时，构造函数抛出 `InvalidParameter`；`weight` 不能给出每个原子一个有限数、盒子不是各方向周期、给直接法传了近邻列表或传的列表不合适、直接法的波矢超过 10<sup>8</sup> 个（需要 1.6 GB）时，`compute` 抛出该异常；元素对没有因子时 `pair` 抛出该异常。

## 按原子属性加权 { #weighted-by-a-property-of-the-atoms }

给 `weight` 时，对原子求和时每个原子按某列的值计入。原子的磁矩给出磁结构因子，即晶体磁有序散射的位置：在反铁磁 bcc 铬中，立方晶胞顶角与体心的磁矩反向，在 (100) 处散射，而原子本身在那里不散射：

```python
import numpy as np
from mdapy.analysis import StructureFactor
from mdapy.build import build_crystal
from mdapy.visualization import plot

a = 2.88
chromium = build_crystal("bcc", a, elements="Cr", repeat=(6, 6, 6))
fractions = chromium["positions"] / a
corner = np.isclose(fractions, np.round(fractions)).all(axis=1)
chromium = chromium.with_columns(moment=np.where(corner, 0.6, -0.6))  # μB

atoms = StructureFactor(q_max=5.6, bins=280).compute(chromium)
magnetic = StructureFactor(q_max=5.6, bins=280, weight="moment").compute(chromium)

with plot.style():
    fig, ax = plot.figure("single")
    shown = np.isfinite(atoms.s)
    ax.plot(atoms.q[shown], atoms.s[shown] / len(chromium), label="atoms, S / N")
    ax.plot(magnetic.q[shown], magnetic.s[shown] / len(chromium) / 0.36,
            label="moments, S / N m²")  # fmt: skip
    ax.set_xlabel("q (1/Å)")
    ax.legend()
    plot.save(fig, "images/magnetic-structure-factor", formats=("png",))
```

![磁结构因子](images/magnetic-structure-factor.png)

*bcc 铬的原子在立方晶胞的 (110)、(200) 和 (211) 处散射，$q$ = 3.09、4.36 和 5.34 Å⁻¹；它们的反铁磁磁矩在 (100)、(111) 和 (210) 处散射，$q$ = 2.18、3.78 和 4.88 Å⁻¹，原子在那里相消。*

磁矩可以来自 [DFT](../dft/dft.md) 或任何其他来源，在一列中每原子一个磁矩。加权因子的单位是权重单位的平方，这里是 μB²：在有序的 Bragg 反射处它为 $N m^2$。磁矩的形状因子和中子的偏振因子依赖于仪器，未包含在内。实空间中磁矩的关联，即相距某距离的两个磁矩乘积的平均，是磁矩列的[空间关联](spatial-correlation.md)。

## 定义 { #definition }

记 $\rho_a(\mathbf q) = \sum_{j \in a} w_j e^{i\mathbf q \cdot \mathbf r_j}$ 为波矢 $\mathbf q$ 处元素 $a$ 的密度，$w_j$ 为原子 $j$ 的权重（不给 `weight` 时为 1），$N$ 为原子数，

$$
S(\mathbf q) = \frac{1}{N} \Big| \sum_j w_j e^{i\mathbf q \cdot \mathbf r_j} \Big|^2,
\qquad
S_{ab}(\mathbf q) = \frac{1}{N} \operatorname{Re}\big[\rho_a(\mathbf q)\, \rho_b(\mathbf q)^*\big],
$$

因此 $S = \sum_a S_{aa} + 2 \sum_{a < b} S_{ab}$。直接法在 $0 < |\mathbf q| \le q_\text{max}$ 的每个分箱中对盒子的波矢 $\mathbf q = h\mathbf b_1 + k\mathbf b_2 + l\mathbf b_3$（$h$、$k$、$l$ 为整数，$\mathbf b$ 为其倒易矢量）取平均。完美晶体在其 Bragg 反射处给出 $N$，别处为 0；理想气体给出 1。

Debye 方法对径向分布函数 $g$ 及其偏函数 $g_{ab}$（在 0.01 Å 的分箱中计算到截断半径 $r_c$）做变换，用窗函数 $w(r) = \sin(\pi r / r_c) / (\pi r / r_c)$ 抑制截断引起的起伏，数密度为 $\rho = N / V$：

$$
S(q) = 1 + \frac{4\pi\rho}{q} \int_0^{r_c} r\, \big[g(r) - 1\big] \sin(qr)\, w(r)\, \mathrm dr ,
$$

$A_{ab}(q)$ 同样用 $g_{ab}$ 得到。积分为各分箱中心处的求和。

Faber–Ziman 偏因子（大 $q$ 时趋于 1）与偏因子的关系为

$$
A_{ab}(q) = \frac{S_{ab}(q) - x_a \delta_{ab}}{x_a x_b} + 1 ,
$$

其中 $x_a = N_a / N$ 为比例，$\delta_{ab}$ 在 $a = b$ 时为 1，否则为 0；这是 OVITO 的约定。

## 结果为什么与 OVITO 不同 { #why-the-results-differ-from-ovito }

MDAPY 遵循上述定义。两者的直接法一致，都对盒子的每对波矢 $\pm\mathbf q$ 取平均（3.18 之前的 OVITO 只取 $h, k, l \ge 0$ 的）。在 Debye 方法中，OVITO 变换的是 $g(r)$ 而不是 $g(r) - 1$，因此虽然求和相同，它的曲线与 MDAPY 的不同。差值

$$
\frac{4\pi\rho}{q} \int_0^{r_c} r \sin(qr)\, w(r)\, \mathrm dr ,
$$

是 $r_c$ 内均匀密度的变换：它不含任何结构信息，$q \to 0$ 时无界增长，大 $q$ 时带起伏地衰减。MDAPY 把它去掉，因此 $S(q)$ 在大 $q$ 时趋于 1，在小 $q$ 时保持有限。

用两种被积函数处理上述合金：

```python
cutoff = 7.2
r = (np.arange(720) + 0.5) * 0.01  # 径向分布函数的分箱
window = np.sinc(r / cutoff)  # sin(πr/cutoff) / (πr/cutoff)
density = len(system) / system.box.volume
uniform = (
    4
    * np.pi
    * density
    / debye.q
    * (r * np.sin(np.outer(debye.q, r)) * window).sum(axis=1)
    * 0.01
)

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(debye.q, debye.s + uniform, label="with g(r), as OVITO")
    ax.plot(debye.q, debye.s, label="with g(r) − 1, mdapy")
    ax.set_xlabel("q (1/Å)")
    ax.set_ylabel("S(q)")
    ax.set_ylim(-2, 8)
    ax.legend()
    plot.save(fig, "images/structure-factor-ovito", formats=("png",))
```

![用 g(r) 和用 g(r) − 1 得到的 Debye 结构因子](images/structure-factor-ovito.png)

*该合金的 Debye 结构因子，分别由 $g(r)$（OVITO 的做法）和由 $g(r) - 1$ 得到：两者相差的均匀密度变换在 2 Å⁻¹ 以下占主导；在 2 Å⁻¹ 以上两者几乎一致。*

## 另见 { #see-also }

- OVITO [Structure factor](https://docs.ovito.org/reference/pipelines/modifiers/structure_factor.html)。

!!! quote "请引用"
    偏因子引 [Faber and Ziman (1965)](../reference/references.md#faber1965)。

<!-- translated from 93648d6786d7 -->
