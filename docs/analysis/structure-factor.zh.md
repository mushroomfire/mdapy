# 结构因子

静态结构因子 S(q) 描述一个结构在波数 q 处怎样散射 X 射线、中子或电子。晶体有尖锐的 Bragg 峰，液体和玻璃则有宽的极大值。在 MDAPY 中它是 `StructureFactor` 类，计算周期性体系的总结构因子和每对元素的偏结构因子。有两种方法：

- 直接法对盒子允许的所有波矢求和。这个和是精确的。
- Debye 方法对径向分布函数做变换。它适合大体系，因为这时精确求和耗时太长。

```python
import numpy as np
from mdapy.analysis import StructureFactor
from mdapy.build import build_crystal, random_alloy

# 随机的 Cu-Ni 合金，无序的 fcc 晶格，4 x 4 x 4 个立方晶胞
crystal = build_crystal("fcc", 3.6, elements="Cu", repeat=(4, 4, 4))
shake = np.random.default_rng(0).normal(0, 0.1, (len(crystal), 3))
disordered = crystal.with_columns(positions=crystal["positions"] + shake)
system = random_alloy(disordered, {"Cu": 0.5, "Ni": 0.5}, seed=0)

direct = StructureFactor(q_max=6.0, bins=60).compute(system)
direct.q, direct.s  # 区间中心（1/Å）和 S(q)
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

*用直接法计算的无序合金的结构因子。各峰是 fcc 的 (111)、(200)、(220) 和 (311) 反射，位于 $q = 2\pi\sqrt{h^2+k^2+l^2}/a$ = 3.02、3.49、4.94 和 5.79 Å⁻¹，其中 $(hkl)$ 是反射的 Miller 指数，$a$ 是晶格常数。在各峰之间，$S(q)$ 保持在 0.3 以下。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `q_max` | float64 | | 1/Å | 最大的 $\lvert \mathbf q \rvert$ |
| `bins` | int32 | 200 | | 从 0 到 `q_max` 等分成多少个区间 |
| `method` | str | `"direct"` | | `"direct"` 对盒子允许的波矢求和，`"debye"` 对径向分布函数做变换 |
| `cutoff` | float64 | `None` | Å | 用于 Debye 方法，径向分布函数的最大距离；默认是最长晶格矢量长度的一半 |
| `weight` | str | `None` | | 用于直接法，每个原子的权重。可以是每个原子一个值的列、某个分量，或者由各列组成的表达式。例如用磁矩作权重，得到的就是[磁结构因子](#weighted-by-a-property-of-the-atoms)；默认每个原子的权重为 1 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 的参数是[所有分析共有的](index.md#parameters)。盒子必须在每个方向上都是周期性的。只有 Debye 方法可以使用近邻列表，列表的截断半径不能小于 `cutoff`。偏结构因子需要 `element` 列。

**计算量。** 直接法的耗时与原子数乘以波矢数成正比。体积为 $V$ 的盒子约有 $q_\text{max}^3 V / (12\pi^2)$ 个波矢，所以耗时与体系大小的平方成正比。Debye 方法的计算量，等于计算一次到 `cutoff` 为止的径向分布函数。对于大体系，请把 `cutoff` 设得远小于默认值，即盒子的一半。

## 结果 { #results }

`compute` 返回 `StructureFactorResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `q` | (bins,) float64 | 各区间的中心（1/Å） |
| `edges` | (bins + 1,) float64 | 各区间的边界（1/Å） |
| `s` | (bins,) float64 | S(q)；用直接法时，没有波矢的区间为 NaN |
| `vectors` | (bins,) int64 或 `None` | 用直接法时，每个区间中有多少个波矢，每对 $\pm\mathbf q$ 只计一个 |
| `partial` | dict，从 (str, str) 到 (bins,) float64 | 每对元素 `(a, b)` 的 $S_{ab}(q)$，`a` 的原子序数不大于 `b` 的 |
| `faber_ziman` | dict，从 (str, str) 到 (bins,) float64 | $A_{ab}(q)$，键与 `partial` 的相同；使用 `weight` 时为空 |
| `method` | str | `"direct"` 或 `"debye"` |
| `pair(a, b)` | (bins,) float64 | $S_{ab}(q)$，`a` 和 `b` 的顺序任意 |

## 错误 { #errors }

遇到下面的情况，构造函数会抛出 `InvalidParameter`：

- `q_max` 不为正，或者 `bins` 小于 1；
- `method` 未知；
- `cutoff` 不为正，或者在直接法中给出了它；
- 在 Debye 方法中给出了 `weight`。

遇到下面的情况，`compute` 会抛出 `InvalidParameter`：

- 盒子不是在每个方向上都是周期性的；
- `weight` 没有给每个原子一个有限的数；
- 在直接法中传入了近邻列表，或者近邻列表不合适；
- 直接法需要的波矢超过 10<sup>8</sup> 个，这会占用几 GB 内存。请减小 `q_max`，或者改用 Debye 方法。

如果结果中没有这两种元素的因子，`pair` 会抛出该异常。

## 按原子的性质加权 { #weighted-by-a-property-of-the-atoms }

使用 `weight` 时，每个原子在求和中按某一列的值计入，而不是按 1 计入。如果这一列是原子的磁矩，得到的就是磁结构因子，它的峰出现在磁有序产生散射的地方。

下面的例子是反铁磁的 bcc 铬，立方晶胞顶角处的磁矩与体心处的磁矩方向相反。这些磁矩在 (100) 处有散射，而原子本身在那里没有：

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

*bcc 铬的原子的结构因子，以及它们的磁矩的结构因子。原子在立方晶胞的 (110)、(200) 和 (211) 处散射，位于 $q$ = 3.09、4.36 和 5.34 Å⁻¹。反铁磁的磁矩在 (100)、(111) 和 (210) 处散射，位于 $q$ = 2.18、3.78 和 4.88 Å⁻¹，在这些地方，各原子的贡献互相抵消。*

磁矩可以来自 [DFT](../dft/dft.md)，也可以来自其他任何地方，只要有一列给出每个原子的磁矩。加权后的因子，单位是权重单位的平方，这里是 μB²。在磁有序的 Bragg 反射处，它等于 $N m^2$，其中 $m$ 是磁矩的大小。

结果中既不包含磁矩的形状因子，也不包含中子的偏振因子，与实验比较时需要加上它们。要在实空间中看磁矩的关联，可以计算磁矩所在列的[空间关联](spatial-correlation.md)，它是两个磁矩乘积的平均值随两者距离的变化。

## 定义 { #definition }

设 $\rho_a(\mathbf q) = \sum_{j \in a} w_j e^{i\mathbf q \cdot \mathbf r_j}$ 是元素 $a$ 在波矢 $\mathbf q$ 处的密度，其中 $w_j$ 是原子 $j$ 的权重（不使用 `weight` 时为 1）。体系有 $N$ 个原子时，

$$
S(\mathbf q) = \frac{1}{N} \Big| \sum_j w_j e^{i\mathbf q \cdot \mathbf r_j} \Big|^2,
\qquad
S_{ab}(\mathbf q) = \frac{1}{N} \operatorname{Re}\big[\rho_a(\mathbf q)\, \rho_b(\mathbf q)^*\big],
$$

所以 $S = \sum_a S_{aa} + 2 \sum_{a < b} S_{ab}$。

**直接法。** 盒子的波矢是 $\mathbf q = h\mathbf b_1 + k\mathbf b_2 + l\mathbf b_3$，其中 $\mathbf b$ 是盒子的倒易矢量，$h$、$k$ 和 $l$ 是整数。在每个区间中，MDAPY 对落入其中、满足 $0 < |\mathbf q| \le q_\text{max}$ 的所有波矢的值取平均。完美晶体在 Bragg 反射处给出 $N$，在别处给出 0。理想气体给出 1。

**Debye 方法。** MDAPY 以 0.01 Å 的区间计算径向分布函数 $g$ 和它的偏函数 $g_{ab}$，直到截断半径 $r_c$，再做变换：

$$
S(q) = 1 + \frac{4\pi\rho}{q} \int_0^{r_c} r\, \big[g(r) - 1\big] \sin(qr)\, w(r)\, \mathrm dr ,
$$

这里 $\rho = N / V$ 是数密度。窗函数 $w(r) = \sin(\pi r / r_c) / (\pi r / r_c)$ 用来减小截断引起的波纹。积分用各区间中心处的值求和得到。把公式中的函数换成 $g_{ab}$，就得到 $A_{ab}(q)$。

**Faber–Ziman 因子。** Faber–Ziman 偏结构因子 $A_{ab}$ 在 $q$ 很大时趋于 1。它们与偏结构因子 $S_{ab}$ 的关系是

$$
A_{ab}(q) = \frac{S_{ab}(q) - x_a \delta_{ab}}{x_a x_b} + 1 ,
$$

其中 $x_a = N_a / N$ 是比例，$\delta_{ab}$ 在 $a = b$ 时为 1，否则为 0。OVITO 使用同样的约定。

## 结果为什么与 OVITO 不同 { #why-the-results-differ-from-ovito }

MDAPY 和 OVITO 的直接法结果一致。两者都对盒子的每对波矢 $\pm\mathbf q$ 取平均。3.18 之前的 OVITO 只取 $h, k, l \ge 0$ 的波矢。

Debye 方法则不同。OVITO 变换的是 $g(r)$，MDAPY 变换的是 $g(r) - 1$，所以 OVITO 的曲线多出一项：

$$
\frac{4\pi\rho}{q} \int_0^{r_c} r \sin(qr)\, w(r)\, \mathrm dr ,
$$

这一项是 $r_c$ 以内均匀密度的变换，不包含任何结构信息。截断半径很大时，它在 $q$ 很小处变得非常大；在 $q$ 很大处，它带着波纹逐渐衰减。MDAPY 去掉了这一项，所以在 $q$ 很小处，$S(q)$ 只反映结构；在 $q$ 很大处，它趋于 1。

下面的例子为上面的合金画出这两条曲线：

```python
cutoff = 7.2
r = (np.arange(720) + 0.5) * 0.01  # 径向分布函数的区间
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

*合金的 Debye 结构因子，一条由 $g(r)$ 得到，这是 OVITO 的做法；另一条由 $g(r) - 1$ 得到，这是 MDAPY 的做法。两者相差的那一项，在最小的 $q$ 处达到 40。在 2 Å⁻¹ 以上，它约为 0.1 或更小，两条曲线几乎一致。*

## 另见 { #see-also }

- OVITO 中同样的分析是 [Structure factor](https://docs.ovito.org/reference/pipelines/modifiers/structure_factor.html)。

!!! quote "请引用"
    使用偏结构因子时，引用 [Faber and Ziman (1965)](../reference/references.md#faber1965)。

<!-- translated from 34e825cc6220 -->
