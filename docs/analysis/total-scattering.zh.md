# 全散射 { #total-scattering }

X 射线或中子的全散射实验，测量玻璃、液体或无序晶体的结构因子 S(q)，再由它得到对分布函数 G(r)。这个分析由原子的位置计算这两个量，这样就可以把模拟与实验相比较。

[结构因子](structure-factor.md)和[径向分布函数](rdf.md)对每个原子同等计数。在实验中，各种元素的散射强弱不同。X 射线按形状因子给每个原子加权，它在 q 很小时约等于原子的电子数。中子按原子核的散射长度加权，它随同位素而不同，也可以是负的。

在 MDAPY 中它是 `mdapy.analysis.TotalScattering(radiation, q_max, bins=200, *, r_max=10.0, r_bins=500, method="direct", cutoff=None, weights=None)` 类。

这个例子比较 X 射线和中子对液态 Cu–Zr 的结果。所用的势函数 [`EAM.zhou`](../simulation/potentials/eam.md#potentials-of-zhou-johnson-and-wadley) 并不是为这种合金拟合的，这里只用来演示函数的用法：

```python
import numpy as np
from mdapy.analysis import TotalScattering
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.visualization import plot

# Cu 和 Zr 的 B2 晶体，在 2000 K 熔化，然后取液体的十帧
cubic = build_crystal("bcc", 3.26, elements="Cu", repeat=(8, 8, 8))
zr = np.arange(len(cubic)) % 2 == 1  # 立方体中心的原子
crystal = cubic.with_columns(element=np.where(zr, "Zr", "Cu").tolist())
with MolecularDynamics(crystal, EAM.zhou(["Cu", "Zr"]), timestep=0.002) as md:
    md.velocities(4000, seed=1)
    md.run(3000, ensemble="nvt", temperature=2000)
    md.run(2000, ensemble="nvt", temperature=2000, save_every=200)
    frames = md.frames[1:]

seen = {}
for radiation, name in (("xray", "X-rays"), ("neutron", "neutrons")):
    analysis = TotalScattering(
        radiation, 12.0, 120, r_max=8.0, r_bins=160, method="debye"
    )
    results = [analysis.compute(frame) for frame in frames]
    seen[name] = (
        results[0].q, np.mean([r.s for r in results], axis=0),
        results[0].r, np.mean([r.pdf for r in results], axis=0),
    )  # fmt: skip

with plot.style():
    fig, (left, right) = plot.figure("double", 70, ncols=2)
    for name, (q, s, r, pdf) in seen.items():
        left.plot(q[q > 1.0], s[q > 1.0], label=name)
        right.plot(r, pdf, label=name)
    left.set_xlabel("q (1/Å)")
    left.set_ylabel("S(q)")
    right.set_xlabel("r (Å)")
    right.set_ylabel("G(r) (1/Å²)")
    left.legend()
    plot.save(fig, "images/total-scattering", formats=("png",))
```

![液态 Cu–Zr 的总结构因子和对分布函数](images/total-scattering.png)

*2000 K 下液态 Cu–Zr 的总结构因子和对分布函数，对十帧取平均。对中子，铜和锆的散射差不多（7.72 和 7.16 fm）。对 X 射线，有 40 个电子的锆比有 29 个电子的铜散射更强。相距较远的 Zr–Zr 原子对因此权重更大，G(r) 的第一个峰向外移动，从约 2.8 Å 移到约 2.9 Å。S(q) 只画出 1 Å⁻¹ 以上的部分。Debye 方法只使用距离小于半个盒子的原子对，所以 q 更小时 S(q) 是错的。*

`result.partial` 给出每对元素在 S(q) − 1 中的份额。在 S(q) 的主峰处，Zr–Zr 对 X 射线贡献约 0.65，对中子贡献约 0.46；Cu–Cu 分别贡献约 0.37 和 0.54。

**同位素。** 对于重水或其他任何同位素，请自己给出散射长度，例如 `weights={"H": 6.6681}`。[`mdapy.elements`](../reference/api/utilities.md) 中有形状因子 `xray_form_factors(elements, q)`，也有各种元素及其同位素的散射长度 `neutron_scattering_lengths(elements, mass_numbers)`。

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `radiation` | str | | | `"xray"` 使用中性原子的形状因子，`"neutron"` 使用天然元素的相干散射长度 |
| `q_max` | float64 | | 1/Å | 最大的 q；用 X 射线时最多为 75.40，这是形状因子的适用范围 |
| `bins` | int32 | 200 | | q 的区间数 |
| `r_max` | float64 | 10.0 | Å | 对分布函数的最大距离 |
| `r_bins` | int32 | 500 | | 距离的区间数 |
| `method` | str | `"direct"` | | 怎样计算 S(q)，与[结构因子](structure-factor.md)相同：对盒子的波矢求和，或者用 `"debye"` 对径向分布函数做变换 |
| `cutoff` | float64 | `None` | Å | 用于 Debye 方法，做变换的径向分布函数的最大距离，与[结构因子](structure-factor.md#parameters)相同 |
| `weights` | dict，从 str 到 float64 | `None` | 电子数或 fm | 用来代替某些元素的形状因子或散射长度的权重 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 的参数是[所有分析共有的](index.md#parameters)。体系需要 `element` 列，盒子必须在每个方向上都是周期性的。只有 Debye 方法可以使用近邻列表，列表的截断半径不能小于 `r_max`，也不能小于 Debye 方法的截断半径。

## 结果 { #results }

`compute` 返回 `TotalScatteringResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `q` | (bins,) float64 | 各区间的中心（1/Å） |
| `s` | (bins,) float64 | 总结构因子 S(q)；用直接法时，没有波矢的区间为 NaN |
| `f` | (bins,) float64 | 全散射 F(q)，单位是电子数² 或 fm² |
| `partial` | dict，从 (str, str) 到 (bins,) float64 | 每对元素 `(a, b)` 在 S(q) − 1 中的份额，`a` 的原子序数不大于 `b` 的，两种顺序都计入；所有份额相加等于 S(q) − 1 |
| `r` | (r_bins,) float64 | 各区间的中心（Å） |
| `g` | (r_bins,) float64 | 加权的径向分布函数 |
| `pdf` | (r_bins,) float64 | 约化对分布函数 G(r)（1/Å²） |
| `weights` | dict | 每种元素在 `q` 处的形状因子，或者它的散射长度 |
| `radiation` | str | `"xray"` 或 `"neutron"` |
| `density` | float64 | 数密度（1/Å³） |
| `transform(r=None, *, q_range=None, lorch=False)` | (len(r),) float64 | G(r)（1/Å²），只由 `q_range` 范围内的 S(q) 计算，与只测量这个范围的实验得到的相同；使用 `lorch` 时，用 Lorch 函数衰减 |

## 错误 { #errors }

遇到下面的情况，构造函数会抛出 `InvalidParameter`：

- `radiation` 或 `method` 未知；
- `q_max` 不为正，或者用 X 射线时大于 75.40 1/Å；
- `bins` 或 `r_bins` 小于 1，或者 `r_max` 不为正；
- `cutoff` 不为正，或者在直接法中给出了它。

如果体系没有 `element` 列，`compute` 会抛出 `MissingProperty`。遇到下面的情况，它会抛出 `InvalidParameter`：

- 盒子不是在每个方向上都是周期性的；
- 某种元素没有权重，`weights` 中也没有给出：X 射线的形状因子到 Cf 为止，而 Tc 等一些元素的散射长度未知；
- 原子的平均权重为零；
- 在直接法中传入了近邻列表，或者近邻列表不合适。

如果 `q_range` 不是递增的，或者低于 `q` 的第一个值，或者高于最后一个值，`transform` 会抛出 `InvalidParameter`。

## 定义 { #definition }

设 $x_a$ 是元素 $a$ 的比例，$w_a$ 是它的权重。用 X 射线时，权重是 [Waasmaier 和 Kirfel (1995)](../reference/references.md#waasmaier1995) 的形状因子 $f_a(q)$；用中子时，是 [Rauch 和 Waschkowski (2003)](../reference/references.md#rauch2003) 的散射长度 $b_a$。设平均权重为 $\langle w \rangle = \sum_a x_a w_a$，[Faber–Ziman 偏结构因子](structure-factor.md#definition)为 $A_{ab}(q)$，则全散射和总结构因子为

$$
F(q) = \sum_{a, b} x_a x_b\, w_a w_b \big[A_{ab}(q) - 1\big], \qquad
S(q) = 1 + \frac{F(q)}{\langle w \rangle^2},
$$

求和对有序的元素对进行。S(q) 在 q 很大时趋于 1（[Faber 和 Ziman 1965](../reference/references.md#faber1965)）。

**实空间。** 径向分布函数 $g_{ab}$ 按同样的方式加权：

$$
g(r) = \frac{\sum_{a,b} x_a x_b\, w_a w_b\, g_{ab}(r)}{\langle w \rangle^2},
\qquad G(r) = 4\pi\rho\, r\, \big[g(r) - 1\big],
$$

这里 $\rho$ 是数密度。用 X 射线时，实空间中的权重是 q = 0 处的形状因子，也就是电子数，与 PDFgui 相同。

**由一段 q 计算。** 实验只能在一段 q 上测量 S(q)。`transform` 像实验那样，由这样的一段计算 G(r)（[Keen 2001](../reference/references.md#keen2001)）：

$$
G(r) = \frac{2}{\pi} \int_{q_\text{min}}^{q_\text{max}} q\, \big[S(q) - 1\big]\,
\sin(qr)\, M(q)\, \mathrm dq ,
$$

使用 `lorch` 时，$M(q) = \sin(\pi q / q_\text{max}) / (\pi q / q_\text{max})$ 是 [Lorch (1969)](../reference/references.md#lorch1969) 的函数，用来减小范围的末端引起的波纹。否则 $M = 1$。

**S(q) 不适用的情况。** 有些元素的散射长度符号相反，取平均时几乎抵消，例如 Ni 和 Ti（10.3 和 −3.37 fm）。这时 S(q) 要除以很小的 $\langle b \rangle^2$，因而比 1 大得多或小得多。用 F(q) 能更好地显示这类数据。

!!! quote "请引用"
    [Faber 和 Ziman (1965)](../reference/references.md#faber1965)；对于所用的权重，引用 [Waasmaier 和 Kirfel (1995)](../reference/references.md#waasmaier1995) 或 [Rauch 和 Waschkowski (2003)](../reference/references.md#rauch2003)。

## 另见 { #see-also }

- [结构因子](structure-factor.md)和[径向分布函数](rdf.md)对每个原子同等计数。
- [粉末衍射](powder-diffraction.md)图给出晶体的 Bragg 峰随角度 2θ 的分布。
- [由实测散射数据得到结构](../simulation/structure-refinement.md)找出 S(q) 或 G(r) 与测量相符的结构。

<!-- translated from eff58c20a85c -->
