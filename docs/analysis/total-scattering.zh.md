# 全散射 { #total-scattering }

`mdapy.analysis.TotalScattering(radiation, q_max, bins=200, *, r_max=10.0,
r_bins=500, method="direct", cutoff=None, weights=None)` 给出 X 射线或中子全散射实验对周期体系的测量量：总结构因子 S(q)（每对元素按其散射强弱加权），以及这类实验报告的对分布函数 G(r)。[结构因子](structure-factor.md)和[径向分布函数](rdf.md)只对原子计数；这里 X 射线按形状因子（约为电子数）给每个原子加权，中子按其原子核的散射长度加权，后者随同位素而异，还可以为负。

X 射线和中子所见的液态 Cu–Zr。这里的势函数 [`EAM.zhou`](../simulation/potentials/eam.md#potentials-of-zhou-johnson-and-wadley) 并未针对这种合金拟合，只是用来演示这些函数的用法：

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

*2000 K 的液态 Cu–Zr，十帧平均。S(q) 从 1 1/Å 画起：Debye 方法只计入相距不超过半个盒子的原子对，更小的 q 处结果因此不可靠。中子看铜和锆大致相同（7.72 和 7.16 fm）；X 射线看锆（40 个电子）比铜（29 个电子）强，因此距离更长的 Zr–Zr 对权重更大，G(r) 的第一峰向外移，从 2.78 到 2.93 Å。*

`result.partial` 给出每对元素在 S(q) − 1 中的份额：在其峰处 Zr–Zr 对 X 射线达 0.65、对中子达 0.46，Cu–Cu 为 0.37 和 0.54。对重水或任意同位素，给出其散射长度 `weights={"H": 6.6681}`；[`mdapy.elements`](../reference/api/utilities.md) 提供形状因子 `xray_form_factors(elements, q)` 以及元素及其同位素的散射长度 `neutron_scattering_lengths(elements, mass_numbers)`。

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `radiation` | str | | | `"xray"`，中性原子的形状因子；或 `"neutron"`，天然元素的相干散射长度 |
| `q_max` | float64 | | 1/Å | 最大的 q；X 射线时至多 75.40，即其形状因子的适用范围 |
| `bins` | int32 | 200 | | q 的分箱数 |
| `r_max` | float64 | 10.0 | Å | 对分布函数的最大距离 |
| `r_bins` | int32 | 500 | | 距离的分箱数 |
| `method` | str | `"direct"` | | S(q) 的计算方式，同[结构因子](structure-factor.md)：对盒子的波矢求和，或 `"debye"`，对径向分布函数做变换 |
| `cutoff` | float64 | `None` | Å | Debye 方法的最大距离 |
| `weights` | dict of str to float64 | `None` | electrons or fm | 替换某些元素由辐射给出的权重 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 接收[所有分析](index.md#parameters)都有的参数；体系需要 `element` 列和各方向周期的盒子。

## 结果 { #results }

返回 `TotalScatteringResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `q` | (bins,) float64 | 分箱中心（1/Å） |
| `s` | (bins,) float64 | 总结构因子 S(q)；直接法中没有波矢的分箱为 NaN |
| `f` | (bins,) float64 | 全散射 F(q)（electrons² 或 fm²） |
| `partial` | dict of (str, str) to (bins,) float64 | 每对元素 `(a, b)` 在 S(q) − 1 中的份额，两种顺序都计入 |
| `r` | (r_bins,) float64 | 分箱中心（Å） |
| `g` | (r_bins,) float64 | 加权的径向分布函数 |
| `pdf` | (r_bins,) float64 | 约化对分布函数 G(r)（1/Å²） |
| `weights` | dict | 每种元素在 `q` 处的形状因子，或其散射长度 |
| `radiation` | str | `"xray"` 或 `"neutron"` |
| `density` | float64 | 数密度（1/Å³） |
| `transform(r=None, *, q_range=None, lorch=False)` | (len(r),) float64 | 由 q 的某一范围内的 S(q) 得到 G(r)，如只测量该范围的实验所给出的那样，需要时在其两端用 Lorch 函数阻尼 |

## 错误 { #errors }

`radiation` 或 `method` 未知，以及 X 射线的 `q_max` 超过 75.40 1/Å 时，`TotalScattering` 抛出 `InvalidParameter`；没有 `element` 列时 `compute` 抛出 `MissingProperty`，元素没有形状因子（Cf 之后）或没有已知散射长度（如 Tc）、权重平均为零或盒子非周期时抛出 `InvalidParameter`。

## 定义 { #definition }

记 $x_a$ 为元素 $a$ 的比例，$w_a$ 为其权重，即 [Waasmaier and Kirfel (1995)](../reference/references.md#waasmaier1995) 的形状因子 $f_a(q)$ 或 [Rauch and Waschkowski (2003)](../reference/references.md#rauch2003) 的散射长度 $b_a$，$\langle w \rangle = \sum_a x_a w_a$，$A_{ab}(q)$ 为 [Faber–Ziman 偏因子](structure-factor.md#definition)，则全散射和总结构因子为

$$
F(q) = \sum_{a, b} x_a x_b\, w_a w_b \big[A_{ab}(q) - 1\big], \qquad
S(q) = 1 + \frac{F(q)}{\langle w \rangle^2},
$$

求和遍历有序对，因此大 q 时 S(q) 趋于 1（[Faber and Ziman 1965](../reference/references.md#faber1965)）。在实空间中径向分布函数 $g_{ab}$ 以同样方式加权，

$$
g(r) = \frac{\sum_{a,b} x_a x_b\, w_a w_b\, g_{ab}(r)}{\langle w \rangle^2},
\qquad G(r) = 4\pi\rho\, r\, \big[g(r) - 1\big],
$$

X 射线取 q = 0 处的形状因子（即电子数），与 PDFgui 相同。`transform` 像实验那样由 S(q) 给出同一函数（[Keen 2001](../reference/references.md#keen2001)）：

$$
G(r) = \frac{2}{\pi} \int_{q_\text{min}}^{q_\text{max}} q\, \big[S(q) - 1\big]\,
\sin(qr)\, M(q)\, \mathrm dq ,
$$

其中 $M(q) = \sin(\pi q / q_\text{max}) / (\pi q / q_\text{max})$ 是 [Lorch (1969)](../reference/references.md#lorch1969) 的函数，用来抑制截断范围造成的起伏，或取 $M = 1$。散射长度几乎相消的元素（如 Ni 和 Ti，10.3 和 −3.37 fm）的中子 S(q) 要除以很小的 $\langle b \rangle^2$，因而大幅偏离 1；F(q) 能更好地显示这类数据。

!!! quote "请引用"
    [Faber and Ziman (1965)](../reference/references.md#faber1965)，权重另引 [Waasmaier and Kirfel (1995)](../reference/references.md#waasmaier1995) 或 [Rauch and Waschkowski (2003)](../reference/references.md#rauch2003)。

<!-- translated from 9aa68545c412 -->
