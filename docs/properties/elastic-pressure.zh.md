# 压强下的弹性常数和三阶弹性常数

晶体受压时，弹性常数会改变。`pressure_elastic_constants` 把晶体依次弛豫到你列出的每个压强，计算那里的[弹性常数](elastic-constants.md)，并指出晶体在多大的压强以内是力学稳定的。

`third_order_elastic_constants` 只需要静止的晶体。它使晶体产生百分之几的应变，测量应力偏离胡克定律多少。三阶弹性常数描述的就是这种偏离，由它们还可以知道普通弹性常数随压强变化的快慢。

下面的例子对钨计算这两种量，并把结果画出来：

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.elastic import (
    pressure_elastic_constants,
    third_order_elastic_constants,
)
from mdapy.simulation import minimize
from mdapy.visualization import plot

potential = EAM.zhou(["W"])
crystal = build_crystal("bcc", 3.165, elements="W")
crystal = minimize(crystal, potential, cell="full", max_stress=1e-4).system

rest = third_order_elastic_constants(crystal, potential)
print(rest.third[0, 0, 0], rest.third[0, 0, 1])  # C111 和 C112，单位 GPa
slopes = rest.pressure_derivatives()
print(slopes[0, 0], slopes[0, 1], slopes[3, 3])  # C11、C12 和 C44 的导数

pressures = np.linspace(0, 240, 25)  # GPa
result = pressure_elastic_constants(crystal, potential, pressures)
print(result.stability_limits())  # GPa

with plot.style():
    fig, (left, right) = plot.figure("double", nrows=1, ncols=2)
    for name, (i, j) in {"C11": (0, 0), "C12": (0, 1), "C44": (3, 3)}.items():
        (line,) = left.plot(pressures, result.constants[:, i, j], label=name)
        tangent = rest.second[i, j] + slopes[i, j] * pressures
        left.plot(pressures, tangent, ":", color=line.get_color())
    left.set_ylabel("Elastic constant (GPa)")
    c = result.constants
    right.plot(pressures, c[:, 0, 0] - c[:, 0, 1], label="C11 − C12")
    right.plot(pressures, 2 * c[:, 3, 3], label="2 C44")
    right.axhline(0, color="0.6", linewidth=0.8)
    right.axvline(result.stability_limits()[0], color="0.6", linestyle="--")
    right.set_ylabel("Stiffness (GPa)")
    for ax, label in ((left, "a"), (right, "b")):
        ax.set_xlabel("Pressure (GPa)")
        ax.legend()
        plot.panel_label(ax, label)
    fig.savefig("images/elastic-pressure.png", dpi=200)
```

```text
-4127.693136451857 -1146.0068800746658
5.334394598969588 4.448899940691861 1.6691366394398393
[178.31650746]
```

![钨的弹性常数随压强的变化，以及失稳的位置](images/elastic-pressure.png)

*受压的钨，使用 Zhou 等人的 EAM 势函数。a：弹性常数（实线），以及由静止晶体的三阶弹性常数预测的直线（点线）。C44 始终沿着它的直线，C11 在约 20 GPa 处开始偏离。b：晶体抵抗形状改变的两种刚度。C11 − C12 在 178 GPa 降为零（虚线）。超过这个压强后，立方晶胞沿一个轴伸长、沿另外两个轴缩短，焓就会降低，这正是 Bain 路径上从 bcc 通向 fcc 的应变。这个极限是该势函数的性质，而该势函数是为零压附近的金属拟合的。所以，这样的曲线也能说明一个势函数在多大的压强以内可信。*

## 这里的弹性常数指什么 { #which-constants-these-are }

在压强下，弹性常数有不止一种定义，它们的数值相差压强项。MDAPY 返回的是**应力-应变系数** $B$，也叫 Birch 系数，即受压晶体的单位微小应变引起的应力变化。它们决定

- 压强下的声速；
- 体积模量 $-V\,dP/dV$，以及 `ElasticResult` 的其他所有模量；
- 晶体的稳定性。

把受压的晶体交给 [`elastic_constants`](elastic-constants.md)，返回的是同样的系数，[有限温度](thermal-elastic.md)的函数也是如此。

另一种常见的定义，是能量对 Lagrange 应变的二阶导数 $C$。对压强 $P$ 下的立方晶体，$C_{11} = B_{11} + P$，$C_{12} = B_{12} - P$，$C_{44} = B_{44} + P$。压强为零时，两种定义一致。与论文比较时，请先确认论文用的是哪一种定义。

## 参数 { #parameters }

### 压强下 { #under-pressure }

`pressure_elastic_constants(system, calculator, pressures, *, strain=1e-3, max_force=1e-4, max_stress=1e-3, max_steps=5000, symmetry=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 各方向都周期的晶体，需要有 `mass` 或 `element` 列。不必事先弛豫 |
| `calculator` | `Calculator` | | | 计算能量、力和维里 |
| `pressures` | (P,) float64 | | GPa | 各个压强。负值表示把晶体拉开。每个压强都从前一个压强的晶体开始弛豫，因此请按路径的顺序排列 |
| `strain` | float64 | 1e-3 | | 应变的大小，与 [`elastic_constants`](elastic-constants.md#parameters) 相同 |
| `max_force` | float64 | 1e-4 | eV/Å | 每次弛豫结束时剩余的最大力 |
| `max_stress` | float64 | 1e-3 | GPa | 弛豫后晶体的压强与所需压强之间允许的最大差别 |
| `max_steps` | int32 | 5000 | | 每次弛豫的最大步数 |
| `symmetry` | bool 或 `None` | `None` | | 是否利用由 [spglib](../analysis/space-group.md) 找到的晶体对称性。`None` 等同于 `True` |

已经失稳的晶体，只要盒子可以改变形状，就会变成另一种结构。因此在使用 `symmetry` 时，MDAPY 让立方晶体的盒子保持立方，这样超过极限以后仍能继续计算弹性常数。其他晶体用 [`minimize`](../simulation/minimize.md) 的 `cell="full"` 弛豫。

### 三阶 { #of-third-order }

`third_order_elastic_constants(system, calculator, *, strain=0.02, relax=True, max_force=1e-4, max_steps=5000, symmetry=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 各方向都周期的晶体。请先弛豫盒子 |
| `calculator` | `Calculator` | | | 计算维里；弛豫原子位置时还计算能量和力 |
| `strain` | float64 | 0.02 | | 应变取两种大小，这是其中较大的 $h$，按应变张量的范数计。另一种是 $h/2$ |
| `relax` | bool | `True` | | 原子在每个有应变的盒子中弛豫，还是保持在盒子中的相对位置 |
| `max_force` | float64 | 1e-4 | eV/Å | 每次弛豫结束时剩余的最大力。如果应变产生的最大力的 10<sup>−4</sup> 小于 `max_force`，就以它为限，但不会低于 `max_force` 的 10<sup>−3</sup> |
| `max_steps` | int32 | 5000 | | 每次弛豫的最大步数 |
| `symmetry` | bool 或 `None` | `None` | | 是否利用晶体的对称性。`None` 等同于 `True` |

MDAPY 根据晶体的对称性找出需要的应变。铜、硅这样的立方晶体需要计算 9 个晶胞，hcp 需要 19 个，没有对称性的晶体需要 45 个。所有晶类的对称性都能利用。

**用 DFT 计算。** 要注意三点：

- 三阶弹性常数来自应力的二阶差分，应力的噪声会因此放大。如果每个应力的误差为 0.001 GPa，立方晶体的三阶弹性常数在 `strain=0.02` 时的不确定度约为 40 GPa，在 `strain=0.04` 时约为 12 GPa。请使用 0.03 到 0.05 的应变，并让[自洽迭代](../dft/scf.md)收敛得足够严格。
- [`DFT`](../dft/dft.md) 对所有应变和所有压强都沿用 `system` 的 k 点网格。如果把晶体压缩得很多，请选择对最小的晶胞也足够密的网格。`VASP` 不会保持网格，因此要给它 `kpoints`。
- 计算三阶时，没有应变的晶体会一直弛豫到力小于 `max_force` 的 1%。如果晶体中有可以自由移动的原子，而力达不到这样的精度，请把 `max_force` 设得大一些。

**使用在截断半径处突然截断的势函数时**，有些近邻会随应变越过截断半径，它们对三阶弹性常数的破坏比对二阶更大。从估计的误差可以看出这一点：`strain` 减半时，误差不再下降。

## 结果 { #results }

### 压强下 { #results-under-pressure }

`pressure_elastic_constants` 返回 `PressureElasticResult`，每个压强对应一项：

| 属性或方法 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `pressures` | (P,) float64 | GPa | 各个压强 |
| `volumes` | (P,) float64 | Å<sup>3</sup> | 每个原子的体积 |
| `constants` | (P, 6, 6) float64 | GPa | 弹性常数，按 Voigt 顺序 xx、yy、zz、yz、xz、xy |
| `stability` | (P,) float64 | GPa | 晶体抵抗各种应变的刚度中最小的一个。它为负时，晶体不稳定 |
| `stability_limits()` | (M,) float64 | GPa | `stability` 变号处的压强，在你给出的压强之间按直线插值。没有变号时为空 |
| `results` | `ElasticResult` 的元组 | | 每个压强下的弹性常数，带有[模量](elastic-constants.md#results)、声速和最软的应变 |
| `systems` | `System` 的元组 | | 弛豫后的晶体 |

如果晶体不能弛豫到某个压强，或者在途中失去了对称性，MDAPY 会发出警告，并返回在它之前的各个压强的结果。拉伸超过晶体的理想强度时就会这样：晶体在任何体积下都承受不住这个拉力。

要看晶体以什么方式失稳，可以查看它最软的应变：

<!-- skip-test -->
```python
last = result.results[-1]
stiffnesses, strains = last.strain_modes()
strains[0]  # (3, 3)，刚度最小的应变，刚度为 stiffnesses[0]
last.sound_velocities(result.systems[-1], [1, 1, 0])  # km/s，不稳定的波为 NaN
```

### 三阶 { #results-of-third-order }

`third_order_elastic_constants` 返回 `ThirdOrderElasticResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `second` | (6, 6) float64 | 由同一组应变得到的二阶弹性常数 $C_{ij}$，单位 GPa。对静止的晶体，它们就是 `elastic_constants` 的弹性常数 |
| `third` | (6, 6, 6) float64 | 三阶弹性常数 $C_{ijk}$，单位 GPa，按 Voigt 顺序 |
| `second_errors`、`third_errors` | (6, 6) 和 (6, 6, 6) float64 | 误差的估计，单位 GPa：弹性常数与只用较小应变所得结果的差别。它们通常比真实误差大得多 |
| `stress` | (3, 3) float64 | 晶体的应力，单位 GPa，应当为零 |
| `cells` | int32 | 计算过的晶胞数 |
| `pressure_derivatives()` | (6, 6) float64 | `pressure_elastic_constants` 所返回的弹性常数对压强的导数，无单位 |
| `bulk_modulus_derivative()` | float64 | 体积模量对压强的导数 $B'$，与[状态方程](../analysis/fitting/equation-of-state.md)中的相同 |

要检查 `strain` 是否合适，请看 `third_errors`。如果其中最大的超过最大弹性常数的百分之几，就把应变减半。如果减半后误差反而变大，说明噪声占主导，这时应当用更大的应变，或者收敛得更严格。

## 定义 { #definition }

**三阶。** 体积为 $V$ 的晶胞按 Lagrange 应变 $\eta$ 变形，即乘以 $F = \sqrt{1 + 2\eta}$，然后弛豫其中的原子。单位体积的能量和它的导数，即第二 Piola–Kirchhoff 应力 $S$，为

$$
\frac{E(\eta)}{V} = \frac{E(0)}{V} + S_i(0)\,\eta_i + \tfrac12 C_{ij}\,\eta_i\eta_j
+ \tfrac16 C_{ijk}\,\eta_i\eta_j\eta_k + \dots, \qquad
S = \det(F)\, F^{-1}\sigma F^{-1},
$$

对重复下标求和。下标取 Voigt 分量，剪切采用工程应变，$\sigma$ 是变形后晶体的应力，拉伸为正（[Brugger (1964)](../reference/references.md#brugger1964)）。对应变的每个方向 $n$，MDAPY 计算 $\eta = \pm h n$ 和 $\pm h n / 2$ 处的 $S$。差分

$$
\frac{S_i(tn) - S_i(-tn)}{2t} = C_{ij}\, n_j + O(t^2), \qquad
\frac{S_i(tn) + S_i(-tn) - 2S_i(0)}{t^2} = C_{ijk}\, n_j n_k + O(t^2)
$$

在 $t = h$ 和 $t = h/2$ 处求值，再外推到 $t = 0$。在所有具有该晶体对称性的弹性常数中，用最小二乘法拟合出与它们最符合的一组。

**压强下。** 设受压晶体的应力为 $\sigma$，它的微小应变为 $\varepsilon$，应力-应变系数为

$$
B_{ijkl} = \frac{\partial \sigma_{ij}}{\partial \varepsilon_{kl}}
= C_{ijkl} - P(\delta_{ik}\delta_{jl} + \delta_{il}\delta_{jk} - \delta_{ij}\delta_{kl}),
$$

其中 $i, j, k, l$ 是笛卡尔下标，$C_{ijkl}$ 是能量对受压晶体的 Lagrange 应变的二阶导数，$\delta_{ik}$ 在 $i = k$ 时为 1，否则为 0（[Barron 和 Klein (1965)](../reference/references.md#barron1965)）。在密度为 $\rho$ 的晶体中，沿单位矢量 $\mathbf n$ 的声速 $v$ 是下面方程的解：

$$
\det\left(B_{ijkl}\, n_j n_l - \rho v^2 \delta_{ik}\right) = 0 .
$$

**稳定性。** 如果任何微小应变都使焓升高，晶体就是稳定的，也就是说，对所有应变 $\varepsilon_{ij} B_{ijkl}\, \varepsilon_{kl}$ 都为正（[Wang 等 (1995)](../reference/references.md#wang1995)）。把 $B$ 看作对称张量之间的映射，`stability` 是它的最小特征值。立方晶体的特征值为 $B_{11} + 2B_{12}$、$B_{11} - B_{12}$ 和 $2B_{44}$，所以稳定条件是

$$
B_{11} + 2B_{12} > 0, \quad B_{11} - B_{12} > 0, \quad B_{44} > 0
\quad\Longleftrightarrow\quad
C_{11} + 2C_{12} + P > 0, \quad C_{11} - C_{12} - 2P > 0, \quad C_{44} - P > 0 .
$$

这些条件只涉及晶体各个晶胞都相同的应变。晶体也可能更早因为一个短波长的波而失稳，这表现为[声子](phonons.md)的虚频。它还可能在远未失稳时就转变为焓更低的结构。

**对压强的导数。** 压强稍微增大时，单位压强使晶体产生应变 $e = -B^{-1}\mathbf 1$。新的弹性常数由 $C_{ijk}$ 以及 $e$ 引起的坐标轴变换和体积变化得到。对零压下的立方晶体，

$$
\begin{aligned}
B_{11}' &= -\frac{2C_{11} + 2C_{12} + C_{111} + 2C_{112}}{C_{11} + 2C_{12}}, \\
B_{12}' &= \frac{C_{11} + C_{12} - 2C_{112} - C_{123}}{C_{11} + 2C_{12}}, \\
B_{44}' &= -\frac{C_{11} + 2C_{12} + C_{44} + C_{144} + 2C_{155}}{C_{11} + 2C_{12}}.
\end{aligned}
$$

## 错误 { #errors }

以下情况两个函数都抛出 `InvalidParameter`：

- 盒子不是各方向都周期，因此也不接受[二维薄片](sheets.md)；
- `strain` 不为正，或计算三阶时大于 0.2；
- 计算器不能计算所需的量；
- 有应变的晶胞在 `max_steps` 步内没有弛豫收敛。

`pressures` 为空或不是有限值，或者晶体不能弛豫到第一个压强时，`pressure_elastic_constants` 也抛出该异常。晶体的应力不是静水压强时，方法 `pressure_derivatives` 和 `bulk_modulus_derivative` 抛出该异常。

<!-- translated from cfd80ab45047 -->
