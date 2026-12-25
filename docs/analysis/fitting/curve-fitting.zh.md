# 曲线拟合 { #curve-fitting }

分析数据时，常常需要一条曲线的参数，例如关联函数的衰减时间、峰的宽度或激活能。`mdapy.fitting` 用最小二乘法求出这些参数，并返回它们的标准误差、协方差以及残差。函数有三个：

- `fit_polynomial` 拟合一个变量的多项式。
- `fit_surface` 拟合两个变量的多项式。
- `fit_curve` 拟合任何带参数的函数。

下面的例子用高斯函数拟合径向分布函数的第一个峰：

```python
import numpy as np
from mdapy.analysis import RadialDistributionFunction
from mdapy.build import build_crystal
from mdapy.fitting import fit_curve, gaussian

# 铜的每个原子按 0.1 Å 的正态分布扰动
copper = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 8))
rng = np.random.default_rng(0)
shaken = copper.with_columns(
    positions=copper["positions"] + rng.normal(0, 0.1, (len(copper), 3))
)
rdf = RadialDistributionFunction(cutoff=4.0, bins=200).compute(shaken)

first = (rdf.r > 2.0) & (rdf.r < 3.1)  # 第一峰
peak = fit_curve(gaussian, rdf.r[first], rdf.g[first])
peak["center"]  # Å，2.548
peak[
    "width"
]  # Å，0.143：两个原子各扰动 0.1 Å，其距离的弥散为 0.1 √2
peak.errors  # 振幅、中心和宽度的标准误差
```

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(rdf.r, rdf.g, label="g(r)")
    ax.plot(rdf.r[first], peak(rdf.r[first]), "--", label="Gaussian fit")
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("g(r)")
    ax.legend()
    plot.save(fig, "images/curve-fitting", formats=("png",))
```

![对径向分布函数的第一个峰拟合的高斯函数](images/curve-fitting.png)

*铜的径向分布函数，原子有 0.1 Å 的随机位移，以及对第一个峰拟合的高斯函数。*

## 多项式和曲面 { #polynomials-and-surfaces }

拟合多项式不需要初始猜测。下面的例子先拟合晶体体积随温度的变化，再用曲面拟合随机点处的值：

```python
from mdapy.fitting import fit_polynomial, fit_surface

temperature = np.array([300.0, 500, 700, 900, 1100])  # K
volume = np.array([11.81, 11.90, 12.00, 12.11, 12.24])  # Å³ 每原子
line = fit_polynomial(temperature, volume, 2)
line.coefficients  # 1、T 和 T² 的系数
line.errors  # 它们的标准误差
line(800.0), line(800.0, 1)  # 800 K 处的体积及其斜率

x, y = rng.random((2, 50))
z = 1 + 2 * x - y + 0.5 * x * y
surface = fit_surface(x, y, z, 2)  # 所有 i + j 不超过 2 的项 x^i y^j
surface.powers  # (6, 2)：各项的幂次 (i, j)
(
    surface(0.5, 0.5),
    surface(0.5, 0.5, dx=1),
)  # 1.625 和 2.25：数值和沿 x 的斜率
```

## 参数 { #parameters }

`fit_polynomial(x, y, degree, *, sigma=None, absolute_sigma=False)` 和 `fit_surface(x, y, z, degree, *, sigma=None, absolute_sigma=False)`：

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `x`、`y` | (n,) float64 | | 对于 `fit_polynomial`，是各点和相应的值；对于 `fit_surface`，是各点的两个坐标，而 `z` 是相应的值 |
| `degree` | int32 | | 次数；对于曲面，是各项的总次数。系数的个数不能多于点数 |
| `sigma` | (n,) float64 | `None` | 各个值的标准差 σ；拟合时每个残差除以它的 σ。默认所有值的权重相同 |
| `absolute_sigma` | bool | `False` | `True`：计算误差时把 σ 当作真实的标准差；`False`：缩放误差，使残差的方差为一 |

`fit_curve(model, x, y, guess=None, *, sigma=None, absolute_sigma=False, max_steps=500, tolerance=1e-12)`：

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `model` | `Model` 或可调用对象 | | `MODELS` 之一、你自己的 `Model`，或函数 `f(x, *parameters)` |
| `x` | 数组 | | 各点，形式与函数接受的相同：(n,) float64，对于多个变量的函数可以是任何数组 |
| `y` | (n,) float64 | | 各点的值 |
| `guess` | (p,) float64 | `None` | 参数的初始猜测。各模型自带猜测；普通函数需要你给出 |
| `sigma`、`absolute_sigma` | | | 同上 |
| `max_steps` | int32 | 500 | 最大步数 |
| `tolerance` | float64 | 1e-12 | 如果一步使平方和的相对变化小于该值，拟合就收敛 |

内置的模型如下，其中 x 是曲线的自变量，参数按函数中的顺序排列：

| 模型 | 函数 | 参数 |
|---|---|---|
| `exponential` | A e<sup>−x/τ</sup> | `amplitude`、`time` |
| `stretched_exponential` | A e<sup>−(x/τ)<sup>β</sup></sup> | `amplitude`、`time`、`exponent` |
| `gaussian` | A e<sup>−(x−μ)²/2w²</sup> | `amplitude`、`center`、`width` |
| `lorentzian` | A w² / ((x−μ)² + w²) | `amplitude`、`center`、`width` |
| `arrhenius` | A e<sup>−E/k<sub>B</sub>T</sup>，其中 x 是温度 T（K），E 的单位是 eV，k<sub>B</sub> 是 Boltzmann 常数 | `prefactor`、`energy` |
| `power_law` | A x<sup>b</sup> | `prefactor`、`exponent` |

`Model(name, function, parameters, guess=None)` 用你自己的函数创建模型。`parameters` 是各参数的名称，顺序与函数接受它们的顺序相同。可选的 `guess(x, y)` 是一个函数，由数据猜测参数。

## 结果 { #results }

这三个函数分别返回 `PolynomialFit`、`SurfaceFit` 和 `CurveFit`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `coefficients` | (k,) float64 | `PolynomialFit`：1、x、x²、…… 的系数；`SurfaceFit`：`powers` 中各项的系数 |
| `powers` | (k, 2) int64 | `SurfaceFit`：每一项 x<sup>i</sup> y<sup>j</sup> 的幂次 (i, j) |
| `parameters` | (p,) float64 | `CurveFit`：拟合得到的参数，也可以按名称读取，例如 `fit["width"]` |
| `model` | `Model` | `CurveFit`：函数及其参数的名称 |
| `errors` | float64 | 标准误差；参数个数与值的个数相同时为 NaN，因为没有多余的值可用来估计误差 |
| `covariance` | float64 | 系数或参数的协方差 |
| `residuals` | (n,) float64 | 各个值减去拟合值 |
| `r_squared` | float64 | 决定系数，完全拟合时为 1 |
| `steps` | int32 | `CurveFit`：拟合的步数 |
| `fit(x)` | float64 | 拟合曲线在各点 x 处的值；要得到导数，对 `PolynomialFit` 使用 `fit(x, derivative)`，对 `SurfaceFit` 使用 `fit(x, y, dx=, dy=)` |

也可以由已知的系数创建多项式或曲面，用来计算任意点处的值和导数，方法是 `PolynomialFit(coefficients, covariance, residuals, r_squared)` 和 `SurfaceFit(powers, coefficients, covariance, residuals, r_squared)`。

## 错误 { #errors }

遇到下面的情况，这些函数会抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)：

- 有的值不是有限的，或者形状不对；
- 次数超出范围；
- 某个 σ 不是正数；
- 普通函数没有给出初始猜测，或者猜测的长度不对；
- 函数在初始猜测处的值不是有限的；
- 拟合在 `max_steps` 步内没有收敛。

## 定义 { #definition }

拟合使加权残差的平方和最小，

$$
\chi^2 = \sum_{i=1}^{n} \frac{\left(y_i - f(x_i; \mathbf p)\right)^2}{\sigma_i^2},
$$

求和遍及 $n$ 个点 $x_i$，相应的值为 $y_i$。这里 $f$ 是多项式、曲面或函数，它的 $p$ 个参数为 $\mathbf p$；$\sigma_i$ 是 $y_i$ 的不确定度，即 `sigma`，默认为 1。多项式和曲面对系数是线性的，不需要迭代。`fit_curve` 使用 Levenberg–Marquardt 方法，从初始猜测出发。

参数的协方差是 $(J^\mathsf{T} W J)^{-1}$。这里 $J$ 是 $f(x_i; \mathbf p)$ 对各参数的导数组成的 $n \times p$ 矩阵，$W$ 是由权重 $1/\sigma_i^2$ 组成的对角矩阵。不使用 `absolute_sigma` 时，协方差还要乘以残差的方差 $\chi^2/(n - p)$。

## 另见 { #see-also }

- [插值](interpolation.md)得到通过每个值的曲线。
- [状态方程](equation-of-state.md)对几个体积下的能量做拟合。

<!-- translated from a6ba666fbe52 -->
