# 曲线拟合 { #curve-fitting }

`mdapy.fitting` 用最小二乘法对数值拟合曲线：`fit_polynomial` 拟合一元多项式，`fit_surface` 拟合二元多项式，`fit_curve` 拟合任意带参数的函数，例如关联的衰减、分布的峰或温度规律。每个函数都给出参数及其标准误差和协方差，以及残差。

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

![拟合到径向分布函数第一峰的高斯函数](images/curve-fitting.png)

*扰动铜的径向分布函数和拟合到其第一峰的高斯函数。*

## 多项式和曲面 { #polynomials-and-surfaces }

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
| `x`, `y` | (n,) float64 | | 数据点；对 `fit_surface` 是它们的两个坐标，`z` 是数值 |
| `degree` | int32 | | 次数，或曲面各项的总次数，系数个数少于数据点数 |
| `sigma` | (n,) float64 | `None` | 数值的标准差，以 1/σ 加权；默认全部相等 |
| `absolute_sigma` | bool | `False` | 把 σ 当作真实标准差来计算误差；否则缩放误差使残差具有单位方差 |

`fit_curve(model, x, y, guess=None, *, sigma=None, absolute_sigma=False, max_steps=500, tolerance=1e-12)`：

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `model` | `Model` or callable | | `MODELS` 之一、一个 `Model`，或函数 `f(x, *parameters)` |
| `x` | array | | 数据点，按函数接收的方式：(n,) float64，多元函数时为任意数组 |
| `y` | (n,) float64 | | 数值 |
| `guess` | (p,) float64 | `None` | 参数的初始猜测；默认为模型的猜测，普通函数必须给出 |
| `sigma`, `absolute_sigma` | | | 同上 |
| `max_steps` | int32 | 500 | 最大步数 |
| `tolerance` | float64 | 1e-12 | 当一步使平方和的变化小于平方和的这一比例时拟合收敛 |

下列模型以 x 为曲线自变量，参数顺序与函数中一致：

| 模型 | 函数 | 参数 |
|---|---|---|
| `exponential` | A e<sup>−x/τ</sup> | `amplitude`, `time` |
| `stretched_exponential` | A e<sup>−(x/τ)<sup>β</sup></sup> | `amplitude`, `time`, `exponent` |
| `gaussian` | A e<sup>−(x−μ)²/2w²</sup> | `amplitude`, `center`, `width` |
| `lorentzian` | A w² / ((x−μ)² + w²) | `amplitude`, `center`, `width` |
| `arrhenius` | A e<sup>−E/k<sub>B</sub>T</sup>，x 为温度 T（K），E 单位为 eV，k<sub>B</sub> 为 Boltzmann 常数 | `prefactor`, `energy` |
| `power_law` | A x<sup>b</sup> | `prefactor`, `exponent` |

`Model(name, function, parameters, guess=None)` 由函数构造模型：`parameters` 按函数接收顺序给参数命名，`guess(x, y)`（若给出）由数据猜测它们。

## 结果 { #results }

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `coefficients` | (k,) float64 | `PolynomialFit` 的 1、x、x² 等的系数；`SurfaceFit` 的 `powers` 中各项的系数 |
| `powers` | (k, 2) int64 | `SurfaceFit` 每项 x<sup>i</sup> y<sup>j</sup> 的幂次 (i, j) |
| `parameters` | (p,) float64 | `CurveFit` 拟合出的参数，也可按名称访问：`fit["width"]` |
| `model` | `Model` | `CurveFit` 的函数及其参数名称 |
| `errors` | float64 | 标准误差，数据点与参数一样多、无从估计时为 NaN |
| `covariance` | float64 | 系数或参数的协方差 |
| `residuals` | (n,) float64 | 数值减去拟合值 |
| `r_squared` | float64 | 决定系数，完美拟合时为 1 |
| `steps` | int32 | `CurveFit` 拟合所用的步数 |
| `fit(x)` | float64 | 各点处的拟合曲线；`PolynomialFit` 的 `fit(x, derivative)` 和 `SurfaceFit` 的 `fit(x, y, dx=, dy=)` 还给出导数 |

`PolynomialFit(coefficients, covariance, residuals, r_squared)` 和 `SurfaceFit(powers, coefficients, covariance, residuals, r_squared)` 由给定系数构造多项式或曲面，可在任意点求值和导数。

## 错误 { #errors }

数值不是有限值或形状不对、次数超出范围、σ 不为正、普通函数没有猜测、猜测长度不对、函数在猜测处不是有限值，以及拟合在 `max_steps` 步内未收敛时，抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)。

## 定义 { #definition }

拟合使加权残差的平方和

$$
\chi^2 = \sum_{i=1}^{n} \frac{\left(y_i - f(x_i; \mathbf p)\right)^2}{\sigma_i^2},
$$

在数值为 $y_i$ 的 $n$ 个点 $x_i$ 上最小，其中 $f$ 是带 $p$ 个参数 $\mathbf p$ 的多项式、曲面或函数，$\sigma_i$ 是 $y_i$ 的不确定度（`sigma`，默认为 1）。多项式和曲面对系数是线性的，一次解出；`fit_curve` 从猜测出发按 Levenberg–Marquardt 方法迭代。参数的协方差为 $(J^\mathsf{T} W J)^{-1}$，其中 $J$ 是 $f(x_i; \mathbf p)$ 对参数导数的 $n \times p$ 矩阵，$W$ 是权重 $1/\sigma_i^2$ 的对角矩阵；除非给 `absolute_sigma`，再乘以残差方差 $\chi^2/(n - p)$。

## 另见 { #see-also }

- [插值](interpolation.md)：曲线经过每个数值。
- [状态方程](equation-of-state.md)：拟合到不同体积下的能量。

<!-- translated from 0d5fff044980 -->
