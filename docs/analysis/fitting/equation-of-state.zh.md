# 状态方程 { #equations-of-state }

`mdapy.fitting.fit_eos(volumes, energies, *, form="birch_murnaghan")` 对不同体积下的能量拟合状态方程：给出能量最小值、该处的体积、体模量及其对压强的导数（带标准误差），以及任意体积下的能量和压强。

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.fitting import fit_eos

potential = EAM.zhou(["Cu"])
a = np.linspace(3.45, 3.80, 11)
cells = [build_crystal("fcc", s, elements="Cu") for s in a]
volumes = a**3 / 4  # Å³ 每原子
energies = np.array([potential.compute(c, ("energy",)).energy / 4 for c in cells])

eos = fit_eos(volumes, energies)
eos.v0, eos.e0  # 11.80 Å³ 和 -3.540 eV 每原子
eos.b0, eos.b0_prime  # 131.7 GPa 和 4.7
eos.errors  # e0、v0、b0 (GPa) 和 b0_prime 的误差
eos.pressure(11.0)  # GPa，受压状态
vinet = fit_eos(volumes, energies, form="vinet")
```

```python
from mdapy.visualization import plot

fine = np.linspace(volumes.min(), volumes.max(), 200)
with plot.style():
    fig, (top, bottom) = plot.figure("single", 100, nrows=2, sharex=True)
    top.plot(volumes, energies, "o", label="EAM")
    top.plot(fine, eos.energy(fine), label="Birch–Murnaghan")
    top.set_ylabel("Energy (eV/atom)")
    top.legend()
    bottom.plot(fine, eos.pressure(fine))
    bottom.axhline(0, color="0.6", lw=0.8)
    bottom.set_ylabel("Pressure (GPa)")
    bottom.set_xlabel("Volume (Å³/atom)")
    plot.save(fig, "images/equation-of-state", formats=("png",))
```

![铜的能量和压强随体积的变化](images/equation-of-state.png)

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `volumes` | (n,) float64 | | Å³ | 五个或更多体积，晶胞的或每原子的 |
| `energies` | (n,) float64 | | eV | 这些体积下的能量，与体积同为晶胞或每原子的 |
| `form` | str | `"birch_murnaghan"` | | `FORMS` 之一：`"birch_murnaghan"`（三阶）、`"vinet"` 或 `"murnaghan"` |

## 结果 { #results }

返回 `EquationOfState`：

| 属性或方法 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `form` | str | | 拟合所用的形式 |
| `e0` | float64 | eV | 能量最小值 |
| `v0` | float64 | Å³ | 能量最小处的体积 |
| `b0` | float64 | GPa | 该处的体模量 |
| `b0_prime` | float64 | | 体模量对压强的导数 |
| `covariance` | (4, 4) float64 | | `e0`、`v0`、`b0` 和 `b0_prime` 的协方差，以各自的单位计 |
| `errors` | (4,) float64 | | `e0`、`v0`、`b0` 和 `b0_prime` 的标准误差 |
| `residuals` | (n,) float64 | eV | 能量减去拟合值 |
| `r_squared` | float64 | | 决定系数 |
| `energy(volume)` | float64 | eV | 给定体积下的能量 |
| `pressure(volume)` | float64 | GPa | 给定体积下的 −dE/dV |

`EquationOfState(form, parameters, covariance, residuals, r_squared)` 由给定参数（`e0`、`v0`、`b0` 和 `b0_prime`，单位如上，如文献给出的值）构造状态方程，用于求任意体积下的能量和压强。

## 错误 { #errors }

形式未知、体积少于五个、体积不为正、数值不是有限值，以及能量在体积范围内没有最小值时，抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)。

## 定义 { #definition }

体积 $V$ 下的能量 $E$ 在三种形式中都有四个参数：$E_0$ 和 $V_0$，能量最小值及其体积（`e0` 和 `v0`）；$B_0$，该处的体模量（`b0`）；$B_0'$，体模量对压强的导数（`b0_prime`）。记 $\eta = (V_0/V)^{2/3}$、$x = (V/V_0)^{1/3}$：

$$
E_\text{BM} = E_0 + \frac{9 V_0 B_0}{16}\left[(\eta - 1)^3 B_0' + (\eta - 1)^2 (6 - 4\eta)\right],
$$

$$
E_\text{Vinet} = E_0 + \frac{2 B_0 V_0}{(B_0' - 1)^2}\left[2 - \left(5 + 3B_0'(x - 1) - 3x\right) e^{-\frac{3}{2}(B_0' - 1)(x - 1)}\right],
$$

$$
E_\text{Murnaghan} = E_0 + \frac{B_0 V}{B_0'}\left[\frac{(V_0/V)^{B_0'}}{B_0' - 1} + 1\right] - \frac{V_0 B_0}{B_0' - 1}.
$$

三阶 Birch–Murnaghan 能量是 $V^{-2/3}$ 的三次多项式，其最小二乘是线性的；它还为其他形式提供初始猜测，其他形式再由 `fit_curve` 拟合。

!!! quote "请引用"
    Birch–Murnaghan 形式引 [Birch (1947)](../../reference/references.md#birch1947)，Vinet 形式引 [Vinet et al. (1987)](../../reference/references.md#vinet1987)，Murnaghan 形式引 [Murnaghan (1944)](../../reference/references.md#murnaghan1944)。

## 另见 { #see-also }

- [曲线拟合](curve-fitting.md)。
- [准谐近似](../../properties/quasi-harmonic.md)：以同样方式对每个温度下的自由能做拟合。

<!-- translated from 1acce1ca1a1e -->
