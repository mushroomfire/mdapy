# 状态方程 { #equations-of-state }

状态方程描述晶体的能量怎样随体积变化。对少数几个计算出的能量做拟合，就能得到平衡体积、体积模量及其对压强的导数。`mdapy.fitting.fit_eos` 做这种拟合，并计算标准误差。它的结果还可以给出任意体积下的能量和压强。

下面的例子对铜在十一个晶格常数下的能量做拟合：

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

*用 EAM 势计算的铜的能量，以及拟合得到的 Birch–Murnaghan 曲线（上）；由同一拟合得到的压强（下）。*

## 参数 { #parameters }

`fit_eos(volumes, energies, *, form="birch_murnaghan")`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `volumes` | (n,) float64 | | Å³ | 五个或更多体积，可以是晶胞的，也可以是每个原子的 |
| `energies` | (n,) float64 | | eV | 这些体积下的能量，与体积一样按晶胞或按每个原子计 |
| `form` | str | `"birch_murnaghan"` | | `FORMS` 之一：`"birch_murnaghan"`（三阶）、`"vinet"` 或 `"murnaghan"` |

## 结果 { #results }

`fit_eos` 返回 `EquationOfState`：

| 属性或方法 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `form` | str | | 拟合所用的形式 |
| `e0` | float64 | eV | 极小值处的能量 |
| `v0` | float64 | Å³ | 极小值处的体积 |
| `b0` | float64 | GPa | 极小值处的体积模量 |
| `b0_prime` | float64 | | 体积模量对压强的导数 |
| `covariance` | (4, 4) float64 | | `e0`、`v0`、`b0` 和 `b0_prime` 的协方差，单位与它们相应 |
| `errors` | (4,) float64 | | `e0`、`v0`、`b0` 和 `b0_prime` 的标准误差 |
| `residuals` | (n,) float64 | eV | 各能量减去拟合值 |
| `r_squared` | float64 | | 决定系数 |
| `energy(volume)` | float64 | eV | 给定体积下的能量 |
| `pressure(volume)` | float64 | GPa | 给定体积下的压强 −dE/dV |

也可以由已知的参数（例如取自文献）创建状态方程，方法是 `EquationOfState(form, parameters, covariance, residuals, r_squared)`。`parameters` 包含 `e0`、`v0`、`b0` 和 `b0_prime`，单位如上。

## 错误 { #errors }

遇到下面的情况，`fit_eos` 会抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)：

- 形式未知；
- 体积少于五个，或者体积和能量的个数不同；
- 某个体积不是正数；
- 某个值不是有限的；
- 能量在给定的体积范围内没有极小值。

## 定义 { #definition }

三种形式都用四个参数描述体积 $V$ 处的能量 $E$。$E_0$ 和 $V_0$ 是极小值处的能量和体积（`e0` 和 `v0`），$B_0$ 是那里的体积模量（`b0`），$B_0'$ 是体积模量对压强的导数（`b0_prime`）。设 $\eta = (V_0/V)^{2/3}$，$x = (V/V_0)^{1/3}$，这三种形式为

$$
E_\text{BM} = E_0 + \frac{9 V_0 B_0}{16}\left[(\eta - 1)^3 B_0' + (\eta - 1)^2 (6 - 4\eta)\right],
$$

$$
E_\text{Vinet} = E_0 + \frac{2 B_0 V_0}{(B_0' - 1)^2}\left[2 - \left(5 + 3B_0'(x - 1) - 3x\right) e^{-\frac{3}{2}(B_0' - 1)(x - 1)}\right],
$$

$$
E_\text{Murnaghan} = E_0 + \frac{B_0 V}{B_0'}\left[\frac{(V_0/V)^{B_0'}}{B_0' - 1} + 1\right] - \frac{V_0 B_0}{B_0' - 1}.
$$

三阶 Birch–Murnaghan 能量是 $V^{-2/3}$ 的三次多项式，所以它的拟合是线性问题。对于其他形式，`fit_curve` 从这个拟合的参数出发。

!!! quote "请引用"
    Birch–Murnaghan 形式引用 [Birch (1947)](../../reference/references.md#birch1947)，Vinet 形式引用 [Vinet et al. (1987)](../../reference/references.md#vinet1987)，Murnaghan 形式引用 [Murnaghan (1944)](../../reference/references.md#murnaghan1944)。

## 另见 { #see-also }

- [曲线拟合](curve-fitting.md)说明拟合的方法。
- [准谐近似](../../properties/quasi-harmonic.md)用同样的方法拟合每个温度下的自由能。

<!-- translated from baab89a678cc -->
