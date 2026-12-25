# 由声子计算热导率

`mdapy.properties.transport.thermal_conductivity(constants, temperatures, *, mesh, sigma=None, symmetry=None, progress=None, cancel=None)` 在弛豫时间近似下给出晶体的晶格热导率：由二阶和三阶[力常数](force-constants.md)计算声子携带的热量：每个模式携带热量，直到三声子散射使其终止。

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.phonons import (
    displaced_supercells,
    force_constants,
    primitive_cell,
)
from mdapy.properties.transport import thermal_conductivity
from mdapy.simulation import minimize

potential = EAM.zhou(["Cu"])
crystal = minimize(
    build_crystal("fcc", 3.615, elements="Cu"), potential, cell="full", max_stress=1e-4
).system
cell = primitive_cell(crystal)
moved = displaced_supercells(cell, supercell=4, method="random", count=2, seed=1)
frames = [
    s.with_columns(forces=potential.compute(s, ("forces",)).forces) for s in moved
]
constants = force_constants(cell, frames, cutoff_third=4.5)  # 三个壳层

temperatures = np.arange(100.0, 801.0, 50.0)
result = thermal_conductivity(constants, temperatures, mesh=11)
result.kappa[:, 0, 0]  # W/(m K)：100 K 时 22.0，300 K 时 7.7
```

用 `EAM.zhou` 的铜的热导率，以及其声子在 300 K 时的寿命：

```python
from mdapy.visualization import plot

with plot.style():
    fig, (left, right) = plot.figure("single", ncols=2)
    left.plot(temperatures, result.kappa[:, 0, 0], marker="o")
    left.set(xlabel="Temperature (K)", ylabel="κ (W/(m K))", ylim=(0, None))
    at = list(temperatures).index(300.0)
    right.scatter(result.frequencies, result.lifetimes[at], s=4)
    right.set(xlabel="Frequency (THz)", ylabel="Lifetime at 300 K (ps)", ylim=(0, None))
    plot.save(fig, "images/thermal-conductivity", formats=("png",))
```

![铜的热导率](images/thermal-conductivity.png)

*用 `EAM.zhou` 的铜的声子热导率（高于 Debye 温度时按 1/T 下降），以及 300 K 时不可约波矢各模式的寿命，频率最高处寿命最短。*

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `constants` | `ForceConstants` | | | 每个方向都周期的晶体的二阶和三阶力常数，每个原子带元素或质量，如给 `cutoff_third` 的 [`force_constants`](force-constants.md) 所给 |
| `temperatures` | float64 或 (T,) float64 | | K | 温度，为正 |
| `mesh` | int32 或 (3,) int32 | | | 过 Γ 点的网格沿各倒格矢的波矢数 |
| `sigma` | float64 或 `None` | `None` | THz | 代表每次散射中能量守恒的 Gauss 函数宽度；默认用线性四面体法 |
| `symmetry` | bool 或 `None` | `None` | | 只计算不可约波矢，并用晶体的旋转对群速度取平均，对称操作由 [spglib](../analysis/space-group.md) 找到：`True` 或 `False`；默认的 `None` 表示 `True` |
| `progress` | callable | `None` | | 以 `progress(done, total)`（已计算的散射分块数）调用，分块依次对应各不可约波矢 |
| `cancel` | `CancelToken` | `None` | | 在分块之间停止计算，计算抛出 `Cancelled` |

**能量守恒。** 每次散射能量守恒，在波矢网格上，表达这一点的 delta 函数会被展宽。默认在网格点之间的线性四面体上积分：共享每个点的 24 个四面体，沿网格单元最短主对角线切分，并包括晶体每个旋转下的四面体，使结果保持其对称性；同一频率的模式取权重平均值，它不依赖于这类模式的极化矢量如何取（[Togo et al. (2015)](../reference/references.md#togo2015)）。用 `sigma` 时，每个 delta 函数改为该宽度的 Gauss 函数，更快，但在粗网格上过窄，很少有散射能满足它：对 300 K 的铜，0.1 THz 的 Gauss 函数在网格 5 上给出 222 W/(m K)，而四面体法给出 8.6；在网格 7 上给出 8.1，四面体法给出 7.4。

**收敛。** 热导率取决于三个选择，每个都要收敛：

- `cutoff_third`，即三阶的作用范围：300 K 的铜在网格 11 上、5 × 5 × 5 个原胞中，只含最近邻时为 12.0 W/(m K)，两个壳层 11.6，三个壳层（4.5 Å）7.67，6 Å 以内 7.71；
- 力常数的超胞：4 × 4 × 4 个原胞中 7.72，5 × 5 × 5 中 7.67；
- `mesh`：沿各矢量 11 个波矢时 7.72，15 个时 7.89，19 个时 7.96。

耗时与不可约波矢数乘以整个网格的波矢数成正比，并按晶胞模式数的四次方增长：铜在网格 11 上需 4 s，15 上需 22 s。

该热导率只是声子的贡献。在铜这类金属中，大部分热量由电子携带，约 400 W/(m K)，这里不包含。

没有对称性时，时间反演仍使 q 与 −q 配对。此时同一频率模式的群速度是其张成空间中某一组基的值，且不做平均，因此粗网格上的热导率可能偏离晶体的对称性；用 spglib 可消除这一点。

## 结果 { #results }

`thermal_conductivity` 返回一个 `ThermalConductivity`，包含网格不可约波矢的模式。

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `temperatures` | (T,) float64 | K | 温度 |
| `kappa` | (T, 3, 3) float64 | W/(m K) | 热导率 |
| `q` | (Q, 3) float64 | | 不可约波矢，以晶胞倒格矢为单位 |
| `weights` | (Q,) int64 | | 每个代表的网格波矢数 |
| `frequencies` | (Q, 3n) float64 | THz | 频率 |
| `group_velocities` | (Q, 3n, 3) float64 | Å/ps | 群速度，同 [`Phonons.group_velocities`](phonons.md#results) 所给 |
| `gamma` | (T, Q, 3n) float64 | THz | 三声子散射给出的各模式自能虚部，即其线宽的一半 |
| `lifetimes` | (T, Q, 3n) float64 | ps | 1/(4π `gamma`)；不发生散射的模式为无穷大，这里它们不携带热量 |
| `heat_capacities` | (T, Q, 3n) float64 | eV/K | 各模式的热容 |

所有属性都是只读的。

## 错误 { #errors }

当力常数没有三阶、盒子不是每个方向都周期、某原子既无元素也无质量、温度不为正、网格不是正整数，或 `sigma` 不为正时，`thermal_conductivity` 抛出 `InvalidParameter`。

## 定义 { #definition }

波矢 $\mathbf q$ 处支 $s$、角频率为 $\omega_\lambda$ 的模式 $\lambda = (\mathbf q, s)$ 与另外两个模式 $\lambda' = (\mathbf q', s')$ 和 $\lambda'' = (\mathbf q'', s'')$ 散射，其中 $\mathbf q = \mathbf q' + \mathbf q''$（可相差一个倒格矢），速率为

$$
\Gamma_\lambda = \frac{18\pi}{\hbar^2} \sum_{\lambda'\lambda''}
\left|\Phi_{-\lambda\lambda'\lambda''}\right|^2
\Big[(n_{\lambda'} + n_{\lambda''} + 1)\,\delta(\omega_\lambda - \omega_{\lambda'} - \omega_{\lambda''})
+ (n_{\lambda'} - n_{\lambda''})\big(\delta(\omega_\lambda + \omega_{\lambda'} - \omega_{\lambda''})
- \delta(\omega_\lambda - \omega_{\lambda'} + \omega_{\lambda''})\big)\Big],
$$

其中 $\hbar$ 为约化 Planck 常数，$n_\lambda$ 为该温度下的 Bose–Einstein 占据数，$\delta$ 为 Dirac delta 函数，每个都在网格四面体上积分或取宽度为 `sigma` 的 Gauss 函数，$-\lambda$ 为模式 $(-\mathbf q, s)$。散射振幅为

$$
\Phi_{\lambda\lambda'\lambda''} = \frac{1}{\sqrt N}\frac{1}{3!}
\sum_{a\alpha, b\beta, c\gamma} \Psi_{a\alpha, b\beta, c\gamma}
\frac{e_{a\alpha}(\lambda)\, e_{b\beta}(\lambda')\, e_{c\gamma}(\lambda'')}
{\sqrt{m_a m_b m_c}}
\sqrt{\frac{\hbar^3}{8\,\omega_\lambda\omega_{\lambda'}\omega_{\lambda''}}}\;
e^{i(\mathbf q'\cdot\mathbf r_{ab} + \mathbf q''\cdot\mathbf r_{ac})},
$$

其中 $\Psi$ 是晶胞中原子 $a$ 与晶体中原子 $b$、$c$ 沿笛卡尔方向 $\alpha$、$\beta$、$\gamma$ 的三阶力常数，$m_a$、$m_b$、$m_c$ 为原子质量，$e_{a\alpha}(\lambda)$ 为模式 $\lambda$ 极化矢量中原子 $a$ 的分量 $\alpha$，$i$ 为虚数单位，$\mathbf r_{ab}$ 和 $\mathbf r_{ac}$ 是原子位置之差 $\mathbf r_b - \mathbf
r_a$ 和 $\mathbf r_c - \mathbf r_a$ 的最短镜像，$N$ 为网格波矢数（[Togo et al. (2015)](../reference/references.md#togo2015)）。`gamma` 为 Γ<sub>λ</sub>/2π，寿命为 τ<sub>λ</sub> = 1/(2Γ<sub>λ</sub>)，同一频率的模式取 Γ 的平均值。热导率为

$$
\kappa_{\alpha\beta} = \frac{1}{N V} \sum_\lambda C_\lambda\,
v_{\lambda\alpha} v_{\lambda\beta}\, \tau_\lambda ,
$$

其中 $\alpha$ 和 $\beta$ 为笛卡尔方向，$V$ 为晶胞体积，$C_\lambda$ 为模式热容，$v_{\lambda\alpha}$ 为其群速度 $\mathbf v_\lambda$ 的分量 $\alpha$，$\tau_\lambda$ 为其寿命；对不可约波矢按权重求和，并对 $v_\alpha
v_\beta$ 在晶体旋转上取平均（[Togo et al. (2023)](../reference/references.md#togo2023)）。

!!! quote "请引用"

    本方法遵循 [Togo et al. (2015)](../reference/references.md#togo2015)，请引用。

<!-- translated from c34f879152ee -->
