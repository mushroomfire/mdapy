# 声子的线形

在简谐晶体中，声子永远存在，频率是一个确定的值。真实晶体中的声子会互相散射，所以中子或 Raman 实验看到的谱线有一定宽度，晶体变热时峰位也会移动。`line_shapes` 由三阶[力常数](force-constants.md)计算每个模式的线宽、频移和完整的谱线形状。波矢可以任取，也可以沿布里渊区中的一条路径计算。

下面计算铜在两个温度下的谱线，路径与[声子谱](phonons.md#band-structures)相同：

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.phonons import (
    displaced_supercells,
    force_constants,
    line_shapes,
    primitive_cell,
)
from mdapy.simulation import minimize
from mdapy.visualization import plot

potential = EAM.zhou(["Cu"])
crystal = minimize(
    build_crystal("fcc", 3.615, elements="Cu"), potential, cell="full", max_stress=1e-4
).system
cell = primitive_cell(crystal)
moved = displaced_supercells(cell, supercell=4, method="random", count=2, seed=1)
frames = [
    s.with_columns(forces=potential.compute(s, ("forces",)).forces) for s in moved
]
constants = force_constants(cell, frames, cutoff_third=4.5)  # 三个近邻壳层

shapes = line_shapes(constants, [300.0, 900.0], mesh=11, path="fcc")

with plot.style():
    fig, axes = plot.figure("double", ncols=2, sharey=True)
    for ax, temperature in zip(axes, shapes.temperatures):
        plot.phonon_spectral_function(shapes, ax=ax, temperature=temperature, vmax=5.0)
        ax.set_title(f"{temperature:g} K")
    plot.save(fig, "images/line-shapes", formats=("png",))
```

![铜的声子在 300 K 和 900 K 的谱函数](images/line-shapes.png)

*铜的声子谱函数，势函数为 `EAM.zhou`，已对各模式求和。300 K 时，X 和 L 附近的纵波模式已经较宽。900 K 时，所有谱线的宽度约为 300 K 的三倍，频率也更低。*

要看单个模式，用 `q` 给出波矢。下面用更密的网格计算 L 点：

```python
at_l = line_shapes(constants, [300.0, 600.0, 900.0], mesh=19, q=[0.5, 0.5, 0.0])
at_l.frequencies[0]  # THz：3.07、3.07 和 8.39
at_l.gamma[:, 0, 2]  # 最高模式的半宽，单位 THz：0.17、0.33、0.49
at_l.shift_bubble[:, 0, 2]  # 它的频移，单位 THz：-0.10、-0.19、-0.28

with plot.style():
    fig, (left, right) = plot.figure("double", ncols=2)
    plot.phonon_line_shape(at_l, 0, 0, ax=left)
    plot.phonon_line_shape(at_l, 0, 2, ax=right)
    plot.save(fig, "images/line-shape-modes", formats=("png",))
```

![L 点横波模式和纵波模式的线形](images/line-shape-modes.png)

*铜在 L 点的一个横波模式（左）和纵波模式（右）。点线是简谐频率。横波的谱线始终接近 Lorentz 函数。温度高时，纵波的谱线出现第二个极大值，只用一个宽度和一个频移描述不了这种形状。*

!!! warning "这不是全部的频移"
    频移有三个来源，`shift_bubble` 只包含其中一个。另外两个通常同样大，符号还可能相反，所以不要只用 `shift_bubble` 与实验比较，详见[频移包含什么](#what-the-shift-contains)。线宽没有这个问题。

## 参数 { #parameters }

`line_shapes(constants, temperatures, *, mesh, q=None, path=None, points=51, step=None, sigma=None, phonons=None, symmetry=None, progress=None, cancel=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `constants` | `ForceConstants` | | | 晶体的二阶和三阶力常数，例如由 [`force_constants`](force-constants.md) 加 `cutoff_third` 得到。晶体在每个方向都必须是周期性的，每个原子要有元素或质量 |
| `temperatures` | float64 或 (T,) float64 | | K | 温度。0 K 时仍有零点运动 |
| `mesh` | int32 或 (3,) int32 | | | 参与散射的其他声子所在的网格：沿每个倒格矢的波矢数 |
| `q` | (3,) 或 (Q, 3) float64 | `None` | | 波矢，以晶胞的倒格矢为单位，不必在网格上 |
| `path` | str 或路径各段 | `None` | | 代替 `q` 的路径，写法与 [`band_structure`](phonons.md#band-structures) 相同。`q` 和 `path` 只给一个 |
| `points` | int32 | 51 | | 路径每条线段上的波矢数，包括两端 |
| `step` | float64 或 `None` | `None` | THz | 计算自能的频率间隔。`None` 表示晶体的最高频率除以 200，且不超过 `sigma` 的五分之一 |
| `sigma` | float64 或 `None` | `None` | THz | 代替能量守恒条件的高斯函数的宽度。默认使用线性四面体方法，[与热导率相同](thermal-conductivity.md#conservation-of-energy) |
| `phonons` | `Phonons` 或 `None` | `None` | | 用同一晶胞的这些声子代替二阶力常数的声子，例如极性晶体的声子 |
| `symmetry` | bool 或 `None` | `None` | | 是否只计算晶体对称性不能互相联系的散射。`None` 表示 `True` |
| `progress` | 可调用对象 | `None` | | 以 `progress(done, total)` 的形式调用，给出已完成的波矢数 |
| `cancel` | `CancelToken` | `None` | | 停止计算，并抛出 `Cancelled` |

**收敛。** 与热导率一样，需要对 `mesh`、`cutoff_third` 和力常数的超胞做收敛测试。以上面 L 点的纵波模式为例，在 300 K，网格为 11、15、19 和 27 时，`gamma` 为 0.164、0.166、0.167 和 0.170 THz，`shift_bubble` 为 −0.096、−0.104、−0.101 和 −0.098 THz。默认的 `step` 对频移的影响远小于网格。

**耗时。** 在 10 核的 Apple M5 上，网格为 19 时，铜在 L 点需要 0.1 s，在没有对称性的波矢处需要 0.5 s，因为那里互不等价的散射更多。上面的路径有 306 个波矢，网格为 11，需要 9 s，用 `sigma=0.2` 时需要 1.3 s。

**极性晶体。** 传入带[非解析修正](phonons.md#polar-crystals)的声子，例如 `phonons=constants.phonons().with_dielectric(epsilon, born_charges)`。沿路径计算时，Γ 处的模式取路径到达 Γ 的方向，其中包括纵向光学模式。`q=[0, 0, 0]` 没有方向，所以只得到横向模式。要看纵向模式，就给一个靠近 Γ 的点，例如 `[0.001, 0, 0]`。

## 结果 { #results }

`line_shapes` 返回 `PhononLineShapes`。表中 T 是温度数，Q 是波矢数，n 是晶胞的原子数，F 是 `grid` 的频率数。所有数组都是只读的。

| 属性或方法 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `temperatures` | (T,) float64 | K | 温度 |
| `q` | (Q, 3) float64 | | 波矢，以晶胞的倒格矢为单位 |
| `frequencies` | (Q, 3n) float64 | THz | 简谐频率，在每个波矢处按升序排列 |
| `gamma` | (T, Q, 3n) float64 | THz | 简谐频率处的 Γ，即谱线半高处全宽的**一半**，与 [`ThermalConductivity`](thermal-conductivity.md#results) 的 `gamma` 相同 |
| `shift_bubble` | (T, Q, 3n) float64 | THz | 简谐频率处的 Δ，即只由气泡图引起的频移 |
| `grid` | (F,) float64 | THz | `self_energy` 的频率，从零开始等间隔排列，直到超过晶体最高频率的两倍 |
| `self_energy` | (T, Q, 3n, F) complex128 | THz | 每个模式在 `grid` 的每个频率 ν 处的自能 Δ(ν) − iΓ(ν) |
| `distances` | (Q,) float64 或 `None` | 1/Å | 每个波矢沿路径的距离。用 `q` 时为 `None` |
| `labels` | (float64, str) 的元组 | 1/Å | 路径上每个特殊点的距离和标记 |
| `spectral(frequencies=None, *, broadening=0.0)` | (T, Q, 3n, M) float64 | 1/THz | 每个模式在 M 个频率处的谱函数，默认取 `grid` 的频率 |

**全宽。** 实验给出的全宽等于 `2 * gamma`，寿命为 1/(4π `gamma`)，单位 ps。

**怎样理解一条谱线。** 如果自能在谱线的范围内几乎不变，谱线就是以 `frequencies + shift_bubble` 为中心、半宽为 `gamma` 的 Lorentz 函数。如果自能有变化，例如上面的纵波模式，谱线就不对称，还可能有几个极大值。这时应使用 `spectral`。

**谱函数。** 每个模式的谱函数从零到无穷的积分为 1。模式可以移动和展宽，但不会失去权重。由此可以检验所取的频率：如果对这些频率求和再乘以间隔，结果不是 1，说明频率对这条谱线来说太稀，或者范围不够大。`broadening` 是与谱函数作卷积的 Lorentz 函数的半宽，例如仪器的分辨率，它不改变积分。不用它时，几乎不散射的模式的谱线比任何网格都窄，完全不散射的模式则没有可见的谱线。L 点的横波模式在 0 K 就是这样，因为没有另外两个声子的频率之和与波矢之和同时等于它的频率和波矢。

**频率相同的模式**取自能的平均值。散射还能使同一波矢处频率不同的模式混合，MDAPY 忽略这一点。只要线宽小于这些模式的频率间隔，这个近似就很好。频率为零或虚数的模式，例如 Γ 处的声学模式，所有结果都为零。

**不稳定的模式。** 设模式的简谐频率为 ν。如果气泡图的贡献过强，使 ν² + 2ν Δ(0) 为负，那么只考虑三阶力常数时晶体不稳定，`spectral` 会发出警告。如果真实的晶体是稳定的，使它稳定的就是四阶力常数，不含四阶贡献的谱线没有意义。

## 频移包含什么 { #what-the-shift-contains }

在最低阶，声子的频率因三种效应而改变：

- **气泡图（bubble）**：声子分裂成另外两个声子，或与另一个声子合并，然后再复原。它来自三阶力常数，就是 `shift_bubble`。三种效应中，只有它随频率变化，也只有它产生线宽。在低于该模式所有散射频率的范围内，它是负的。
- **圈图（loop）**：声子在所有原子振动的平均场中运动。它来自四阶力常数，不随频率变化，通常为正。MDAPY 在这里不包含它。
- **热膨胀**：温度不为零时晶体的体积不同，力常数随体积改变。要包含这一效应，用该温度下的晶格常数计算力常数，晶格常数可由[准谐近似](quasi-harmonic.md)等方法得到。

如果二阶力常数或传入的 `phonons` 来自该温度下的自洽声子，圈图的贡献已经在简谐频率中，只需再加上气泡图。[由分子动力学拟合](thermal-phonons.md)的声子则不同，它们的频率还包含了零频率处气泡图的贡献，再加 `shift_bubble` 就会把其中的大部分算两次。

同位素和合金原子也会使谱线展宽，`line_shapes` 不包含这一项。对网格上的波矢，[`thermal_conductivity`](heat-transport.md#masses) 用 `gamma_masses` 返回它们的贡献，可以与 `gamma` 相加。

## 绘图 { #plotting }

`plot.phonon_spectral_function(shapes, *, ax=None, temperature=None, frequencies=None, broadening=0.03, vmax=None, cmap="viridis")` 把沿路径的谱函数对模式求和，画成色图。`temperature` 是 `shapes.temperatures` 中的一个，默认取第一个。`vmax` 是最后一种颜色对应的值。Γ 附近的窄谱线峰值很高，把 `vmax` 取得远低于这些峰值，才能看清其他模式。`broadening` 使窄谱线不会落在图中两个频率之间而看不到。

`plot.phonon_line_shape(shapes, q, mode, *, ax=None, frequencies=None, broadening=0.0)` 画出一个模式在各个温度下的谱线。`q` 和 `mode` 是 `shapes.frequencies` 中的索引。

## 错误 { #errors }

遇到下面的情况，`line_shapes` 抛出 `InvalidParameter`：

- 力常数没有三阶部分；
- 盒子既不是在每个方向都有周期性，也不是[二维薄片](sheets.md)的盒子；
- 有原子既没有元素也没有质量；
- 温度为负，`sigma` 或 `step` 不是正数，或 `mesh` 不是正整数；
- `q` 和 `path` 都给出或都没有给出，`q` 不是波矢列表，或者 [`band_structure`](phonons.md#band-structures) 不接受这条路径；
- `phonons` 属于另一个晶胞。

频率不是数的列表，或 `broadening` 为负时，`spectral` 抛出该异常。温度没有计算过，或没有路径却要画色图时，两个绘图函数抛出该异常。

计算被取消时，`line_shapes` 抛出 `Cancelled`。

## 定义 { #definition }

模式 $\lambda$ 在角频率 $\omega$ 处由气泡图引起的自能为 $\Delta_\lambda(\omega) - i\Gamma_\lambda(\omega)$，其中

$$
\Gamma_\lambda(\omega) = \frac{18\pi}{\hbar^2} \sum_{\lambda'\lambda''}
\left|\Phi_{-\lambda\lambda'\lambda''}\right|^2
\Big[(n_{\lambda'} + n_{\lambda''} + 1)\,\delta(\omega - \omega_{\lambda'} - \omega_{\lambda''})
+ (n_{\lambda'} - n_{\lambda''})\big(\delta(\omega + \omega_{\lambda'} - \omega_{\lambda''})
- \delta(\omega - \omega_{\lambda'} + \omega_{\lambda''})\big)\Big]
$$

此式适用于 $\omega > 0$（[Maradudin 和 Fein (1962)](../reference/references.md#maradudin1962)）。各符号与[热导率](thermal-conductivity.md#definition)中的相同，那里的 $\Gamma_\lambda$ 就是这个函数在 $\omega = \omega_\lambda$ 处的值。它是 $\omega$ 的奇函数。实部由 Kramers–Kronig 关系得到：

$$
\Delta_\lambda(\omega) = -\frac{1}{\pi}\, \mathrm{P}\!\!\int_{-\infty}^{\infty}
\frac{\Gamma_\lambda(\omega')}{\omega' - \omega}\, d\omega' ,
$$

其中 P 表示主值积分。谱函数为

$$
A_\lambda(\omega) = \frac{1}{\pi}\,
\frac{4\,\omega\,\omega_\lambda \Gamma_\lambda(\omega)}
{\big[\omega^2 - \omega_\lambda^2 - 2\omega_\lambda \Delta_\lambda(\omega)\big]^2
+ 4\,\omega_\lambda^2\, \Gamma_\lambda(\omega)^2},
\qquad \int_0^\infty A_\lambda(\omega)\, d\omega = 1 .
$$

只要自能满足 Kramers–Kronig 关系，并且没有使模式不稳定，这个积分就严格等于 1。这里的 $A_\lambda$ 是模式速度的谱。模式位移的谱是 $A_\lambda(\omega)\,\omega_\lambda/\omega$，其他程序也称它为谱函数，它的积分只是接近 1。产生一个声子的单声子中子散射，强度正比于 $A_\lambda(\omega)\,[n(\omega) + 1]/\omega$，其中 $n$ 是 Bose–Einstein 占据数。

`gamma`、`shift_bubble`、`grid` 和 `self_energy` 是这些量除以 2π 的结果。

**数值方法。** MDAPY 在 `grid` 的各频率处计算 $\Gamma_\lambda$，相邻频率之间取直线。使用四面体方法时，每个值是 $\Gamma_\lambda$ 在该频率附近的加权平均，权重是三角形，到 `grid` 中相邻的频率处降为零。这样，无论 $\Gamma_\lambda$ 的峰多窄，它的积分都是准确的。`gamma` 直接在简谐频率处计算，不取这种平均。直线的主值积分有解析式，所以实部没有额外的误差，$\Delta_\lambda$ 和 $\Gamma_\lambda$ 严格满足 Kramers–Kronig 关系。MDAPY 因此对 $\Gamma_\lambda$ 作变换，而不在网格上对 $1/(\omega - \omega')$ 求和：这种求和在两个频率相遇处发散，需要人为引入一个小的宽度。

!!! quote "请引用"

    [Togo 等 (2015)](../reference/references.md#togo2015)，四面体方法和散射强度的计算采用其方法。

<!-- translated from b4c344eb2051 -->
