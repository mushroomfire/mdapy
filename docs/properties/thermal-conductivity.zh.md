# 由声子计算热导率

晶体中的热量由声子携带，直到声子被其他声子散射。`thermal_conductivity` 由三个声子之间的散射计算每个声子能走多远，再把所有声子携带的热量加起来。这就是弛豫时间近似。它需要晶体的二阶和三阶[力常数](force-constants.md)，不需要分子动力学。怎样考虑同位素、合金原子、晶界、四声子散射和极性晶体，以及怎样超出这个近似，见[质量、边界与完整求解](heat-transport.md)。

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

下面绘制热导率随温度的变化，以及 300 K 时声子的寿命：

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

*使用 `EAM.zhou` 的铜。左：声子的热导率，在德拜温度以上按 1/T 下降。右：300 K 时不可约波矢处每个模式的寿命。频率最高的模式寿命最短。*

!!! note "金属"
    结果只是声子的热导率。在铜这样的金属中，大部分热量由电子携带，约为 400 W/(m K)，这个计算不包含它们。

## 参数 { #parameters }

`thermal_conductivity(constants, temperatures, *, mesh, method="relaxation", sigma=None, four_phonons=False, phonons=None, mass_variances=None, boundary=None, thickness=None, symmetry=None, device="cpu", precision=None, progress=None, cancel=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `constants` | `ForceConstants` | | | 晶体的二阶和三阶力常数，例如由给出 `cutoff_third` 的 [`force_constants`](force-constants.md) 得到；使用 `four_phonons` 时还要有四阶力常数。晶体必须在各方向都周期，也可以是[二维薄片](sheets.md#thermal-conductivity)，每个原子需要有元素或质量 |
| `temperatures` | float64 或 (T,) float64 | | K | 温度，必须为正 |
| `mesh` | int32 或 (3,) int32 | | | 沿每个倒格矢的波矢数。网格包含 Γ。对二维薄片，一个整数用于面内 |
| `method` | str | `"relaxation"` | | `"relaxation"` 表示弛豫时间近似，`"direct"` 表示求解[完整的 Boltzmann 方程](heat-transport.md#direct-solution) |
| `sigma` | float64 或 `None` | `None` | THz | 代替能量守恒条件的高斯函数的宽度，见[下文](#conservation-of-energy)。默认使用线性四面体方法 |
| `four_phonons` | bool | `False` | | 是否加入[四声子散射](heat-transport.md#four-phonons)。这时 `constants` 必须包含四阶力常数 |
| `phonons` | `Phonons` 或 `None` | `None` | | 同一晶胞的声子，用来代替由二阶力常数得到的声子，例如[极性晶体](heat-transport.md#polar-crystals)的声子 |
| `mass_variances` | bool、dict 或 (n,) float64 | `None` | | [同位素与合金原子](heat-transport.md#masses)的散射：`True` 表示天然同位素；也可以按元素或按晶胞中的每个原子给出质量方差与平均质量平方之比。`None` 表示不考虑 |
| `boundary` | float64 或 `None` | `None` | Å | 样品或晶粒的尺寸，其[边界](heat-transport.md#boundaries)散射声子。`None` 表示不考虑 |
| `thickness` | float64 或 `None` | `None` | Å | [二维薄片](sheets.md#thermal-conductivity)的厚度。薄片必须给出，晶体不能给出 |
| `symmetry` | bool 或 `None` | `None` | | 是否利用由 [spglib](../analysis/space-group.md) 找到的晶体对称性，只计算不可约波矢。`None` 等同于 `True` |
| `device` | str | `"cpu"` | | `"cpu"` 在 CPU 上计算，`"cuda"` 在 [GPU](#on-a-gpu) 上计算 |
| `precision` | str 或 `None` | `None` | | `"double"`，或者只能在 GPU 上使用的 [`"mixed"`](#on-a-gpu)。`None` 表示 `"double"` |
| `progress` | callable | `None` | | 以 `progress(done, total)` 的形式调用，参数是已完成的计算块数和总块数 |
| `cancel` | `CancelToken` | `None` | | 在下一个计算块处停止计算，并抛出 `Cancelled` |

### 使结果收敛 { #converging-the-result }

有三个选择影响结果，每一个都应检验收敛。下面的数值是使用 `EAM.zhou` 的铜在 300 K 的热导率，单位 W/(m K)：

- 力常数的 **`cutoff_third`**：只含最近邻时为 12.0，含两个壳层时为 11.6，含三个壳层（4.5 Å）时为 7.67，6 Å 以内时为 7.71；网格为 11，超胞为 5 × 5 × 5 个原胞。
- 力常数的**超胞**：4 × 4 × 4 个原胞时为 7.72，5 × 5 × 5 个原胞时为 7.67。
- **`mesh`**：11 时为 7.72，15 时为 7.89，19 时为 7.96。

计算时间与不可约波矢数乘以全部波矢数成正比，晶胞较大时还与模式数的四次方成正比。在 10 核的 Apple M5 上，铜的网格为 11 时需要 0.08 s，15 时需要 0.3 s，19 时需要 0.9 s。64 个原子的晶胞，网格为 3 时需要 10 s。

### 在 GPU 上计算 { #on-a-gpu }

网格较密或晶胞较大时，用 [GPU](../getting-started/installation.md#on-a-gpu) 计算要快得多，只需设置 `device="cuda"`：

<!-- skip-test -->
```python
result = thermal_conductivity(constants, temperatures, mesh=19, device="cuda")
```

GPU 计算散射，包括[四声子散射](heat-transport.md#four-phonons)和质量引起的散射，并求解[完整的 Boltzmann 方程](heat-transport.md#direct-solution)。网格上的声子和群速度由 CPU 计算。结果与 CPU 上的只差舍入误差。下表是计算一个温度所需的时间，单位 s，比较两种 GPU 和 Intel Xeon E5-2698 v4 的六个核：

| 晶体 | 网格 | 6 核 | V100 | A100 |
|---|---|---|---|---|
| Cu，晶胞含 1 个原子 | 19 | 3.6 | 0.3 | 0.2 |
| Cu<sub>3</sub>Ni，4 个原子 | 19 | 55 | 1.0 | 0.7 |
| 合金，8 个原子 | 9 | 17 | 0.5 | 0.3 |
| 合金，36 个原子 | 4 | 51 | 1.3 | 0.8 |
| 合金，72 个原子 | 3 | 153 | 2.7 | 1.8 |

表中的时间都用双精度，这也是这里的默认精度。大多数消费级显卡的双精度计算很慢。例如在 RTX A2000 上，计算 4 个原子的晶胞比用同一台计算机的 CPU 还慢。设置 `precision="mixed"` 后，GPU 用单精度计算每次散射的强度，其余部分仍用双精度。这时热导率和寿命的相对变化小于 1e-6，而在这块显卡上，36 个原子的晶胞只需 7 s，双精度则需要 20 s。

### 能量守恒 { #conservation-of-energy }

只有能量匹配的三个声子才能发生散射。在波矢网格上，能量不会严格匹配，因此需要把这个条件展宽到一段能量范围。

默认情况下，MDAPY 用线性四面体方法在网格点之间对频率插值（[Togo 等 (2015)](../reference/references.md#togo2015)）。它对晶体对称操作产生的各种四面体取平均，也对频率相同的模式取平均，因此结果保持晶体的对称性。

使用 `sigma` 时，这个条件变为以它为宽度的高斯函数。这样更快，但在较粗的网格上，很窄的高斯函数会漏掉大部分散射，得到的热导率会过大。对 300 K 的铜，宽度为 0.1 THz 时，网格为 5 时热导率为 222 W/(m K)，而四面体方法给出 8.6；网格为 7 时为 8.1，四面体方法为 7.4。

[二维薄片](sheets.md#thermal-conductivity)的网格在面内，用线性三角形代替四面体。

### 不利用对称性 { #without-symmetry }

使用 `symmetry=False` 时，MDAPY 仍然利用 q 与 −q 的声子相同这一点。这时，频率相同的模式的群速度不再对晶体的转动取平均。因此在较粗的网格上，热导率可能偏离晶体的对称性。

## 结果 { #results }

`thermal_conductivity` 返回 `ThermalConductivity`。除了热导率，它还包含不可约波矢处的模式。所有属性都只读。

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `method` | str | | `"relaxation"` 或 `"direct"` |
| `temperatures` | (T,) float64 | K | 温度 |
| `kappa` | (T, 3, 3) float64 | W/(m K) | 热导率，来自声子以群速度携带的热量 |
| `thickness` | float64 或 `None` | Å | 二维薄片的厚度，热导率按它计算。晶体为 `None` |
| `kappa_coherences` | (T, 3, 3) float64 | W/(m K) | 模式之间的[相干贡献](heat-transport.md#coherences)，要加到上一项 |
| `q` | (Q, 3) float64 | | 不可约波矢，以晶胞的倒格矢为单位 |
| `weights` | (Q,) int64 | | 每个不可约波矢代表网格上多少个波矢 |
| `frequencies` | (Q, 3n) float64 | THz | 频率 |
| `group_velocities` | (Q, 3n, 3) float64 | Å/ps | 群速度，与 [`Phonons.group_velocities`](phonons.md#group-velocities) 给出的相同 |
| `gamma` | (T, Q, 3n) float64 | THz | 三声子散射引起的每个模式自能的虚部，等于其线宽的一半 |
| `gamma_four` | (T, Q, 3n) float64 | THz | 四声子散射引起的同一个量，不使用 `four_phonons` 时为零 |
| `gamma_masses`、`gamma_boundary` | (Q, 3n) float64 | THz | 质量和边界引起的同一个量，不考虑它们时为零 |
| `lifetimes` | (T, Q, 3n) float64 | ps | 每个模式的寿命，1/(4π γ)，γ 是上面四项之和。不发生散射的模式寿命为无穷大，不计入热导率 |
| `heat_capacities` | (T, Q, 3n) float64 | eV/K | 每个模式的热容 |
| `mean_free_paths` | (T, Q, 3n, 3) float64 | Å | 每个模式能把热量带多远，是一个矢量。它等于群速度乘以寿命，直接求解时是代替它的量。不发生散射的模式为零 |
| `by_mean_free_path(lengths=None)` | (M,) 和 (T, M, 3, 3) float64 | Å、W/(m K) | 各个长度，以及平均自由程不超过它的模式[对 `kappa` 的贡献](heat-transport.md#which-phonons)。默认在最短与最长之间取 200 个长度 |
| `by_frequency(frequencies=None)` | (M,) 和 (T, M, 3, 3) float64 | THz、W/(m K) | 不超过各个频率的模式的贡献。默认从零到最高频率取 200 个频率 |

## 错误 { #errors }

以下情况 `thermal_conductivity` 抛出 `InvalidParameter`：

- 力常数没有三阶部分，或使用 `four_phonons` 时没有四阶部分；
- 盒子既不是各方向都周期，也不是[二维薄片](sheets.md)的盒子；
- 薄片没有给出 `thickness`，晶体却给出了厚度，或薄片的 `mesh` 沿 z 多于一个波矢；
- 某个原子既没有元素也没有质量；
- 某个温度、`sigma`、`boundary` 或 `thickness` 不为正，或 `mesh` 不是由正整数组成；
- `method` 不是上面两种之一，或 `phonons` 属于另一个晶胞；
- `mass_variances` 为负，缺少某种元素，或不是晶胞中每个原子一个；
- 直接求解需要的内存超过机器的一半；
- `device` 或 `precision` 是其他值，在 CPU 上把 `precision` 设为 `"mixed"`，或设置了 `device="cuda"` 却没有 GPU；
- 直接求解的碰撞矩阵不是正定的，因为网格对这个温度太粗，或 `sigma` 太小。

`by_mean_free_path` 和 `by_frequency` 的上限不是一列数时，也会报同样的错误。

取消计算时抛出 `Cancelled`。网格上的声子放不进显存时，抛出 `MemoryError`。

## 定义 { #definition }

模式 $\lambda = (\mathbf q, s)$ 是波矢 $\mathbf q$ 处的分支 $s$，角频率为 $\omega_\lambda$。它与另外两个模式 $\lambda' = (\mathbf q', s')$ 和 $\lambda'' = (\mathbf q'', s'')$ 发生散射，三者满足 $\mathbf q = \mathbf q' + \mathbf q''$，可以相差一个倒格矢。散射率的一半为

$$
\Gamma_\lambda = \frac{18\pi}{\hbar^2} \sum_{\lambda'\lambda''}
\left|\Phi_{-\lambda\lambda'\lambda''}\right|^2
\Big[(n_{\lambda'} + n_{\lambda''} + 1)\,\delta(\omega_\lambda - \omega_{\lambda'} - \omega_{\lambda''})
+ (n_{\lambda'} - n_{\lambda''})\big(\delta(\omega_\lambda + \omega_{\lambda'} - \omega_{\lambda''})
- \delta(\omega_\lambda - \omega_{\lambda'} + \omega_{\lambda''})\big)\Big],
$$

其中 $\hbar$ 是约化 Planck 常数，$n_\lambda$ 是该温度下的 Bose–Einstein 占据数，$-\lambda$ 是模式 $(-\mathbf q, s)$。δ 函数 $\delta$ 在网格的四面体上积分，或用宽度为 `sigma` 的高斯函数代替。散射强度为

$$
\Phi_{\lambda\lambda'\lambda''} = \frac{1}{\sqrt N}\frac{1}{3!}
\sum_{a\alpha, b\beta, c\gamma} \Psi_{a\alpha, b\beta, c\gamma}
\frac{e_{a\alpha}(\lambda)\, e_{b\beta}(\lambda')\, e_{c\gamma}(\lambda'')}
{\sqrt{m_a m_b m_c}}
\sqrt{\frac{\hbar^3}{8\,\omega_\lambda\omega_{\lambda'}\omega_{\lambda''}}}\;
e^{i(\mathbf q'\cdot\mathbf r_{ab} + \mathbf q''\cdot\mathbf r_{ac})}.
$$

其中 $\Psi$ 是晶胞中的原子 $a$ 与晶体中的原子 $b$ 和 $c$ 沿笛卡尔方向 $\alpha$、$\beta$ 和 $\gamma$ 的三阶力常数。$m_a$、$m_b$ 和 $m_c$ 是质量，$e_{a\alpha}(\lambda)$ 是模式 $\lambda$ 中原子 $a$ 极化矢量的 $\alpha$ 分量。$\mathbf r_{ab}$ 和 $\mathbf r_{ac}$ 是考虑周期边界时从原子 $a$ 到 $b$ 和 $c$ 的最短矢量，$N$ 是网格的波矢数，指数中的 $i$ 是虚数单位（[Togo 等 (2015)](../reference/references.md#togo2015)）。

`gamma` 等于 Γ<sub>λ</sub>/2π，寿命为 τ<sub>λ</sub> = 1/(2Γ<sub>λ</sub>)。频率相同的模式取它们的 Γ 的平均值。热导率为

$$
\kappa_{\alpha\beta} = \frac{1}{N V} \sum_\lambda C_\lambda\,
v_{\lambda\alpha} v_{\lambda\beta}\, \tau_\lambda ,
$$

其中 $V$ 是晶胞体积，对二维薄片则是晶胞面积乘以 `thickness`，$C_\lambda$ 是模式的热容，$v_{\lambda\alpha}$ 是其群速度的 $\alpha$ 分量，$\tau_\lambda$ 是其寿命。MDAPY 对不可约波矢按权重求和，并对晶体的转动取 $v_\alpha v_\beta$ 的平均（[Togo 等 (2023)](../reference/references.md#togo2023)）。

!!! quote "请引用"

    [Togo 等 (2015)](../reference/references.md#togo2015)，MDAPY 采用其方法。

<!-- translated from 4e22af77ee72 -->
