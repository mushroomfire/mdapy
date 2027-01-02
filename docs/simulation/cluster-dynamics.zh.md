# 辐照缺陷的团簇动力学

<p class="runs-on" markdown>**运行环境** CPU，单核</p>

辐照会产生空位和间隙原子。它们不断移动、复合，也会聚集成空洞和位错环。分子动力学能看到级联碰撞在几皮秒里怎样产生这些缺陷，但空洞要几小时甚至几年才能长大。要计算这样长的过程，可以用 `cluster_dynamics`。它不管原子的位置，只统计每种大小的团簇有多少，再根据团簇的能量和小团簇扩散的快慢，计算这些数目怎样随时间变化。这种方法也叫速率理论，既能算恒温或变温下的辐照，也能算退火。

这里的时间以**秒**为单位，剂量以**每个原子的平均离位次数（dpa）**为单位。其他量仍用 MDAPY 的常用单位，如 Å、eV 和 Å²/ps。

下面的例子在 575 K 下辐照一种类似铁的金属，计算其中的空洞直到 100 dpa。能移动的只有单空位和单个间隙原子。空位聚集成空洞，空洞的能量由 1.656 J/m² 的表面能算出；间隙原子不聚集：

```python
import numpy as np
from mdapy.simulation.rate_theory import (
    DefectClusters,
    Stage,
    capillary_law,
    cluster_dynamics,
)
from mdapy.visualization import plot

volume = 11.8  # 每个原子，Å³
vacancies = DefectClusters(
    energies=[1.73],  # eV，单空位；更大的由 law 接着算
    law=capillary_law(1.656, volume),
    prefactors=10.0,  # Å²/ps
    barriers=[0.67],  # eV，只有单空位能移动
    production=[1.0],  # 每个离位原子留下一个空位
    largest=30_000_000,
)
interstitials = DefectClusters(
    energies=[4.0], prefactors=10.0, barriers=[0.34], production=[1.0]
)
crystal = {
    "volume": volume,
    "contact": 3.7,  # Å
    "dislocation_density": 5e-7,  # 1/Å²，即 5e13 m⁻²
    "dislocation_efficiency": (1.36, 1.43),
}
irradiation = Stage(duration=1e5, temperature=575.0, dose_rate=1e-3)
times = np.geomspace(1.0, 1e5, 51)  # s
run = cluster_dynamics(vacancies, interstitials, irradiation, **crystal, times=times)

run.doses[-1]  # 100 dpa
run.density("vacancies", 2)[-1]  # 每 Å³ 有 1.40e-8 个空洞，即每 m³ 1.4e22 个
2 * run.mean_radius("vacancies")[-1]  # 平均直径 231 Å
run.swelling()[-1]  # 0.104，即肿胀 10.4 %

with plot.style():
    fig, (a, b) = plot.figure("double", 65, ncols=2)
    a.loglog(run.doses[1:], run.density("vacancies", 2)[1:] * 1e24)
    a.set(xlim=(1e-3, 100), ylim=(1e13, 1e17))
    a.set_xlabel("Dose (dpa)")
    a.set_ylabel("Voids (cm$^{-3}$)")
    for dose in (0.1, 1.0, 10.0, 100.0):
        index = np.argmin(abs(run.doses - dose))
        radii, density = run.distribution("vacancies", index)
        b.plot(radii / 5.0, density * 5e24, label=f"{dose:g} dpa")
    b.set(xlim=(0, 32), yscale="log", ylim=(1e12, 1e16))
    b.set_xlabel("Diameter (nm)")
    b.set_ylabel("Voids per diameter (cm$^{-3}$ nm$^{-1}$)")
    b.legend()
    plot.save(fig, "images/cluster-dynamics", formats=("png",))
```

![空洞密度随剂量的变化，以及四个剂量下空洞直径的分布](images/cluster-dynamics.png)

*左：单位体积内的空洞数随剂量的变化，含两个或更多空位的都算空洞。右：四个剂量下空洞直径的分布。位错吸收的间隙原子比空位略多，剩下的空位使空洞长大。*

在 Apple M5 上，这次计算约用 0.3 s。能量、扩散参数和其他数值取自 [Kohnert、Wirth 和 Capolungo (2018)](../reference/references.md#kohnert2018) 的表 2。这张表没有说明空位离位错多近时会被俘获。我们假定这个距离为 3.7 Å，与 `contact` 相同，按[下面的公式](#the-efficiency-of-dislocations)得到吸收效率 1.36，间隙原子的效率再大 5 %。因此，这个例子只用来说明怎样计算，不是对铁的预测。

## 输入参数的影响有多大 { #how-much-the-input-matters }

结果随能量按指数变化。对每个没有把握的输入，请按它的误差改一改，看看结果怎样变：

```python
from dataclasses import replace

for barrier in (0.62, 0.72):
    other = replace(vacancies, barriers=[barrier])
    run_2 = cluster_dynamics(other, interstitials, irradiation, **crystal)
    run_2.density("vacancies", 2)[-1], 2 * run_2.mean_radius("vacancies")[-1]
# 0.62 eV：每 Å³ 4.8e-9 个，385 Å；0.72 eV：每 Å³ 3.7e-8 个，142 Å
```

势垒低 0.05 eV，空洞就只剩三分之一。最小的那些团簇的能量影响最大，因为能形成多少空洞由它们决定。所以，小团簇的能量要逐个计算，只有更大的团簇才用能量公式。反应距离和吸收效率往往是假定的，这个例子也是如此，所以也要改变它们试一试。

## 退火与多个阶段 { #annealing-and-several-stages }

要改变温度或者停止辐照，就传入由几个阶段组成的列表。`Stage` 中写两个温度，表示从第一个温度线性变到第二个。用 `initial` 可以从前一次计算的终点接着算。下面把辐照过的金属在半小时内从 575 K 加热到 1100 K，再保温一小时：

```python
anneal = [Stage(1800.0, (575.0, 1100.0)), Stage(3600.0, 1100.0)]
after = cluster_dynamics(vacancies, interstitials, anneal, initial=run, **crystal)
after.density("vacancies", 2)[-1], 2 * after.mean_radius("vacancies")[-1]
# 每 Å³ 2.7e-9 个，333 Å：小空洞溶解，大空洞长大
```

`initial` 也可以是一个字典，按大小给出平均每个原子的团簇数。正的大小表示间隙原子，负的表示空位。例如，`{-1: 1e-5}` 是一块淬火后的金属，每 100 000 个原子有一个空位。级联碰撞的结果也可以这样输入。如果不考虑某一类缺陷，就为它传入 `None`。

## 输入参数从哪里来 { #where-the-input-comes-from }

| 输入 | 在 MDAPY 中怎样得到 |
|---|---|
| 单个缺陷的能量 | [`vacancy_formation_energy` 和 `interstitial_formation_energy`](../properties/defect-energies.md) |
| 小团簇的能量 | 去掉或加入原子，用 [`minimize`](minimize.md) 弛豫，再减去完整晶体中同样多原子的能量 |
| `capillary_law` 的表面能 | [`surface_energy`](../properties/defect-energies.md) |
| 势垒 | [微动弹性带](neb.md)或[二聚体方法](dimer.md) |
| 扩散系数的前因子 | [均方位移](../analysis/msd.md)；或者用 [`vineyard_rate`](transition-rates.md) 算出跳跃速率，乘以跳跃距离的平方，再乘以近邻数，除以 6 |
| 位错密度 | [位错分析](../analysis/dislocations.md)，位错线总长除以体积 |
| 每个离位原子留下的团簇 | 对[级联碰撞](../examples/radiation-cascade.md)做 [Wigner–Seitz 分析](../analysis/wigner-seitz.md)，再做[退火](object-monte-carlo.md#from-a-cascade-to-cluster-dynamics) |

如果已知的是结合能，那么团簇的能量等于其中各单个缺陷的能量之和，减去直到这个大小为止的所有结合能：`F = n * F1 - np.cumsum([0, E2, E3, ...])`，`n` 从 1 开始。

## 参数 { #parameters }

`mdapy.simulation.rate_theory.cluster_dynamics(vacancies, interstitials, stages, *, volume, contact=0.0, recombination_distance=0.0, dislocation_density=0.0, dislocation_efficiency=(1.0, 1.0), grain_size=None, thickness=None, initial=None, times=None, tolerance=1e-4, group_width=0.03, progress=None, cancel=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `vacancies`、`interstitials` | `DefectClusters` 或 `None` | | | 两类缺陷的团簇，见下一个表。`None` 表示不考虑这一类 |
| `stages` | `Stage` 或由它们组成的序列 | | | 整个过程，见下文 |
| `volume` | float64 | | Å³ | 一个原子的体积 |
| `contact` | float64 | 0.0 | Å | 两个团簇的表面相距这么近时发生反应 |
| `recombination_distance` | float64 | 0.0 | Å | 空位和间隙原子相距这么近时会自发复合。它是异类团簇之间反应距离的下限 |
| `dislocation_density` | float64 | 0.0 | 1/Å² | 单位体积内位错线的长度。10¹⁴ m⁻² 即 1e-6 |
| `dislocation_efficiency` | (float64, float64) | (1.0, 1.0) | | 位错吸收空位和间隙原子的效率 |
| `grain_size` | float64 或 `None` | `None` | Å | 晶粒直径，晶界会吸收缺陷 |
| `thickness` | float64 或 `None` | `None` | Å | 薄膜厚度，两个表面会吸收缺陷 |
| `initial` | dict、`RateTheoryResult` 或 `None` | `None` | 每个原子 | 开始时的团簇，以带符号的大小为键；也可以是以前的结果，其大小分组必须相同。`None` 表示完整晶体 |
| `times` | (T,) float64 或 `None` | `None` | s | 除开始时刻和每个阶段的终点外，还要保存哪些时刻的状态。`None` 表示每个阶段保存 60 个状态：恒温时从阶段长度的百万分之一开始按等比取时刻，变温时按等间隔取 |
| `tolerance` | float64 | 1e-4 | | 每个时间步允许的相对误差 |
| `group_width` | float64 | 0.03 | | 大团簇分组的宽度与团簇大小之比，见[方法](#the-method) |
| `progress` | 可调用对象或 `None` | `None` | | 以 `progress(done, total)` 的形式调用 |
| `cancel` | `CancelToken` 或 `None` | `None` | | 取消计算，见[并行](../structures/parallelism.md) |

`DefectClusters(energies, prefactors, barriers, law=None, production=(), shape="sphere", burgers=None, efficiency=(1.0, 1.0), largest=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `energies` | (K,) float64 | | eV | 含 1、2、…、K 个缺陷的团簇的形成能 |
| `prefactors` | float64 或 (M,) float64 | | Å²/ps | 扩散系数的前因子，可以所有能移动的大小共用一个，也可以每个大小一个。1 Å²/ps 即 10⁻⁸ m²/s |
| `barriers` | (M,) float64 | | eV | 含 1、…、M 个缺陷的团簇的迁移能。更大的团簇不移动 |
| `law` | 可调用对象或 `None` | `None` | eV | 更大团簇的能量，`law(sizes)`。它得到一个由大小组成的 float64 数组，其中的大小不一定是整数，要返回同样多个能量。MDAPY 会加上一个常数，使它与 `energies` 衔接 |
| `production` | (J,) float64 | 无 | | 一个离位原子留下多少个含 1、…、J 个缺陷的团簇 |
| `shape` | str | `"sphere"` | | `"sphere"`；或 `"loop"`，表示含两个或更多缺陷的团簇是平的位错环 |
| `burgers` | float64 或 `None` | `None` | Å | Burgers 矢量的长度，位错环必须给出 |
| `efficiency` | (float64, float64) | (1.0, 1.0) | | 含两个或更多缺陷的团簇吸收空位和间隙原子时所乘的系数 |
| `largest` | int64 或 `None` | `None` | | 最大的团簇。`None` 在有 `law` 时表示 1 000 000，否则表示 K。取 1 时缺陷不聚集 |

`Stage(duration, temperature, dose_rate=0.0)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `duration` | float64 | | s | 这个阶段持续多久 |
| `temperature` | float64 或 (float64, float64) | | K | 恒定温度，或线性变化的起始和终止温度 |
| `dose_rate` | float64 | 0.0 | dpa/s | 每秒的 dpa。0 表示退火 |

计算大团簇的能量有两个现成的公式，也可以用自己写的关于大小的函数：

- `capillary_law(surface_energy, volume)` 计算球形空洞的表面的能量，表面能以 J/m² 为单位。
- `loop_law(shear_modulus, poisson_ratio, burgers, volume, core_radius, fault_energy=0.0)` 计算各向同性晶体中圆形棱柱位错环的能量。剪切模量以 GPa 为单位，长度以 Å 为单位，层错能以 J/m² 为单位。请先用原子模型算出一些位错环的能量，再由它们拟合 `core_radius`。

## 结果 { #results }

`cluster_dynamics` 返回 `RateTheoryResult`。其中的浓度都是平均每个原子的团簇数。小团簇每个大小单独算，大团簇按大小分组，每组有第一个和最后一个大小。

| 名称 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `times` | (T,) float64 | s | 从开始算起的时间 |
| `doses` | (T,) float64 | dpa | 剂量 |
| `temperatures` | (T,) float64 | K | 温度 |
| `smallest`、`largest` | (C,) int64 | | 每组的第一个和最后一个大小，n 表示 n 个间隙原子，−n 表示 n 个空位 |
| `numbers` | (T, C) float64 | 每个原子 | 每组的团簇数 |
| `contents` | (T, C) float64 | 每个原子 | 每组团簇中的空位数或间隙原子数 |
| `produced` | (T, 2) float64 | 每个原子 | 辐照产生的空位数和间隙原子数 |
| `absorbed` | (T, 2) float64 | 每个原子 | 被位错和表面吸收的空位数和间隙原子数。如果位错和表面放出的比吸收的多，就是负数 |
| `outgrown` | (T, 2) float64 | 每个原子 | 长得比 `largest` 更大的团簇中的空位数和间隙原子数 |
| `negative_share` | (T,) float64 | | 不移动的团簇中数目为负的占多少，这是分组太宽造成的误差 |
| `vacancies`、`interstitials`、`volume` | | | 输入的参数 |

下面的方法计算实验能测量的量。`kind` 是 `"vacancies"` 或 `"interstitials"`，`minimum` 是计入的最小团簇，可以取显微镜刚好能看到的大小：

| 方法 | 返回值 | 单位 |
|---|---|---|
| `density(kind, minimum=1)` | (T,) float64，单位体积内的团簇数 | 1/Å³ |
| `mean_radius(kind, minimum=2)` | (T,) float64，平均半径，没有团簇时为 NaN | Å |
| `swelling(minimum=2)` | (T,) float64，空洞体积与晶体体积之比 | |
| `distribution(kind, index=-1)` | 两个 (K,) float64：半径，以及 `times[index]` 时刻单位体积内、半径每 Å 区间的团簇数 | Å、1/Å⁴ |

## 错误 { #errors }

参数超出上面各表的范围时，会抛出 `InvalidParameter`。下面几种情况也会：

- 有辐照时，`production` 留下的空位数和间隙原子数相差超过 0.1 %；
- 能移动的团簇的能量不是正数，这样晶体会被它们充满；
- `law` 没有为每个大小返回有限的能量；
- `initial` 是以前的结果，但大小分组不同。

下面两种情况会抛出 `CalculationFailed`：

- 长得比 `largest` 更大的团簇带走了团簇中超过 0.1 % 的缺陷。请增大这个值，增加的计算量很小；
- 一个阶段需要超过 200 000 步，或者时间步变得太小。错误信息会说明算到了哪个时刻。原因通常是某两个能量值使一种团簇一形成就分解。

如果数目为负的团簇超过 0.5 %，MDAPY 会发出警告。这时请减小 `group_width`。

## 这种方法没有考虑什么 { #what-the-method-leaves-out }

- **位置。** 每个团簇遇到的都是其他团簇的平均浓度。电子辐照产生的近距离缺陷对，以及级联碰撞中心密集的缺陷，实际的复合比这样算出的多。请先用[对象动力学蒙特卡洛](object-monte-carlo.md#from-a-cascade-to-cluster-dynamics)对级联碰撞做退火，再输入剩下的团簇。模型中的浓度也不随离表面的深度变化。
- **小体积。** 算出的数目都是平均值。如果所考虑的体积中平均不到一个团簇左右，结果就由偶然性决定，这时要用[对象动力学蒙特卡洛](object-monte-carlo.md)。
- **滑移的位错环。** 所有能移动的团簇都做三维扩散。沿一条直线滑移的位错环，反应速率与此不同。
- **大团簇相遇。** 两个不移动的空洞或位错环不会合并，位错密度也不变。
- **溶质、氦和应力。** 可以改变势垒来描述陷阱，但不能加入第二种元素。溶质怎样借助空位形成有序结构和析出相，可以用[空位的动力学蒙特卡洛](vacancy-monte-carlo.md)计算。
- **密集的空洞。** 空洞很密时，每个空洞吸收的缺陷比它单独存在时略多。在上面的例子中，到 100 dpa 时，这会使空洞密度至多降低约 27 %，直径至多增大约 9 %，肿胀至多减小约 7 %。低于 0.1 dpa 时，影响小于 5 %。

## 方法 { #the-method }

这里的大小带符号：x = n 表示 n 个间隙原子，x = −n 表示 n 个空位，x = 0 表示完整晶体。\(c_x\) 是平均每个原子的团簇数，其中 \(c_0 = 1\)；\(F_x\) 是团簇的形成能。能移动的团簇 m 与团簇 x 的每个反应，速率都是

\[
R = \frac{K}{\Omega}\left[c_m c_x - c_{m+x}\,
e^{-(F_m + F_x - F_{m+x})/k_\mathrm{B}T}\right]\frac{1}{1+\delta_{mx}},
\]

其中 Ω 是一个原子的体积。第一项是两个团簇相遇，第二项是较大的团簇放出 m。复合、长大、缩小和成对，都由这一个公式得到。因此，如果有位错或表面而没有辐照，每种浓度最后都会达到平衡值 \(e^{-F_x/k_\mathrm{B}T}\)。

速率常数 K 是两个团簇各自扩散的贡献之和：

\[
K = 4\pi\,\left[D_m\,Z\,C(x; m) + D_x\,Z\,C(m; x)\right],\qquad D = D_0\,e^{-E/k_\mathrm{B}T},
\]

其中 Z 是吸收一方的 `efficiency`。C 是吸收能力相同的球的半径。对球形团簇，它等于两个半径加上 `contact`。对位错环，MDAPY 把它当作一个圆环来算，圆环的半径就是位错环的半径，截面的半径等于移动团簇的半径加上 `contact`。

### 位错的吸收效率 { #the-efficiency-of-dislocations }

设晶体的位错密度为 ρ，位错在距离 \(r\) 处俘获缺陷，那么它的效率是

\[
Z = \frac{2\pi\,(1-h^2)}{\ln(1/h) - 3/4 + h^2(4-h^2)/4},\qquad h = r\sqrt{\pi\rho}.
\]

间隙原子引起的晶格畸变更大，在比空位更远的地方就会被俘获。空洞正是因为这个差别才长大，所以肿胀对它很敏感。

### 薄膜与晶粒 { #foils-and-grains }

薄膜的表面和晶界每秒吸收 \(D k^2 c\) 的缺陷，其中 c 是整个薄膜或晶粒内的**平均**浓度。如果没有别的东西吸收缺陷，厚度为 l 的薄膜有 \(k^2 = 12/l^2\)，直径为 d 的晶粒有 \(k^2 = 60/d^2\)，用半径表示就是 \(15/R^2\)。如果团簇和位错也在吸收缺陷，内部的浓度分布会更平坦，\(k^2\) 也更大。MDAPY 在每个时刻都会计算它。你可能还会见到 \(8/l^2\) 和 \(6/R^2\)。这两个值对应的是中心处的**最大**浓度，不能与平均浓度一起使用。

计算复合时用的是两个平均浓度的乘积。如果只有表面吸收缺陷，这个乘积偏小，偏小的倍数在薄膜中最大为 1.2，在晶粒中最大为 1.43。

### 大团簇与时间步 { #large-sizes-and-steps-in-time }

大小不超过 16 的团簇，每个大小有一个方程；如果有更大的团簇能移动，单独列方程的大小还会更多。再往上，团簇按大小分组，每组的宽度是 `group_width` 乘以团簇大小。每组有两个未知数：团簇的数目和平均大小。这就是 [Golubov 等 (2001)](../reference/references.md#golubov2001) 的分组方法，这里推广到了任意大小的移动团簇。这样分组，空位和间隙原子的总数严格守恒。辐照时，分组宽度几乎不影响结果。退火时，大团簇会靠消耗小团簇长大，这时宽度应保持在 0.03 或更小。

时间积分用 RODAS4，这是一种四阶隐式方法，按 `tolerance` 自动选择步长。[Jourdan 等 (2014)](../reference/references.md#jourdan2014) 介绍了这些方程，以及大小很多时怎样求解。

MDAPY 的测试把反应速率与一个逐个写出每个反应的程序比较，把解与另一种积分方法的结果比较。此外，还与下列结果比较：团簇聚集和长大的精确解，空洞和位错环的粗化规律，在网格上求解的向薄膜表面和晶界的扩散，以及每个大小都有自己方程的计算。

## 参考文献 { #references }

- [Kohnert、Wirth 和 Capolungo (2018)](../reference/references.md#kohnert2018)，这种方法的综述
- [Golubov 等 (2001)](../reference/references.md#golubov2001)，每组有两个未知数的分组方法
- [Jourdan 等 (2014)](../reference/references.md#jourdan2014)，有移动团簇时的高效求解

<!-- translated from 280a2b021685 -->
