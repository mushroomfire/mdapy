# 自 Van Hove 函数

`SelfVanHove` 给出轨迹中的原子在给定时间内走了多远，即它们位移的分布，而[均方位移](msd.md)只是其平均值。它能区分所有原子都略有扩散与少数原子跳跃、其余原子停留这两种情况（如过冷液体或玻璃中），非高斯参数则给两者的差别一个数值。

90 K（接近熔点）的液态氩：

```python
import numpy as np

from mdapy.analysis import SelfVanHove
from mdapy.build import build_crystal
from mdapy.calculators import LennardJones
from mdapy.simulation import MolecularDynamics

liquid = build_crystal("fcc", 5.75, elements="Ar", repeat=(5, 5, 5))  # 500 个原子
argon = LennardJones((0.0104, 3.40), 8.5)
with MolecularDynamics(liquid, argon, timestep=0.005) as md:
    md.velocities(400, seed=1)
    md.run(
        2000,
        ensemble="nvt",
        temperature=90,
        thermostat="langevin",
        keep_momentum=True,  # 液体不能漂移
        seed=1,
    )
    frames = list(md.iterate(12000, save_every=10))  # 60 ps，每 0.05 ps 一帧

few = SelfVanHove([0.5, 2, 8], r_max=6).compute(frames)
few.r, few.density  # Å，以及（时间, 距离）上的值，1/Å

many = SelfVanHove(np.geomspace(0.05, 20, 16)).compute(frames)
many.times, many.non_gaussian
```

```python
from mdapy.visualization import plot

with plot.style():
    fig, (a, b) = plot.figure("double", 60, nrows=1, ncols=2)
    plot.van_hove(few, ax=a, gaussian=True)
    b.semilogx(many.times, many.non_gaussian, "o-")
    b.axhline(0, color="0.75", lw=0.5)
    b.set(xlabel="time (ps)", ylabel="non-Gaussian parameter")
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/van-hove", formats=("png",))
```

![液态氩原子在三个时间后的位移分布，以及非高斯参数随时间的变化](images/van-hove.png)

*a：2 ps 后，与均方位移相同的高斯运动（虚线）相比，更多原子仍在起点附近，也有更多原子走得很远。b：原子自由飞行时非高斯参数为 0；约 2 ps 时最高，此时一些原子已离开近邻构成的笼子、另一些还没有；当全部原子都在扩散时又回落。*

## 参数 { #parameters }

`SelfVanHove(times, r_max=10.0, bins=200, *, unwrap=True)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `times` | float64 or (T,) float64 | | ps | 时间，每个取为帧间时间最接近的整数倍；落在同一倍数上的只计一次 |
| `r_max` | float64 | `10.0` | Å | 分箱的最大位移 |
| `bins` | int32 | `200` | | 分箱数 |
| `unwrap` | bool | `True` | | 跨周期边界追踪原子，同[均方位移](msd.md#parameters)；否则直接使用给定位置（已展开） |

`compute(*runs, atoms=None, interval=None, progress=None, cancel=None)` 像 [`VelocityAutocorrelation`](velocity-autocorrelation.md#parameters) 那样接收一段或多段运行的帧、部分原子和帧间时间。盒子可以变化。每一帧都是一个时间起点。运行必须长于最长时间；长十倍才能得到值得看的尾部。

会保留与最长时间对应帧数的位置：10,000 个原子、1000 帧为 0.24 GB。超过时，用 `atoms` 只取部分原子，或让长时间部分的帧间隔更大。一万个原子每个时间和每帧约需 0.25 ms。

## 结果 { #results }

返回 `SelfVanHoveResult`，对 T 个时间和 B 个分箱：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `times` | (T,) float64 | ps | 时间，从短到长，为帧间时间的整数倍 |
| `r` | (B,) float64 | Å | 分箱中点 |
| `density` | (T, B) float64 | 1/Å | 位移分布 4πr² G<sub>s</sub>(r, t)；其积分是移动小于 `r_max` 的原子比例 |
| `msd` | (T,) float64 | Å² | 均方位移，包括任意长度的位移 |
| `non_gaussian` | (T,) float64 | | 非高斯参数 α₂；没有原子移动时为 NaN |
| `partial_density`, `partial_msd`, `partial_non_gaussian` | dict | | 各元素原子的对应量 |
| `num_frames` | int32 | | 读取的帧数 |

整个体系的漂移也算作位移：像上面那样在运行中保持动量，或用 [`remove_drift`](drift.md) 去掉漂移。

## 错误 { #errors }

| 抛出 | 条件 |
|---|---|
| `InvalidParameter` | 某个时间、`r_max` 或 `bins` 不为正；某个时间短于帧间时间的一半；运行不长于最长时间；没有帧或原子；帧没有时间且未给 `interval`，或帧间隔不相等；各段运行的原子不同 |
| `Cancelled` | 计算被取消 |

## 定义 { #definition }

[Van Hove (1954)](../reference/references.md#vanhove1954) 函数的自部分和 [Rahman (1964)](../reference/references.md#rahman1964) 的非高斯参数为

$$
G_s(\mathbf r, t) = \frac 1N \Big\langle \sum_j \delta\big(\mathbf r - \mathbf r_j(t_0 + t) + \mathbf r_j(t_0)\big) \Big\rangle ,
\qquad
\alpha_2(t) = \frac{3 \langle r^4 \rangle}{5 \langle r^2 \rangle^2} - 1 .
$$

对自由运动的原子、格点全部等价且具有立方对称性的简谐晶体，以及长时间下的各向同性扩散，$G_s$ 是高斯分布，α₂ 为 0。当比例为 c 的原子跳跃同一距离而其余原子停留时，α₂ = 3 / (5c) − 1。$G_s$ 的傅里叶变换是自中间散射函数，即[动态结构因子](dynamic-structure-factor.md)的 `incoherent_f`。

## 另见 { #see-also }

- [均方位移](msd.md)：每个时间的平均值。
- [动态结构因子](dynamic-structure-factor.md)：波矢空间中的同一量，并包括原子对。

<!-- translated from 018c3385e7e9 -->
