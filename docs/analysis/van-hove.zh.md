# 自 Van Hove 函数

自 Van Hove 函数是原子在给定时间内移动距离的分布。[均方位移](msd.md)只是这个分布的一种平均。完整的分布还能显示，是所有原子都扩散了一点，还是少数原子跳跃而其余原子留在原处，后者见于过冷液体和玻璃。非高斯参数用一个数衡量这种差别。

在 MDAPY 中它是 `SelfVanHove` 类。下面的例子分析 90 K 的液态氩，这个温度接近它的熔点：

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

![液态氩的原子在三个时间后的位移分布，以及非高斯参数随时间的变化](images/van-hove.png)

*液态氩中的位移。a：三个时间后的分布。虚线是均方位移相同的高斯运动。与它相比，2 ps 后有更多原子仍在起点附近，也有更多原子移动得很远。b：原子自由飞行时，非高斯参数为 0。它在约 2 ps 时最大，这时一些原子已经离开近邻构成的笼子，另一些还没有。此后所有原子都在扩散，它又减小。*

## 参数 { #parameters }

`SelfVanHove(times, r_max=10.0, bins=200, *, unwrap=True)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `times` | float64 或 (T,) float64 | | ps | 测量经过这些时间后的位移。每个时间都取为相邻两帧时间间隔的最接近的整数倍，取整后相同的时间只计一次 |
| `r_max` | float64 | `10.0` | Å | 位移区间的上端 |
| `bins` | int32 | `200` | | 区间的个数 |
| `unwrap` | bool | `True` | | `True`：跨过周期边界跟踪原子，与[均方位移](msd.md#parameters)相同；`False`：直接使用给出的位置，它们应当已经展开 |

`compute(*runs, atoms=None, interval=None, progress=None, cancel=None)` 接受一次或多次模拟的各帧、所选的原子，以及相邻两帧的时间间隔，用法与 [`VelocityAutocorrelation`](velocity-autocorrelation.md#parameters) 相同。模拟过程中盒子可以变化。

**模拟的长度。** 每一帧都是一个时间起点。模拟必须比最长的时间长。达到它的十倍时，分布的尾部才可靠。

**内存和用时。** MDAPY 保留最长时间内所有帧的位置，对于 10,000 个原子和 1000 帧，这需要 0.24 GB。要减少内存，可以用 `atoms` 选择一部分原子，或者用间隔更大的帧分析较长的时间。对于 10,000 个原子，每个时间、每一帧的计算约需 0.25 ms。

**漂移。** 整个体系的漂移也算作位移。请像例子中那样在模拟中保持动量守恒，或者用 [`remove_drift`](drift.md) 消除漂移。

## 结果 { #results }

`compute` 返回 `SelfVanHoveResult`，这里设有 T 个时间和 B 个区间：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `times` | (T,) float64 | ps | 各个时间，由短到长，是相邻两帧时间间隔的整数倍 |
| `r` | (B,) float64 | Å | 各区间的中心 |
| `density` | (T, B) float64 | 1/Å | 位移的分布 4πr² G<sub>s</sub>(r, t)；它的积分是移动距离小于 `r_max` 的原子所占的比例 |
| `msd` | (T,) float64 | Å² | 均方位移，包括超过 `r_max` 的位移 |
| `non_gaussian` | (T,) float64 | | 非高斯参数 α₂；没有原子移动时为 NaN |
| `partial_density`、`partial_msd`、`partial_non_gaussian` | 字典 | | 每种元素的原子的相同的量 |
| `num_frames` | int32 | | 读取的帧数 |

## 错误 { #errors }

如果某个时间、`r_max` 或 `bins` 不是正数，构造函数会抛出 `InvalidParameter`。遇到下面的情况，`compute` 会抛出该异常：

- 没有帧，或者 `atoms` 没有选中原子；
- 某个时间短于相邻两帧时间间隔的一半；
- 某次模拟不比最长的时间长；
- 各帧没有时间，也没有给出 `interval`；
- 各帧的时间间隔不相等；
- 各次模拟的原子不同。

## 定义 { #definition }

[Van Hove (1954)](../reference/references.md#vanhove1954) 的函数的自部分，以及 [Rahman (1964)](../reference/references.md#rahman1964) 的非高斯参数，为

$$
G_s(\mathbf r, t) = \frac 1N \Big\langle \sum_j \delta\big(\mathbf r - \mathbf r_j(t_0 + t) + \mathbf r_j(t_0)\big) \Big\rangle ,
\qquad
\alpha_2(t) = \frac{3 \langle r^4 \rangle}{5 \langle r^2 \rangle^2} - 1 .
$$

在三种情况下，$G_s$ 是高斯分布，α₂ 为 0：自由运动的原子，所有格点都等价并具有立方对称性的简谐晶体，以及长时间的各向同性扩散。如果比例为 c 的原子跳跃同一距离，其余原子不动，则 α₂ = 3 / (5c) − 1。$G_s$ 的傅里叶变换是自中间散射函数，即[动态结构因子](dynamic-structure-factor.md)的 `incoherent_f`。

## 另见 { #see-also }

- [均方位移](msd.md)计算每个时间的平均值。
- [动态结构因子](dynamic-structure-factor.md)在波矢处描述同样的运动，也描述原子对的运动。

<!-- translated from e8cd99df27f0 -->
