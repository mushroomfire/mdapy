# 均方位移

均方位移（MSD）表示轨迹中的原子在给定时间内移动了多远。在固体中，它很快就不再增大，因为原子只在格点附近振动。在液体中，它随时间线性增大，由斜率可以得到扩散系数。在 MDAPY 中它是 `MeanSquaredDisplacement` 类：

```python
import numpy as np
import mdapy as mp
from mdapy.analysis import MeanSquaredDisplacement

# 10 Å 盒子中 50 个原子做随机行走的 100 帧，位置卷回盒内
rng = np.random.default_rng(0)
box = mp.Box(10.0)
walk = np.cumsum(rng.normal(scale=0.1, size=(100, 50, 3)), axis=0)
frames = [mp.System(box.wrap(x)[0], box, elements="Ar") for x in walk]

result = MeanSquaredDisplacement().compute(frames)  # 或一个 Trajectory
result.lag, result.msd  # 间隔（帧），MSD（Å²）
dt = 0.1  # 相邻两帧的时间间隔（ps）
slope = np.polyfit(result.lag[1:50] * dt, result.msd[1:50], 1)[0]
diffusion = slope / 6  # Å²/ps，约 0.05
```

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    plot.msd(result, timestep=dt, ax=ax, fit=(1, 50))
    plot.save(fig, "images/msd", formats=("png",))
```

![均方位移](images/msd.png)

*随机行走的均方位移随时间线性增大。图例中给出扩散系数，即拟合直线的斜率除以 6。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `window` | bool | `True` | | `True`：对所有时间起点取平均；`False`：只从第一帧算起 |
| `unwrap` | bool | `True` | | `True`：跨过周期边界跟踪原子；`False`：直接使用给出的位置，它们应当已经展开 |

`compute(frames)` 接受一系列体系，每一帧的原子都相同，例如列表或 [`Trajectory`](../structures/trajectory.md)。

**原子的顺序。** 如果第一帧有 `id` 列，例如 LAMMPS 的 dump，那么每一帧都要有这一列。这时原子按 id 对应，所以各帧中原子的顺序可以不同。没有 id 时，各帧中原子的顺序必须相同。

**跨过周期边界的原子。** 使用 `unwrap=True` 时，MDAPY 逐帧跟踪每个原子，跨过周期边界也不会跟丢：

- 如果相邻两帧都有镜像标志，就使用它们。镜像标志是 `image` 列，在 LAMMPS 的 dump 中是 `ix iy iz`。
- 否则，取离前一帧的位置最近的周期镜像。这要求每个原子在两帧之间移动的距离小于盒子的一半。

使用 `unwrap=False` 时，MDAPY 直接使用给出的位置。如果位置已经展开，就选用它。读取带 `xu yu zu` 的 LAMMPS dump 时不需要这样设置，因为 MDAPY 会给各帧加上[全为零的镜像标志](../reference/formats/lammps-dump.md#columns)。

**变化的盒子。** 各帧的盒子可以不同。有镜像标志时，原子展开后的位置是它的位置加上标志乘以这一帧的盒子矢量，与 LAMMPS 和 OVITO 相同。因此，如果一个原子已经跨过盒子 n 次，盒子变化时，它的位置就随之移动盒子变化量的 n 倍，即使它并没有扩散。

**小盒子中的扩散。** 周期盒子会减慢液体中的扩散，只有几百个原子时减慢 10 % 或更多。修正量可以由液体的[粘度](../properties/viscosity.md#diffusion)得到。

## 用于分子动力学 { #from-molecular-dynamics }

[`MolecularDynamics`](../simulation/records.md) 的各帧带有 `image` 列，记录每个原子跨过盒子多少次。计数从起始体系的镜像标志接着算。在 MDAPY 中、在 GPU 上和在 LAMMPS 中运行都是如此。因此，不论原子在两帧之间移动多远，都能准确跟踪。只有在 LAMMPS 中有一个限制：在 `thermo` 的两行之间，一个原子最多跨过盒子 511 次。

```python
from mdapy.build import build_crystal
from mdapy.calculators import LennardJones
from mdapy.simulation import MolecularDynamics

liquid = build_crystal("fcc", 5.26, elements="Ar", repeat=(3, 3, 3))
argon = LennardJones((0.0104, 3.40), 8.0)
with MolecularDynamics(liquid, argon, timestep=0.005) as md:
    md.velocities(600, seed=1)
    md.run(2000, save_every=50, ensemble="nvt", temperature=600)
    result = MeanSquaredDisplacement().compute(md.frames)  # 间隔以帧为单位，每帧 0.25 ps
```

[`mdapy.io.write`](../structures/io.md) 会在扩展 XYZ 文件、LAMMPS 的 dump（写成 `ix iy iz`）和 MDAPY 自己的格式中保留 `image` 列。因此，长时间模拟的各帧可以用 [`iterate`](../simulation/records.md#frames-in-files) 写入文件，再用 [`read_trajectory`](../structures/trajectory.md) 读回来，得到的位移相同。

## 结果 { #results }

`compute` 返回 `DisplacementResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `lag` | (T,) int64 | 以帧为单位的间隔 $m$，从 0 到 T − 1；对应的时间是 $m$ 乘以相邻两帧的时间间隔 |
| `msd` | (T,) float64 | 每个间隔的均方位移（Å²） |
| `components` | (T, 3) float64 | 它的 x、y 和 z 部分（Å²） |

## 错误 { #errors }

遇到下面的情况，`compute` 会抛出 `InvalidParameter`：

- 没有帧，或者帧中没有原子；
- 各帧的原子数不同；
- 第一帧中有重复的 id；
- 第一帧有 id，而后面某一帧没有 id，或者 id 不同。

## 定义 { #definition }

设体系有 $N$ 个原子、$T$ 帧，$\mathbf r_i(k)$ 是原子 $i$ 在第 $k$ 帧中展开后的位置。使用 `window=True` 时，均方位移对所有时间起点取平均：

$$
\text{MSD}(m) = \frac{1}{N} \sum_i \frac{1}{T - m} \sum_{k=0}^{T-m-1}
\lvert \mathbf r_i(k + m) - \mathbf r_i(k) \rvert^2 ,
$$

MDAPY 用快速傅里叶变换计算它，方法见 [Calandrini 等 (2011)](../reference/references.md#calandrini2011)。使用 `window=False` 时，只从第一帧算起：

$$
\text{MSD}(m) = \frac{1}{N} \sum_i \lvert \mathbf r_i(m) - \mathbf r_i(0) \rvert^2 .
$$

对所有起点取平均，曲线更平滑。不过，间隔很大时起点很少：间隔 $m$ 有 $T - m$ 个起点，$m = T - 1$ 时只有一个。拟合时不要使用这些间隔。

如果原子以扩散系数 $D$ 扩散，那么时间 $t$ 很长时，均方位移趋于 $6 D t$，它的三个分量各趋于 $2 D t$。

!!! quote "请引用"
    使用 `window=True` 时，引用 [Calandrini 等 (2011)](../reference/references.md#calandrini2011)。

## 另见 { #see-also }

- [自 Van Hove 函数](van-hove.md)给出这个平均值背后的位移分布。
- LAMMPS 的 [`compute msd`](https://docs.lammps.org/compute_msd.html) 给出的结果与 `window=False` 相同。
- 在 OVITO 中，先用 [Unwrap trajectories](https://docs.ovito.org/reference/pipelines/modifiers/unwrap_trajectories.html)，再用 [Calculate displacements](https://docs.ovito.org/reference/pipelines/modifiers/displacement_vectors.html)。

<!-- translated from ee0000623821 -->
