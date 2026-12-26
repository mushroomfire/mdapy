# 均方位移

`MeanSquaredDisplacement` 给出轨迹中原子的均方位移随帧间间隔的变化，由此可得扩散系数。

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
dt = 0.1  # 帧间时间（ps）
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

*随机行走随时间线性扩展；拟合斜率除以 6 即图例中的扩散系数。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `window` | bool | `True` | | 对所有时间起点取平均，否则只相对第一帧度量 |
| `unwrap` | bool | `True` | | 跨越周期边界追踪原子；否则直接使用给定位置（已展开） |

`compute(frames)` 接收体系序列，如列表或 [`Trajectory`](../structures/trajectory.md)，每帧中原子相同。当第一帧有 `id` 列时（如 LAMMPS dump），每帧都需要有该列，原子按 id 匹配，各帧列出原子的顺序任意；没有 id 时，各帧原子顺序相同。

给 `unwrap=True` 时，跨越周期边界逐帧追踪每个原子：

- 当两个相邻帧都有镜像标志（`image` 列，如带 `ix iy iz` 的 LAMMPS dump）时依据该标志；
- 否则取离它在上一帧中位置最近的周期镜像，这要求每个原子在两帧之间的移动小于盒子的一半。

盒子可以逐帧变化。有镜像标志时，原子在某帧中的位置是其位置加上标志乘以该帧的晶格矢量，即 LAMMPS 和 OVITO 的展开方式：盒子变化时，离出发点若干个盒子远的原子随盒子移动，移动量为变化量乘以这个倍数。给 `unwrap=False` 时（位置已经展开，如 LAMMPS dump 的 `xu yu zu`），直接使用给定位置。

## 来自分子动力学的数据 { #from-molecular-dynamics }

[`MolecularDynamics`](../simulation/records.md) 保存或给出的每一帧都带有 `image` 列，即每个原子自开始以来跨过的盒子数（从起始体系的标志接着计数），在 MDAPY、GPU 和 LAMMPS 中都一样，因此无论原子在两帧之间移动多远都能准确追踪：

```python
from mdapy.build import build_crystal
from mdapy.calculators import LennardJones
from mdapy.simulation import MolecularDynamics

liquid = build_crystal("fcc", 5.26, elements="Ar", repeat=(3, 3, 3))
argon = LennardJones((0.0104, 3.40), 8.0)
with MolecularDynamics(liquid, argon, timestep=0.005) as md:
    md.velocities(600, seed=1)
    md.run(2000, save_every=50, ensemble="nvt", temperature=600)
    result = MeanSquaredDisplacement().compute(md.frames)  # 间隔以帧计，每帧 0.25 ps
```

[`mdapy.io.write`](../structures/io.md) 在它写出的文件（扩展 XYZ、LAMMPS dump（`ix iy iz`）和 MDAPY 自己的格式）中保留 `image` 列，因此长时间运行中用 [`iterate`](../simulation/records.md#frames-in-files) 边跑边写的帧，再用 [`read_trajectory`](../structures/trajectory.md) 读回，给出相同的位移。

## 结果 { #results }

返回 `DisplacementResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `lag` | (T,) int64 | 以帧计的间隔 $m$，从 0 到 T − 1；间隔时间为 $m$ 乘以帧间时间 |
| `msd` | (T,) float64 | 每个间隔的均方位移（Å²） |
| `components` | (T, 3) float64 | 其 x、y 和 z 分量（Å²） |

## 错误 { #errors }

没有帧、各帧原子数不同、帧中没有原子，以及第一帧有 id 时 id 重复或某帧缺少相同的 id，`compute` 抛出 `InvalidParameter`。

## 定义 { #definition }

记 $N$ 个原子在 $T$ 帧中第 $k$ 帧的位置为 $\mathbf r_i(k)$（按上述方式展开），对所有时间起点取平均的均方位移（`window=True`）为

$$
\text{MSD}(m) = \frac{1}{N} \sum_i \frac{1}{T - m} \sum_{k=0}^{T-m-1}
\lvert \mathbf r_i(k + m) - \mathbf r_i(k) \rvert^2 ,
$$

按 [Calandrini et al. (2011)](../reference/references.md#calandrini2011) 所述的方法用快速傅里叶变换计算；只相对第一帧（`window=False`）时为

$$
\text{MSD}(m) = \frac{1}{N} \sum_i \lvert \mathbf r_i(m) - \mathbf r_i(0) \rvert^2 .
$$

对所有起点取平均更平滑，但最大的间隔只有很少的起点：$T - m$ 个，$m = T - 1$ 时只有一个。对于扩散系数为 $D$ 的扩散原子，长时间 $t$ 下 $\text{MSD} \to 6 D t$，每个分量趋于 $2 D t$。

!!! quote "请引用"
    使用 `window=True` 时，请引用 [Calandrini et al. (2011)](../reference/references.md#calandrini2011)。

## 另见 { #see-also }

- [自 Van Hove 函数](van-hove.md)：平均值背后的分布。
- LAMMPS [`compute msd`](https://docs.lammps.org/compute_msd.html)，与 `window=False` 相同。
- OVITO [Calculate displacements](https://docs.ovito.org/reference/pipelines/modifiers/displacement_vectors.html)，在 [Unwrap trajectories](https://docs.ovito.org/reference/pipelines/modifiers/unwrap_trajectories.html) 之后使用。

<!-- translated from efeb947ea588 -->
