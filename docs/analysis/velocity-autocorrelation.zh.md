# 速度自相关与振动态密度 { #velocity-autocorrelation-and-vibrational-density-of-states }

`VelocityAutocorrelation` 追踪轨迹中原子速度如何失去记忆。由它得到运行温度下的振动态密度（全部原子的和各元素的）以及扩散系数。

300 K 的铝，四次独立运行，与静止晶体的[声子](../properties/phonons.md)对照：

```python
import numpy as np

from mdapy.analysis import VelocityAutocorrelation
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.phonons import phonons, primitive_cell
from mdapy.simulation import MolecularDynamics

potential = EAM.zhou(["Al"])
crystal = build_crystal("fcc", 4.07, elements="Al", repeat=(8, 8, 8))  # 2048 个原子

runs = []
for seed in (1, 2, 3, 4):
    with MolecularDynamics(crystal, potential, timestep=0.002) as md:
        md.velocities(300, seed=seed)
        md.run(
            1000,
            ensemble="nvt",
            temperature=300,
            thermostat="langevin",
            keep_momentum=True,
            seed=seed,
        )  # 恒温器设定温度，之后不再干扰运动
        runs.append(list(md.iterate(2500, save_every=10)))  # 5 ps，每 0.02 ps 一帧

result = VelocityAutocorrelation(resolution=0.5).compute(*runs)
result.frequencies, result.dos  # THz，1/THz 每原子
result.temperature  # K

cell = primitive_cell(build_crystal("fcc", 4.07, elements="Al"))
width = 0.5 / np.sqrt(8 * np.log(2))  # 相同的展宽
rest = phonons(cell, potential).dos(20, frequencies=result.frequencies, sigma=width)
```

```python
from mdapy.visualization import plot

with plot.style():
    fig, (a, b) = plot.figure("double", 60, nrows=1, ncols=2)
    plot.velocity_autocorrelation(result, ax=a)
    a.set_xlim(0, 2)
    plot.vibrational_dos(result, ax=b)
    b.plot(rest.frequencies, rest.dos, "k--", lw=0.8, label="phonons, at rest")
    b.set_xlim(0, 12)
    b.legend()
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/velocity-autocorrelation", formats=("png",))
```

![300 K 铝的速度自相关，以及它的振动态密度与其声子态密度的对照](images/velocity-autocorrelation.png)

*a：速度在 0.1 ps 内反向，如晶体中的原子那样；0.6 ps 后还剩二十分之一的关联。b：运动原子的态密度有静止声子的两个峰，但更低更宽，因为 300 K 下的振动寿命有限。*

## 液体中的扩散 { #diffusion-in-a-liquid }

关联积分的三分之一趋于扩散系数。液态氩，与同一批帧的[均方位移](msd.md)对照：

```python
from mdapy.analysis import MeanSquaredDisplacement
from mdapy.calculators import LennardJones

liquid = build_crystal("fcc", 5.70, elements="Ar", repeat=(5, 5, 5))
argon = LennardJones((0.0104, 3.40), 8.5)
with MolecularDynamics(liquid, argon, timestep=0.005) as md:
    md.velocities(300, seed=1)
    md.run(
        2000,
        ensemble="nvt",
        temperature=120,
        thermostat="langevin",
        keep_momentum=True,  # 液体不能漂移
        seed=1,
    )
    frames = list(md.iterate(12000, save_every=8))  # 60 ps，每 0.04 ps 一帧

flow = VelocityAutocorrelation(resolution=0.5).compute(frames)
msd = MeanSquaredDisplacement().compute(frames)
slope = (msd.msd[200] - msd.msd[50]) / (150 * 0.04) / 6  # Å²/ps

flow.diffusion[-1], flow.diffusion_error[-1], slope
```

```python
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(flow.times, flow.diffusion, label="velocities")
    ax.fill_between(
        flow.times,
        flow.diffusion - flow.diffusion_error,
        flow.diffusion + flow.diffusion_error,
        alpha=0.3,
        lw=0,
    )
    ax.axhline(slope, color="k", ls="--", lw=0.8, label="slope of the MSD / 6")
    ax.set(xlabel="time (ps)", ylabel="D (Å²/ps)", ylim=(0, None))
    ax.legend()
    plot.save(fig, "images/velocity-diffusion", formats=("png",))
```

![液态氩速度自相关的积分，在均方位移的扩散系数处趋于平稳](images/velocity-diffusion.png)

*取曲线平稳处的值：在此之前积分仍在增长，很久之后只增加噪声。这里在 3 ps 处给出 0.272 ± 0.005 Å²/ps，均方位移给出 0.276。色带为标准误差。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `resolution` | float64 | `0.2` | THz | 使态密度展宽的高斯的半高全宽；关联函数的间隔最大到 1.5 / `resolution`，0.2 THz 时为 7.5 ps |

`compute(*runs, atoms=None, interval=None, progress=None, cancel=None)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `*runs` | `System` 的可迭代对象 | | | 一段运行的帧：列表、[`Trajectory`](../structures/trajectory.md)，或运行进行中的 [`iterate`](../simulation/records.md)；或同一批原子的多段独立运行。每一帧有 `velocities`，以及 `element` 或 `mass` |
| `atoms` | (N,) bool or (M,) int64 | 全部 | | 要取的原子，是每段运行第一帧的掩码或索引 |
| `interval` | float64 | | ps | 帧间时间；默认取 `info["time"]` 的间隔，MDAPY 的动力学会写它。LAMMPS dump 没有，需给出 |
| `progress` | callable | | | 按 `progress(done, total)` 调用，传入已读帧数，总数未知时 total 为 0 |
| `cancel` | `CancelToken` | | | 停止计算 |

当第一帧有 `id` 列时按它匹配原子。盒子可以变化。

- **帧间时间。** 最高频率是每 ps 帧数的一半，更快的运动会以虚假的较低频率出现。在最短周期内至少取四帧：金属取 0.02 ps，含氢键的取 0.002 ps。
- **运行长度。** 必须长于 1.5 / `resolution`；长十倍才能得到有参考价值的误差。
- **盒子大小。** 小晶体的频率少，表现为分立的峰，延长运行并不能消除：如 500 个铝原子、分辨率 0.3 THz。换大盒子或更宽的分辨率。
- **系综。** 在恒定能量下记录。Langevin 恒温器使速度受阻尼：它给每条谱线的宽度增加 1 / (2π × 其阻尼时间)，并改变扩散。
- **漂移。** Langevin 恒温器使整个体系带有一个小速度 V，它在间隔 t 处给扩散增加 V²t / 3，对 500 个原子有百分之几。像上面那样用 `keep_momentum=True` 平衡，或用默认恒温器。
- **多次运行。** 冷晶体中各振动之间几乎不交换能量：每个都保持起始时的能量，一次运行给出位置正确的谱线，但高度并非该温度下的高度，而其误差也看不出这一点。请给出多次不同种子的运行。

## 结果 { #results }

返回 `VelocityAutocorrelationResult`，第一个间隔之后还有 L 个间隔：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `times` | (L + 1,) float64 | ps | 间隔 |
| `correlation` | (L + 1,) float64 | Å²/ps² | **v**(t) · **v**(0) 的平均值 |
| `frequencies`, `energies` | (L + 1,) float64 | THz, meV | ν（不是 2πν）和 hν |
| `dos` | (L + 1,) float64 | 1/THz | 每原子的振动态密度；积分为 3，同[声子](../properties/phonons.md)的 |
| `diffusion` | (L + 1,) float64 | Å²/ps | 关联函数积分到各间隔为止的三分之一；1 Å²/ps 为 10⁻⁸ m²/s |
| `correlation_error`, `dos_error`, `diffusion_error` | (L + 1,) float64 or None | | 它们的标准误差 |
| `partial_correlation`, `partial_dos`, `partial_diffusion` | dict | | 各元素的对应量，按该元素每原子计 |
| `temperature` | float64 | K | 由动能得到的温度 |
| `num_frames`, `num_blocks` | int32 | | 读取的帧数，以及计算误差所用的分块数 |

误差来自时间上 16 到 32 个分块的离散，运行不少于四次时则来自各次运行的离散；分块不足四个时为 `None`。它们是相关数据的标准误差，自身的不确定度约为 15 到 20 %，在 ν = 0 处（其涨落最慢）偏小。

占用的内存相当于帧数为间隔数两倍的速度数据，与总帧数无关：10,000 个原子、750 个间隔为 0.36 GB。原子更多时用 `atoms` 随机抽取一部分。

## 错误 { #errors }

| 抛出 | 条件 |
|---|---|
| `MissingProperty` | 帧没有 `velocities`，或既没有 `element` 也没有 `mass` |
| `InvalidParameter` | `resolution` 或 `interval` 不为正；没有帧或原子；帧没有时间且未给 `interval`，或帧间隔不相等；运行短于最长间隔；各段运行的原子不同；原子不运动 |
| `Cancelled` | 计算被取消 |

## 定义 { #definition }

以每一帧为时间起点，每原子态密度为

$$
g(\nu) = \frac{12}{C(0)} \int_0^\infty C(t) \cos(2\pi\nu t)\, w(t)\, dt , \qquad
C(t) = \Big\langle \sum_j m_j\, \mathbf v_j(t_0 + t) \cdot \mathbf v_j(t_0) \Big\rangle ,
$$

$w(t) = \exp(-(\pi\, \Delta\nu\, t)^2 / 4 \ln 2)$ 用半高全宽为 $\Delta\nu$（即 `resolution`）的高斯对其展宽。给出的关联函数不含 $w$。在简谐晶体中，$g$ 就是声子态密度 [(Dickey and Paskin 1969)](../reference/references.md#dickey1969)。在液体中它在零频处不为零：$g(0) = 12\, m D / k_B T$ [(Lin et al. 2003)](../reference/references.md#lin2003)。运动是经典的。

## 另见 { #see-also }

- [动态结构因子](dynamic-structure-factor.md)：每个波矢处的同一量。
- [有限温度下的声子](../properties/thermal-phonons.md)：由运行得到力常数，含全部声子支。

<!-- translated from 650758c502bc -->
