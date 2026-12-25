# 速度自相关与振动态密度 { #velocity-autocorrelation-and-vibrational-density-of-states }

速度自相关函数衡量模拟中的原子在多长时间内还“记得”自己的速度。由它可以得到两个重要的量。它的傅里叶变换是模拟温度下的振动态密度，可以是所有原子的，也可以是每种元素的。它的积分是扩散系数。

在 MDAPY 中它是 `VelocityAutocorrelation` 类。下面的例子对 300 K 的铝使用四次独立的模拟，并把态密度与静止晶体的[声子](../properties/phonons.md)态密度比较：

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

![300 K 下铝的速度自相关，以及它的振动态密度与声子态密度的比较](images/velocity-autocorrelation.png)

*300 K 下的铝。a：速度在 0.1 ps 内反向，晶体中的原子通常如此。0.6 ps 后，相关还剩二十分之一。b：运动原子的态密度与静止晶体的声子有同样的两个峰。它的峰更低、更宽，因为 300 K 下的振动寿命有限。*

## 液体中的扩散 { #diffusion-in-a-liquid }

相关函数的积分的三分之一趋于扩散系数。下面的例子对液态氩计算它，并用同样各帧的[均方位移](msd.md)再算一次：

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

![液态氩的速度自相关的积分，它趋于平稳，等于由均方位移得到的扩散系数](images/velocity-diffusion.png)

*液态氩的扩散系数，由积分到每个时间的结果得到，色带是标准误差。请取曲线平稳处的值。在此之前，积分仍在增大；很久以后，增加的只是噪声。这里在 3 ps 处为 0.272 ± 0.005 Å²/ps，由均方位移得到 0.276。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `resolution` | float64 | `0.2` | THz | 展宽态密度的高斯分布的半高全宽；相关函数计算到间隔 1.5 / `resolution`，对于 0.2 THz 是 7.5 ps |

`compute(*runs, atoms=None, interval=None, progress=None, cancel=None)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `*runs` | `System` 的可迭代对象 | | | 一次模拟的各帧：列表、[`Trajectory`](../structures/trajectory.md)，或正在进行的模拟的 [`iterate`](../simulation/records.md)。也可以给出相同原子的几次独立模拟。每一帧都需要有 `velocities`，以及 `element` 或 `mass` |
| `atoms` | (N,) bool 或 (M,) int64 | 全部 | | 使用哪些原子，可以是掩码，也可以是每次模拟第一帧中的索引 |
| `interval` | float64 | | ps | 相邻两帧的时间间隔；默认由 `info["time"]` 得到，MDAPY 的分子动力学会写入它。LAMMPS 的 dump 没有这个时间，所以要给出间隔 |
| `progress` | 可调用对象 | | | 以 `progress(done, total)` 的形式调用，给出已读取的帧数；总数未知时为 0 |
| `cancel` | `CancelToken` | | | 停止计算 |

如果第一帧有 `id` 列，原子按 id 对应。模拟过程中盒子可以变化。

### 怎样运行模拟 { #how-to-run }

- **相邻两帧的时间间隔。** 频谱的最高频率是每皮秒帧数的一半。更快的运动会出现在一个较低的、错误的频率处。在最短的周期内至少保存四帧：金属每 0.02 ps 一帧，与氢成的键每 0.002 ps 一帧。
- **模拟的长度。** 模拟必须长于 1.5 / `resolution`。达到它的十倍时，误差才小到可以接受。
- **盒子的大小。** 小晶体只有少数几个频率。它们表现为分开的峰，延长模拟也不能消除，例如 500 个铝原子在分辨率为 0.3 THz 时就是如此。请使用更大的盒子，或者更宽的展宽。
- **系综。** 请在能量守恒的条件下记录。Langevin 恒温器会使速度衰减。它使每条谱线增宽 1 / (2π × 它的阻尼时间)，并改变扩散。
- **漂移。** Langevin 恒温器会使整个体系留有一个小的速度 V。它在间隔 t 处使扩散系数增加 V²t / 3，对于 500 个原子，这是百分之几。请像例子中那样用 `keep_momentum=True` 平衡，或者使用默认的恒温器。
- **多次模拟。** 在低温晶体中，各个振动几乎不交换能量，每个振动都保持开始时的能量。这样，单次模拟的谱线频率正确，但高度与温度不对应，而误差反映不出这一点。请使用几次随机种子不同的模拟。

## 结果 { #results }

`compute` 返回 `VelocityAutocorrelationResult`，这里设第一个间隔之后还有 L 个间隔：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `times` | (L + 1,) float64 | ps | 各个间隔 |
| `correlation` | (L + 1,) float64 | Å²/ps² | **v**(t) · **v**(0) 的平均值 |
| `frequencies`、`energies` | (L + 1,) float64 | THz、meV | 频率 ν（不是 2πν）和能量 hν |
| `dos` | (L + 1,) float64 | 1/THz | 每个原子的振动态密度，积分为 3，与[声子](../properties/phonons.md)相同 |
| `diffusion` | (L + 1,) float64 | Å²/ps | 相关函数积分到每个间隔的结果的三分之一；1 Å²/ps 是 10⁻⁸ m²/s |
| `correlation_error`、`dos_error`、`diffusion_error` | (L + 1,) float64 或 None | | 这三个量的标准误差 |
| `partial_correlation`、`partial_dos`、`partial_diffusion` | 字典 | | 每种元素的相同的量，按该元素的每个原子计 |
| `temperature` | float64 | K | 与动能对应的温度 |
| `num_frames`、`num_blocks` | int32 | | 读取的帧数，以及计算误差所用的块数 |

**结果的误差。** MDAPY 把模拟的时间分成若干块，长的模拟分成 16 到 32 块，由各块之间的离散程度计算误差。有四次或更多次模拟时，使用各次模拟之间的离散程度。少于四块时，误差为 `None`。这些标准误差考虑了数据之间的关联，其自身的不确定度约为 15 到 20 %。在 ν = 0 处它们略偏小，因为那里的涨落最慢。

**内存。** 这个分析保存的帧数是间隔数的两倍，保存的是这些帧的速度，与给出多少帧无关。对于 10,000 个原子和 750 个间隔，这是 0.36 GB。原子更多时，请用 `atoms` 随机选择一部分。

## 错误 { #errors }

如果 `resolution` 不是正数，构造函数会抛出 `InvalidParameter`。如果各帧没有 `velocities`，或者 `element` 和 `mass` 都没有，`compute` 会抛出 `MissingProperty`。遇到下面的情况，它会抛出 `InvalidParameter`：

- 没有帧，或者 `atoms` 没有选中原子；
- `interval` 不是正数；
- 各帧没有时间，也没有给出 `interval`；
- 各帧的时间间隔不相等；
- 某次模拟短于最长的间隔；
- 各次模拟的原子不同；
- 原子不运动。

## 定义 { #definition }

每一帧都是一个时间起点。每个原子的态密度为

$$
g(\nu) = \frac{12}{C(0)} \int_0^\infty C(t) \cos(2\pi\nu t)\, w(t)\, dt , \qquad
C(t) = \Big\langle \sum_j m_j\, \mathbf v_j(t_0 + t) \cdot \mathbf v_j(t_0) \Big\rangle ,
$$

其中 $w(t) = \exp(-(\pi\, \Delta\nu\, t)^2 / 4 \ln 2)$ 使它按高斯分布展宽，半高全宽 $\Delta\nu$ 就是 `resolution`。结果中的 `correlation` 不包含 $w$。

在简谐晶体中，$g$ 就是声子态密度[（Dickey and Paskin 1969）](../reference/references.md#dickey1969)。在液体中，它在零频率处不为零：$g(0) = 12\, m D / k_B T$[（Lin et al. 2003）](../reference/references.md#lin2003)。原子的运动是经典的。

## 另见 { #see-also }

- [动态结构因子](dynamic-structure-factor.md)按波矢分辨原子的运动。
- [有限温度的声子](../properties/thermal-phonons.md)对模拟的数据拟合力常数，并计算每个声子支。

<!-- translated from 32f93c31a562 -->
