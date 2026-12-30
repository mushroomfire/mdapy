# 有限温度下的声子

<p class="runs-on" markdown>**运行环境** CPU · [GPU](../simulation/gpu.md)（势函数在 GPU 上时） · [LAMMPS](../simulation/in-lammps.md)</p>

在高温晶体中，原子偏离各自位置很远，振动不再是简谐的，而且晶体已经膨胀。两者都会改变频率，而[简谐声子](phonons.md)都不包含。`thermal_phonons` 在给定温度下运行[分子动力学](../simulation/running.md)，求出最能描述运动原子受力的力常数。如果已有其他动力学的帧，例如*从头算*分子动力学，请使用 [`phonons_from_frames`](#from-frames-of-any-dynamics)。

下面以铜为例，使用 Mishin 等人的 EAM 势函数，文件为 LAMMPS 的 [`Cu_mishin1.eam.alloy`](https://github.com/lammps/lammps/blob/develop/potentials/Cu_mishin1.eam.alloy)。256 个原子、120 ps 的动力学约需半分钟：

<!-- skip-test -->
```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.phonons import phonons, primitive_cell, thermal_phonons
from mdapy.simulation import minimize

potential = EAM("Cu_mishin1.eam.alloy")
crystal = minimize(
    build_crystal("fcc", 3.615, elements="Cu"), potential, cell="full", max_stress=1e-4
).system
cell = primitive_cell(crystal)

cold = phonons(cell, potential)
hot = thermal_phonons(cell, potential, 1000.0)  # 一个 Phonons，同 phonons 所给
hot.band_structure("fcc")
hot.dos(20)
hot.thermal([1000.0])
```

`thermal_phonons` 返回 [`Phonons`](phonons.md#results)，因此声子谱、态密度和热力学性质的用法与简谐声子相同。

为了比较两组声子谱，下面的脚本对高温晶体的路径进行拉伸。高温晶体更大，因此倒易空间中的路径更短。拉伸之后，两者的特殊点重合：

<!-- skip-test -->
```python
from mdapy.visualization import plot

at_rest = cold.band_structure("fcc")
with plot.style():
    fig, ax = plot.figure("single")
    for result, name, color in ((cold, "at rest", "0.6"), (hot, "1000 K", "#0072B2")):
        bands = result.band_structure("fcc")
        along = bands.distances * at_rest.distances[-1] / bands.distances[-1]
        lines = ax.plot(along, bands.frequencies, color=color, lw=1.2)
        lines[0].set_label(name)
    bands = at_rest
    ax.set_xticks([d for d, _ in bands.labels], [label for _, label in bands.labels])
    for d, _ in bands.labels:
        ax.axvline(d, color="0.8", lw=0.6)
    ax.set_xlim(bands.distances[0], bands.distances[-1])
    ax.set_ylim(0, None)
    ax.set_ylabel("Frequency (THz)")
    ax.legend(frameon=False, loc="upper right")
    plot.save(fig, "images/thermal-phonons", formats=("png",))
```

![静止时和 1000 K 时铜的声子](images/thermal-phonons.png)

*铜的声子谱，简谐（灰色）和 1000 K（蓝色）。1000 K 时频率低 9 到 17 %。晶体的体积膨胀了 5.5 %，原子偏离各自的位置也更远。*

**何时使用。** 分子动力学中的原子是经典的。温度远低于德拜温度时，量子效应很重要，应改用[自洽声子](self-consistent-phonons.md)，或者简谐声子和[准谐近似](quasi-harmonic.md)。

## 参数 { #parameters }

`thermal_phonons(cell, potential, temperature, *, supercell=None, pressure=0.0, timestep=0.001, equilibration=10.0, production=100.0, num_frames=200, symmetry=None, seed=1, progress=None, cancel=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cell` | `System` | | | 弛豫后的晶体晶胞，各方向都周期，带有 `element` 列。用原胞需要的帧最少 |
| `potential` | `Calculator` | | | 任意能给出能量和力的计算器。动力学在 MDAPY 中运行；用 [LAMMPS 计算器](../simulation/potentials/lammps.md)时在 LAMMPS 中运行 |
| `temperature` | float64 | | K | 温度 |
| `supercell` | int32、(3,) int32 或 (3, 3) int32 | | | 原子在其中运动的超胞，默认值与 [`phonons`](phonons.md#parameters) 相同 |
| `pressure` | float64 或 `None` | 0 | GPa | 先在这一压强下确定盒子的尺寸。为 `None` 时保持 `cell` 的盒子 |
| `timestep` | float64 | 0.001 | ps | 时间步长 |
| `equilibration` | float64 | 10 | ps | 每次平衡的时间 |
| `production` | float64 | 100 | ps | 记录帧的时间 |
| `num_frames` | int32 | 200 | | 帧数 |
| `symmetry` | bool 或 `None` | `None` | | 是否对由 [spglib](../analysis/space-group.md) 找到的晶体对称操作取力常数的平均。`None` 等同于 `True` |
| `seed` | int32 | 1 | | 随机数种子 |
| `progress` | callable | `None` | | 以 `progress(done, total)` 的形式调用，参数是已运行的步数和总步数 |
| `cancel` | `CancelToken` | `None` | | 停止计算，并抛出 `Cancelled` |

模拟分为以下几步：

1. 在给定压强下，用 Nosé–Hoover 恒温器和恒压器使盒子达到该温度下的平均尺寸。平均盒子保持晶体的对称性。`pressure=None` 时省略这一步。
2. 在这个盒子中用 Langevin 恒温器使原子平衡，然后记录各帧。使用 Langevin 恒温器，是因为 Nosé–Hoover 恒温器不能正确地对接近简谐的振动采样。
3. 用各帧中的力拟合力常数。

结果的 `cell` 采用该温度下的平均盒子。

## 由任意动力学的帧计算 { #from-frames-of-any-dynamics }

`phonons_from_frames(cell, frames, *, supercell, symmetry=None)` 用已有的帧拟合力常数：

<!-- skip-test -->
```python
from mdapy.properties.phonons import phonons_from_frames

result = phonons_from_frames(cell, frames, supercell=4)
```

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `cell` | `System` | | 与这些帧体积相同的晶体晶胞，原子处于理想位置，各方向都周期，带有 `element` 或 `mass` 列 |
| `frames` | `System` 的可迭代对象 | | 超胞的各帧，带有 `forces` 列。各帧的时间间隔要足够大，使它们互不相同 |
| `supercell` | int32、(3,) int32 或 (3, 3) int32 | | 帧中晶胞重复多少次，或整数矩阵 |
| `symmetry` | bool 或 `None` | `None` | 与 `thermal_phonons` 相同 |

每一帧的原子必须按 MDAPY 生成的超胞的顺序排列：晶胞依次排列，沿晶胞第三个矢量变化最快。如果帧的顺序不同，请使用 `force_constants`，它按位置匹配原子。晶胞中每个原子至少需要 3 帧，帧越多，拟合越好。

**该用哪个函数。** [`force_constants`](force-constants.md) 可以用 `force_constants(cell, frames).phonons()` 拟合同样的帧。它在拟合时就利用了对称性，因此需要的帧更少。以 4 × 4 × 4 个原胞的铜为例，随机位移为 0.08 Å，大约相当于室温附近的位移。要与 200 帧的结果相差不超过 0.2 THz，`force_constants` 需要 3 到 5 帧，`phonons_from_frames` 需要 10 到 20 帧。使用 200 帧时，两者相差不超过 0.006 THz。对原子很多而对称性很低的晶胞，例如特殊准随机结构，`force_constants` 的拟合需要太多内存，用 `phonons_from_frames` 更好。

## 错误 { #errors }

`thermal_phonons` 抛出

- `InvalidParameter`：盒子不是各方向都周期、温度或某个时间不为正、`num_frames` 或 `seed` 小于 1、`potential` 不是计算器、帧太少而不能确定力常数，或动力学失败；
- `MissingProperty`：体系没有 `element` 列；
- `Cancelled`：计算被取消。

以下情况 `phonons_from_frames` 抛出 `InvalidParameter`：盒子不是各方向都周期，某个原子既没有元素也没有质量，某一帧的原子数与超胞不同，帧太少，或 `supercell` 无效。如果某一帧没有力，它抛出 `MissingProperty`。

## 定义 { #definition }

设 $u_i$ 为原子 $i$ 偏离其位置的位移，$f_i$ 为它的受力。力常数 $\Phi$ 使

$$
\sum_\mathrm{frames} \sum_i \Big| f_i + \sum_{j \ne i} \Phi_{ij} (u_j - u_i) \Big|^2,
$$

最小，并且在超胞的每个晶胞中都相同。式中只出现位移之差，因此平移整个晶体不改变能量（[Hellman 等 (2011)](../reference/references.md#hellman2011)）。MDAPY 随后使力常数在交换一对原子时保持对称；使用 `symmetry` 时，还对把超胞变换到自身的晶体对称操作取平均。

!!! quote "请引用"
    所用方法：[Hellman 等 (2011)](../reference/references.md#hellman2011)。

<!-- translated from 0c89c5cf8e4f -->
