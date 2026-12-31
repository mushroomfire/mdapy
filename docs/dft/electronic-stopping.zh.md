# TDDFT 计算电子阻止本领 { #electronic-stopping-from-tddft }

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#electronic-stopping)</p>

!!! warning "实验性功能"
    这是新功能，已用铝和氟化锂中的氢检验过。接口仍可能改变。

快速运动的原子会把能量损失给沿途的电子。单位路径长度上损失的能量就是电子阻止本领，`electronic_stopping` 从第一性原理计算它。它让一个原子（入射粒子）以恒定速度穿过晶体，电子按含时密度泛函理论（TDDFT）实时演化，由此得到电子获得的能量。

所得的表可以直接传给 [`ElectronicStopping`](../simulation/electronic-stopping.md)，这个控制器在分子动力学模拟中加入电子的摩擦力。下面的例子计算质子在铝中沿 [100] 沟道中央运动时的阻止本领：

<!-- skip-test -->
```python
import numpy as np

from mdapy import System
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_stopping
from mdapy.simulation.controls import ElectronicStopping
from mdapy.visualization import plot

a = 4.05  # Å
crystal = build_crystal("fcc", a, elements="Al", repeat=(4, 2, 2))
start = [[a / 4, a / 4, a / 4]]  # 位于沿 [100] 的沟道中央
system = System(
    np.vstack([crystal["positions"], start]),
    crystal.box,
    elements=["Al"] * len(crystal) + ["H"],
)

dft = DFT(680.0, kpoints=(1, 2, 2))
energies = [2e3, 6e3, 14e3, 25e3, 50e3, 100e3, 225e3]  # eV
s = electronic_stopping(system, dft, energies, direction=(1, 0, 0), distance=16.0,
                        restart="stopping", log="stopping.log")  # fmt: skip
s.stopping  # eV/Å
s.force_stopping  # eV/Å，由质子所受的力得到

control = ElectronicStopping({"H": s.table()})

with plot.style():
    fig, (left, right) = plot.figure("double", 60, ncols=2)
    for i in (1, 3, 5):
        left.plot(s.paths[i], s.forces[i], label=f"{energies[i] / 1e3:g} keV")
    left.set(xlabel="path (Å)", ylabel="force against the motion (eV/Å)")
    left.legend()
    right.semilogx(s.energies / 1e3, s.stopping, "o-")
    right.set(xlabel="energy (keV)", ylabel="stopping power (eV/Å)", ylim=(0, None))
    plot.save(fig, "images/stopping-power-aluminium", formats=("png",))
```

![三种能量下质子在铝中沿路径所受的力，以及阻止本领](images/stopping-power-aluminium.png)

*左：使质子减速的力。质子经过各个原子面时，力随之起伏。右：阻止本领，即这个力的平均值。使用 PBE，七个能量在一块 GH200 上共需 18 分钟。*

## 参数 { #parameters }

```text
electronic_stopping(system, dft, energies, direction, *, projectile=-1, distance=20.0,
                    skip=4.0, step=0.05, timestep=5e-6, corrections=0, restart=None,
                    log=None)
```

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 晶体，其中入射粒子位于路径的起点。必须沿 a、b、c 都是周期性的，并且有 `element` 列 |
| `dft` | `DFT` | | | 计算基态的计算器 |
| `energies` | (E,) float64 | | eV | 入射粒子的动能，为正且按升序排列 |
| `direction` | (3,) float64 | | | 入射粒子的速度方向，矢量长度任意 |
| `projectile` | int32 | -1 | | 入射粒子的原子索引；-1 表示最后一个原子 |
| `distance` | float64 | 20.0 | Å | 路径的长度 |
| `skip` | float64 | 4.0 | Å | 路径开头不计入平均的长度 |
| `step` | float64 | 0.05 | Å | 沿路径的最大步长 |
| `timestep` | float64 | 5e-6 | ps | 最大时间步长。速度低于 10 000 Å/ps（对氢为 5 keV）时由它限制每一步，高于此速度时由 `step` 限制 |
| `corrections` | int32 | 0 | | 用步末得到的势把每一步重算几次 |
| `restart` | str 或 os.PathLike | `None` | | 文件夹，保存基态和运行状态，供以后[续算](#long-runs) |
| `log` | str、os.PathLike 或流 | `None` | | 日志写到哪里，每一步写一行 |

把能量换算成速度时，MDAPY 使用 `mass` 列中的质量；没有这一列时，使用入射粒子所属元素的质量。

## 结果 { #results }

`electronic_stopping` 返回 `StoppingPower`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `projectile` | str | | 入射粒子的元素 |
| `direction` | (3,) float64 | | 速度方向的单位矢量 |
| `energies` | (E,) float64 | eV | 与输入相同 |
| `velocities` | (E,) float64 | Å/ps | 各能量对应的速率 |
| `stopping` | (E,) float64 | eV/Å | 阻止本领，由电子获得的能量得到 |
| `force_stopping` | (E,) float64 | eV/Å | 同一个量，由入射粒子所受的力得到 |
| `skip` | float64 | Å | 路径开头不计入平均的长度 |
| `paths` | (T,) float64 的元组 | Å | 对每个能量，各步时已经走过的距离 |
| `gains` | (T,) float64 的元组 | eV | 对每个能量，各步时电子从起点算起获得的能量 |
| `forces` | (T,) float64 的元组 | eV/Å | 对每个能量，各步时入射粒子所受的与速度方向相反的力 |

`table()` 返回 `(energies, stopping)`，即 `ElectronicStopping` 对入射粒子的元素所要求的形式。`ElectronicStopping` 不接受负的阻止本领。在绝缘体中，能量低于阈值时，平均后可能得到负值，这时表中写为 0。

能量范围要根据模拟来选：

- **起点要足够低。** 能量低于表中第一个能量时，`ElectronicStopping` 没有摩擦力；低于它自己的 `min_energy`（默认 10 eV）时也没有。在金属中，低能量时的阻止本领与速率成正比。
- **终点要足够高。** 如果有原子的能量超过最后一个能量，模拟就会停止。

`averaged(skip, distance=None)` 对同一次计算在路径的另一段上取平均。

## 计算方法 { #how-it-is-computed }

**运动。** 晶体的原子固定不动，入射粒子保持速度不变。因此，结果是电子在单一速度下的阻止本领，不包含原子的反冲。

**电子。** 能带从基态出发，这时入射粒子静止在起点。之后它们按下式演化，

$$
i \frac{\partial \psi}{\partial t} = H[n(t), \mathbf{R}(t)]\, \psi ,
$$

占据数保持基态的值。每一时刻的交换关联势由该时刻的密度决定（绝热近似，[Runge 和 Gross 1984](../reference/references.md#runge1984)）。运动的原子破坏晶体的对称性，也破坏 **k** 与 −**k** 之间的对称性，所以网格上的所有波矢都要计算。

**时间步。** 每一步都把该步中点处哈密顿量的指数函数作用到能带上（[Castro 等 2004](../reference/references.md#castro2004)）。这个指数函数用 Chebyshev 多项式求和（[Tal-Ezer 和 Kosloff 1984](../reference/references.md#talezer1984)），精度为 1e-10，中点处的势由前三步外推得到。误差与步长的平方成正比。

**运动的投影子。** 运动原子的赝势投影子带有由运动产生的相位 exp(i**v**·**r**)（[Stengel 等 2026](../reference/references.md#stengel2026)）。没有这个相位，原子带着自己的电子一起运动时，其行为就会与静止的原子不同。对氢，这个相位使阻止本领在 6 keV 时改变 0.1 %，25 keV 时改变 0.3 %，100 keV 时改变 1.4 %。

**能量和力。** 阻止本领用两种独立的方法计算：

- `gains` 是各步时电子在原子场中的总能量减去起点处的值。
- 入射粒子所受的力，是在能带和速度固定时，这个能量对入射粒子位置的导数取负号（Hellmann–Feynman 力）。它包括局域赝势、带相位的投影子、芯电荷和其他离子的贡献。`forces` 是这个力与速度方向相反的分量。

哈密顿量只因这个原子的运动才随时间变化。因此，电子获得的能量必须等于维持入射粒子速度的力所做的功，也就是 `forces` 沿路径的积分。两者的差别来自有限的步长，并与步长的平方成正比：`step` 取默认值时，`stopping` 与 `force_stopping` 相差 0.1 到 0.2 %，取 0.0125 Å 时相差 0.01 %。

**平均。** 两个量都从 `skip` 到路径终点取平均，并使用 sin² 窗函数。只要路径经过两个或更多原子面，不论面间距是多少，这样都能消除原子面之间的起伏。

## 需要收敛的量 { #what-to-converge }

| 需要收敛的量 | 如何看出 | 处理办法 |
|---|---|---|
| 路径的开头：电子需要几个 Å 才能适应运动的原子 | `averaged(4.0, 14.0)` 与 `averaged(6.0, 16.0)` 不同，这两个窗口的长度相同 | 增大 `skip`，或加长路径 |
| 路径的长度 | `averaged(4.0, 12.0)` 与 `averaged(4.0)` 不同 | 增大 `distance`，并使用沿路径更长的晶胞 |
| 晶胞在垂直于路径方向上的宽度：入射粒子会遇到自己的尾迹，晶胞也容不下长波长的等离激元 | 晶胞加宽后结果改变，首先出现在高速时 | 使用更宽的晶胞 |
| 晶胞的能级：对慢速的入射粒子来说间隔太大 | 阻止本领低于直线 S ∝ v | 增加 k 点，使用更大的晶胞 |
| 步长 | `stopping` 与 `force_stopping` 不同 | 减小 `step`；低速时减小 `timestep` |

**路径不能回到自己走过的直线上。** 晶胞是周期性的，如果回到原来的直线，入射粒子会遇到已经被它扰动过的电子。如果路径与之前走过的直线相距不到 1 Å，`electronic_stopping` 会发出警告。例子中晶胞长 16.2 Å，路径长 16 Å。

**结果与穿过晶体的直线有关。** 在沟道中央，入射粒子不会碰到原子芯。如果需要用于各个方向运动的原子的表，应对多条直线取平均，其中包括一些从原子附近经过的直线，每条直线单独计算。在原子附近，芯电子也很重要。这里所用的铝赝势每个原子有 3 个电子，因此能量高于约 50 keV 时，沟道以外氢的阻止本领偏小（[Schleife 等 2015](../reference/references.md#schleife2015)）。

## 适用范围 { #what-it-does-not-do }

`electronic_stopping` 支持模守恒赝势和 LDA、PBE 或 PBEsol，可以不考虑自旋，也可以使用共线磁矩。以下情况抛出 `InvalidParameter`：

- 超软赝势和 PAW 赝势、r2SCAN、HSE06 和 DFT+U；
- 自旋轨道耦合、非共线磁矩、自旋螺旋、`total_magnetization`、`constrain_moments` 和 `relax_moments`；
- `charge`、`dipole_correction`、`excitation`、`electron_temperature` 和 `rescue`；
- `ecutrho` 大于 `encut` 的四倍；
- 进程数（`comm`）多于自旋与 k 点的组合数。

有两种效应没有包括。原子不会在力的作用下移动。另外，泛函不记忆更早时刻的密度，因此缺少这种记忆在低速时产生的摩擦（这是绝热近似的结果）。

## 长时间计算 { #long-runs }

256 个铝原子中的氢，在一块 GH200 上每步需要 3.6 s，每个能量需要 20 分钟。这样的计算应设置 `restart`。文件夹中保存基态，以及每五分钟更新一次的能带。如果作业中断，再次执行同样的调用就能续算。已经算完的能量从文件夹中读取，也可以增加新的能量。如果文件夹来自另一个体系、计算器或路径，则会报错。

设置计算器的 `comm` 后，多块 GPU 可以分担一次计算的 k 点和自旋，用法与[单个构型的计算](gpus.md#one-configuration-on-several-gpus)相同。只有第一个进程写日志和文件。中断的计算可以换用不同数量的 GPU 续算。

列表中的各个能量互不依赖。因此可以把它们分给几个同时运行的作业，每个作业使用自己的文件夹。

每完成一步，`log` 就立即写入一行，可以用 `numpy.loadtxt` 读取。各列依次为：入射粒子的能量、步数、时间（fs）、路径（Å）、获得的能量和力所做的功（eV）、力（eV/Å）、能带范数的最大误差，以及从开始算起的秒数。

## 错误 { #errors }

| 错误 | 触发条件 |
|---|---|
| `InvalidParameter` | `dft` 不是 `DFT`，或使用了[上面列出的](#what-it-does-not-do)设置；能量不是正数或不按升序排列；`direction` 不是矢量；`projectile` 不是体系中的原子；`distance`、`step` 或 `timestep` 不是正数；`skip` 之后剩下不到 8 步；`corrections` 小于 0；`restart` 文件夹属于另一次计算 |
| `MissingProperty` | 体系没有 `element` 列 |
| `CalculationFailed` | 自洽计算不收敛，或能带的范数不再守恒 |
| `MemoryError` | 显存不足。256 个铝原子需要 26 GB |

## 另请参阅 { #see-also }

- [`ElectronicStopping`](../simulation/electronic-stopping.md) 在分子动力学中施加这种摩擦力，损失的能量可以传给[双温模型](../simulation/two-temperature.md)。
- [热电子](hot-electrons.md)计算双温模型所用的表。
- [SRIM](http://www.srim.org) 根据实验数据计算离子在物质中的阻止本领。

如果使用这个函数，请引用 [Schleife 等 (2015)](../reference/references.md#schleife2015)，他们针对铝中的氢和氦把这种方法与实验作了比较；也请引用[计算方法](#how-it-is-computed)中提到的论文。

<!-- translated from b53b97743cc7 -->
