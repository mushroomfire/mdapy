# TDDFT 计算电子阻止本领 { #electronic-stopping-from-tddft }

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#electronic-stopping)</p>

!!! warning "实验性功能"
    本版本新增，已用铝和氟化锂中的氢做过检验；接口仍可能改变。

快速原子把能量损失给它经过的电子。`electronic_stopping` 从电子本身计算损失了多少：它让一个原子（入射粒子）以恒定速度穿过晶体，用含时密度泛函理论让电子实时跟随，给出单位路径长度上电子获得的能量，即电子阻止本领。它的数值表可直接用于 [`ElectronicStopping`](../simulation/electronic-stopping.md)，即分子动力学中电子的摩擦力。质子在铝中沿 [100] 沟道中央运动：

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

![三种能量下质子沿其在铝中路径所受的力，以及阻止本领](images/stopping-power-aluminium.png)

*左：阻碍质子运动的力，它在经过各原子面时起伏。右：阻止本领，即该力的平均值。PBE；七个能量在一块 GH200 上耗时 18 分钟。*

## 参数 { #parameters }

```text
electronic_stopping(system, dft, energies, direction, *, projectile=-1, distance=20.0,
                    skip=4.0, step=0.05, timestep=5e-6, corrections=0, restart=None,
                    log=None)
```

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 晶体和位于路径起点处的入射粒子，沿 a、b、c 周期性，带 `element` 列 |
| `dft` | `DFT` | | | 基态的计算器 |
| `energies` | (E,) float64 | | eV | 入射粒子的动能，为正且升序 |
| `direction` | (3,) float64 | | | 其速度方向，长度任意 |
| `projectile` | int32 | -1 | | 入射粒子在原子中的下标；-1 为最后一个 |
| `distance` | float64 | 20.0 | Å | 路径长度 |
| `skip` | float64 | 4.0 | Å | 路径起始处在取平均时略去的长度 |
| `step` | float64 | 0.05 | Å | 路径的最大步长 |
| `timestep` | float64 | 5e-6 | ps | 最大时间步长；速度低于 10 000 Å/ps 时起限制作用的是它（对氢即 5 keV 以下） |
| `corrections` | int32 | 0 | | 每一步用步末自身的势重做的次数 |
| `restart` | str or os.PathLike | `None` | | 保存基态和运行状态的文件夹 |
| `log` | str, os.PathLike or stream | `None` | | 每一步写一行 |

把能量换算成速度所用的质量，是入射粒子元素的质量，或 `mass` 列给出的质量。

## 结果 { #results }

`StoppingPower` 包含：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `projectile` | str | | 入射粒子的元素 |
| `direction` | (3,) float64 | | 其速度的单位矢量 |
| `energies` | (E,) float64 | eV | 与给定值相同 |
| `velocities` | (E,) float64 | Å/ps | 各能量对应的速率 |
| `stopping` | (E,) float64 | eV/Å | 阻止本领，由获得的能量得到 |
| `force_stopping` | (E,) float64 | eV/Å | 同一量，由入射粒子所受的力得到 |
| `skip` | float64 | Å | 路径起始处在取平均时略去的部分 |
| `paths` | tuple of (T,) float64 | Å | 各能量下每一步的路径长度 |
| `gains` | tuple of (T,) float64 | eV | 从起点起获得的能量 |
| `forces` | tuple of (T,) float64 | eV/Å | 入射粒子所受的与速度反向的力 |

`table()` 返回 `(energies, stopping)`，即 `ElectronicStopping` 对入射粒子元素所用的形式。低于表中第一个能量时 `ElectronicStopping` 没有摩擦力，因此表应从足够低的能量开始；在金属中，低速时阻止本领与速率成正比。`averaged(skip, distance=None)` 对同样的运行在路径的另一段上取平均。

## 计算方法 { #how-it-is-computed }

- 晶体中的原子保持不动，入射粒子保持其速度，因此阻止本领是单一速度下电子的阻止本领，不含原子反冲。
- 能带从入射粒子静止于起始位置时的基态出发，按下式演化
  $$i \frac{\partial \psi}{\partial t} = H[n(t), \mathbf{R}(t)]\, \psi ,$$
  占据数取基态的，交换和关联取每一时刻的密度（[Runge 与 Gross 1984](../reference/references.md#runge1984) 的绝热近似）。运动的原子既不保留晶体对称性，也不保留 **k** 与 −**k** 的对称性，因此要带上整个波矢网格。
- 每一步是中点处哈密顿量的指数（[Castro 等 2004](../reference/references.md#castro2004)），用 Chebyshev 多项式求和（[Tal-Ezer 与 Kosloff 1984](../reference/references.md#talezer1984)）到 1e-10；中点处的势由前三步外推。误差随步长的平方减小。
- 运动原子赝势的投影子带有其运动的相位 exp(i**v**·**r**)（[Stengel 等 2026](../reference/references.md#stengel2026)）。没有它，一个原子与随之运动的电子就不会是静止时的原子。对氢，它使阻止本领在 6 keV 时改变 0.1 %，25 keV 时 0.3 %，100 keV 时 1.4 %。
- `gains` 是每一步电子在原子场中的总能量减去起点处的值。`forces` 是该能量对入射粒子位置的导数取负号，求导时能带和速度固定（即 Hellmann-Feynman 力：局域赝势、带相位的投影子、芯电荷和其他离子），取与速度反向的分量。只有运动原子使哈密顿量随时间变化，因此 `forces` 沿路径的积分，即维持入射粒子匀速的外部作用所做的功，就等于获得的能量。两者独立计算，有限步长在两者之间留下的差随步长平方减小：默认 `step` 下 `stopping` 与 `force_stopping` 相差 0.1 到 0.2 %，取 0.0125 Å 时为 0.01 %。
- 两者都从 `skip` 到路径末端取平均，并加 sin² 窗函数，只要路径覆盖两个或更多原子面周期，就能在不知道周期的情况下消除经过原子面时的起伏。

## 需要收敛的量 { #what-to-converge }

| 项目 | 表现 | 处理办法 |
|---|---|---|
| 起点：电子需要最初几个 Å 在运动原子周围达到稳定 | `averaged(6.0)` 与 `averaged(4.0)` 的差别超出更长路径所能消除的起伏 | 增大 `skip` |
| 路径长度 | 同上 | 增大 `distance`，使用沿路径方向更长的晶胞 |
| 晶胞在垂直于路径方向的尺寸：入射粒子撞上自己的尾迹，长波长等离激元放不下 | 更宽的晶胞给出不同的值，首先出现在高速时 | 加宽晶胞 |
| 晶胞的能级，对慢速入射粒子间距过大 | 阻止本领低于直线 S ∝ v | 更多 k 点、更大的晶胞 |
| 步长 | `stopping` 与 `force_stopping` 分离 | 减小 `step`；低速时减小 `timestep` |

路径不能回到走过的地方：穿过周期性晶胞后，入射粒子会撞上被它扰动过的电子。当路径再次进入自身轨迹 1 Å 以内时，`electronic_stopping` 会给出警告。例子中晶胞长 16.2 Å，路径长 16 Å。

晶体给出的结果依赖于所走的路线。在沟道中央，入射粒子碰不到任何原子芯；原子沿任意方向运动时用的表，是对也会近距离经过原子的各条路线逐一计算后取的平均。这时芯电子同样重要：这里铝的赝势每原子只含 3 个电子，在约 50 keV 以上，沟道外氢的阻止本领偏小（[Schleife 等 2015](../reference/references.md#schleife2015)）。

## 做不到的事 { #what-it-does-not-do }

它支持模守恒赝势配合 LDA、PBE 或 PBEsol，无自旋或共线磁矩，每次调用使用一块 GPU。超软赝势和 PAW 赝势、r2SCAN、HSE06、DFT+U、自旋轨道耦合、带电晶胞、`excitation`、`relax_moments`、`rescue`、约束磁矩和多 GPU 都会被拒绝。原子不受力移动，泛函对更早时刻的密度没有记忆，绝热近似因此略去了低速时由记忆效应带来的摩擦。

## 长时间运行 { #long-runs }

256 个铝原子中的氢在一块 GH200 上每步耗时 3.6 s，每个入射能量需 20 分钟。给了 `restart` 后，该文件夹保存基态，并每五分钟保存一次运行的能带，作业结束后用相同的调用即可从中断处继续；已完成的能量直接读回，也可以加入新的能量。来自另一体系、另一计算器或另一路径的文件夹会被拒绝。列表中的各能量彼此独立：可以并行提交多个作业，各用各的文件夹，分担这些能量。

`log` 在每一步完成时写一行，可用 `numpy.loadtxt` 读取：入射粒子能量、步数、以 fs 为单位的时间、以 Å 为单位的路径长度、以 eV 为单位的获得能量和力所做的功、以 eV/Å 为单位的力、能带范数的最大误差，以及从开始起的秒数。

## 错误 { #errors }

| 错误 | 触发条件 |
|---|---|
| `InvalidParameter` | `dft` 不是 `DFT`，或含有时间演化所不支持的设置；能量不为正且升序；`direction` 不是矢量；`projectile` 不是某个原子；`distance`、`step` 或 `timestep` 不为正；`skip` 使剩下的步数少于 8；`corrections` 小于 0；`restart` 属于另一次运行 |
| `MissingProperty` | 体系没有 `element` 列 |
| `CalculationFailed` | 自洽场不收敛，或能带丢失范数 |
| `MemoryError` | GPU 内存不足：256 个铝原子需要 26 GB |

## 另请参阅 { #see-also }

- [`ElectronicStopping`](../simulation/electronic-stopping.md)，分子动力学中的摩擦力；以及能量可以传给的[双温模型](../simulation/two-temperature.md)
- [热电子](hot-electrons.md)，该模型所用的数值表
- [SRIM](http://www.srim.org)，由实验测量得到的离子在物质中的阻止本领

如果使用它，请引用 [Schleife 等 (2015)](../reference/references.md#schleife2015)（他们用铝中氢和氦的实验测量检验了该方法），以及上述各步骤的论文。

<!-- translated from 44b4846cac8d -->
