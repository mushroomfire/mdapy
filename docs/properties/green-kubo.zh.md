# Green–Kubo 热导率

<p class="runs-on" markdown>**运行环境** CPU · [GPU](../simulation/gpu.md)（势函数在 GPU 上时：EAM、对势、NEP、至多一个消息层的 MIRAP、Stillinger–Weber 或 Tersoff） · [LAMMPS](../simulation/in-lammps.md)（多体势须向 LAMMPS 给出各原子的质心形式应力）</p>

即使处于平衡态，材料中的热量也在随机地来回流动。这种涨落有多强、持续多久，决定了热导率。`green_kubo` 在没有温差的情况下运行[分子动力学](../simulation/running.md)，记录热流，由热流的时间关联计算热导率。它适用于晶体和液体。

与[弛豫时间近似](thermal-conductivity.md)不同，这种方法包含全部非谐效应，也不需要力常数。原子是经典粒子，因此不包含低温下的量子效应。

下面以使用 [Lennard-Jones](../simulation/potentials/pair-potentials.md) 势的固态氩为例。256 个原子运行 105 000 步约需两分钟：

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import LennardJones
from mdapy.properties.transport import green_kubo

argon = LennardJones({"Ar": (0.0104, 3.405)}, 8.5)  # ε（eV）、σ（Å）、截断半径
crystal = build_crystal("fcc", 5.28, elements="Ar", repeat=4)  # 256 个原子

result = green_kubo(
    crystal,
    argon,
    40.0,
    timestep=0.004,
    equilibration=5000,
    production=100000,
    every=5,
    correlation=10.0,
)
result.kappa, result.errors  # W/(m K)
result  # GreenKubo(0.4546 ± 0.099 W/(m K) at 39.9926 K)，x、y、z 的平均
```

请务必查看关联函数的积分随积分上限的变化。它在最初几皮秒内增长，然后大致保持不变。时间更长时，它会漂移，因为那里的关联函数只剩噪声：

<!-- skip-test -->
```python
import numpy as np
from mdapy.visualization import plot

mean = np.trace(result.running, axis1=1, axis2=2) / 3
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(result.times, mean)
    ax.set(xlabel="Correlation time (ps)", ylabel="κ (W/(m K))", ylim=(0, None))
    plot.save(fig, "images/green-kubo", formats=("png",))
```

![氩的 Green-Kubo 积分随积分上限的变化](images/green-kubo.png)

*40 K 时固态氩的热导率，由热流关联函数的积分得到，横轴是积分上限。曲线是 x、y 和 z 的平均，来自 256 个原子的一次 400 ps 运行。*

## 参数 { #parameters }

`green_kubo(system, potential, temperature, *, timestep=0.001, equilibration=10000, production=100000, every=5, correlation=10.0, blocks=5, seed=1)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 原子，带有 `element` 列，盒子在各方向都周期。盒子保持不变，因此必须采用该温度下的尺寸 |
| `potential` | `Calculator` | | | 势函数。在 MDAPY 中可以是 [EAM](../simulation/potentials/eam.md)、[对势](../simulation/potentials/pair-potentials.md)、[NEP](../simulation/potentials/nep.md)、最多一个消息层的 [MIRAP](../simulation/potentials/mirap.md)（不能是 MIRAP-X）、[Stillinger–Weber](../simulation/potentials/stillinger-weber.md) 或 [Tersoff](../simulation/potentials/tersoff.md)。用 LAMMPS 时见[热流](#the-heat-flux) |
| `temperature` | float64 | | K | 温度 |
| `timestep` | float64 | 0.001 | ps | 时间步长 |
| `equilibration` | int32 | 10000 | | 测量之前恒温运行的步数 |
| `production` | int32 | 100000 | | 恒能运行并记录热流的步数 |
| `every` | int32 | 5 | | 每隔多少步记录一次热流 |
| `correlation` | float64 | 10 | ps | 积分上限，即关联函数的最长时间差 |
| `blocks` | int32 | 5 | | 为估计误差，把运行分成多少段 |
| `seed` | int32 | 1 | | 初始速度的随机数种子 |

先用 Nosé–Hoover 恒温器使原子达到给定温度，然后在恒定能量下记录热流，因为恒温器会干扰热流。结果中的 `temperature` 是第二段的平均温度。

**运行多久。** `errors` 来自 `blocks` 各段结果之间的差别，与模拟时间的平方根成反比。单次运行的结果可能相差很大。对 40 K 的氩，256 个原子的 200 ps 运行给出 0.3 到 1.0 W/(m K) 之间的值。用不同种子做十次这样的运行，平均值在 MDAPY 中为 0.67 ± 0.08 W/(m K)，在 LAMMPS 中为 0.70 ± 0.06 W/(m K)。

**关联时间取多长。** `correlation` 必须足够长，使积分达到最终值；也不要长出太多，因为噪声随它增大。取积分上升时间的几倍比较合适。

**盒子取多大。** 波长大于盒子的声子不存在，因此小盒子可能给出偏小的热导率。请比较逐渐增大的盒子。对 40 K 的氩，500 个原子运行 800 ps 给出 0.75 ± 0.14 W/(m K)。使用相同的势函数，弛豫时间近似给出 0.81 W/(m K)。

### 热流 { #the-heat-flux }

计算热流需要每个原子的能量和维里。维里可以用不同的方式分配到各原子，对多体势，并非每种分配方式都给出正确的热流。

**在 MDAPY 中**，原子的维里由近邻的能量随该原子位置的变化得到，与 GPUMD 相同（[Fan 等 (2015)](../reference/references.md#fan2015)）。对上表中的势函数，这给出正确的热流；其他势函数（例如 ADP 和 MEAM）会被拒绝。每记录一次热流，MDAPY 都要多计算一次力。

**在 LAMMPS 中**，`green_kubo` 使用 `compute heat/flux` 和每个原子的[质心形式应力](https://docs.lammps.org/compute_stress_atom.html)（[Surblys 等 (2019)](../reference/references.md#surblys2019)）。LAMMPS 不能给出质心形式应力的势函数（例如 Stillinger–Weber 和 Tersoff）会被拒绝。对于对势，MDAPY 和 LAMMPS 计算的热流相同。

**EAM 请用 MDAPY 计算。** 对 EAM，LAMMPS 把原子对的力平均分给两个原子，这样得不到正确的热流。对使用 Zhou 的 EAM 的铜，在相同的轨迹上，由 LAMMPS 的热流得到的热导率在 300 K 时高 9 %（7.55 对 6.94 W/(m K)），在 1600 K 的液体中高 12 %。

### 使用自己记录的热流 { #from-a-heat-flux-of-your-own }

`green_kubo_from_flux(flux, *, interval, volume, temperature, correlation, blocks=5)` 对任意分子动力学中记录的热流做同样的计算。`flux` 是 (S, 3) 数组，为热流乘以体积，单位 eV Å/ps，与 LAMMPS 的 `compute heat/flux` 在 metal 单位制下的输出相同。`interval` 是相邻两次记录的时间间隔，单位 ps；`volume` 的单位是 Å³，`temperature` 的单位是 K。

## 结果 { #results }

`green_kubo` 和 `green_kubo_from_flux` 返回 `GreenKubo`。所有数组都只读。

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `temperature` | float64 | K | 温度 |
| `volume` | float64 | Å³ | 体积 |
| `times` | (C,) float64 | ps | 关联函数的时间差，从 0 开始 |
| `running` | (C, 3, 3) float64 | W/(m K) | 以其中每个时间为积分上限时的热导率 |
| `kappa` | (3, 3) float64 | W/(m K) | 热导率，即 `running` 的最后一个值 |
| `errors` | (3, 3) float64 | W/(m K) | `kappa` 的标准误差，由各段得到 |
| `flux` | (S, 3) float64 | eV Å/ps | 记录的热流乘以体积 |

## 错误 { #errors }

以下情况 `green_kubo` 抛出 `InvalidParameter`：

- 盒子不是各方向都周期；
- 温度或某个步数不为正；
- `potential` 不是计算器，或不能给出热流。

它还会抛出 `green_kubo_from_flux` 和 [`MolecularDynamics`](../simulation/running.md) 的错误。

以下情况 `green_kubo_from_flux` 抛出 `InvalidParameter`：

- `flux` 的形状不是 (S, 3)，或含有非有限值；
- `interval`、`volume`、`temperature` 或 `correlation` 不为正；
- `blocks` 不是不小于 2 的整数，或每段的长度短于 `correlation`。

## 定义 { #definition }

热流为

$$
\mathbf J = \frac{1}{V}\Big[\sum_i e_i \mathbf v_i + \sum_i \mathsf S_i \mathbf v_i\Big],
$$

其中 $V$ 是盒子的体积，$\mathbf v_i$ 是原子 $i$ 的速度，$e_i$ 是它的动能与势能之和，$\mathsf S_i$ 是它的维里，见[热流](#the-heat-flux)。温度 $T$ 下的热导率为

$$
\kappa_{\alpha\beta} = \frac{V}{k_B T^2} \int_0^{\tau} \langle J_\alpha(0)\, J_\beta(t)
\rangle\, dt,
$$

其中 $\alpha$ 和 $\beta$ 是笛卡尔方向 x、y 和 z，$k_B$ 是 Boltzmann 常数。$\langle J_\alpha(0)\, J_\beta(t) \rangle$ 是时间差为 $t$ 时热流的关联函数，对运行中所有时间起点取平均，并对 $\alpha$ 和 $\beta$ 对称化。积分用梯形法则计算到 $\tau$，即 `correlation`（[Schelling 等 (2002)](../reference/references.md#schelling2002)）。

!!! quote "请引用"

    [Schelling 等 (2002)](../reference/references.md#schelling2002)；多体势的热流另引 [Surblys 等 (2019)](../reference/references.md#surblys2019)。

<!-- translated from 1344ff85122e -->
