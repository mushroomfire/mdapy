# Green–Kubo 热导率

<p class="runs-on" markdown>**运行环境** CPU · [GPU](../simulation/gpu.md)（势函数在 GPU 上时：EAM、对势、NEP、至多一个消息层的 MIRAP、Stillinger–Weber 或 Tersoff） · [LAMMPS](../simulation/in-lammps.md)（多体势须向 LAMMPS 给出各原子的质心形式应力）</p>

`mdapy.properties.transport.green_kubo(system, potential, temperature, ...)` 由平衡[分子动力学](../simulation/running.md)中热流的涨落，按 Green–Kubo 关系给出晶体或液体的热导率，动力学在 MDAPY 中运行，[LAMMPS 计算器](../simulation/potentials/lammps.md)则在 LAMMPS 中运行；`green_kubo_from_flux` 用任何分子动力学的热流做同样的事。与[弛豫时间近似](thermal-conductivity.md)不同，它包含各阶非谐性，原子按经典粒子运动，且不需要力常数。

用 MDAPY 的 [Lennard-Jones](../simulation/potentials/pair-potentials.md) 势的固态氩；256 个原子的 105 000 步在 MDAPY 中运行约两分钟：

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

热流关联函数的积分在最初几个皮秒内增长，之后保持其值，在更长延迟处受关联函数噪声影响在该值附近起伏：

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

![氩的累积 Green–Kubo 积分](images/green-kubo.png)

*40 K 下 Lennard-Jones 势的固态氩，256 个原子、400 ps：热流关联函数积分到各关联时间的值，取 x、y、z 的平均。*

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 原子，处在每个方向都周期、具有该温度下尺寸的盒子中，带 `element` 列 |
| `potential` | `Calculator` | | | 相互作用：在 MDAPY 中为 [EAM](../simulation/potentials/eam.md)、[对势](../simulation/potentials/pair-potentials.md)、[NEP](../simulation/potentials/nep.md)、至多一个消息传递层的 [MIRAP](../simulation/potentials/mirap.md)、[Stillinger–Weber](../simulation/potentials/stillinger-weber.md) 或 [Tersoff](../simulation/potentials/tersoff.md)；在 LAMMPS 中，多体势须向 LAMMPS 给出各原子的质心形式应力 |
| `temperature` | float64 | | K | 温度 |
| `timestep` | float64 | 0.001 | ps | 时间步长 |
| `equilibration` | int32 | 10000 | | 首先在恒温下运行的步数 |
| `production` | int32 | 100000 | | 在恒能量下记录热流的步数 |
| `every` | int32 | 5 | | 热流采样之间的步数 |
| `correlation` | float64 | 10 | ps | 关联函数的最长延迟，即积分上限 |
| `blocks` | int32 | 5 | | 用于估计标准误差的热流分块数 |
| `seed` | int32 | 1 | | 初始速度的随机数种子 |

原子先用 Nosé–Hoover 控温器达到目标温度，然后在恒能量下运行（控温器会干扰热流），同时每 `every` 步记录热流：各原子携带的能量和各原子维里所做的功。维里必须能给出热流：

- 在 LAMMPS 中，为各原子的[质心形式应力](https://docs.lammps.org/compute_stress_atom.html)（centroid stress），对多体势是正确的形式（[Surblys et al. (2019)](../reference/references.md#surblys2019)），配合 `compute heat/flux`；LAMMPS 没有其质心形式应力的势（如 Stillinger–Weber 或 Tersoff）会被拒绝，而 EAM 的质心形式应力是其对力对半分配，给不出它的热流（见下文）；
- 在 MDAPY 中，为各原子的能量，以及由其他原子能量对该原子位置的导数得到的各原子维里，同 GPUMD 的算法（[Fan et al. (2015)](../reference/references.md#fan2015)）：在自由团簇中，该热流等于能量矩的变化，正如热流本应如此。对对势，该维里就是其成对力对半分配，即 LAMMPS 的质心形式应力，因此对相同原子，热流与 `compute heat/flux` 相同。对 EAM 则不然：其对力对半分配（即 LAMMPS 对 EAM 的质心形式应力）与其能量矩的变化不符，在自由的铜镍团簇中相差 15 到 44 %；在用 Zhou 的 EAM 的铜的相同轨迹上，它给出的热导率在 300 K 时比 MDAPY 的热流高 9 %（三次运行，7.55 对 6.94 W/(m K)），1600 K 的液体中高 12 %。Stillinger–Weber 和 Tersoff 把每个三体项的能量整个归给其中心原子，因为按 LAMMPS 对这些项的分摊方式同样会得到错误的热流；ADP 和 MEAM 会被拒绝。在 MDAPY 中，每次记录要多一次力计算。

结果中的温度是恒能量运行的平均温度。

`green_kubo_from_flux(flux, *, interval, volume, temperature, correlation, blocks=5)` 接受任何分子动力学的热流：(S, 3) 的热流乘体积的样本（eV Å/ps，即 LAMMPS 的 `compute heat/flux` 在 metal 单位制下给出的量），采样间隔 `interval` ps，体积（Å³）和温度（K）。

**收敛。** 单次运行的热导率有 `errors` 所给的不确定度，它来自 `blocks` 段热流各自热导率的离散；运行越长误差越小，按时间平方根的倒数减小。`correlation` 应足够长使积分达到其值，但不应更长，因为关联函数的噪声随延迟增大：取积分上升时间的几倍即可。比盒子长的声子缺失，因此小盒子给出的热导率偏小；应比较尺寸递增的盒子。对 40 K 的氩，500 个原子、800 ps 给出 0.75 ± 0.14 W/(m K)，由同一势函数力常数的弛豫时间近似给出 0.81 W/(m K)；两者的差别来自一者包含而另一者略去的非谐阶次、原子的经典运动以及运行的统计涨落。256 个原子、200 ps 的十次运行（各用不同种子）在 MDAPY 中给出 0.67 ± 0.08 W/(m K)，在 LAMMPS 中给出 0.70 ± 0.06 W/(m K)（各次运行的均值及其标准误差），而单次运行散布在 0.3 到 1.0 W/(m K) 之间。

## 结果 { #results }

`green_kubo` 和 `green_kubo_from_flux` 返回一个 `GreenKubo`。

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `temperature` | float64 | K | 温度 |
| `volume` | float64 | Å³ | 体积 |
| `times` | (C,) float64 | ps | 关联函数的延迟，从 0 起 |
| `running` | (C, 3, 3) float64 | W/(m K) | 积分到各延迟的热导率 |
| `kappa` | (3, 3) float64 | W/(m K) | 热导率，即最后一个延迟处的值 |
| `errors` | (3, 3) float64 | W/(m K) | 由热流分块得到的标准误差 |
| `flux` | (S, 3) float64 | eV Å/ps | 各采样处热流乘以体积 |

所有数组都是只读的。

## 错误 { #errors }

当盒子不是每个方向都周期、温度或步数不为正、`potential` 不是计算器或其维里给不出热流，以及出现 `green_kubo_from_flux` 和 [`MolecularDynamics`](../simulation/running.md) 的错误时，`green_kubo` 抛出 `InvalidParameter`。当热流不是有限值的 (S, 3) 数组、间隔、体积、温度或关联时间不为正、`blocks` 小于 2 或不是整数，以及分块短于关联时间时，`green_kubo_from_flux` 抛出该异常。

## 定义 { #definition }

原子的热流为

$$
\mathbf J = \frac{1}{V}\Big[\sum_i e_i \mathbf v_i + \sum_i \mathsf S_i \mathbf v_i\Big],
$$

其中 $V$ 为盒子体积，$\mathbf v_i$ 为原子 $i$ 的速度，$e_i$ 为其动能与势能之和，$\mathsf S_i$ 为其质心形式应力乘以体积。温度 $T$ 下的热导率为

$$
\kappa_{\alpha\beta} = \frac{V}{k_B T^2} \int_0^{\tau} \langle J_\alpha(0)\, J_\beta(t)
\rangle\, dt,
$$

其中 $\alpha$ 和 $\beta$ 为笛卡尔方向 x、y、z，$k_B$ 为 Boltzmann 常数，$\langle J_\alpha(0)\, J_\beta(t) \rangle$ 为延迟 $t$ 处的热流关联函数，每个延迟对样本中所有时间原点取平均，积分用梯形法取到 $\tau$（即 `correlation`），关联函数对 $\alpha$ 和 $\beta$ 做对称化（[Schelling et al. (2002)](../reference/references.md#schelling2002)）。

!!! quote "请引用"

    [Schelling et al. (2002)](../reference/references.md#schelling2002)；对多体势的热流另引 [Surblys et al. (2019)](../reference/references.md#surblys2019)。

<!-- translated from 6cf426eea7da -->
