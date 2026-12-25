# HNEMD 热导率

<p class="runs-on" markdown>**运行环境** CPU · [GPU](../simulation/gpu.md)（势函数在 GPU 上时：EAM、对势、NEP、至多一个消息层的 MIRAP、Stillinger–Weber 或 Tersoff） · 不能在 LAMMPS 中运行</p>

!!! note "使用 LAMMPS 势函数时"
    HNEMD 只在 MDAPY 的动力学中运行，且需要各原子的质心形式应力（centroid stress）。LAMMPS 计算器传递的是 LAMMPS 的 `stress/atom`，而非其 `centroid/stress/atom`，因此即使用 `engine="mdapy"` 也不能做 HNEMD：应改用 MDAPY 自己的同一势函数计算器，例如 EAM 文件用 `EAM`、NEP 模型用 `NEP`。

`mdapy.properties.transport.hnemd(system, potential, temperature, *, field)` 在 MDAPY 中由均匀非平衡分子动力学（HNEMD）给出晶体的热导率（[Fan et al. (2019)](../reference/references.md#fan2019)）：一个小的驱动场通过各原子的维里推动它，使热量沿场流动，同时控温器保持温度，平均热流除以场即热导率。它不像 [Green–Kubo 关系](green-kubo.md)那样需要涨落的关联，也不像两个热浴之间的温差那样需要温度梯度。

40 K 下用 MDAPY 的 [Lennard-Jones](../simulation/potentials/pair-potentials.md) 势的固态氩，场沿 x：

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import LennardJones
from mdapy.properties.transport import hnemd

argon = LennardJones({"Ar": (0.0104, 3.405)}, 8.5, shift=True)
crystal = build_crystal("fcc", 5.28, elements="Ar", repeat=4)  # 256 个原子

result = hnemd(
    crystal,
    argon,
    40.0,
    field=(2e-3, 0.0, 0.0),  # 1/Å
    timestep=0.004,
    equilibration=5000,
    production=100000,
)
result  # HNEMD(0.596 ± 0.089 W/(m K) along the field at 39.9303 K)
result.kappa  # 热导率张量乘以场的方向，W/(m K)
```

105 000 步在 MDAPY 中运行约两分钟。平均热流随运行进行而趋于稳定：

<!-- skip-test -->
```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(result.times, result.running[:, 0], label="along the field, x")
    ax.plot(result.times, result.running[:, 1], label="y")
    ax.axhline(0.0, color="0.6", lw=0.8)
    ax.set(xlabel="Time (ps)", ylabel="κ (W/(m K))", ylim=(-0.5, 1.5))
    ax.legend()
    plot.save(fig, "images/hnemd", formats=("png",))
```

![固态氩的累积 HNEMD 热导率](images/hnemd.png)

*40 K 下 Lennard-Jones 势的固态氩，256 个原子、400 ps：各时刻之前平均热流给出的热导率，沿场方向和垂直于场方向，后者趋于零。*

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 原子，处在每个方向都周期、具有该温度下尺寸的盒子中，带 `element` 列 |
| `potential` | `Calculator` | | | 相互作用，其各原子维里给出热流：[EAM](../simulation/potentials/eam.md)、[对势](../simulation/potentials/pair-potentials.md)、[NEP](../simulation/potentials/nep.md)、至多一个消息传递层的 [MIRAP](../simulation/potentials/mirap.md)、[Stillinger–Weber](../simulation/potentials/stillinger-weber.md) 或 [Tersoff](../simulation/potentials/tersoff.md)，在 CPU 或 [GPU](../simulation/gpu.md) 上 |
| `temperature` | float64 | | K | 控温器温度 |
| `field` | (3,) float64 | | 1/Å | 驱动场 |
| `timestep` | float64 | 0.001 | ps | 时间步长 |
| `equilibration` | int32 | 10000 | | 首先在目标温度下不加场运行的步数 |
| `production` | int32 | 1000000 | | 加场运行并对热流取平均的步数 |
| `every` | int32 | 10 | | 热流采样之间的步数 |
| `blocks` | int32 | 5 | | 用于估计标准误差的分块数，至少 2 |
| `thermostat_damping` | float64 | 100 个时间步 | ps | Nosé–Hoover 控温器的阻尼时间 |
| `seed` | int32 | 1 | | 初始速度的随机数种子 |
| `convective` | bool | `False` | | 各原子携带的能量是否计入场和热流，用于单一元素、单一质量的原子：见[定义](#definition) |
| `progress` | callable | `None` | | 以 `progress(done, total)`（已运行步数）调用 |
| `cancel` | `CancelToken` | `None` | | 停止计算，计算抛出 `Cancelled` |

**场。** 热流随场增大，噪声则不然：场越大误差越小，直到响应不再线性。在 40 K 的氩中，场为 2e-3 /Å 的四次 400 ps 运行给出 0.67 ± 0.08 W/(m K)，与同一热流的 Green–Kubo 热导率 0.56 ± 0.08 相当；场为 4e-3 和 8e-3 /Å 时热导率升到 0.74 和 0.89 W/(m K)，超出线性响应。应检查场减半是否给出相同的热导率。对导热好的晶体（如硅或石墨烯），用 1e-5 到 1e-4 /Å 的场。

**热流。** 默认的 HNEMD 热流是其势部分 $\sum_i \mathsf W_i \mathbf v_i$，同 GPUMD；各原子携带的能量 $\sum_i E_i \mathbf v_i$ 既不计入场，也不计入热流。它在固体中很小：在 40 K 的氩中，仅势部分的 Green–Kubo 热导率为 0.56 ± 0.08 W/(m K)，计入携带能量时为 0.61 ± 0.08；两者取自同样的六次运行，每次运行中仅势部分的值都约低 8 %。`convective=True` 把它同时计入场和热流，用于液体和高温固体。它要求原子为单一元素、单一质量：在混合物中，各元素携带的能量会驱使该元素的原子与其他元素的原子反向运动。

在三相点的 Lennard-Jones 液体（87 K、2048 个原子的氩）中，`convective=True` 的 HNEMD 在场 0.006、0.015 和 0.029 /Å 下都给出 0.132 ± 0.001 W/(m K)，不加时为 0.107 ± 0.001：携带的能量占传导的五分之一。同一液体的 Green–Kubo 热导率（四次 5 ns 运行）对整个热流为 0.130 ± 0.004，对势部分为 0.104 ± 0.003，LAMMPS 的 `compute heat/flux` 给出 0.134 ± 0.005。在 2000 K 的 Stillinger 和 Weber 液态硅中，HNEMD 给出 1.13 和 1.07 W/(m K)，对应 Green–Kubo 的 1.13 ± 0.05 和 1.09 ± 0.05。

## 结果 { #results }

`hnemd` 返回一个 `HNEMD`；所有数组都是只读的。

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `temperature` | float64 | K | 加场运行的平均温度 |
| `volume` | float64 | Å³ | 体积 |
| `field` | (3,) float64 | 1/Å | 场 |
| `times` | (S,) float64 | ps | 各样本距加场开始的时间 |
| `running` | (S, 3) float64 | W/(m K) | 各时刻之前平均热流给出的热导率 |
| `kappa` | (3,) float64 | W/(m K) | 整个运行的值：热导率张量乘以场的单位矢量 |
| `errors` | (3,) float64 | W/(m K) | `kappa` 的标准误差，由运行分块得到 |
| `flux` | (S, 3) float64 | eV Å/ps | 各样本处热流乘以体积：其势部分，`convective` 时为整个热流 |
| `along` | float64 | W/(m K) | 沿场方向的热导率，即 `kappa` 沿场方向的分量 |

## 定义 { #definition }

每个原子 $i$ 除受力外还受到场 $\mathbf F_e$ 的推力 $\mathsf W_i^\mathsf T \mathbf F_e$，减去推力的平均值，使动量守恒，其中 $\mathsf W_i$ 是给出热流的原子 $i$ 的维里（质心形式应力，见 [Green–Kubo 热导率](green-kubo.md)）。场对原子做功 $\mathbf F_e \cdot \mathbf J$，$\mathbf J = \sum_i \mathsf W_i
\mathbf v_i$，控温器将其带走，按线性响应

$$
\kappa_{\mu\nu} F_{e,\nu} = \frac{\langle J_\mu \rangle}{T V},
$$

其中 $T$ 为温度，$V$ 为体积，$\langle \cdot \rangle$ 为加场运行上的平均。

用 `convective` 时，每个原子还受到推力 $(E_i - \bar E)\,\mathbf F_e$，其中 $E_i$ 是其能量（势能部分加动能），$\bar E$ 为能量平均值，同 Evans 的方法（[Evans (1982)](../reference/references.md#evans1982)）；此时场所做的功为 $\mathbf F_e \cdot \mathbf J$，整个热流 $\mathbf J = \sum_i E_i \mathbf v_i +
\sum_i \mathsf W_i \mathbf v_i$，同一关系给出热导率。推力中的动能取该步末原子获得的速度（由该步的力得到）所对应的动能。

## 错误 { #errors }

当盒子不是每个方向都周期、温度不为正、场不是三个有限数或为零、步数不为正、分块少于两个或样本少于分块、势函数的各原子维里给不出热流（如 ADP 和 MEAM）、使用 LAMMPS 计算器、对多种元素或质量的原子使用 `convective`，以及出现 [`MolecularDynamics`](../simulation/running.md) 的错误时，`hnemd` 抛出 `InvalidParameter`；被中止时抛出 `Cancelled`。

!!! quote "请引用"
    该方法引用 [Fan et al. (2019)](../reference/references.md#fan2019)。

<!-- translated from 34a8616c5f45 -->
