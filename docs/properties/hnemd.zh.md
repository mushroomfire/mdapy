# HNEMD 热导率

<p class="runs-on" markdown>**运行环境** CPU · [GPU](../simulation/gpu.md)（势函数在 GPU 上时：EAM、对势、NEP、至多一个消息层的 MIRAP、Stillinger–Weber 或 Tersoff） · 不能在 LAMMPS 中运行</p>

!!! note "使用 LAMMPS 势函数时"
    HNEMD 只能在 MDAPY 自己的动力学中运行，`hnemd` 拒绝 LAMMPS 计算器，即使使用 `engine="mdapy"` 也是如此。该方法需要每个原子的质心形式应力，而这种计算器不传递它。请对同一势函数使用 MDAPY 自己的计算器，例如用 `EAM` 读取 EAM 文件，用 `NEP` 读取 NEP 模型。

`hnemd` 用均匀非平衡分子动力学计算热导率（[Fan 等 (2019)](../reference/references.md#fan2019)）。一个很小的驱动场推动原子，使热量沿场的方向流动，同时由恒温器保持温度不变。热导率等于平均热流除以驱动场和温度。

这里直接对热流取平均，不需要像 [Green–Kubo](green-kubo.md) 方法那样对热流的涨落积分。它也不像 [NEMD](nemd.md) 那样有高温区和低温区，因此不存在限制声子的热浴间距。

下面以 40 K 的固态氩为例，使用 [Lennard-Jones](../simulation/potentials/pair-potentials.md) 势，驱动场沿 x：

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

运行 105 000 步约需两分钟。绘制热流从开始到每个时刻的平均值，检查它是否已经稳定：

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

![固态氩的 HNEMD 热导率随平均时间的变化](images/hnemd.png)

*40 K 时固态氩的热导率，由热流从开始到每个时刻的平均值得到，分别为沿驱动场方向（x）和垂直方向（y）。沿驱动场方向趋于稳定，垂直方向趋于零。来自 256 个原子的一次 400 ps 运行。*

## 参数 { #parameters }

`hnemd(system, potential, temperature, *, field, timestep=0.001, equilibration=10000, production=1000000, every=10, blocks=5, thermostat_damping=None, seed=1, convective=False, progress=None, cancel=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 原子，带有 `element` 列，盒子在各方向都周期。盒子保持不变，因此必须采用该温度下的尺寸 |
| `potential` | `Calculator` | | | [EAM](../simulation/potentials/eam.md)、[对势](../simulation/potentials/pair-potentials.md)、[NEP](../simulation/potentials/nep.md)、最多一个消息层的 [MIRAP](../simulation/potentials/mirap.md)（不能是 MIRAP-X）、[Stillinger–Weber](../simulation/potentials/stillinger-weber.md) 或 [Tersoff](../simulation/potentials/tersoff.md)，在 CPU 或 [GPU](../simulation/gpu.md) 上 |
| `temperature` | float64 | | K | 恒温器保持的温度 |
| `field` | (3,) float64 | | 1/Å | 驱动场，见[下文](#choosing-the-field) |
| `timestep` | float64 | 0.001 | ps | 时间步长 |
| `equilibration` | int32 | 10000 | | 加上驱动场之前，在该温度下运行的步数 |
| `production` | int32 | 1000000 | | 加上驱动场后运行并对热流取平均的步数 |
| `every` | int32 | 10 | | 每隔多少步记录一次热流 |
| `blocks` | int32 | 5 | | 为估计误差，把运行分成多少段，至少 2 段 |
| `thermostat_damping` | float64 | 100 个时间步长 | ps | Nosé–Hoover 恒温器的阻尼时间 |
| `seed` | int32 | 1 | | 初始速度的随机数种子 |
| `convective` | bool | `False` | | 是否计入运动的原子自身携带的能量，见[下文](#liquids-and-hot-solids) |
| `progress` | callable | `None` | | 以 `progress(done, total)` 的形式调用，参数是已运行的步数和总步数 |
| `cancel` | `CancelToken` | `None` | | 停止计算，并抛出 `Cancelled` |

### 选择驱动场 { #choosing-the-field }

热流随驱动场增大，而噪声不变，因此驱动场越大，误差越小。如果驱动场太大，热流不再与它成正比，热导率就不正确。请检验驱动场减半时热导率是否相同。

对 40 K 的氩，驱动场为 2e-3 1/Å 时，四次 400 ps 的运行给出 0.67 ± 0.08 W/(m K)，与使用相同热流的 Green–Kubo 的 0.56 ± 0.08 W/(m K) 一致。驱动场为 4e-3 和 8e-3 1/Å 时，结果升到 0.74 和 0.89 W/(m K)，说明这两个场太大。对硅或石墨烯这样导热很好的晶体，请使用 1e-5 到 1e-4 1/Å 的驱动场。

### 液体和高温固体 { #liquids-and-hot-solids }

热量以两种方式流动：原子相互做功，以及原子运动时携带自身的能量。与 GPUMD 一样，`hnemd` 默认只包含第一部分。在固体中，第二部分很小。对 40 K 的氩，去掉它使 Green–Kubo 热导率减小约 8 %。

在液体中，第二部分不可忽略，设置 `convective=True` 可以计入它。对 87 K 的液态氩，2048 个原子：

| 方法 | 全部热流的 κ (W/(m K)) | 不含原子携带的能量 (W/(m K)) |
|---|---|---|
| HNEMD | 0.132 ± 0.001 | 0.107 ± 0.001 |
| Green–Kubo，四次 5 ns 的运行 | 0.130 ± 0.004 | 0.104 ± 0.003 |
| 使用 LAMMPS 的 `compute heat/flux` 的 Green–Kubo | 0.134 ± 0.005 | |

驱动场为 0.006、0.015 和 0.029 1/Å 时，HNEMD 给出相同的值。对使用 Stillinger–Weber 势的 2000 K 液态硅，HNEMD 对全部热流给出 1.13 W/(m K)，不含原子携带的能量时给出 1.07 W/(m K)；Green–Kubo 相应给出 1.13 ± 0.05 和 1.09 ± 0.05 W/(m K)。

只有所有原子的元素和质量都相同时，才能使用 `convective=True`。在混合物中，不同元素的原子能量不同，驱动场会使各元素相对运动。

## 结果 { #results }

`hnemd` 返回 `HNEMD`。所有数组都只读。

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `temperature` | float64 | K | 加上驱动场后运行的平均温度 |
| `volume` | float64 | Å³ | 体积 |
| `field` | (3,) float64 | 1/Å | 驱动场 |
| `times` | (S,) float64 | ps | 每次记录的时间，从加上驱动场时算起 |
| `running` | (S, 3) float64 | W/(m K) | 由截至每个时刻的平均热流得到的热导率 |
| `kappa` | (3,) float64 | W/(m K) | 由整个运行得到的热导率：热导率张量乘以沿驱动场的单位矢量 |
| `errors` | (3,) float64 | W/(m K) | `kappa` 的标准误差，由各段得到 |
| `flux` | (S, 3) float64 | eV Å/ps | 记录的热流乘以体积；只有设置 `convective` 时才包含原子携带的能量 |
| `along` | float64 | W/(m K) | 沿驱动场的热导率 |

## 错误 { #errors }

以下情况 `hnemd` 抛出 `InvalidParameter`：

- 盒子不是各方向都周期；
- 温度或某个步数不为正；
- `field` 不是三个有限的数，或为零；
- `blocks` 小于 2，或记录数少于段数；
- 势函数的维里不能给出热流，例如 ADP 和 MEAM，或势函数是 LAMMPS 计算器；
- 有几种元素或质量时使用 `convective`。

它还会抛出 [`MolecularDynamics`](../simulation/running.md) 的错误；取消计算时抛出 `Cancelled`。

## 定义 { #definition }

驱动场 $\mathbf F_e$ 对每个原子 $i$ 增加力 $\mathsf W_i^\mathsf T \mathbf F_e$，其中 $\mathsf W_i$ 是给出[热流](green-kubo.md#the-heat-flux)的原子维里。再减去这些力的平均值，使总动量不变。驱动场单位时间内对原子做功 $\mathbf F_e \cdot \mathbf J$，其中 $\mathbf J = \sum_i \mathsf W_i \mathbf v_i$，$\mathbf v_i$ 是速度；恒温器带走这些热量。驱动场很小时，

$$
\kappa_{\mu\nu} F_{e,\nu} = \frac{\langle J_\mu \rangle}{T V},
$$

其中 $T$ 是温度，$V$ 是体积，$\langle \cdot \rangle$ 是对加上驱动场后的运行取平均。

使用 `convective` 时，每个原子还受到力 $(E_i - \bar E)\,\mathbf F_e$，其中 $E_i$ 是它的势能与动能之和，$\bar E$ 是所有原子的平均值（[Evans (1982)](../reference/references.md#evans1982)）。这时热流为全部热流 $\mathbf J = \sum_i E_i \mathbf v_i + \sum_i \mathsf W_i \mathbf v_i$，热导率由同一关系式得到。动能由时间步结束时的速度计算。

!!! quote "请引用"
    所用方法：[Fan 等 (2019)](../reference/references.md#fan2019)。

<!-- translated from 8a40c3dbdbea -->
