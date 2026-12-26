# 自由能

<p class="runs-on" markdown>**运行环境** CPU · [GPU](../simulation/gpu.md)（势函数在 GPU 上时） · [LAMMPS](../simulation/in-lammps.md)</p>

`mdapy.properties.thermodynamics.free_energy(system, potential, temperatures)` 由[分子动力学](../simulation/running.md)给出固体或液体每原子的自由能，动力学在 MDAPY 中运行，[LAMMPS 计算器](../simulation/potentials/lammps.md)则在 LAMMPS 中运行：在一个温度下切换到自由能已知的体系得到，再沿一次运行中的焓推到其他温度。

40 K、零压下的固态氩，用 MDAPY 的 [Lennard-Jones](../simulation/potentials/pair-potentials.md) 势：

```python
from mdapy.build import build_crystal
from mdapy.calculators import LennardJones
from mdapy.simulation import minimize
from mdapy.properties.thermodynamics import free_energy

argon = LennardJones({"Ar": (0.0104, 3.4)}, 8.5, shift=True)
crystal = minimize(
    build_crystal("fcc", 5.26, elements="Ar", repeat=3),
    argon,
    cell="full",
    max_stress=1e-4,
).system
solid = free_energy(
    crystal, argon, 40.0, timestep=0.002, equilibration=4.0, switching=20.0
)
solid.free_energy, solid.dissipation  # 每原子约 -0.0743 eV 和 6e-5 eV
```

对同一晶体，LAMMPS 给出每原子 −0.07428 eV，MDAPY 给出 −0.07430（各为三个种子的平均），标准误差 1e-5 eV。

由固体和液体自由能的交点得到铜的熔点，两者各 5324 个原子，用 Mishin 等人的 EAM 势函数，在 [GPU](../simulation/gpu.md) 上：

<!-- skip-test -->
```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize
from mdapy.properties.thermodynamics import free_energy

potential = EAM("Cu_mishin1.eam.alloy", device="cuda")  # LAMMPS 的文件
crystal = minimize(
    build_crystal("fcc", 3.615, elements="Cu", repeat=(11, 11, 11)),
    potential,
    cell="full",
    max_stress=1e-4,
).system

temperatures = np.arange(1000.0, 1601.0, 25.0)
options = dict(switching=100, scan=300, repeats=2)
solid = free_energy(crystal, potential, temperatures, **options)
liquid = free_energy(
    crystal, potential, temperatures[::-1], phase="liquid", equilibration=15, **options
)
solid.free_energy  # 各温度下每原子 eV
melting = solid.crossing(liquid)
melting.temperature, melting.latent_heat  # 1327 K，每原子 0.124 eV
```

铜的两相在其熔点处相交：

<!-- skip-test -->
```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    difference = liquid.free_energy[::-1] - solid.free_energy
    ax.plot(solid.temperatures, 1e3 * difference)
    ax.axhline(0.0, color="0.75", lw=0.5, zorder=0)
    ax.axvline(melting.temperature, color="0.6", lw=0.8)
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel(r"$G_\mathrm{liquid} - G_\mathrm{solid}$ (meV/atom)")
    plot.save(fig, "images/free-energy", formats=("png",))
```

![固态和液态铜的自由能](images/free-energy.png)

*用 Mishin 等人 EAM 势函数的铜，5324 个原子，在一块 V100 上用 29 分钟：1327 K 以上液体的自由能更低，与 LAMMPS 的 1328 K 一致。这里每原子 1 毫电子伏对应 11 K。*

这些是恰好这些原子在其周期盒子中的自由能，因此略依赖于原子数，两相的交点也是如此：同样的铜用 2048 个原子给出 1331 K，16384 个原子给出 1326 K，用 16000 个原子的[两相法](melting-point.md)给出的结果与后者一致。

!!! warning "势函数要光滑"
    势函数在其截断半径处必须连续，为金属拟合的势函数就是如此；Lennard-Jones 势需要 `pair_modify shift yes`。截断处的能量跳变出现在积分读取的能量中，却不出现在推动原子的力中，它在 60 K 的氩晶体中造成每原子 1.6 meV 的误差。

原子是经典的，同分子动力学：自由能不含零点能，远低于 Debye 温度时[准谐近似](quasi-harmonic.md)更好。在 MDAPY 中势函数在 CPU 或 [GPU](../simulation/gpu.md) 上计算；LAMMPS 中固体需要 `EXTRA-FIX` 包，液体需要 `EXTRA-PAIR` 包。

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 原子，带 `element` 列，处在每个方向都周期的盒子中：固体时原子处于其晶体中的位置（先弛豫），液体时任意位置，因为会先将其熔化 |
| `potential` | `Calculator` | | | 相互作用：任何计算能量、力和维里的计算器，在 CPU 或 GPU 上；在 LAMMPS 中，液体需要单一对势样式，不能是 hybrid |
| `temperatures` | float64 或 (T,) float64 | | K | 在第一个温度计算自由能，再由它依次推到其他温度，这些温度按顺序位于其一侧 |
| `phase` | str | `"solid"` | | `"solid"` 或 `"liquid"` |
| `pressure` | float64 或 `None` | 0 | GPa | 压强，用于 Gibbs 能量；`None` 表示在 `system` 的盒子中求 Helmholtz 能量 |
| `timestep` | float64 | 0.001 | ps | 时间步长 |
| `equilibration` | float64 | 10 | ps | 每次平衡的时间 |
| `switching` | float64 | 50 | ps | 两种相互作用之间每次切换的时间 |
| `scan` | float64 | 100 | ps | 第一个与最后一个温度之间每次运行的时间 |
| `repeats` | int32 | 1 | | 在第一个温度处的独立计算次数，用于 `error` |
| `mixing` | bool | `False` | | 加入随机固溶体的理想混合熵（其原子在动力学中不交换位置）；液体自身已包含 |
| `melt_temperature` | float64 | 第一个温度的两倍 | K | 熔化液体的温度 |
| `barostat` | str | `"aniso"`，液体为 `"iso"` | | 盒子如何变化，同 [`run`](../simulation/running.md#running)；液体总是以 `"iso"` 平衡，此项只作用于它在多个温度上的运行 |
| `seed` | int32 | 1 | | 随机数种子 |
| `progress` | callable | `None` | | 以 `progress(done, total)`（已运行步数）调用 |
| `cancel` | `CancelToken` | `None` | | 停止计算，计算抛出 `Cancelled` |

固体从低的第一个温度开始（靠近晶体稳定的区域）向上扫描；液体从高温开始向下。晶体过热会熔化，液体过冷会凝固：当某次扫描的焓显示出这一点时，会在该处之前重新扫描，超出的温度则舍去并给出警告。在 200 ps 的扫描中，铜、铝和镍的晶体直到约熔点的 1.2 倍仍保持其结构。

## 结果 { #results }

`free_energy` 返回一个 `FreeEnergyResult`，各量均按每原子计；数组是只读的。

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `temperatures` | (T,) float64 | K | 温度 |
| `pressure` | float64 或 `None` | GPa | 压强 |
| `free_energy` | (T,) float64 | eV | Gibbs 能量，定容时为 Helmholtz 能量 |
| `enthalpy` | (T,) float64 | eV | 焓，定容时为能量，经平滑 |
| `entropy` | (T,) float64 | eV/K | 熵 $(H - G)/T$；经典值，因此低温下为负 |
| `volume` | (T,) float64 | Å³ | 体积 |
| `phase` | str | | `"solid"` 或 `"liquid"` |
| `error` | float64 或 `None` | eV | 第一个温度处由 `repeats` 得到的标准误差；只重复一次时为 `None` |
| `dissipation` | (T,) float64 | eV | 去程与回程做功之差的一半：当切换和扫描足够慢且相保持不变时接近零 |
| `system` | `System` | | 第一个温度盒子中的原子 |

`crossing(other)` 给出该相与同一压强下另一相自由能相等之处，为一个 `PhaseCoexistence`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `temperature` | float64 | K | 温度 |
| `latent_heat` | float64 | eV | 转到另一相时的焓变 |
| `entropy` | float64 | eV/K | 熵变 |
| `volume` | float64 | Å³ | 体积变化 |

## 定义 { #definition }

**固体**（体积 $V$）切换为位于其原子位置、弹簧常数为 $k_i$ 的独立简谐弹簧（弹簧常数的选取使各元素的均方位移与其在晶体中的相同），再切换回来（[Frenkel and Ladd (1984)](../reference/references.md#frenkel1984)；[Freitas et al. (2016)](../reference/references.md#freitas2016)）：

$$
F = F_\mathrm{springs} + F_\mathrm{cm} + \frac{1}{2N}
\left[ \int_0^1 (U - U_\mathrm{springs})\, d\lambda
- \int_1^0 (U - U_\mathrm{springs})\, d\lambda \right],
$$

即温度 $T$ 下 $N$ 个原子每原子的自由能 $F$，其中 $U$ 为晶体的势能，$U_\mathrm{springs}$ 为弹簧的势能，耦合参数 $\lambda$ 从 0 到 1 再返回，力为 $(1-\lambda)$ 倍的晶体力加 $\lambda$ 倍的弹簧力；积分分别沿去程和回程。弹簧和质心给出

$$
F_\mathrm{springs} = \frac{3 k_B T}{N} \sum_i \ln\frac{\hbar\omega_i}{k_B T},
\qquad
F_\mathrm{cm} = \frac{k_B T}{N} \ln\left[ \frac{N}{V}
\left( 2\pi \sum_i \frac{m_i^2}{M^2} \frac{k_B T}{k_i} \right)^{3/2} \right]
$$

后一项为保持固定的质心的贡献，其中 $k_B$ 为 Boltzmann 常数，$\hbar$ 为约化 Planck 常数，$\omega_i = \sqrt{k_i/m_i}$ 为原子 $i$ 弹簧的角频率，$m_i$ 为其质量（取 `mass` 列，没有时取元素的质量），$M$ 为全部原子的质量。两程之差的一半扣除途中损失的热量。

在 MDAPY 中，切换是带 [`Switch`](../simulation/switching.md) 的运行，切换到 [`Springs`](../simulation/switching.md#springs) 或 [`UhlenbeckFord`](../simulation/potentials/pair-potentials.md#the-uhlenbeckford-model)，固体时 Langevin 控温器保持动量（`keep_momentum`）；在 LAMMPS 中为 `fix ti/spring` 和带 `ufm` 的 `pair_style hybrid/scaled`，以及带 `zero yes` 的 `fix langevin`。

**液体**（体积 $V$）以同样方式切换到原子对距离为 $r$ 的 Uhlenbeck-Ford 模型 $U_\mathrm{UF} = -p\,k_B T \ln(1 - e^{-r^2/\sigma^2})$（对原子对求和），强度 $p = 50$，长度 $\sigma = 1.5$ Å（[Paula Leite et al. (2016)](../reference/references.md#paulaleite2016)）；该模型又从无相互作用（即理想气体）切换而来：

$$
F = F_\mathrm{gas} + \frac{1}{N} \int_0^1 \langle U_\mathrm{UF} \rangle_\lambda\, d\lambda
+ \frac{1}{N} \int_0^1 \langle U - U_\mathrm{UF} \rangle_\lambda\, d\lambda,
$$

其中 $F_\mathrm{gas}$ 是同样原子在相同体积和温度下理想气体的每原子自由能，$\langle \cdot \rangle_\lambda$ 为耦合参数 $\lambda$ 下运行的平均。

**不同温度之间**，每原子 Gibbs 能量 $G$ 沿温度升降两个方向运行中的每原子焓 $H$ 推算，取两者平均：

$$
\frac{G(T)}{T} = \frac{G(T_0)}{T_0} - \int_{T_0}^{T} \frac{H(T')}{T'^2}\, dT',
$$

从切换给出 $G$ 的第一个温度 $T_0$ 出发，$T'$ 为沿运行的温度。

压强 $P$ 下的 Gibbs 能量为 $G = F + PV$，$V$ 为第一个温度和 $P$ 下的平均体积。

## 错误 { #errors }

当选项无效、盒子不是每个方向都周期、液体使用 hybrid 对势样式、液体原子不离开其近邻、每次扫描中相都发生变化、`potential` 不是计算器，或动力学失败时，`free_energy` 抛出 `InvalidParameter`；体系没有 `element` 列时抛出 `MissingProperty`；被中止时抛出 `Cancelled`。当压强不同、温度范围不重叠，或两者之间自由能不相交时，`crossing` 抛出 `InvalidParameter`。

!!! quote "请引用"
    固体引用 [Frenkel and Ladd (1984)](../reference/references.md#frenkel1984) 和 [Freitas et al. (2016)](../reference/references.md#freitas2016)；液体引用 [Paula Leite et al. (2016)](../reference/references.md#paulaleite2016)。

<!-- translated from e48a2c2805b6 -->
