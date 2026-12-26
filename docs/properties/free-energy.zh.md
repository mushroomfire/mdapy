# 自由能

<p class="runs-on" markdown>**运行环境** CPU · [GPU](../simulation/gpu.md)（势函数在 GPU 上时） · [LAMMPS](../simulation/in-lammps.md)</p>

`free_energy` 由[分子动力学](../simulation/running.md)计算固体或液体中每个原子的自由能。在一个温度下，它把相互作用逐渐变为一个自由能已知的体系的相互作用，再从那里求出其他温度下的自由能。两相自由能相等的温度，就是两相共存的温度，例如熔点。

示例是 40 K、零压强下的固态氩，使用 MDAPY 的 [Lennard-Jones](../simulation/potentials/pair-potentials.md) 势：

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

对同一晶体，LAMMPS 给出每原子 −0.07428 eV，MDAPY 给出 −0.07430 eV。两者都是三个种子的平均值，标准误差为 1e-5 eV。

## 铜的熔点 { #the-melting-point-of-copper }

固态铜和液态铜的自由能在熔点处相交。这个示例对每一相使用 5324 个原子和 Mishin 等人的 EAM 势函数，在 [GPU](../simulation/gpu.md) 上运行：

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

绘制两个自由能之差：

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

![液态铜与固态铜的自由能之差随温度的变化，在 1327 K 处过零](images/free-energy.png)

*使用 Mishin 等人的 EAM 势函数的铜，液体的自由能减去固体的自由能。高于 1327 K 时，液体的自由能更低。LAMMPS 给出 1328 K。每原子 1 meV 的误差使交点移动 11 K。计算在一块 V100 上用时 29 分钟。*

得到的是周期性盒子中恰好这么多原子的自由能。它略微依赖于原子数，两相自由能相等的温度也是如此。同样的铜，2048 个原子给出 1331 K，16384 个原子给出 1326 K。使用 16000 个原子的[两相法](melting-point.md)与后者一致。

## 开始之前 { #before-you-start }

!!! warning "势函数要平滑"
    能量必须在截断半径处连续地趋于零，为金属拟合的势函数就是这样。Lennard-Jones 势需要 `shift=True`，在 LAMMPS 中需要 `pair_modify shift yes`。否则，被积分的能量在截断半径处跳变，而推动原子的力并不包含这个跳变。对 60 K 的氩晶体，这造成每原子 1.6 meV 的误差。

**经典原子。** 原子按经典力学运动，因此自由能不包含零点能。远低于德拜温度时，[准谐近似](quasi-harmonic.md)更好。

**温度的顺序。** 固体请从最低温度（晶体在那里稳定）开始，逐渐升温；液体请从最高温度开始，逐渐降温。晶体过热太多会熔化，液体过冷太多会凝固。`free_energy` 由焓识别出这种情况，在更小的范围内重新扫描，略去超出该范围的温度，并发出警告。在 200 ps 的扫描中，铜、铝和镍的晶体在约 1.2 倍熔点以内都保持结构不变。

**在 LAMMPS 中。** 使用 [LAMMPS 计算器](../simulation/potentials/lammps.md)时，动力学在 LAMMPS 中运行。固体需要 `EXTRA-FIX` 包，液体需要 `EXTRA-PAIR` 包。

## 参数 { #parameters }

`free_energy(system, potential, temperatures, *, phase="solid", pressure=0.0, timestep=0.001, equilibration=10.0, switching=50.0, scan=100.0, repeats=1, mixing=False, melt_temperature=None, barostat=None, seed=1, progress=None, cancel=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 原子，带有 `element` 列，盒子在各方向都周期。对固体，原子应位于晶体中的平衡位置，因此请先弛豫。对液体，原子可以在任何位置，因为体系会先被熔化。在 MDAPY 中，如果有 `mass` 列，质量就取自该列，否则取各元素的标准质量。LAMMPS 使用标准质量或势函数文件中的质量，如果该列中是其他质量，运行会被拒绝 |
| `potential` | `Calculator` | | | 任意能给出能量、力和维里的计算器，在 CPU 或 GPU 上。在 LAMMPS 中，液体需要单一的 pair style，不能是 hybrid |
| `temperatures` | float64 或 (T,) float64 | | K | 在第一个温度下计算自由能，再由此求出其他温度下的值。温度必须依次升高或依次降低 |
| `phase` | str | `"solid"` | | `"solid"`（固体）或 `"liquid"`（液体） |
| `pressure` | float64 或 `None` | 0 | GPa | 压强，此时得到 Gibbs 能。`None` 保持 `system` 的盒子不变，得到 Helmholtz 自由能 |
| `timestep` | float64 | 0.001 | ps | 时间步长 |
| `equilibration` | float64 | 10 | ps | 每次平衡的时长 |
| `switching` | float64 | 50 | ps | 每次从一种相互作用变为另一种的时长 |
| `scan` | float64 | 100 | ps | 从第一个温度到最后一个温度的运行时长，返回的运行时长与此相同 |
| `repeats` | int32 | 1 | | 在第一个温度下做多少次独立计算；要得到 `error`，至少需要两次 |
| `mixing` | bool | `False` | | 是否加上无规固溶体的理想混合熵，因为在动力学中，固体的原子不会交换位置。液体已经包含这个熵，因此对液体不能设为 `True` |
| `melt_temperature` | float64 | 第一个温度的两倍 | K | 在哪个温度下熔化得到液体 |
| `barostat` | str | `"aniso"`，液体为 `"iso"` | | 盒子可以怎样变化，与 [`run`](../simulation/running.md#running) 相同。液体总是用 `"iso"` 平衡，所以对液体来说，它只作用于扫过多个温度的运行 |
| `seed` | int32 | 1 | | 随机数种子，为正 |
| `progress` | callable | `None` | | 以 `progress(done, total)` 的形式调用，参数是步数 |
| `cancel` | `CancelToken` | `None` | | 停止计算，并抛出 `Cancelled` |

## 结果 { #results }

`free_energy` 返回 `FreeEnergyResult`。所有量都按每个原子计，数组只读。

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `temperatures` | (T,) float64 | K | 温度 |
| `pressure` | float64 或 `None` | GPa | 压强，恒定体积时为 `None` |
| `free_energy` | (T,) float64 | eV | Gibbs 能；恒定体积时为 Helmholtz 自由能 |
| `enthalpy` | (T,) float64 | eV | 焓；恒定体积时为能量。沿扫描的值经过平滑 |
| `entropy` | (T,) float64 | eV/K | 熵，$(H - G)/T$。这是经典原子的熵，因此在低温下会变为负数 |
| `volume` | (T,) float64 | Å³ | 体积，沿扫描的值同样经过平滑 |
| `phase` | str | | `"solid"` 或 `"liquid"` |
| `error` | float64 或 `None` | eV | 第一个温度下的标准误差，由 `repeats` 次计算得到；只有一次时为 `None` |
| `dissipation` | (T,) float64 | eV | 去程与回程所做功之差的一半。切换和扫描足够慢且相保持不变时，它接近零 |
| `system` | `System` | | 第一个温度下处于平均盒子中的原子 |

`solid.crossing(liquid)` 求出同一压强下两相自由能相等的位置。它返回 `PhaseCoexistence`，其中的变化量都是从第一相到第二相的变化：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `temperature` | float64 | K | 温度 |
| `latent_heat` | float64 | eV | 焓的变化 |
| `entropy` | float64 | eV/K | 熵的变化 |
| `volume` | float64 | Å³ | 体积的变化 |

## 错误 { #errors }

以下情况 `free_energy` 抛出 `InvalidParameter`：

- 某个选项无效，或温度不是沿一个方向变化；
- 盒子不是各方向都周期；
- `potential` 不是计算器，或在 LAMMPS 中对液体使用 hybrid 的 pair style；
- 液体的原子没有离开它们的近邻，说明它不是液体；
- 三次缩小扫描范围后，相仍然改变；
- 动力学运行失败。

体系没有 `element` 列时抛出 `MissingProperty`，取消计算时抛出 `Cancelled`。两相的压强不同，或温度没有重叠，或自由能在两者共同覆盖的范围内不相交时，`crossing` 抛出 `InvalidParameter`。

## 定义 { #definition }

**固体**在体积 $V$ 下逐渐变为把原子束缚在各自位置上的独立简谐弹簧，再变回来（[Frenkel 和 Ladd (1984)](../reference/references.md#frenkel1984)；[Freitas 等 (2016)](../reference/references.md#freitas2016)）。弹簧常数 $k_i$ 的选取，使每种元素的均方位移与其在晶体中相同。温度 $T$ 下，$N$ 个原子中每个原子的自由能为

$$
F = F_\mathrm{springs} + F_\mathrm{cm} + \frac{1}{2N}
\left[ \int_0^1 (U - U_\mathrm{springs})\, d\lambda
- \int_1^0 (U - U_\mathrm{springs})\, d\lambda \right].
$$

其中 $U$ 是晶体的势能，$U_\mathrm{springs}$ 是弹簧的势能。耦合参数 $\lambda$ 在第一次运行中从 0 变到 1，在第二次运行中变回 0。原子受到的力是晶体的力乘以 $1-\lambda$，加上弹簧的力乘以 $\lambda$。沿途损失的热量在两次运行中符号相同，因此切换足够慢时，它在两者的平均中抵消。另外两项是弹簧的自由能，以及因质心固定而需要的修正：

$$
F_\mathrm{springs} = \frac{3 k_B T}{N} \sum_i \ln\frac{\hbar\omega_i}{k_B T},
\qquad
F_\mathrm{cm} = \frac{k_B T}{N} \ln\left[ \frac{N}{V}
\left( 2\pi \sum_i \frac{m_i^2}{M^2} \frac{k_B T}{k_i} \right)^{3/2} \right],
$$

其中 $k_B$ 是 Boltzmann 常数，$\hbar$ 是约化 Planck 常数，$m_i$ 是原子 $i$ 的质量，$\omega_i = \sqrt{k_i/m_i}$ 是其弹簧的角频率，$M$ 是所有原子的总质量。

**液体**在体积 $V$ 下以同样的方式变为 Uhlenbeck–Ford 模型（[Paula Leite 等 (2016)](../reference/references.md#paulaleite2016)）。在这个模型中，距离为 $r$ 的每对原子的能量为 $-p\,k_B T \ln(1 - e^{-r^2/\sigma^2})$，这里强度 $p = 50$，长度 $\sigma = 1.5$ Å。所有原子对的能量之和为 $U_\mathrm{UF}$。然后再把这个模型关闭，变为理想气体，并重新打开，这些运行的时长是 `switching` 的四倍：

$$
F = F_\mathrm{gas} + \frac{1}{N} \int_0^1 \langle U_\mathrm{UF} \rangle_\lambda\, d\lambda
+ \frac{1}{N} \int_0^1 \langle U - U_\mathrm{UF} \rangle_\lambda\, d\lambda,
$$

其中 $F_\mathrm{gas}$ 是同样的原子在相同体积和温度下作为理想气体时每个原子的自由能，$\langle \cdot \rangle_\lambda$ 是耦合参数为 $\lambda$ 时的平均值。

**压强。** 压强 $P$ 下的 Gibbs 能为 $G = F + PV$，其中 $V$ 是第一个温度和压强 $P$ 下每个原子的平均体积。

**其他温度。** 随后，温度从第一个值 $T_0$ 缓慢变到最后一个值，再变回来。两次运行中每个原子的平均焓 $H$ 给出其间每个温度下的 Gibbs 能：

$$
\frac{G(T)}{T} = \frac{G(T_0)}{T_0} - \int_{T_0}^{T} \frac{H(T')}{T'^2}\, dT'.
$$

在 MDAPY 中，切换运行使用 [`Switch`](../simulation/switching.md)，切换到 [`Springs`](../simulation/switching.md#springs) 或 [`UhlenbeckFord`](../simulation/potentials/pair-potentials.md#the-uhlenbeckford-model)。对固体，Langevin 恒温器用 `keep_momentum` 保持动量守恒。在 LAMMPS 中，对应的是 `fix ti/spring`，以及带有 `ufm` 的 `pair_style hybrid/scaled`；固体的恒温器是带有 `zero yes` 的 `fix langevin`。

!!! quote "请引用"
    固体请引用 [Frenkel 和 Ladd (1984)](../reference/references.md#frenkel1984) 和 [Freitas 等 (2016)](../reference/references.md#freitas2016)，液体请引用 [Paula Leite 等 (2016)](../reference/references.md#paulaleite2016)。

<!-- translated from eba71c311b36 -->
