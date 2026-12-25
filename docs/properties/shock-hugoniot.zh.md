# 冲击的 Hugoniot 曲线

<p class="runs-on" markdown>**运行位置** CPU，基于任何计算器的[分子动力学](../simulation/running.md)运行 · [验证方法](../dft/verification.md#the-hugoniot-of-a-shock)</p>

稳定的冲击波在其后方留下的物质，其内能 E、体积 V 和压强 P 与波前的 E₀、V₀、P₀ 满足

$$
E - E_0 = \tfrac{1}{2} (P + P_0)(V_0 - V).
$$

`mdapy.properties.thermodynamics.shock_hugoniot(crystal, hugoniot, temperatures, runs)` 从已完成的平衡运行中找出这些状态，即 Hugoniot 曲线：在每个体积下用两个或更多温度的运行，在它们之间找到上式成立的温度。各运行相互独立，时间长时可各自作为一个作业，且无论参考态如何都仍然有用：它们是物态方程上的点。这是用于 [DFT](../dft/warm-dense-matter.md) 的途径，因为每次运行代价高，且其电子处于一个温度；用经典或机器学习势函数时，[Hugoniostat](../simulation/hugoniostat.md) 可在给定压强下一次运行得到一个状态。

300 K、零压的铜，压缩到四个体积：

<!-- skip-test -->
```python
from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.thermodynamics import shock_hugoniot
from mdapy.simulation import MolecularDynamics

copper = EAM.zhou(["Cu"])


def equilibrium(a, temperature):
    """The thermo of 256 atoms of lattice constant a at a temperature."""
    cell = build_crystal("fcc", a, elements="Cu", repeat=4)
    with MolecularDynamics(cell, copper, timestep=0.002) as md:
        md.velocities(2 * temperature, seed=1)
        md.run(2000, ensemble="nvt", temperature=temperature)
        equilibrated = len(md.thermo)
        md.run(10000, ensemble="nvt", temperature=temperature, thermo=10)
        return md.thermo[equilibrated:]


crystal = build_crystal("fcc", 3.645, elements="Cu", repeat=4)
cold = equilibrium(3.645, 300.0)
missing = 1.5 * units.BOLTZMANN * 300.0  # 原子质心（静止）的部分
before = (
    cold["total_energy"].mean() + missing,
    crystal.box.volume,
    cold["pressure"].mean()
    + 2 * missing / (3 * crystal.box.volume) * units.EV_PER_A3_TO_GPA,
)

temperatures, runs = [], []
for a, guesses in {
    3.50: (380.0, 480.0),
    3.42: (560.0, 700.0),
    3.34: (900.0, 1100.0),
    3.27: (1450.0, 1750.0),
}.items():
    for temperature in guesses:
        temperatures.append(temperature)
        runs.append(equilibrium(a, temperature))

shock = shock_hugoniot(crystal, before, temperatures, runs)
shock.pressure, shock.pressure_error  # GPa
shock.temperature, shock.temperature_error  # K
shock.shock_velocity / 10, shock.particle_velocity / 10  # km/s
shock.states  # 各运行的表格
```

<!-- skip-test -->
```python
from mdapy.visualization import plot

with plot.style():
    fig, (left, right) = plot.figure("double", 60, ncols=2)
    left.errorbar(shock.density, shock.pressure, yerr=shock.pressure_error, fmt="o-")
    left.set_xlabel("density (g/cm$^3$)")
    left.set_ylabel("pressure (GPa)")
    right.errorbar(
        shock.pressure, shock.temperature, yerr=shock.temperature_error, fmt="o-"
    )
    right.set_xlabel("pressure (GPa)")
    right.set_ylabel("temperature (K)")
    plot.save(fig, "images/shock-hugoniot-copper", formats=("png",))
```

![铜的 Hugoniot 曲线：压强对密度和温度对压强](images/shock-hugoniot-copper.png)

*用 EAM 势函数的铜的 Hugoniot 曲线，沿各轴等量压缩。误差小于符号大小。*

| 密度（g/cm³） | P（GPa） | T（K） | U<sub>s</sub>（km/s） | u<sub>p</sub>（km/s） | 该 P 下 `"nphug"` 的 T（K） |
|---|---|---|---|---|---|
| 9.844 | 18.61 | 430.8 ± 0.7 | 4.289 | 0.492 | 432.0 ± 0.4 |
| 10.552 | 36.34 | 627.1 ± 0.9 | 4.881 | 0.849 | 628.7 ± 0.4 |
| 11.328 | 59.93 | 999.1 ± 1.5 | 5.450 | 1.257 | 1000.1 ± 0.3 |
| 12.071 | 86.75 | 1580.5 ± 2.5 | 5.976 | 1.661 | 1580.2 ± 0.8 |

最后一列是用 [Hugoniostat](../simulation/hugoniostat.md) 三次 120 ps 运行的平均，是示例中未展示的一项核对。

## 参数 { #parameters }

| 参数 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `crystal` | `System` | | | 各运行的晶胞（任意体积）：提供原子数和质量 |
| `hugoniot` | (float64, float64, float64) | | eV, Å³, GPa | 冲击前的状态，取法同 [`"nphug"`](../simulation/hugoniostat.md#parameters)：与 `crystal` 原子数相同的体系的内能 E₀、体积 V₀ 和压强 P₀ |
| `temperatures` | float64 的 sequence | | K | 各运行控温器的温度 |
| `runs` | `polars.DataFrame` 的 sequence | | | 各运行恒体积下、去掉平衡段后的 `thermo`，各行在时间上均匀分布 |
| `phases` | str 的 sequence | `None` | | 各运行的相，如 `"solid"` 和 `"liquid"`：各相的状态由其自身的运行求出 |

用 `md.thermo.write_parquet("run.parquet")` 保存的运行可用 `polars.read_parquet` 读回。

## 结果 { #results }

`ShockHugoniot` 对每个体积（和相）保存一个状态，按体积从大到小：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `volume`, `density` | (S,) float64 | Å³, g/cm³ | 晶胞体积及其密度 |
| `temperature`, `pressure` | (S,) float64 | K, GPa | 上式成立处 |
| `energy` | (S,) float64 | eV | 该处晶胞的内能 |
| `shock_velocity`, `particle_velocity` | (S,) float64 | Å/ps | U<sub>s</sub> = V₀ √((P − P₀) / (M (V₀ − V)))（M 为晶胞质量），以及 u<sub>p</sub> = U<sub>s</sub> (1 − V/V₀) |
| `temperature_error`, `pressure_error`, `shock_velocity_error`, `particle_velocity_error` | (S,) float64 | 同对应的值 | 由运行长度得到的标准误差 |
| `curvature` | (S,) float64 | K | 过三次运行的抛物线给出的温度与过其两侧两次运行的直线给出的温度相差多少；两次运行时为 NaN |
| `phases` | str 的 tuple | | 各状态的相，未给 `phases` 时为 `None` |
| `states` | `polars.DataFrame` | | 每次运行一行：其均值和误差、`distance`（eV，能量减去该体积和压强下 Hugoniot 曲线的能量）、`kinetic_missing`（eV）和 `correlation_time`（行数） |

## 求解方法 { #how-it-finds-them }

- **能量。** 当运行的计算器含有限温度下的电子（[`entropy_term`](../dft/warm-dense-matter.md)）时取其 `internal_energy` 列，否则取 `total_energy`。
- **动能。** 在 `"nvt"` 运行中原子质心静止，因此其动能是 3N − 3 个方向的动能，压强也缺少相应部分。在平衡态中 N 个原子的动能是已知的，即控温器温度下的 3/2 N k<sub>B</sub>T：它在能量和压强中逐行替换运行给出的动能。`kinetic_missing` 是由此加上的量，当质心也在运动时其平均值为零。如上所述，给定的 E₀ 和 P₀ 也需要它。[路径积分](../simulation/pimd.md)的动能是量子动能的估计量，保持不变。
- **温度**是过最近三次运行的 T 的抛物线与 Hugoniot 曲线的交点，只有两次时用直线。误差不包含直线插值的误差：对上面 60 GPa 处的铜，用 800 和 1800 K 的运行得到的状态比用 900 和 1100 K 的低 4 K。应紧密地夹住该状态，或给第三个温度，并把 `curvature` 与所要求的误差比较。
- **误差**来自每次运行的自相关时间，能量和压强的合并计算，因为两者随原子一起变化。短于 20 个关联时间的运行会发出警告。
- **两相之间**能量有跳变：在固体运行与液体运行之间找到的状态两者都不是。应给出 `phases`。当某体积的运行与 Hugoniot 曲线相交不止一次时，取能与邻近体积衔接的状态，并给出列出所有交点的警告；邻近体积无法判断时不取任何状态，即 NaN。
- **压强**是三个轴的平均：即液体或无强度固体的压强。[沿单轴的 Hugoniostat](../simulation/hugoniostat.md) 保留剪应力。

## 错误 { #errors }

当 `hugoniot` 不是体积为正的三个数、温度或相的数目与运行数不同、某运行体积变化或动能属于其他原子数、同一相的两次运行处于相同体积和温度时抛出 `InvalidParameter`；运行缺少 `thermo` 的列、晶体没有元素或质量时抛出 `MissingProperty`。若某体积的运行之间不存在状态，则给出 NaN 和一条警告，说明应向更高还是更低温度扩展。

<!-- translated from 78b6bcd80d29 -->
