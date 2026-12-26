# 冲击的 Hugoniot 曲线

<p class="runs-on" markdown>**运行环境** CPU，基于任何计算器的[分子动力学](../simulation/running.md)运行 · [验证方法](../dft/verification.md#the-hugoniot-of-a-shock)</p>

`shock_hugoniot` 求出冲击能使材料达到的状态：每个密度下的压强、温度和冲击波的速度。这些状态构成 Hugoniot 曲线。函数只需要已完成的恒定体积和温度下的平衡运行，不需要模拟冲击波。

稳定的冲击波过后，材料的内能 E、体积 V 和压强 P 满足

$$
E - E_0 = \tfrac{1}{2} (P + P_0)(V_0 - V),
$$

其中 E₀、V₀ 和 P₀ 属于冲击前的状态。你在每个体积下给出两个或更多温度的运行，函数求出它们之间使该方程成立的温度。

这些运行互不依赖，因此每个都可以作为单独的作业。它们是状态方程上的点，对任何其他初始状态仍然有用。这适合每次运行都很昂贵的 [DFT](../dft/warm-dense-matter.md)。对经典势函数或机器学习势，[Hugoniostat](../simulation/hugoniostat.md) 只用一次运行就能求出给定压强下的状态。

示例把初始为 300 K、压强接近零（0.2 GPa）的铜压缩到四个体积：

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

![铜的 Hugoniot 曲线：压强随密度的变化和温度随压强的变化](images/shock-hugoniot-copper.png)

*使用 EAM 势函数的铜的 Hugoniot 曲线，沿各轴压缩相同。左：压强随密度的变化。右：温度随压强的变化。误差小于符号的大小。*

表中最后一列用 [Hugoniostat](../simulation/hugoniostat.md) 检验这些状态。它是三次各 120 ps 运行的平均值，示例中没有给出这些运行。

| 密度 (g/cm³) | P (GPa) | T (K) | U<sub>s</sub> (km/s) | u<sub>p</sub> (km/s) | 该 P 下 `"nphug"` 的 T (K) |
|---|---|---|---|---|---|
| 9.844 | 18.61 | 430.8 ± 0.7 | 4.289 | 0.492 | 432.0 ± 0.4 |
| 10.552 | 36.34 | 627.1 ± 0.9 | 4.881 | 0.849 | 628.7 ± 0.4 |
| 11.328 | 59.93 | 999.1 ± 1.5 | 5.450 | 1.257 | 1000.1 ± 0.3 |
| 12.071 | 86.75 | 1580.5 ± 2.5 | 5.976 | 1.661 | 1580.2 ± 0.8 |

## 参数 { #parameters }

`shock_hugoniot(crystal, hugoniot, temperatures, runs, *, phases=None)`

| 参数 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `crystal` | `System` | | | 各次运行的原子，只使用其原子数和质量，体积没有影响 |
| `hugoniot` | (float64, float64, float64) | | eV, Å³, GPa | 冲击前的状态：与 `crystal` 原子数相同的体系的内能 E₀、体积 V₀ 和压强 P₀。[`"nphug"`](../simulation/hugoniostat.md#parameters) 系综接受同样的值 |
| `temperatures` | float64 的序列 | | K | 每次运行中恒温器的温度 |
| `runs` | `polars.DataFrame` 的序列 | | | 每次恒定体积运行的 `thermo`，不含平衡阶段，各行的时间间隔相等 |
| `phases` | str 的序列 | `None` | | 每次运行的相，例如 `"solid"` 和 `"liquid"`。给出后，每个相的状态只由该相的运行求出 |

要保存一次运行，可以用 `md.thermo.write_parquet("run.parquet")` 写入文件，再用 `polars.read_parquet` 读回。

## 结果 { #results }

`shock_hugoniot` 返回 `ShockHugoniot`。每个体积和相有一个状态，按体积从大到小排列：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `volume`、`density` | (S,) float64 | Å³, g/cm³ | 晶胞的体积和密度 |
| `temperature`、`pressure` | (S,) float64 | K, GPa | 使方程成立的温度和压强 |
| `energy` | (S,) float64 | eV | 该状态下晶胞的内能 |
| `shock_velocity`、`particle_velocity` | (S,) float64 | Å/ps | 冲击波的速度 U<sub>s</sub> = V₀ √((P − P₀) / (M (V₀ − V)))，其中 M 是晶胞的质量；以及波后材料的速度 u<sub>p</sub> = U<sub>s</sub> (1 − V/V₀)。只有密度和压强都升高时才有值，否则为 NaN |
| `temperature_error`、`pressure_error`、`shock_velocity_error`、`particle_velocity_error` | (S,) float64 | 与相应的值相同 | 运行长度有限造成的标准误差 |
| `curvature` | (S,) float64 | K | 由三次运行的抛物线得到的温度，与由两次运行的直线得到的温度相差多少。只有两次运行时为 NaN |
| `phases` | str 的元组或 `None` | | 每个状态的相；没有给出 `phases` 时为 `None` |
| `states` | `polars.DataFrame` | | 每次运行一行，包含各平均值及其误差。`distance` 是该运行的能量减去其体积和压强下 Hugoniot 方程给出的能量，单位 eV。`kinetic_missing`（单位 eV）和 `correlation_time`（以行数计）在下文说明 |

如果某个体积下的各次运行没有把一个状态夹在中间，该状态的值为 NaN。

## 状态是怎样求出的 { #how-it-finds-them }

**能量**取运行的 `total_energy` 列。计算器中的[电子处于有限温度](../dft/warm-dense-matter.md)时，取 `internal_energy` 列。

**动能。** 在 `"nvt"` 运行中，原子的质心静止，因此动能只有 3N − 3 个方向的，而不是 3N 个方向的，压强也缺少相应的部分。平衡时，N 个原子的平均动能是已知的：在恒温器的温度下为 3/2 N k<sub>B</sub>T。在每一行的能量和压强中，都用这个值代替运行中的动能。`kinetic_missing` 是平均补上的量。你给出的 E₀ 和 P₀ 也必须包含这一部分，如示例所示。在使用[路径积分](../simulation/pimd.md)的运行中，动能是量子动能的估计值，不作替换。

**温度。** 有两次运行时，能量用直线插值；更多时，用通过最近三次运行的抛物线插值。给出的误差不包含插值的误差。对上面的铜，在 60 GPa 处，由 800 K 和 1800 K 的运行得到的温度，比由 900 K 和 1100 K 的运行得到的低 4 K。请选择接近所求状态的温度，或给出第三个温度，看 `curvature` 是否足够小。

**误差**由每次运行的自相关时间计算。能量和压强一起涨落，因此一起处理。运行短于 20 个关联时间时发出警告。

**两个相。** 固体与液体之间的能量有跳变，因此在一次固体运行与一次液体运行之间求出的状态，既不是固体也不是液体。请给出 `phases` 把两者分开。某个体积下的运行多次穿过 Hugoniot 曲线时，会发出警告并列出这些状态。函数选取与相邻体积的状态相衔接的那一个；如果相邻体积不能决定，就一个也不选。

**压强**是沿三个轴的平均值。这适用于液体，或没有强度的固体。[沿一个轴的 Hugoniostat](../simulation/hugoniostat.md) 保留剪切应力。

## 错误 { #errors }

以下情况 `shock_hugoniot` 抛出 `InvalidParameter`：

- `hugoniot` 不是三个有限的数，或其中的体积不为正；
- 运行、温度和相的数目不同，或某个温度不为正；
- 某次运行少于两行，或体积有变化，或动能所对应的原子数与 `crystal` 不同；
- 同一相的两次运行具有相同的体积和温度。

某次运行缺少 `thermo` 的某一列，或晶体既没有元素也没有质量时，抛出 `MissingProperty`。

某个体积下的各次运行之间没有状态时，它发出警告，并说明应给出更高还是更低的温度。某次运行的平均温度与恒温器的温度不符时，也发出警告。

<!-- translated from bcf1129960cd -->
