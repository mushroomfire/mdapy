# Hugoniostat

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md) · [LAMMPS](in-lammps.md)，对应 `fix nphug`</p>

`run(..., ensemble="nphug")` 把晶体保持在某压强下（沿一个轴，或各轴相同），同时其恒温器把能量驱向某参考态的 Hugoniot 曲线：即定常冲击波在其后方留下的状态，

$$
E - E_0 = \tfrac{1}{2}\,(P + P_0)\,(V_0 - V).
$$

每次运行给出 Hugoniot 曲线上的一个点及其温度，无需冲击波本身：盒子均匀压缩，同 LAMMPS 的 `fix nphug` [(Ravelo et al. 2004)](../reference/references.md#ravelo2004)。[活塞](walls.md)则驱动冲击波本身穿过一个长晶体。

300 K、无压强的铜沿 z 压缩到 10–50 GPa，每个压强运行 20 ps：

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics

copper = EAM.zhou(["Cu"])
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=8)  # 2048 个原子
with MolecularDynamics(crystal, copper, timestep=0.001) as md:
    md.velocities(600, seed=1)
    md.run(10000, ensemble="npt", temperature=300, pressure=0.0, barostat="aniso")
    warm = md.system
    md.run(0)
    ambient = md.thermo[-1]
reference = (ambient["total_energy"][0], ambient["volume"][0], 0.0)

points = []
for pressure in (10.0, 20.0, 30.0, 40.0, 50.0):
    with MolecularDynamics(warm, copper, timestep=0.001) as md:
        md.run(
            20000,
            ensemble="nphug",
            pressure=pressure,
            barostat="z",
            hugoniot=reference,
            thermostat_damping=0.1,
            barostat_damping=1.0,
        )
        late = md.thermo.filter(md.thermo["time"] >= 10.0)  # 最后 10 ps
    points.append(
        (
            pressure,
            late["particle_velocity"].mean(),
            late["shock_velocity"].mean(),
            late["temperature"].mean(),
            late["hugoniot"].mean(),
        )
    )
```

每次运行都从同一晶体开始并保持同一条 Hugoniot 曲线，其参考态 `hugoniot` 是 0 GPa 下的状态：热平衡后晶体的能量和体积，以及零压强。速度单位为 Å/ps，10 Å/ps 即 1 km/s：

<!-- skip-test -->
```python
import numpy as np

from mdapy.visualization import plot

pressure, particle, shock, temperature, distance = np.array(points).T
with plot.style():
    fig, (a, b) = plot.figure("double", 60, nrows=1, ncols=2)
    a.plot(particle / 10, shock / 10, "o-")
    a.set(xlabel="Particle velocity (km/s)", ylabel="Shock velocity (km/s)")
    b.plot(pressure, temperature, "o-")
    b.set(xlabel="Pressure along z (GPa)", ylabel="Temperature (K)")
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/hugoniostat", formats=("png",))
```

![铜沿 z 的 Hugoniot 曲线上冲击波速度随粒子速度的变化，以及温度随压强的变化](images/hugoniostat.png)

*a：粒子速度从 0.25 升到 1.07 km/s 时，冲击波速度从 4.6 升到 5.4 km/s；在 0.9 到 1.07 km/s 之间约为 5.18 km/s，即 1 km/s 的[活塞](walls.md)驱动的前沿的速度。b：Hugoniot 曲线上的温度。30 GPa 以内晶体保持弹性，其剪应力（沿 z 的压强减去横向压强之差的一半）增大到 4.5 GPa。40 GPa 时层错使它弛豫到 2.7 GPa，按[共近邻分析](../analysis/cna.md)有 700 个原子为 hcp，Hugoniot 能量中更多变成热：600 K 而不是 450 K。在每个压强下，到 Hugoniot 曲线的距离平均小于 1.5 K。*

## 参数 { #parameters }

[`run` 和 `iterate`](running.md#running) 的系综 `"nphug"`，使用它们的下列参数：

| 参数 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `pressure` | float64 | | GPa | 压强，一个值 |
| `barostat` | str | `"iso"` | | 压强各轴相同且盒子同步变化（`"iso"`）、各轴分别控制（`"aniso"`）或任意方式（`"tri"`）；或只沿一个轴，即单轴压缩（`"x"`、`"y"` 或 `"z"`），要求盒子第一个矢量沿 x、第二个在 xy 平面内 |
| `hugoniot` | (float64, float64, float64) | `None` | eV, Å³, GPa | 参考态：其内能、体积和压强（恒压器只沿一个轴时为沿该轴的值）；`None` 为运行开始时的状态 |
| `thermostat_damping` | float64 | 100 个时间步 | ps | 恒温器的阻尼时间 |
| `barostat_damping` | float64 | 1000 个时间步 | ps | 恒压器的阻尼时间 |

除常规列外，`thermo` 还记录：

| 列 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `hugoniot` | float64 | K | 状态离 Hugoniot 曲线多远：所缺能量 ½(P + P₀)(V₀ − V) + E₀ − E 除以 1 K 的动能 N_f k_B |
| `shock_velocity` | float64 | Å/ps | 到达该状态的定常冲击波速度 √((P − P₀)/(ρ₀ε))，ε = 1 − V/V₀，ρ₀ 为参考态密度；盒子被压缩前为 0 |
| `particle_velocity` | float64 | Å/ps | 其后物质的速度，即 ε 乘以冲击波速度 |

## 如何起作用 { #how-it-acts }

- 恒压器是 `"nph"` 的恒压器，保持在一个压强；恒温器是 `"nvt"` 的 Nosé–Hoover 恒温器链。在每一步开始时，其目标温度为当前温度加上到 Hugoniot 曲线的距离，因此能量随盒子压缩沿 Hugoniot 曲线变化。P 为恒压器沿一个轴时该轴的压强，否则为对角元的平均。
- E 是含原子动能的内能：即 `total_energy`；若计算器的能量是热电子自由能（[带 `electron_temperature` 的 DFT](../dft/warm-dense-matter.md#with-the-hugoniostat)），则再减去其 `entropy_term`，而力和压强仍取自由能的。电子保持给定温度：只有当原子的平均温度等于电子温度时，该状态才在 Hugoniot 曲线上。
- 恒温器和恒压器的质量是运行开始时温度对应的质量，且保持不变；除非由 `hugoniot` 给出，参考态为开始时的状态。接续另一次运行的运行需要相同的 `hugoniot`。
- 沿一个轴时盒子保持其他长度：即平面冲击波的压缩。晶体被均匀压缩，没有冲击波前沿；它何处开始流动取决于盒子大小和运行长度，如上面的铜在 30 到 40 GPa 之间。
- 在 LAMMPS 中它是带 `temp`、恒压器，以及（给 `hugoniot` 时）`fix_modify ... e0 v0 p0` 的 `fix nphug`；运行与 MDAPY 逐步一致。在 [GPU](gpu.md) 上与 CPU 上运行相同。

## 错误 { #errors }

对下列情况，`run` 和 `iterate` 抛出 `InvalidParameter`：`"nphug"` 没有压强、给了压强的起止值、给了温度、有 Langevin 动力学或 Langevin 控制项、恒压器为 `"xy"`、盒子不在每个方向周期、含没有温度的原子，以及 `hugoniot` 不是体积为正的三个数，或把它用于其他系综。

<!-- translated from 7169b261fce1 -->
