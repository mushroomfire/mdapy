# Hugoniostat

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md) · [LAMMPS](in-lammps.md)，对应 `fix nphug`</p>

定常冲击波经过之后，材料从参考态（能量 $E_0$、体积 $V_0$、压强 $P_0$）变到 Hugoniot 曲线上的一个状态：

$$
E - E_0 = \tfrac{1}{2}\,(P + P_0)\,(V_0 - V).
$$

选定一个压强，`run(..., ensemble="nphug")` 就能找到这样的状态。恒压器让晶体保持在这个压强，可以只沿一个轴，也可以三个轴都控制；恒温器则把能量调到 Hugoniot 曲线上。这就是 LAMMPS 中 `fix nphug` 的方法 [(Ravelo et al. 2004)](../reference/references.md#ravelo2004)。

每段模拟得到 Hugoniot 曲线上的一个点，以及它的温度。盒子是均匀压缩的，所以模拟里没有冲击波。想在长晶体中模拟冲击波本身，请用[活塞](walls.md)。

下面的例子从 300 K、零压的铜开始，把它沿 z 压缩到 10–50 GPa，每个压强模拟 20 ps：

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

每段模拟都从同一个晶体开始，并使用同一个参考态，由 `hugoniot` 传入，即 300 K 时晶体的能量和体积，以及零压强。速度的单位是 Å/ps，10 Å/ps 就是 1 km/s：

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

![铜沿 z 的 Hugoniot 曲线：冲击波速度随粒子速度的变化，以及温度随压强的变化](images/hugoniostat.png)

*铜沿 z 压缩时的 Hugoniot 曲线。a：冲击波速度随粒子速度的变化。b：温度随压强的变化。*

**冲击波速度（a）。** 粒子速度从 0.25 升到 1.07 km/s 时，冲击波速度从 4.6 升到 5.4 km/s。在粒子速度为 1 km/s 处，最后两点的连线对应 5.27 km/s。用 1 km/s 的[活塞](walls.md)推动时，波阵面的速度是 5.18 km/s，慢 2 %。

**温度（b）。** 30 GPa 以内，晶体保持弹性。它的剪应力，也就是沿 z 的压强与横向压强之差的一半，增大到 4.5 GPa。40 GPa 时出现层错，按[共近邻分析](../analysis/cna.md)有 700 个 hcp 原子，剪应力弛豫到 2.7 GPa。这时 Hugoniot 曲线上的能量有更多变成了热，温度是 600 K，而不是 450 K。

在每个压强下，到 Hugoniot 曲线的距离平均都小于 1.5 K。

## 参数 { #parameters }

系综 `"nphug"` 使用 [`run` 和 `iterate`](running.md#running) 的下列参数：

| 参数 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `pressure` | float64 | | GPa | 压强，只能是一个值 |
| `barostat` | str | `"iso"` | | 盒子的哪些长度可以变化。`"iso"`、`"aniso"` 和 `"tri"` 时，各轴的压强相同，盒子分别是各轴同比例变化、各轴独立变化、可以任意变化。`"x"`、`"y"` 或 `"z"` 时，盒子只沿这一个轴压缩，这时第一个矢量必须沿 x，第二个必须在 xy 平面内 |
| `hugoniot` | (float64, float64, float64) | `None` | eV, Å³, GPa | 参考态的内能、体积和压强。恒压器只沿一个轴作用时，压强指沿这个轴的压强。`None` 表示用模拟开始时的状态 |
| `thermostat_damping` | float64 | 100 个时间步 | ps | 恒温器的阻尼时间 |
| `barostat_damping` | float64 | 1000 个时间步 | ps | 恒压器的阻尼时间 |

除了通常的列，`thermo` 还记录：

| 列 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `hugoniot` | float64 | K | 到 Hugoniot 曲线的距离：还缺的能量 ½(P + P₀)(V₀ − V) + E₀ − E 除以 N_f k_B，其中 N_f 是自由度的数目 |
| `shock_velocity` | float64 | Å/ps | 到达当前状态的定常冲击波的速度 √((P − P₀)/(ρ₀ε))，其中 ε = 1 − V/V₀，ρ₀ 是参考态的密度。V 不小于 V₀ 或 P 低于 P₀ 时为 0 |
| `particle_velocity` | float64 | Å/ps | 冲击波后面物质的速度，等于 ε 乘以冲击波速度 |

## 怎样起作用 { #how-it-acts }

- **恒压器和恒温器。** 恒压器与 `"nph"` 的相同，压强只有一个值。恒温器是 `"nvt"` 的 Nosé–Hoover 链。每一步开始时，它的目标温度设为当前温度加上到 Hugoniot 曲线的距离，所以压缩盒子时，能量会一直沿着 Hugoniot 曲线变化。恒压器只沿一个轴作用时，P 是沿这个轴的压强，否则是压强张量对角元的平均值。
- **能量。** E 是内能，包括原子的动能，所以通常就是 `total_energy`。使用[设了 `electron_temperature` 的 DFT](../dft/warm-dense-matter.md#with-the-hugoniostat) 时，能量是热电子的自由能，MDAPY 会从中减去 `entropy_term`；力和压强仍然是自由能对应的力和压强。电子一直保持你设定的温度，所以只有原子的平均温度与它相等时，这个状态才在 Hugoniot 曲线上。
- **几段模拟。** 恒温器和恒压器的质量由模拟开始时的温度算出，之后不变。除非传入 `hugoniot`，参考态就是这段模拟开始时的状态。如果要接着上一段模拟继续，请再次传入同样的 `hugoniot`。
- **只沿一个轴压缩。** 盒子的其他长度不变，与平面冲击波一样。晶体是均匀压缩的，没有波阵面，所以从多大的压强开始流动，与盒子大小和模拟时间有关。对上面的铜，这个压强在 30 到 40 GPa 之间。
- **在 LAMMPS 中**，这个系综对应设了 `temp` 和恒压器的 `fix nphug`；传入 `hugoniot` 时，还要加上 `fix_modify ... e0 v0 p0`。得到的模拟与 MDAPY 逐步一致。

## 错误 { #errors }

使用 `"nphug"` 时，`run` 和 `iterate` 在下面几种情况会抛出 `InvalidParameter`：

- 没有设压强，或者给了起止两个值；
- 给了温度，恒温器是 `"langevin"`，或者用了 `Langevin`、[`SwapAtoms`](swap-monte-carlo.md#swaps-in-molecular-dynamics)、[`TwoTemperature`](two-temperature.md) 或 [`Deposit`](deposition.md)；
- 恒压器是 `"xy"`，或者盒子不是各方向都周期；
- 恒压器只沿一个轴作用，而盒子的第一个矢量不沿 x，或第二个不在 xy 平面内；
- 用 [`Hold` 或 `Move`](controls.md) 固定或移动了原子。`movable` 列则可以使用；
- 计算器不能计算维里；
- 开始时原子没有温度，因为恒温器和恒压器的质量要由温度算出；
- `hugoniot` 不是三个有限的数，或者其中的体积不是正数。

把 `hugoniot` 用在 `"nphug"` 和 `"msst"` 以外的系综上，也会抛出该异常。

<!-- translated from 7704816856e2 -->
