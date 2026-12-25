# 多尺度冲击技术

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md) · [LAMMPS](in-lammps.md)，对应 `fix msst`</p>

`run(..., ensemble="msst")` 沿一个轴压缩周期盒子，如同给定速度的定常冲击波压缩它经过的物质，同 LAMMPS 的 `fix msst` [(Reed et al. 2003)](../reference/references.md#reed2003)：盒子沿该轴的长度服从一个运动方程，把沿该轴的应力驱向冲击波速度 $U_s$ 的 Rayleigh 线，

$$
P - P_0 = \rho_0 U_s^2 \left(1 - \frac{V}{V_0}\right),
$$

而原子保持 Hugoniot 曲线的能量。因此小盒子在时间上跟随冲击波前沿后方的物质，而没有前沿：[Hugoniostat](hugoniostat.md) 取压强给出冲击波速度，MSST 则取冲击波速度给出压强。

300 K、无压强的铜沿 z 以 4.62、4.91 和 5.08 km/s 冲击 20 ps：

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

runs = {}
for speed in (46.2, 49.1, 50.8):  # Å/ps
    with MolecularDynamics(warm, copper, timestep=0.001) as md:
        md.run(
            20000,
            ensemble="msst",
            barostat="z",
            shock_velocity=speed,
            msst={"mu": 1.0},
        )
        runs[speed] = md.thermo
```

<!-- skip-test -->
```python
import numpy as np

from mdapy.visualization import plot

with plot.style():
    fig, (a, b) = plot.figure("double", 60, nrows=1, ncols=2)
    for speed, thermo in runs.items():
        pressure = -np.stack(thermo["stress"].to_numpy())[:, 2]
        a.plot(thermo["time"], pressure, label=f"{speed / 10:.2f} km/s")
        b.plot(thermo["time"], thermo["particle_velocity"] / 10)
    a.set(xlabel="Time (ps)", ylabel="Pressure along z (GPa)")
    a.legend()
    b.set(xlabel="Time (ps)", ylabel="Particle velocity (km/s)")
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/msst", formats=("png",))
```

![铜在三种速度冲击波后的沿 z 压强和粒子速度](images/msst.png)

*a：盒子开始运动时沿 z 的压强过冲，3 ps 内稳定下来，最后 10 ps 上分别为 9.7、19.4 和 29.4 GPa。b：粒子速度稳定在 0.24、0.46 和 0.67 km/s，温度为 353、398 和 445 K。这些就是 [Hugoniostat](hugoniostat.md) 在 10、20 和 30 GPa 下得到的状态，其冲击波速度与这三个值相差在 2 % 以内。到 Rayleigh 线和到 Hugoniot 曲线的距离平均分别在 0.01 GPa 和 0.1 K 以内。*

## 参数 { #parameters }

[`run` 和 `iterate`](running.md#running) 的系综 `"msst"`，使用它们的下列参数：

| 参数 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `barostat` | str | | | 冲击波的轴 `"x"`、`"y"` 或 `"z"`，盒子在每个方向周期，第一个矢量沿 x、第二个在 xy 平面内 |
| `shock_velocity` | float64 | | Å/ps | 冲击波速度，不能为负 |
| `msst` | dict | `None` | | 其设置，可含任意项：`"q"`，盒子的质量，单位 amu²/Å⁴（默认 10）；`"mu"`，阻尼盒子运动的人工粘性，单位 amu/(Å ps)（默认 0）；`"tscale"`，开始时分给压缩、用以启动它的原子动能份额（默认 0.01） |
| `hugoniot` | (float64, float64, float64) | `None` | eV, Å³, GPa | 参考态：其内能、体积和沿该轴的压强；`None` 为运行开始时的状态 |

除常规列外，`thermo` 还记录：

| 列 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `hugoniot` | float64 | K | 状态离 Hugoniot 曲线多远，同 [Hugoniostat](hugoniostat.md#parameters) |
| `rayleigh` | float64 | GPa | 沿该轴的压强高出 Rayleigh 线多少 |
| `particle_velocity` | float64 | Å/ps | 冲击波后物质的速度 $U_s (1 - V/V_0)$ |
| `lagrangian_position` | float64 | Å | 盒子在静止物质中相对于冲击波到达处的位置：为负，每 ps 下降 $U_s V/V_0$ |
| `msst_energy` | float64 | eV | 盒子运动和冲击波做功的能量；`"mu"` 为 0 时它与 `total_energy` 之和守恒，误差为积分器的误差 |

## 如何起作用 { #how-it-acts }

- MSST 取代积分器：体积、其变化率和原子速度像 LAMMPS 的 `fix msst` 那样运动，盒子沿该轴关于其中部缩放，沿该轴的速度随之缩放。盒子的其他长度和倾斜量保持不变。
- 开始时取参考态（除非由 `hugoniot` 给出），并把 `"tscale"` 份额的动能转入体积变化率（朝压缩方向）；温度相应下降。每次运行重新开始：接续另一次运行的运行需要相同的 `hugoniot`。
- 没有 `"mu"` 时盒子围绕冲击波后的状态振荡；粘性使它在那里衰减下来。最终稳定的压强、温度和粒子速度不取决于 `"q"` 和 `"mu"`，二者只影响到达该状态的快慢。
- 晶体被均匀压缩，没有冲击波前沿；它何处开始流动取决于盒子大小和运行长度。
- 在 LAMMPS 中它是带 `q`、`mu` 和 `tscale`，以及（给 `hugoniot` 时）`p0`、`v0` 和 `e0` 的 `fix msst`；运行与 MDAPY 逐步一致。在 [GPU](gpu.md) 上与 CPU 上运行相同。

## 错误 { #errors }

对下列情况，`run` 和 `iterate` 抛出 `InvalidParameter`：`"msst"` 没有 `shock_velocity` 或其为负，`barostat` 中没有轴，给了压强、温度或控制项，盒子不在每个方向周期或不是 LAMMPS 形式，原子被 `movable` 列固定，计算器没有维里，`msst` 不是由 `"q"`、`"mu"` 和 `"tscale"` 组成且 `"q"` 为正、`"mu"` 非负、`"tscale"` 在 0 到 1 内的 dict，以及把 `shock_velocity` 或 `msst` 给了其他系综。

<!-- translated from 1306b67cc51b -->
