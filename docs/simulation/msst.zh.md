# 多尺度冲击技术

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md) · [LAMMPS](in-lammps.md)，对应 `fix msst`</p>

如果只想知道冲击波过后材料怎样随时间变化，不想模拟波阵面本身，可以用 `run(..., ensemble="msst")`。它沿一个轴压缩一个小的周期盒子，压缩的方式与给定速度的定常冲击波压缩所经过的物质相同。这就是 LAMMPS 中 `fix msst` 的方法 [(Reed et al. 2003)](../reference/references.md#reed2003)。

盒子沿这个轴的长度按一个运动方程变化，使沿轴的应力落到冲击波速度 $U_s$ 对应的 Rayleigh 线上：

$$
P - P_0 = \rho_0 U_s^2 \left(1 - \frac{V}{V_0}\right),
$$

同时，原子的能量保持在 Hugoniot 曲线上。用 MSST 时，给定冲击波速度，得到压强；用 [Hugoniostat](hugoniostat.md) 时，给定压强，得到冲击波速度。

下面的例子从 300 K、零压的铜开始，沿 z 分别施加 4.62、4.91 和 5.08 km/s 的冲击，各模拟 20 ps：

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

把沿 z 的压强和粒子速度随时间的变化画出来：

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

![三种速度的冲击波后面，铜沿 z 的压强和粒子速度](images/msst.png)

*a：沿 z 的压强随时间的变化。盒子刚开始运动时，压强会冲过头，3 ps 内稳定下来，最后 10 ps 的平均值是 9.7、19.4 和 29.4 GPa。b：粒子速度随时间的变化，最后稳定在 0.24、0.46 和 0.67 km/s。*

温度稳定在 353、398 和 445 K。这三个冲击波速度，就是 [Hugoniostat](hugoniostat.md) 在 10、20 和 30 GPa 下得到的速度。MSST 到达的状态与它相同，压强相差在 3 % 以内。到 Rayleigh 线和到 Hugoniot 曲线的距离，平均分别在 0.01 GPa 和 0.1 K 以内。

## 参数 { #parameters }

系综 `"msst"` 使用 [`run` 和 `iterate`](running.md#running) 的下列参数：

| 参数 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `barostat` | str | | | 冲击沿哪个轴，`"x"`、`"y"` 或 `"z"`。盒子必须各方向都是周期的，第一个矢量沿 x，第二个在 xy 平面内 |
| `shock_velocity` | float64 | | Å/ps | 冲击波速度，不能为负 |
| `msst` | dict | `None` | | 其他设置，可以只设其中几个：`"q"` 是盒子的质量，单位 amu²/Å⁴（默认 10）；`"mu"` 是阻尼盒子运动的人工黏性，单位 amu/(Å ps)（默认 0）；`"tscale"` 是开始时把多大比例的原子动能转给盒子，用来启动压缩（默认 0.01） |
| `hugoniot` | (float64, float64, float64) | `None` | eV, Å³, GPa | 参考态的内能、体积和沿这个轴的压强。`None` 表示用模拟开始时的状态 |

除了通常的列，`thermo` 还记录：

| 列 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `hugoniot` | float64 | K | 到 Hugoniot 曲线的距离，定义与 [Hugoniostat](hugoniostat.md#parameters) 的相同 |
| `rayleigh` | float64 | GPa | 沿这个轴的压强比 Rayleigh 线高多少 |
| `particle_velocity` | float64 | Å/ps | 冲击波后面物质的速度 $U_s (1 - V/V_0)$ |
| `lagrangian_position` | float64 | Å | 盒子在静止物质中的位置，从冲击波到达它的地方算起。它是负数，每 ps 减小 $U_s V/V_0$ |
| `msst_energy` | float64 | eV | 盒子运动的能量加上冲击波做的功。`"mu"` 为 0 时，只要体积一直小于 $V_0$，它与 `total_energy` 之和就守恒，只差积分器的误差 |

## 怎样起作用 { #how-it-acts }

- **积分器。** MSST 用自己的积分器代替通常的积分器。体积、体积的变化率和原子速度的变化，都与 LAMMPS 的 `fix msst` 相同。盒子沿这个轴以中点为中心缩放，原子沿这个轴的速度也随之缩放。盒子的其他长度和倾斜不变。
- **一段模拟的开始。** 除非传入 `hugoniot`，MDAPY 先记下参考态，再把 `"tscale"` 这个比例的动能转成体积的变化率，方向是压缩，温度也下降同样的比例。每段模拟开始时都会这样做。如果要接着上一段模拟继续，请再次传入同样的 `hugoniot`。
- **阻尼。** 不设 `"mu"` 时，盒子会在冲击波后面的状态附近振荡，黏性能让振荡衰减。最后稳定下来的压强、温度和粒子速度与 `"q"` 和 `"mu"` 无关，这两个参数只影响多快到达那里。
- **没有波阵面。** 晶体是均匀压缩的，所以从多大的压强开始流动，与盒子大小和模拟时间有关。
- **在 LAMMPS 中**，这个系综对应设了 `q`、`mu` 和 `tscale` 的 `fix msst`；传入 `hugoniot` 时，还有 `p0`、`v0` 和 `e0`。得到的模拟与 MDAPY 逐步一致。

## 错误 { #errors }

使用 `"msst"` 时，`run` 和 `iterate` 在下面几种情况会抛出 `InvalidParameter`：

- 没有设 `shock_velocity` 或者它是负数，或者 `barostat` 不是一个轴；
- 给了压强、温度或任何控制项；
- 盒子不是各方向都周期，第一个矢量不沿 x，或者第二个不在 xy 平面内；
- 用 `movable` 列固定了原子，或者体系中有参与运动的[磁矩](spin-lattice.md)；
- 计算器不能计算维里；
- `msst` 不是由 `"q"`、`"mu"` 和 `"tscale"` 组成的 dict，`"q"` 不是正数，`"mu"` 是负数，或者 `"tscale"` 不在 0 到 1 之间。

把 `shock_velocity` 或 `msst` 用在其他系综上，也会抛出该异常。

<!-- translated from 72c5a314ba2a -->
