# 自适应时间步长

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md) · [LAMMPS](in-lammps.md)，对应 `fix dt/reset`</p>

`AdaptiveTimestep` 是[分子动力学](running.md)运行的一个[控制项](controls.md)，按最快的原子设定时间步长：任何原子在一步中的移动不超过给定距离。碰撞级联中的原子起初带几百电子伏，在不到一皮秒内减速；起初对它足够短的时间步长会浪费其余部分的运行时间，而适合其余部分的步长又会让它过深地闯入近邻。

300 K 的铜，靠近中心的一个原子沿 [1 3 5] 以 50 eV 射出，在恒定能量下运行 1500 步，一次用最多移动 0.05 Å 的步长，一次用固定的 2 fs 步长：

```python
import numpy as np

from mdapy import units
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import AdaptiveTimestep

copper = EAM.zhou(["Cu"])
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=8)  # 2048 个原子
with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(1000, ensemble="nvt", temperature=300)
    warm = md.system

center = warm.box.matrix.sum(axis=0) / 2
atom = int(np.argmin(np.linalg.norm(warm["positions"] - center, axis=1)))
speed = np.sqrt(2 * 50.0 / (63.546 * units.AMU_A2_PER_PS2_TO_EV))  # Å/ps
velocities = warm["velocities"].copy()
velocities[atom] = speed * np.array([1, 3, 5]) / np.sqrt(35)
knocked = warm.with_columns(velocities=velocities)

runs = {}
for name, controls in (("adaptive", AdaptiveTimestep(0.05)), ("2 fs", None)):
    with MolecularDynamics(knocked, copper, timestep=0.002) as md:
        md.run(1500, ensemble="nve", thermo=10, controls=controls)
        runs[name] = md.thermo
```

`thermo` 的 `time` 是各步时间累加的时间：

```python
from mdapy.visualization import plot

with plot.style():
    fig, (a, b) = plot.figure("double", 60, nrows=1, ncols=2)
    thermo = runs["adaptive"]
    time = thermo["time"].to_numpy()
    steps = np.diff(time) / np.diff(thermo["step"].to_numpy())
    a.plot(time[1:], steps * 1000)
    a.set(xlabel="Time (ps)", ylabel="Time step (fs)", xlim=(0, 0.5), ylim=(0, None))
    for name, thermo in runs.items():
        energy = thermo["total_energy"].to_numpy()
        b.plot(thermo["time"], energy - energy[0], label=name)
    b.set(xlabel="Time (ps)", ylabel="Change of the total energy (eV)")
    b.legend()
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/adaptive-timestep", formats=("png",))
```

![含快原子的铜晶体的时间步长，以及自适应与固定步长下的总能量](images/adaptive-timestep.png)

*a：步长从 0.41 fs 开始（即 123 Å/ps 的原子移动 0.05 Å 所用时间），随其减速而增大，0.13 ps 后达到 2 fs，即 `MolecularDynamics` 的时间步长和最长步长。b：从一开始就用 2 fs 步长时，总能量在第一次碰撞处跳升 0.13 eV，并停留在比起始值高 0.025 eV 处；用自适应步长时保持在 0.02 eV 以内。*

## 参数 { #parameters }

`AdaptiveTimestep(max_distance, *, min_timestep=None, max_timestep=None, every=1)`，通过 `controls` 传给 `run` 或 `iterate`。

| 参数 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `max_distance` | float64 | | Å | 一步中原子的最大移动距离 |
| `min_timestep` | float64 | `None` | ps | 最短时间步长；`None` 表示无下限 |
| `max_timestep` | float64 | `None` | ps | 最长时间步长；`None` 为 `MolecularDynamics` 的时间步长 |
| `every` | int32 | 1 | | 两次设定时间步长之间的步数 |

## 如何起作用 { #how-it-acts }

- 在运行开始时，以及每个步数为 `every` 倍数的步结束时，每个质量为 $m$、速度为 $v$、受力为 $f$ 的原子给出时间步长 $\min(d / |v|, \sqrt{2 d m / |f|})$，$d$ = `max_distance`；若其移动 $v\,\delta t + f\,\delta t^2 / 2m$ 仍大于 $d$，则按比例缩短；取所有原子中最短者，限制在上下界内，即为之后各步的时间步长。
- `thermo` 和帧的 `time` 是各步时间的累加。恒温器、恒压器和 Langevin 热浴的时间步随之变化；它们以 ps 计的阻尼时间不变。下一次运行重新从 `MolecularDynamics` 的时间步长开始。
- 在 LAMMPS 中它是带 `units box` 的 `fix dt/reset`：运行与 MDAPY 逐步一致，但当 Langevin 恒温器或热浴起作用时例外，因为其摩擦和随机力计入 LAMMPS 的力中。在 [GPU](gpu.md) 上时间步长与 CPU 上相同。

## 错误 { #errors }

当 `max_distance`、`min_timestep` 或 `max_timestep` 不为正、`min_timestep` 不小于 `max_timestep`，或 `every` 不是正整数时，`AdaptiveTimestep` 抛出 `InvalidParameter`。没有给出 `max_timestep` 而 `min_timestep` 不小于动力学的时间步长、一次运行中有两个 `AdaptiveTimestep`，以及与 [`Deform`](deformation.md) 或 `Move` 移动原子并用时，`run` 和 `iterate` 抛出该异常。

<!-- translated from 0fabc7348d41 -->
