# 自适应时间步长

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md) · [LAMMPS](in-lammps.md)，对应 `fix dt/reset`</p>

级联碰撞中的原子，开始时有几百电子伏的能量，不到一皮秒就慢了下来。如果时间步长一直短到适合开始阶段，后面的模拟就会浪费时间；如果按后面的阶段来选，原子开始时又会在一步中闯进近邻太深。

`AdaptiveTimestep` 解决的就是这个问题。它是[分子动力学](running.md)的[控制项](controls.md)，按最快的原子设定时间步长，使任何原子在一步中移动的距离都不超过给定值。

下面的例子让 300 K 的铜晶体中靠近中心的一个原子沿 [1 3 5] 获得 50 eV，然后在 NVE 系综中模拟 1500 步。一次用自适应时间步长，每步最多移动 0.05 Å；另一次用固定的时间步长 2 fs：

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

`thermo` 的 `time` 列是各步时间步长的累加，所以相邻两行相减就能得到时间步长：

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

![有一个快原子的铜晶体：时间步长，以及用自适应和固定时间步长时的总能量](images/adaptive-timestep.png)

*a：自适应时间步长随时间的变化。它从 0.41 fs 开始，这正是原子以 123 Å/ps 移动 0.05 Å 所用的时间，之后随原子减速而增大，0.13 ps 后达到 2 fs，也就是 `MolecularDynamics` 的时间步长，这是上限。b：总能量的变化。固定用 2 fs 时，总能量在第一次碰撞时跳了 0.13 eV，之后停在比开始时高 0.025 eV 的地方；用自适应时间步长时，变化始终在 0.02 eV 以内。*

## 参数 { #parameters }

`AdaptiveTimestep(max_distance, *, min_timestep=None, max_timestep=None, every=1)` 通过 `controls` 传给 `run` 或 `iterate`。

| 参数 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `max_distance` | float64 | | Å | 原子在一步中最多移动多远 |
| `min_timestep` | float64 | `None` | ps | 最短的时间步长，`None` 表示没有下限 |
| `max_timestep` | float64 | `None` | ps | 最长的时间步长，`None` 表示用 `MolecularDynamics` 的时间步长 |
| `every` | int32 | 1 | | 每隔多少步重新设定时间步长 |

## 怎样起作用 { #how-it-acts }

- **时间步长。** MDAPY 在模拟开始时设定它，之后每当步数是 `every` 的倍数，就在这一步结束时重新设定。对质量为 $m$、速度为 $v$、受力为 $f$ 的每个原子，先算出 $\min(d / |v|, \sqrt{2 d m / |f|})$，其中 $d$ 是 `max_distance`。如果位移 $v\,\delta t + f\,\delta t^2 / 2m$ 仍然大于 $d$，就按比例缩短。所有原子中最短的那个值，限制在上下限以内，就是后面各步的时间步长。
- **下限。** 如果 `min_timestep` 比 `max_distance` 允许的时间步长还长，就用 `min_timestep`，这时最快的原子会移动得比 `max_distance` 更远。这个下限必须小于最长的时间步长，也就是 `max_timestep`；没有设这个上限时，就是 `MolecularDynamics` 的时间步长。
- **时间和热浴。** `thermo` 和各帧里的 `time` 是各步时间步长的累加。恒温器、恒压器和 Langevin 热浴都使用当前的时间步长，它们以 ps 为单位的阻尼时间不变。下一段模拟重新从 `MolecularDynamics` 的时间步长开始。
- **在 LAMMPS 中**，这个控制项对应设了 `units box` 的 `fix dt/reset`。得到的模拟与 MDAPY 逐步一致，只有使用 Langevin 恒温器或热浴时例外，因为 LAMMPS 把摩擦力和随机力也算进原子受的力。
- **在 [GPU](gpu.md) 上**，时间步长与 CPU 上的相同。

## 错误 { #errors }

如果 `max_distance`、`min_timestep` 或 `max_timestep` 不是正数，`min_timestep` 不小于 `max_timestep`，或者 `every` 不是正整数，`AdaptiveTimestep` 会抛出 `InvalidParameter`。没有给出 `max_timestep` 时，如果 `min_timestep` 不小于动力学的时间步长，`run` 和 `iterate` 也会抛出它。

`run` 和 `iterate` 在下面几种情况会抛出该异常，在 MDAPY 和 LAMMPS 中都是如此：

- `max_timestep` 为 `None`，而 `min_timestep` 不小于 `MolecularDynamics` 的时间步长；
- 一段模拟用了两个 `AdaptiveTimestep`，或者把它与 [`Deform`](deformation.md)、移动的[`Wall`](walls.md)、移动的[`Indenter`](indentation.md) 或用 `Move` 移动的原子一起使用。

<!-- translated from 597e64f72c20 -->
