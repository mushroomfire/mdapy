# 有限温度下的层错

<p class="runs-on" markdown>**运行环境** CPU · [GPU](../simulation/gpu.md)（势函数在 GPU 上时） · [LAMMPS](../simulation/in-lammps.md)</p>

`mdapy.properties.defects.stacking_fault_free_energy(crystal, potential, direction,
temperatures)` 给出各温度下层错单位面积的自由能：有层错与无层错晶体[自由能](free-energy.md)之差，两者在同一个盒子中，尺寸为该温度和压强下晶体的尺寸。静止时的能量由 [`stacking_fault_energy`](defect-energies.md) 计算。

<!-- skip-test -->
```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import LAMMPS
from mdapy.simulation import minimize
from mdapy.properties.defects import stacking_fault_free_energy

potential = LAMMPS(
    "pair_style eam/alloy\npair_coeff * * Cu_mishin1.eam.alloy Cu", elements=["Cu"]
)
a = 3.615
layers = minimize(
    build_crystal(
        "fcc",
        a,
        elements="Cu",
        orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
        repeat=(6, 10, 4),
    ),
    potential,
    cell="axes",  # 无论势函数的舍入如何，都保持该面垂直于 z
    max_stress=1e-3,
).system

result = stacking_fault_free_energy(
    layers,
    potential,
    [a * np.sqrt(6) / 6, 0, 0],  # 1/6 [11-2]
    [230, 460, 690, 920, 1150],
    repeats=8,
)
result.energy, result.error  # J/m²
```

作为对比，计算同一差值的简谐部分：用完美晶胞和含层错晶胞（各含 24 层 (111) 面）的[声子](phonons.md)描述经典原子，每个晶胞取该温度下晶体的每原子体积。经典原子的振动自由能是 $k_BT\sum\ln(h\nu/k_BT)$，对频率为 $\nu$ 的各模式求和，$h$ 为 Planck 常数、$k_B$ 为 Boltzmann 常数、$T$ 为温度，因此原子数相同的两个晶胞之差是 $k_BT$ 乘以它们 $\ln\nu$ 之和的差，这里在避开 Γ 的波矢网格上取平均。0 K 时只剩静态部分，即静止的层错：

<!-- skip-test -->
```python
from mdapy import units
from mdapy.build import slip
from mdapy.properties.phonons import phonons

grid = (np.arange(10) + 0.5) / 10
mesh = [[x, y, z] for x in grid for y in grid for z in (0.25, 0.75)]
harmonic = []
for temperature, volume in zip([0, *result.temperatures], [a**3 / 4, *result.volume]):
    side = (4 * volume) ** (1 / 3)  # 该温度下的晶格常数
    perfect = build_crystal(
        "fcc",
        side,
        elements="Cu",
        orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
        repeat=(1, 1, 8),
    )
    faulted = slip(perfect, [side * np.sqrt(6) / 6, 0, 0])  # 盒子随之倾斜
    energy, logs = [], []
    for cell in (perfect, faulted):
        cell = minimize(cell, potential, max_force=1e-5).system
        frequencies = phonons(cell, potential, supercell=(4, 7, 1)).frequencies(mesh)
        energy.append(potential.compute(cell).energy)
        logs.append(np.log(frequencies).sum(axis=1).mean())
    kt = units.BOLTZMANN * temperature
    area = perfect.box.matrix[0, 0] * perfect.box.matrix[1, 1]
    difference = energy[1] - energy[0] + kt * (logs[1] - logs[0])
    harmonic.append(difference / area * units.EV_PER_A2_TO_J_PER_M2)
```

层错能随温度降低：

<!-- skip-test -->
```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    every = [0, *result.temperatures]
    ax.plot(every, 1e3 * np.array(harmonic), "--", color="0.6", label="harmonic")
    ax.plot(0, 1e3 * harmonic[0], "s", color="0.25", label="at rest")
    ax.errorbar(
        result.temperatures,
        1e3 * result.energy,
        1e3 * result.error,
        fmt="o",
        capsize=2,
        label="free energy",
    )
    ax.axhline(0.0, color="0.75", lw=0.5, zorder=0)
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel(r"Stacking fault energy (mJ/m$^2$)")
    ax.legend()
    plot.save(fig, "images/stacking-fault-temperature", formats=("png",))
```

![铜的层错能随温度的变化](images/stacking-fault-temperature.png)

*用 Mishin 等人 EAM 势函数的铜，1440 个原子，层错面 684 Å²，静止时 44 mJ/m²。约 500 K 以下自由能跟随简谐部分；以上下降得更慢：1150 K 时为 23 mJ/m²，而简谐部分为 -5 mJ/m²。简谐部分忽略了非简谐振动，而自由能的切换过程包含它。*

面越宽误差越小：全部原子自由能的误差随原子数的平方根增长，层错自由能随面积增长。误差在接近熔点时也增大：192 个原子的这种铜在 1250 K 给出 ±33 mJ/m²，1040 K 时为 ±7 mJ/m²：请查看 `error` 和 `dissipation`。运行中晶体必须保持其层错：滑移矢量若不通向能量的任何极小值（例如在没有稳定层错的势函数中的分位错），会滑回去，给出低于静止能量的结果。

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `crystal` | `System` | | | 弛豫过的晶体，带 `element` 列，每个方向都周期，层错面垂直于 `axis` 的笛卡尔轴，如 z 沿 [111] 的 fcc |
| `potential` | `Calculator` | | | 相互作用：任何计算能量、力和维里的计算器，CPU 或 GPU 上均可；动力学在 MDAPY 中运行，[LAMMPS 计算器](../simulation/potentials/lammps.md)则在 LAMMPS 中运行 |
| `direction` | (3,) float64 | | Å | (3,) 面内滑移矢量，如 a/6 [11-2] |
| `temperatures` | float64 或 (T,) float64 | | K | 温度 |
| `height` | float64 | 最接近中部的两层之间 | | 层错位置，为沿 `axis` 盒子矢量的分数坐标 |
| `axis` | int32 或 str | `z` | | 垂直于层错的笛卡尔轴 |
| `pressure` | float64 | 0 | GPa | 压强 |
| `timestep` | float64 | 0.001 | ps | 时间步长 |
| `equilibration` | float64 | 10 | ps | 每次平衡的时间 |
| `switching` | float64 | 50 | ps | 晶体与弹簧之间每次切换的时间 |
| `repeats` | int32 | 4 | | 每个温度下每个晶体独立自由能计算的次数 |
| `max_force` | float64 | 1e-4 | eV/Å | 在每种盒子尺寸下层错弛豫的收敛判据 |
| `max_steps` | int32 | 10000 | | 每次弛豫的最大步数 |
| `seed` | int32 | 1 | | 随机数种子 |
| `progress` | callable | `None` | | 以 `progress(done, total)`（已运行步数）调用 |
| `cancel` | `CancelToken` | `None` | | 停止计算，计算抛出 `Cancelled` |

## 结果 { #results }

返回一个 `FaultFreeEnergyResult`；数组是只读的。

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `temperatures` | (T,) float64 | K | 温度 |
| `energy` | (T,) float64 | J/m² | 层错单位面积的自由能 |
| `error` | (T,) float64 | J/m² | 由多次重复得到的标准误差；只重复一次时为零 |
| `area` | float64 | Å² | 第一个温度下的层错面积 |
| `volume` | (T,) float64 | Å³ | 晶体的每原子体积 |
| `dissipation` | (T,) float64 | eV | 每原子去程与回程做功之差的一半，取各次运行中的最大值 |

## 定义 { #definition }

$$
\gamma(T) = \frac{F_\mathrm{fault}(T) - F_\mathrm{crystal}(T)}{A},
$$

是温度 $T$ 下层错单位面积的自由能，$A$ 为盒子中层错面积，两个自由能都是固体的 [`free_energy`](free-energy.md) 所给，原子相同、盒子相同（除层错使其倾斜的那个盒子矢量外）。原子是经典的，同分子动力学。用两个晶胞的声子，这一差值的[简谐部分](phonons.md)计算更便宜且无噪声，但温度越高越差。

## 错误 { #errors }

选项无效、层错面不垂直于该轴、盒子不是每个方向都周期、`potential` 不是计算器，或动力学失败时，`stacking_fault_free_energy` 抛出 `InvalidParameter`；晶体没有 `element` 列时抛出 `MissingProperty`；被中止时抛出 `Cancelled`。

!!! quote "请引用"
    自由能方法引用 [Frenkel and Ladd (1984)](../reference/references.md#frenkel1984) 和 [Freitas et al. (2016)](../reference/references.md#freitas2016)；高温下的层错另见 [Zhang et al. (2018)](../reference/references.md#zhang2018)。

<!-- translated from c07c67fe96f2 -->
