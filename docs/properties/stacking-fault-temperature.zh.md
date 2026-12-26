# 有限温度下的层错

<p class="runs-on" markdown>**运行环境** CPU · [GPU](../simulation/gpu.md)（势函数在 GPU 上时） · [LAMMPS](../simulation/in-lammps.md)</p>

层错能决定位错的两个不全位错分开多远，而且随温度变化。`stacking_fault_free_energy` 计算给定的每个温度下层错的单位面积自由能。它是含层错的晶体与不含层错的晶体的[自由能](free-energy.md)之差，两者的盒子都取晶体在该温度和压强下的尺寸。对于 0 K 的能量，用 [`stacking_fault_energy`](defect-energies.md) 就够了，而且快得多。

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

## 与简谐部分比较 { #compared-with-the-harmonic-part }

代价更低的估计只用完美晶胞和含层错晶胞的[声子](phonons.md)。下一个示例对同样的铜做这种估计，晶胞有 24 个 (111) 原子层，每个原子的体积取晶体在各温度下的值。

对经典原子，振动自由能为对所有模式求和的 $k_BT\sum\ln(h\nu/k_BT)$，其中 $\nu$ 是模式的频率，$h$ 是 Planck 常数，$k_B$ 是 Boltzmann 常数，$T$ 是温度。对原子数相同的两个晶胞，自由能之差等于 $k_BT$ 乘以两者 $\ln\nu$ 之和的差。求和对不含 Γ 的波矢网格取平均。在 0 K 时只剩下层错的静态能量。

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

下面的代码绘制两者随温度的变化：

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

*铜中层错的自由能随温度的变化，来自分子动力学（点）和声子（虚线），使用 Mishin 等人的 EAM 势函数，1440 个原子，层错面积为 684 Å²。静止时能量为 44 mJ/m²。约 500 K 以下两者一致。温度更高时，自由能比简谐部分下降得慢，1150 K 时两者分别为 23 和 −5 mJ/m²。简谐部分不包含非谐振动。*

## 怎样得到可靠的结果 { #a-reliable-result }

- **层错面要大。** 自由能的误差与原子数的平方根成正比，而层错的自由能与其面积成正比，因此面越大，相对误差越小。
- **检查 `error` 和 `dissipation`**，尤其是在误差变大的熔点附近。这种铜的晶体只有 192 个原子时，1040 K 的误差为 ±7 mJ/m²，1250 K 的误差为 ±33 mJ/m²。
- **层错必须稳定。** 如果滑移矢量没有到达能量极小值，晶体会在运行中滑回原处，结果就低于静止时的能量。如果势函数没有稳定的层错，不全位错的滑移就会出现这种情况。

## 参数 { #parameters }

`stacking_fault_free_energy(crystal, potential, direction, temperatures, *, ...)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `crystal` | `System` | | | 弛豫后的晶体，各方向都周期，带有 `element` 列。层错面必须垂直于笛卡尔轴 `axis`，例如 z 沿 [111] 的 fcc |
| `potential` | `Calculator` | | | 相互作用：任意能给出能量、力和维里的计算器。动力学在 MDAPY 中运行；用 [LAMMPS 计算器](../simulation/potentials/lammps.md)时在 LAMMPS 中运行 |
| `direction` | (3,) float64 | | Å | 面内的滑移矢量，例如 a/6 [11-2] |
| `temperatures` | float64 或 (T,) float64 | | K | 温度，大于 0 |
| `height` | float64 | 最靠近中间的两个原子层之间 | | 层错的高度，用沿 `axis` 的盒子矢量的分数坐标表示 |
| `axis` | int32 或 str | `z` | | 垂直于层错面的笛卡尔轴 |
| `pressure` | float64 | 0 | GPa | 压强 |
| `timestep` | float64 | 0.001 | ps | 时间步长 |
| `equilibration` | float64 | 10 | ps | 每次平衡的时间 |
| `switching` | float64 | 50 | ps | 把晶体变为由弹簧束缚的原子所用的时间，变回来也用这么长时间 |
| `repeats` | int32 | 4 | | 每个温度下每个晶体独立计算多少次自由能 |
| `max_force` | float64 | 1e-4 | eV/Å | 在每个盒子尺寸下弛豫层错后剩余的最大力 |
| `max_steps` | int32 | 10000 | | 每次弛豫的最大步数 |
| `seed` | int32 | 1 | | 随机数种子 |
| `progress` | callable | `None` | | 以 `progress(done, total)` 的形式调用的函数，参数是步数 |
| `cancel` | `CancelToken` | `None` | | 停止计算，并抛出 `Cancelled` |

## 结果 { #results }

函数返回 `FaultFreeEnergyResult`，其中的数组只读。

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `temperatures` | (T,) float64 | K | 温度 |
| `energy` | (T,) float64 | J/m² | 层错的单位面积自由能 |
| `error` | (T,) float64 | J/m² | 由重复计算得到的标准误差；只算一次时为零 |
| `area` | float64 | Å² | 第一个温度下层错的面积 |
| `volume` | (T,) float64 | Å³ | 晶体中每个原子的体积 |
| `dissipation` | (T,) float64 | eV | 切换过程的功与返回过程的功之差的一半，按每个原子计；取各次运行中的最大值。如果切换得足够慢，它接近零 |

## 定义 { #definition }

温度 $T$ 下层错的单位面积自由能为

$$
\gamma(T) = \frac{F_\mathrm{fault}(T) - F_\mathrm{crystal}(T)}{A},
$$

其中 $A$ 是盒子中层错的面积。两个自由能都按 [`free_energy`](free-energy.md) 对固体的方法计算，对应相同的原子和相同的盒子，只是层错使其中一个盒子矢量倾斜。与所有分子动力学一样，原子是经典的。

## 错误 { #errors }

`stacking_fault_free_energy` 抛出

- `InvalidParameter`：选项无效、层错面不垂直于 `axis`、盒子不是各方向都周期、`potential` 不是计算器、弛豫不收敛，或动力学失败；
- `MissingProperty`：晶体没有 `element` 列；
- `Cancelled`：用 `cancel` 取消了计算。

!!! quote "请引用"
    自由能：[Frenkel 和 Ladd (1984)](../reference/references.md#frenkel1984) 以及 [Freitas 等 (2016)](../reference/references.md#freitas2016)；关于高温下的层错，另见 [Zhang 等 (2018)](../reference/references.md#zhang2018)。

<!-- translated from 221a08f2acaf -->
