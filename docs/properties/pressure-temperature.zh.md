# 压强–温度相图

`pressure_temperature_diagram` 说明一种元素在每个压强和温度下哪个相稳定。你需要给出各相在几个压强下的[自由能](free-energy.md)。在每个温度下，自由能最低的相是稳定相；稳定相改变的地方就是相界。

示例是铜从 0 到 20 GPa 的熔化曲线：

<!-- skip-test -->
```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize
from mdapy.properties.thermodynamics import free_energy, pressure_temperature_diagram
from mdapy.visualization import plot

potential = EAM("Cu_mishin1.eam.alloy")
crystal = minimize(
    build_crystal("fcc", 3.615, elements="Cu", repeat=(16, 16, 16)),
    potential,
    cell="full",
    max_stress=1e-4,
).system

# 在各压强的熔点附近取温度，不要超出太多：晶体必须保持晶态
windows = {0.0: (1100, 1600), 5.0: (1400, 1700), 10.0: (1600, 1900), 20.0: (1900, 2250)}
options = dict(switching=100, scan=300, repeats=2)
solid, liquid = [], []
for pressure, (low, high) in windows.items():
    temperatures = np.arange(low, high + 1.0, 25.0)
    solid.append(
        free_energy(crystal, potential, temperatures, pressure=pressure, **options)
    )
    liquid.append(
        free_energy(
            crystal,
            potential,
            temperatures[::-1],
            phase="liquid",
            pressure=pressure,
            equilibration=15,
            **options,
        )
    )

diagram = pressure_temperature_diagram({"fcc": solid, "liquid": liquid})
melting = diagram.boundaries[0]
melting.temperatures, melting.slope  # K，K/GPa
diagram.phase_at(10.0, 1650.0), diagram.phase_at(10.0, 1800.0)  # "fcc"，"liquid"

with plot.style():
    fig, ax = plot.figure("single")
    plot.pressure_temperature(diagram, ax=ax)
    plot.save(fig, "images/pressure-temperature", formats=("png",))
```

![铜的熔化温度随压强的变化，从 0 GPa 时的 1326 K 升到 20 GPa 时的 2040 K](images/pressure-temperature.png)

*使用 Mishin 等人的 EAM 势函数和 16384 个原子得到的铜的熔化曲线。熔点在 0 GPa 时为 1326 K，5 GPa 时为 1526 K，10 GPa 时为 1709 K，20 GPa 时为 2040 K；这些压强处的斜率分别为 43、38、35 和 31 K/GPa。这些自由能用同一势函数在 LAMMPS 中计算。使用 16456 个原子的[两相法](melting-point.md)给出 1326、1525、1708 和 2035 K。*

## 参数 { #parameters }

`pressure_temperature_diagram(phases, *, points=1001)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `phases` | 映射 | | | 每个相的名称，对应它的自由能的列表。每个自由能是一个压强下的 `FreeEnergyResult` |
| `points` | int32 | 1001 |  | 相图有多少个温度，从这些自由能的最低温度到最高温度 |

**温度。** 在每个压强下，请选择相界附近的温度。晶体加热到远高于熔点时会在扫描中熔化，[`free_energy`](free-energy.md) 会略去那些温度并发出警告。每个自由能只在自身的温度范围内使用。只有一个相有自由能的地方，相图就显示该相。要得到相界，它两侧都需要有两个相的自由能。

**压强。** 在每个压强下沿温度寻找相界。有些相界（例如两种固体之间的相界）在所有温度下几乎处于同一压强。对这样的相界，所给的压强必须取得很密。

**精度。** 对 2048 个原子的液体，单次运行的误差约为每原子 0.25 meV，在这里相当于约 3 K。因此，做几次 `repeats` 比延长扫描更有效。

## 结果 { #results }

`pressure_temperature_diagram` 返回 `PressureTemperatureDiagram`。所有数组都只读。

| 属性或方法 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `phases` | str 的元组 | | 各相的名称 |
| `pressures` | (P,) float64 | GPa | 压强 |
| `temperatures` | (T,) float64 | K | 温度 |
| `stable` | (P, T) int64 |  | 稳定相在 `phases` 中的索引，没有已知自由能处为 -1 |
| `boundaries` | `PhaseBoundary` 的元组 | | 每对相之间的相界 |
| `phase_at(pressure, temperature)` | str 或 `None` | | 在相图中最接近的压强和温度下的稳定相，没有已知自由能处为 `None` |

`PhaseBoundary` 有以下属性：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `first`、`second` | str | | 低于相界温度时稳定的相，以及高于相界温度时稳定的相 |
| `pressures` | (B,) float64 | GPa | 压强 |
| `temperatures` | (B,) float64 | K | 每个压强下相界的温度 |
| `latent_heat` | (B,) float64 | eV/原子 | 从第一相到第二相焓的变化 |
| `volume` | (B,) float64 | Å³/原子 | 从第一相到第二相体积的变化 |
| `slope` | (B,) float64 | K/GPa | 相界的斜率 $\mathrm{d}T/\mathrm{d}P$，由 Clausius–Clapeyron 关系得到 |

`plot.pressure_temperature(result, *, ax=None, labels=True)` 绘制相界，并在每个相稳定的地方写上它的名称。

## 错误 { #errors }

以下情况 `pressure_temperature_diagram` 抛出 `InvalidParameter`：

- 相少于两个，或所有相都没有自由能；
- `points` 小于 2；
- 某个自由能没有压强，因为它是在恒定体积下计算的；
- 一个相在同一压强下有两个自由能。

## 定义 { #definition }

在每个压强 $P$ 和温度 $T$ 下，稳定相的 Gibbs 能 $G(T, P)$ 最低。Gibbs 能相等的地方两相共存。这条相界的斜率服从 Clausius–Clapeyron 关系

$$
\frac{\mathrm{d}T}{\mathrm{d}P} = \frac{T \Delta V}{\Delta H},
$$

其中 $\Delta V$ 和 $\Delta H$ 是从一相到另一相体积和焓的变化。

!!! quote "请引用"
    自由能的计算：[Freitas 等 (2016)](../reference/references.md#freitas2016)。

<!-- translated from 199fdb8a0b65 -->
