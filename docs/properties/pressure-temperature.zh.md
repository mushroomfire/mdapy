# 压强–温度相图

`mdapy.properties.thermodynamics.pressure_temperature_diagram(phases)` 由单一元素各相在各压强下的[自由能](free-energy.md)给出其压强–温度相图：在每个温度下，自由能最低的相是稳定相，稳定相发生改变处即为相界。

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

# 围绕各压强的熔化处取温度，不要超出太多：晶体必须保持晶态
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

![铜的熔化线](images/pressure-temperature.png)

*用 Mishin 等人 EAM 势函数的铜的熔化线，16384 个原子，用同一势函数在 LAMMPS 中计算：0 GPa 时 1326 K，5 GPa 时 1526 K，10 GPa 时 1709 K，20 GPa 时 2040 K，斜率为 43、38、35 和 31 K/GPa。[两相法](melting-point.md)用 16456 个原子在这些压强下给出 1326、1525、1708 和 2035 K。*

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `phases` | mapping | | | 对每个相名给出其自由能，每个压强一个，每个为该压强下运行的 `FreeEnergyResult` |
| `points` | int32 | 1001 |  | 相图的温度点数，从自由能的最低温度到最高温度 |

各压强的温度应选在其相界附近。远高于熔点加热的晶体在扫描中会熔化，[`free_energy`](free-energy.md) 会以警告丢弃这些温度。相界是在每个压强下沿温度找到的，因此在温度上几乎平坦的相界（如两种固体之间）需要间距很小的压强。2048 个原子时一次液体运行的误差约 0.25 meV/atom，这里约 3 K，因此 `repeats` 比长扫描更重要。

## 结果 { #results }

返回一个 `PressureTemperatureDiagram`；数组是只读的。

| 属性或方法 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `phases` | str 的 tuple | | 各相名称 |
| `pressures` | (P,) float64 | GPa | 压强 |
| `temperatures` | (T,) float64 | K | 温度 |
| `stable` | (P, T) int64 |  | 在该处已知的相中自由能最低者在 `phases` 中的索引，无已知相时为 -1 |
| `boundaries` | `PhaseBoundary` 的 tuple | | 平衡中的每对相 |
| `phase_at(pressure, temperature)` | str 或 `None` | | 相图中最接近的压强和温度处的稳定相 |

`PhaseBoundary`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `first`, `second` | str | | 两相，第一个在相界温度以下稳定，第二个在其以上稳定 |
| `pressures` | (B,) float64 | GPa | 压强 |
| `temperatures` | (B,) float64 | K | 各压强下相界的温度 |
| `latent_heat` | (B,) float64 | 每原子 eV | 从第一相到第二相的焓变 |
| `volume` | (B,) float64 | 每原子 Å³ | 从第一相到第二相的体积变化 |
| `slope` | (B,) float64 | K/GPa | 由 Clausius-Clapeyron 关系得到的 $\mathrm{d}T/\mathrm{d}P$ |

## 定义 { #definition }

在每个压强下稳定相具有最低的 Gibbs 自由能 $G(T, P)$，两相在其自由能相等处共存。沿这样的相界

$$
\frac{\mathrm{d}T}{\mathrm{d}P} = \frac{T \Delta V}{\Delta H},
$$

即 Clausius-Clapeyron 关系，$\Delta V$ 和 $\Delta H$ 为从一相到另一相的体积和焓的变化。

`plot.pressure_temperature(result, *, ax=None, labels=True)` 画出相界，并在各相稳定处标出名称。

## 错误 { #errors }

当相少于两个、点数太少、某自由能没有压强，或同一相在同一压强下有两个自由能时，`pressure_temperature_diagram` 抛出 `InvalidParameter`。

!!! quote "请引用"
    自由能引用 [Freitas et al. (2016)](../reference/references.md#freitas2016)。

<!-- translated from 55f258ab8d47 -->
