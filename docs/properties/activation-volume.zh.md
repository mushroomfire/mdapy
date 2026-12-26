# 激活体积

`mdapy.properties.defects.activation_volume(initial, saddle, calculator)` 给出应力如何改变热激活事件（如空位跳跃）的势垒：从初态到鞍点的[弹性偶极子](elastic-dipole.md)变化，给出弹性常数时还有激活体积张量。

```python
import numpy as np

import mdapy
from mdapy.build import add_vacancies, build_crystal
from mdapy.calculators import EAM
from mdapy.properties.defects import activation_volume
from mdapy.properties.elastic import elastic_constants
from mdapy.simulation import minimize, neb

tungsten = EAM.zhou(["W"])
unit = minimize(
    build_crystal("bcc", 3.165, elements="W"), tungsten, cell="full", max_stress=1e-6
).system
elastic = elastic_constants(unit, tungsten)
a = unit.box.matrix[0, 0]
crystal = build_crystal("bcc", a, elements="W", repeat=(4, 4, 4))


def jump(crystal):
    """The band of a vacancy at atom 0 jumping to its neighbor along [111]."""
    positions = crystal["positions"]
    neighbor = np.argmin(np.linalg.norm(positions - positions[0] - a / 2, axis=1))
    jumped = positions.copy()
    jumped[neighbor] = positions[0]
    first = add_vacancies(crystal, atoms=[0])
    second = add_vacancies(crystal.with_columns(positions=jumped), atoms=[0])
    first = minimize(first, tungsten, max_force=1e-6).system
    second = minimize(second, tungsten, max_force=1e-6).system
    return neb(first, second, tungsten, images=5, max_force=1e-4)


band = jump(crystal)
result = activation_volume(
    band.images[0], band.images[band.highest], tungsten, elastic=elastic
)
result.barrier  # eV，1.91
result.dipole  # eV，对角元 0.15，非对角元 -2.77
np.trace(result.volume)  # Å³，0.08，激活体积
```

应力 σ 使势垒降低 $\sigma_{ij}\,\Delta V_{ij}$：在 xy 平面的剪应力下，在受该应力应变的盒子中重新求得的弹性带的势垒沿激活体积给出的直线变化：

```python
from mdapy import units
from mdapy.visualization import plot

stresses = np.linspace(-1.0, 1.0, 5)  # GPa，sigma_xy
changes = []
for sigma in stresses:
    strain = np.linalg.solve(elastic.constants, [0, 0, 0, 0, 0, sigma])
    deformation = np.eye(3) + 0.5 * strain[5] * np.array(
        [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
    )
    strained = crystal.with_box(mdapy.Box(crystal.box.matrix @ deformation))
    strained = strained.with_columns(positions=crystal["positions"] @ deformation)
    changes.append(jump(strained).barrier - result.barrier)

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(stresses, changes, "o", label="bands in strained boxes")
    line = -2 * stresses * result.volume[0, 1] / units.EV_PER_A3_TO_GPA
    ax.plot(stresses, line, label=r"$-2\sigma_{xy}\,\Delta V_{xy}$")
    ax.set_xlabel(r"shear stress $\sigma_{xy}$ (GPa)")
    ax.set_ylabel("change of the barrier (eV)")
    ax.legend()
    plot.save(fig, "images/activation-volume", formats=("png",))
```

![应力下空位跳跃的势垒](images/activation-volume.png)

*钨中空位沿 [111] 跳跃的势垒在剪应力 σ_xy 下的变化（来自在受它应变的盒子中重新求得的弹性带），以及激活体积给出的直线 −2σ_xy ΔV_xy，其中 ΔV_xy = −1.38 Å³。该直线是零应力处的斜率；在 1 GPa 时势垒偏离它百分之几，即应力的下一阶项。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `initial` | `System` | | 初态，能量极小值，周期性 |
| `saddle` | `System` | | 鞍点，同样的原子、同样的盒子，例如带爬坡像点的 [`neb`](../simulation/neb.md) 中能量最高的像点 |
| `calculator` | `Calculator` | | 计算能量和维里 |
| `elastic` | `ElasticResult` 或 (6, 6) float64 | `None` | 晶体的弹性常数（GPa，Voigt 顺序），即 [`elastic_constants`](elastic-constants.md) 所给，用于求激活体积张量 |

两个状态按原样使用，盒子也保持原样：应先弛豫初态并找到鞍点，晶胞要大到使事件远离其镜像。

## 结果 { #results }

`activation_volume` 返回一个 `ActivationVolumeResult`。

| 属性 | 类型 | 含义 |
|---|---|---|
| `barrier` | float64 | 鞍点能量减初态能量，eV |
| `dipole` | (3, 3) float64 | 鞍点的弹性偶极子减初态的，eV；盒子的应变 ε 使势垒降低 $\Delta P_{ij}\varepsilon_{ij}$ |
| `volume` | (3, 3) float64 或 `None` | 给 `elastic` 时为激活体积张量（Å³）；应力 σ 使势垒降低 $\sigma_{ij}\Delta V_{ij}$；其迹为激活体积 |

## 错误 { #errors }

当某个状态不是在每个方向都周期、两个状态的原子数、元素或盒子不同、计算器不计算能量和维里，或弹性常数不是 (6, 6) 或不可逆时，`activation_volume` 抛出 `InvalidParameter`。

## 定义 { #definition }

构型在其盒子的均匀应变 ε 下能量改变 $-P_{ij}\varepsilon_{ij}$，P 为其弹性偶极子，因此事件势垒改变

$$
\Delta E^*(\varepsilon) - \Delta E^*(0) = -\Delta P_{ij}\,\varepsilon_{ij},
\qquad \Delta P = P^\text{saddle} - P^\text{initial},
$$

在应力 σ 下，记柔度为 S，则

$$
\Delta V_{ij} = S_{ijkl}\,\Delta P_{kl} = -\frac{\partial \Delta G^*}{\partial \sigma_{ij}},
$$

即激活体积张量（[Varvenne and Clouet 2017](../reference/references.md#varvenne2017)）。两个状态处于同一盒子中，因此完美晶体的应力在 ΔP 中消去。

!!! quote "请引用"
    [Varvenne and Clouet (2017)](../reference/references.md#varvenne2017)。

<!-- translated from 2456122f8a6f -->
