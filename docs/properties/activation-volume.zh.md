# 激活体积

应力可以使空位跳跃或其他热激活事件变得更容易或更难。`activation_volume` 给出这种影响的大小。它由事件的初态和鞍点计算[弹性偶极子](elastic-dipole.md)在此过程中的变化；如果有弹性常数，还给出激活体积张量。

下面的示例计算钨中空位跳跃的激活体积：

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

应力 σ 使势垒降低 $\sigma_{ij}\,\Delta V_{ij}$。为了检验这一点，下面的代码用 xy 面内的切应力使盒子产生应变，重新求弹性带，再把势垒与预测值比较：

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

*钨中空位沿 [111] 跳跃的势垒随切应力 σ_xy 的变化。各点来自在有应变的盒子中重新求得的弹性带。直线是预测值 −2σ_xy ΔV_xy，其中 ΔV_xy = −1.38 Å³。应力很小时预测是精确的；在 1 GPa 时，势垒与它相差百分之几。*

## 参数 { #parameters }

`activation_volume(initial, saddle, calculator, *, elastic=None)`

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `initial` | `System` | | 初态，能量极小值处的构型，盒子为周期盒子 |
| `saddle` | `System` | | 鞍点，原子和盒子与初态相同，例如带爬坡像点的 [`neb`](../simulation/neb.md) 中能量最高的像点 |
| `calculator` | `Calculator` | | 计算能量和维里 |
| `elastic` | `ElasticResult` 或 (6, 6) float64 | `None` | 晶体的弹性常数，单位 GPa，按 Voigt 顺序，来自 [`elastic_constants`](elastic-constants.md)。计算激活体积张量时需要 |

这个函数不做任何弛豫。请先弛豫初态并求出鞍点，所用晶胞要足够大，使事件感受不到自己的周期镜像。

## 结果 { #results }

`activation_volume` 返回 `ActivationVolumeResult`。

| 属性 | 类型 | 含义 |
|---|---|---|
| `barrier` | float64 | 鞍点能量减去初态能量，单位 eV |
| `dipole` | (3, 3) float64 | 鞍点的弹性偶极子减去初态的弹性偶极子，单位 eV。盒子的应变 ε 使势垒降低 $\Delta P_{ij}\varepsilon_{ij}$ |
| `volume` | (3, 3) float64 或 `None` | 激活体积张量，单位 Å³，在给出 `elastic` 时计算。应力 σ 使势垒降低 $\sigma_{ij}\Delta V_{ij}$。它的迹就是激活体积 |

## 错误 { #errors }

以下情况 `activation_volume` 抛出 `InvalidParameter`：

- 其中一个状态不是各方向都周期；
- 两个状态的原子数、各原子的元素或盒子不同；
- 计算器不能计算能量和维里；
- 弹性常数的形状不是 (6, 6)，或不可逆。

## 定义 { #definition }

如果盒子受到均匀应变 ε，一个构型的能量变化 $-P_{ij}\varepsilon_{ij}$，其中 P 是该构型的弹性偶极子。因此，事件的势垒变化为

$$
\Delta E^*(\varepsilon) - \Delta E^*(0) = -\Delta P_{ij}\,\varepsilon_{ij},
\qquad \Delta P = P^\text{saddle} - P^\text{initial}.
$$

在应力 σ 下，设柔度为 S，相应的量是激活体积张量（[Varvenne 和 Clouet 2017](../reference/references.md#varvenne2017)）

$$
\Delta V_{ij} = S_{ijkl}\,\Delta P_{kl} = -\frac{\partial \Delta G^*}{\partial \sigma_{ij}}.
$$

两个状态在同一个盒子中，因此完美晶体的应力在 ΔP 中抵消。

!!! quote "请引用"
    [Varvenne 和 Clouet (2017)](../reference/references.md#varvenne2017)。

<!-- translated from 8c965c24bd0d -->
