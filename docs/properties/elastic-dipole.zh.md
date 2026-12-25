# 弹性偶极子

`mdapy.properties.defects.elastic_dipole(perfect, defect, calculator)` 给出点缺陷（如空位、间隙原子或溶质）的弹性偶极子：缺陷在完美晶体盒子中留下的应力乘以盒子体积。它描述缺陷对周围晶体的作用：给出弹性常数时，还有它的弛豫体积以及与应变的相互作用能。

```python
import numpy as np
from mdapy.build import add_interstitials, add_vacancies, build_crystal
from mdapy.calculators import EAM
from mdapy.properties.defects import elastic_dipole
from mdapy.properties.elastic import elastic_constants
from mdapy.simulation import minimize

tungsten = EAM.zhou(["W"])
unit = minimize(
    build_crystal("bcc", 3.165, elements="W"), tungsten, cell="full", max_stress=1e-6
).system
elastic = elastic_constants(unit, tungsten)
a = unit.box.matrix[0, 0]
perfect = build_crystal("bcc", a, elements="W", repeat=(8, 8, 8))  # 1024 个位置

vacancy = add_vacancies(perfect, atoms=[0])
result = elastic_dipole(perfect, vacancy, tungsten, elastic=elastic)
result.dipole  # eV，对角元 -2.32
np.trace(result.relaxation_volume)  # Å³，-1.20

# 原子 0 位置上沿 [111] 的哑铃构型
site = perfect["positions"][0]
step = 0.8 * np.ones(3) / np.sqrt(3)
dumbbell = add_interstitials(
    add_vacancies(perfect, atoms=[0]), "W", positions=[site + step, site - step]
)
result = elastic_dipole(perfect, dumbbell, tungsten, elastic=elastic)
result.dipole  # eV，对角元 44.7，非对角元 15.0
np.trace(result.relaxation_volume)  # Å³，23.1
```

偶极子随晶胞尺寸的收敛与缺陷自身区域的收敛同步，这里几百个位置即可：

```python
from mdapy.visualization import plot

sizes, dipoles = [], []
for n in (3, 4, 5, 6, 8, 10):
    perfect = build_crystal("bcc", a, elements="W", repeat=(n, n, n))
    site = perfect["positions"][0]
    vacancy = add_vacancies(perfect, atoms=[0])
    dumbbell = add_interstitials(vacancy, "W", positions=[site + step, site - step])
    p = elastic_dipole(perfect, dumbbell, tungsten).dipole
    q = elastic_dipole(perfect, vacancy, tungsten).dipole
    sizes.append(len(perfect))
    dipoles.append((p[0, 0], p[0, 1], q[0, 0]))

with plot.style():
    fig, ax = plot.figure("single")
    for values, label in zip(np.transpose(dipoles), ["dumbbell, $P_{xx}$",
                                                     "dumbbell, $P_{xy}$",
                                                     "vacancy, $P_{xx}$"]):  # fmt: skip
        ax.plot(sizes, values, "o-", label=label)
    ax.set_xscale("log")
    ax.set_xlabel("sites of the cell")
    ax.set_ylabel("elastic dipole (eV)")
    ax.legend()
    plot.save(fig, "images/elastic-dipole", formats=("png",))
```

![钨中缺陷的弹性偶极子](images/elastic-dipole.png)

*钨中 [111] 哑铃构型和空位的弹性偶极子随晶胞位置数（54 到 2000）的变化：从 432 个位置起变化小于 0.2 %。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `perfect` | `System` | | 完美晶体，周期性，最好取其弛豫晶格的盒子 |
| `defect` | `System` | | 同一盒子中带缺陷的晶体 |
| `calculator` | `Calculator` | | 计算能量、力和维里 |
| `elastic` | `ElasticResult` 或 (6, 6) float64 | `None` | 完美晶体的弹性常数（GPa，Voigt 顺序），即 [`elastic_constants`](elastic-constants.md) 所给，用于求弛豫体积 |
| `relax` | bool | `True` | 在各自盒子中弛豫两个晶体的位置；`False` 时按原样使用，例如[路径](../simulation/neb.md)的鞍点 |
| `max_force` | float64 | 1e-4 | 最小化的收敛判据（eV/Å） |
| `max_steps` | int32 | 10000 | 每次最小化的最大步数 |

盒子始终是完美晶体的盒子：偶极子就是缺陷在其中留下的应力。用[结构构建器](../structures/build/defects.md)构建缺陷，晶胞要足够大，使缺陷自身的区域（晶体远离线弹性处）远离它的镜像。

## 结果 { #results }

`elastic_dipole` 返回一个 `ElasticDipoleResult`。

| 属性 | 类型 | 含义 |
|---|---|---|
| `dipole` | (3, 3) float64 | 弹性偶极子（eV），把晶体向外推开的缺陷为正 |
| `relaxation_volume` | (3, 3) float64 或 `None` | 给 `elastic` 时为弛豫体积张量（Å³）；其迹为弛豫体积 |
| `system` | `System` | 带缺陷的晶体，在完美晶体盒子中弛豫 |

空位把晶体向内拉：偶极子为负。哑铃构型把晶体向外推开，在钨中沿其轴向比横向更强。弛豫体积是缺陷周围无应力晶体的体积变化：加上被移除或添加原子的体积，就是形成体积。

## 错误 { #errors }

当晶体不是在每个方向都周期、两个盒子不同、计算器不计算能量、力和维里、最小化不收敛，或弹性常数不是 (6, 6) 或不可逆时，`elastic_dipole` 抛出 `InvalidParameter`。

## 定义 { #definition }

在体积为 V 的完美晶体盒子中，缺陷留下平均应力 $\bar\sigma_{ij}$，其弹性偶极子为

$$
P_{ij} = -V\,\bar\sigma_{ij},
$$

其中已减去完美晶体的应力。在线弹性中，它是缺陷对周围晶体所施力的一阶矩，而缺陷与其镜像的相互作用不改变平均应力，因此它与晶胞尺寸无关（[Varvenne and Clouet 2017](../reference/references.md#varvenne2017)）。缺陷在均匀应变 $\varepsilon$ 下的能量改变 $-P_{ij}\varepsilon_{ij}$，在无应力晶体中它使盒子应变

$$
\Delta V_{ij} = S_{ijkl}\,P_{kl},
$$

即弛豫体积张量，$S$ 为弹性柔度（[Clouet et al. 2018](../reference/references.md#clouet2018)）。

!!! quote "请引用"
    [Varvenne and Clouet (2017)](../reference/references.md#varvenne2017)、[Clouet et al. (2018)](../reference/references.md#clouet2018)。

<!-- translated from f78f8726a2ce -->
