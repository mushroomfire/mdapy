# 弹性偶极子

点缺陷会使周围的晶体变形：空位把近邻原子拉近，间隙原子把它们推开。弹性偶极子用一个张量描述这个应变场。`elastic_dipole` 计算空位、间隙原子或溶质原子的弹性偶极子，依据是缺陷在完美晶体的盒子中引起的应力。

有了弹性偶极子，就知道晶体受到应变时缺陷的能量怎样变化。如果同时给出弹性常数，还能得到弛豫体积。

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

只要晶胞能容纳缺陷周围严重畸变的区域，偶极子就几乎不依赖于晶胞的尺寸。这里几百个格点就够了：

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

*钨中 [111] 哑铃和空位的弹性偶极子随晶胞中格点数的变化，格点数从 54 到 2000。从 432 个格点起，变化小于 0.2 %。*

空位的偶极子为负，因为空位使晶体向内收缩。哑铃的偶极子为正。在钨中，它沿自身轴向的推力大于横向的推力。

## 参数 { #parameters }

`elastic_dipole(perfect, defect, calculator, *, elastic=None, relax=True, max_force=1e-4, max_steps=10000)`

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `perfect` | `System` | | 周期盒子中的完美晶体，最好采用弛豫后的晶格常数 |
| `defect` | `System` | | 含缺陷的晶体，盒子相同 |
| `calculator` | `Calculator` | | 计算能量、力和维里 |
| `elastic` | `ElasticResult` 或 (6, 6) float64 | `None` | 完美晶体的弹性常数，单位 GPa，按 Voigt 顺序，来自 [`elastic_constants`](elastic-constants.md)。计算弛豫体积时需要 |
| `relax` | bool | `True` | 是否在各自的盒子中弛豫两个晶体的原子。对必须保持原样的结构用 `False`，例如[路径](../simulation/neb.md)的鞍点 |
| `max_force` | float64 | 1e-4 | 弛豫后剩余的最大力，单位 eV/Å |
| `max_steps` | int32 | 10000 | 每次弛豫的最大步数 |

缺陷用[结构构建器](../structures/build/defects.md)构建。晶胞必须足够大，使缺陷周围严重畸变的区域远离其周期镜像的畸变区域。盒子始终是完美晶体的盒子。

## 结果 { #results }

`elastic_dipole` 返回 `ElasticDipoleResult`。

| 属性 | 类型 | 含义 |
|---|---|---|
| `dipole` | (3, 3) float64 | 弹性偶极子，单位 eV；把晶体向外推的缺陷为正 |
| `relaxation_volume` | (3, 3) float64 或 `None` | 弛豫体积张量，单位 Å³，在给出 `elastic` 时计算。它的迹就是弛豫体积 |
| `system` | `System` | 含缺陷的晶体，在完美晶体的盒子中弛豫 |

弛豫体积是缺陷周围的晶体可以自由膨胀或收缩时体积的变化。要得到形成体积，空位要加上一个原子的体积，间隙原子要减去一个原子的体积。

## 错误 { #errors }

以下情况 `elastic_dipole` 抛出 `InvalidParameter`：

- 其中一个晶体不是各方向都周期，或两者的盒子不同；
- 计算器不能计算能量、力和维里；
- 弛豫在 `max_steps` 步内不收敛；
- 弹性常数的形状不是 (6, 6)，或不可逆。

## 定义 { #definition }

在完美晶体的盒子（体积为 V）中，缺陷引起平均应力 $\bar\sigma_{ij}$。减去完美晶体的应力后，弹性偶极子为

$$
P_{ij} = -V\,\bar\sigma_{ij}.
$$

在线弹性理论中，它就是缺陷作用于周围晶体的力的一阶矩。缺陷与其周期镜像的相互作用不改变平均应力，因此偶极子不依赖于晶胞的尺寸（[Varvenne 和 Clouet 2017](../reference/references.md#varvenne2017)）。

如果晶体受到均匀应变 $\varepsilon$，缺陷的能量变化 $-P_{ij}\varepsilon_{ij}$。如果晶体不受应力，缺陷会使它产生应变，弛豫体积张量为

$$
\Delta V_{ij} = S_{ijkl}\,P_{kl},
$$

其中 $S$ 是弹性柔度（[Clouet 等 2018](../reference/references.md#clouet2018)）。

!!! quote "请引用"
    [Varvenne 和 Clouet (2017)](../reference/references.md#varvenne2017)、[Clouet 等 (2018)](../reference/references.md#clouet2018)。

<!-- translated from 5a5194a48147 -->
