# 原子温度

`AtomicTemperature` 给出每个原子与其近邻所构成原子组的温度，由它们相对该组质心的速度得到；它显示热点，例如级联碰撞周围或运动裂纹周围。

```python
import numpy as np
from mdapy import units
from mdapy.analysis import AtomicTemperature
from mdapy.build import build_crystal

# 由 6 x 6 x 6 个立方晶胞构成、速度对应 300 K 的 fcc Cu 晶体
a = 3.615
system = build_crystal("fcc", a, elements="Cu", repeat=(6, 6, 6))
mass = 63.546  # amu
spread = np.sqrt(units.BOLTZMANN * 300 / (mass * units.AMU_A2_PER_PS2_TO_EV))
velocities = np.random.default_rng(0).normal(scale=spread, size=(len(system), 3))
system = system.with_columns(velocities=velocities)  # Å/ps

result = AtomicTemperature(cutoff=3.0).compute(system)
result.temperature.mean()  # 约 300 K
system = system.with_columns(result)  # 列 'temperature'
```

热尖峰：较大晶体中部附近的原子运动如同处于 2300 K，其他原子为 300 K：

```python
from mdapy.build import build_crystal
from mdapy.visualization import render

crystal = build_crystal("fcc", a, elements="Cu", repeat=(14, 14, 14))
x = crystal["positions"] - crystal.box.matrix.diagonal() / 2
kelvin = 300 + 2000 * np.exp(-(x**2).sum(axis=1) / (2 * 8.0**2))
spread = np.sqrt(units.BOLTZMANN * kelvin / (mass * units.AMU_A2_PER_PS2_TO_EV))
rng = np.random.default_rng(1)
spike = crystal.with_columns(velocities=rng.normal(size=x.shape) * spread[:, None])

local = AtomicTemperature(cutoff=5.0).compute(spike).temperature
render(spike, "images/temperature.png", atoms=x[:, 1] < 0, color=local, colormap="coolwarm",
       value_range=(0, 2400), width=800, height=700, legend="temperature (K)")  # fmt: skip
```

![热尖峰的原子温度](images/temperature.png)

*从中间切开的晶体：对 5 Å 内近邻平均的温度，从 300 K（蓝色）到芯部约 2000 K（红色）。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff` | float64 | | Å | 距离小于它的近邻构成原子的组 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 接收[所有分析](index.md#parameters)都有的参数。给定的近邻列表必须达到 `cutoff`；不给时，近邻在找到的同时即被使用，不保存。体系需要单位为 Å/ps 的 `velocities`，以及单位为 amu 的 `mass` 列，否则需要 `element` 列以取标准原子量。

## 结果 { #results }

返回 `TemperatureResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `temperature` | (N,) float64 | 每个原子及其近邻的温度（K）；没有近邻的原子为 NaN；对应的列为 `temperature` |

## 错误 { #errors }

截断半径不为正时，构造函数抛出 `InvalidParameter`；近邻列表不适用时 `compute` 抛出该异常，没有 `velocities`，或 `mass` 和 `element` 都没有时抛出 `MissingProperty`。

## 定义 { #definition }

原子 $i$ 及其截断半径内近邻组成 $G_i$，共 $n_i$ 个原子，质量为 $m_j$、速度为 $\mathbf v_j$；记 $k_B$ 为玻尔兹曼常数，$\bar{\mathbf v}_i$ 为该组质心速度，则原子 $i$ 的温度 $T_i$ 为

$$
T_i = \frac{1}{3(n_i - 1)\, k_B} \sum_{j \in G_i} m_j
\lvert \mathbf v_j - \bar{\mathbf v}_i \rvert^2 ,
\qquad
\bar{\mathbf v}_i = \frac{\sum_{j \in G_i} m_j \mathbf v_j}{\sum_{j \in G_i} m_j} .
$$

去掉质心运动占用了 $3 n_i$ 个自由度中的三个，因此处于温度 $T$ 平衡的一组原子平均有 $T_i = T$，原子的整体匀速漂移不改变任何结果。原子自身的周期镜像不计入；在小盒子中，若一个原子有多个镜像位于截断半径之内，它只计一次。

<!-- translated from 31d50f20d395 -->
