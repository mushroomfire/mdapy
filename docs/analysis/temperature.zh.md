# 原子温度

模拟盒子中可能一处热、一处冷，例如在级联碰撞或正在扩展的裂纹周围。原子温度可以显示这样的热点。对每个原子，它是该原子与其近邻组成的原子组的温度，由各原子相对该组质心的速度得到。

在 MDAPY 中它是 `AtomicTemperature` 类。下面的例子对 300 K 的铜晶体计算原子温度：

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

下面的例子是热尖峰。在一个较大的晶体中，中部附近的原子的速度对应约 2300 K，其余原子对应 300 K：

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

*有热尖峰的晶体，从中间切开。颜色表示用 5 Å 内的近邻得到的温度，从 300 K（蓝色）到中心的约 2000 K（红色）。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cutoff` | float64 | | Å | 距离小于该值的近邻属于这个原子的原子组 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` 的参数与[其他分析](index.md#parameters)相同。传入的近邻列表必须达到 `cutoff`。

体系需要有 `velocities`，单位为 Å/ps。质量取自 `mass` 列，单位为 amu。没有这一列时，MDAPY 使用 `element` 列中元素的标准原子量。

## 结果 { #results }

`compute` 返回 `TemperatureResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `temperature` | (N,) float64 | 每个原子及其近邻的温度（K），没有近邻的原子为 NaN；写入 `temperature` 列 |

## 错误 { #errors }

如果截断半径不是正数，构造函数会抛出 `InvalidParameter`。如果近邻列表不符合要求，`compute` 会抛出该异常。如果体系没有 `velocities`，或者 `mass` 列和 `element` 列都没有，它会抛出 `MissingProperty`。

## 定义 { #definition }

原子 $i$ 的原子组 $G_i$ 由该原子和截断半径内的近邻组成。它有 $n_i$ 个原子，质量为 $m_j$，速度为 $\mathbf v_j$。原子 $i$ 的温度 $T_i$ 为

$$
T_i = \frac{1}{3(n_i - 1)\, k_B} \sum_{j \in G_i} m_j
\lvert \mathbf v_j - \bar{\mathbf v}_i \rvert^2 ,
\qquad
\bar{\mathbf v}_i = \frac{\sum_{j \in G_i} m_j \mathbf v_j}{\sum_{j \in G_i} m_j} ,
$$

其中 $k_B$ 是 Boltzmann 常数，$\bar{\mathbf v}_i$ 是原子组质心的速度。

减去质心的运动后，$3 n_i$ 个自由度中少了三个。因此，在温度 $T$ 下处于平衡的原子组，平均有 $T_i = T$，而所有原子一起作均匀漂移不影响结果。在小的周期性盒子中，一个近邻的几个镜像都在截断半径内时只算一次，原子自身的镜像不计入。

<!-- translated from c97106fc52a7 -->
