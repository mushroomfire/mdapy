# 由过渡态理论计算速率

`mdapy.properties.transport.vineyard_rate(initial, saddle, calculator)` 在简谐过渡态理论中给出热激活事件（如空位或溶质的跳跃）的速率：由势垒以及初态和鞍点的简正模式得到，鞍点由 [`neb`](neb.md) 找到。

```python
import numpy as np
from mdapy.build import add_vacancies, build_crystal
from mdapy.calculators import EAM
from mdapy.properties.transport import vineyard_rate
from mdapy.simulation import minimize, neb

tungsten = EAM.zhou(["W"])
unit = minimize(
    build_crystal("bcc", 3.165, elements="W"), tungsten, cell="full", max_stress=1e-6
).system
a = unit.box.matrix[0, 0]
crystal = build_crystal("bcc", a, elements="W", repeat=(4, 4, 4))

# 原子 0 处的空位跳到沿 [111] 的近邻
positions = crystal["positions"]
neighbor = np.argmin(np.linalg.norm(positions - positions[0] - a / 2, axis=1))
jumped = positions.copy()
jumped[neighbor] = positions[0]
first = add_vacancies(crystal, atoms=[0])
second = add_vacancies(crystal.with_columns(positions=jumped), atoms=[0])
first = minimize(first, tungsten, max_force=1e-6).system
second = minimize(second, tungsten, max_force=1e-6).system
band = neb(first, second, tungsten, images=5, max_force=1e-4)

result = vineyard_rate(band.images[0], band.images[band.highest], tungsten)
result.barrier  # eV，1.91
result.prefactor  # THz，36
result.rate(1500.0)  # 1/s，1.4e7，空位八个跳跃中的这一个
```

速率遵循 Arrhenius 直线：

```python
from mdapy.visualization import plot

temperatures = np.linspace(800.0, 2400.0, 50)
with plot.style():
    fig, ax = plot.figure("single")
    ax.semilogy(1000.0 / temperatures, result.rate(temperatures))
    ax.set_xlabel("1000 / T (1/K)")
    ax.set_ylabel("rate (1/s)")
    plot.save(fig, "images/transition-rate", formats=("png",))
```

![钨中空位跳跃的速率](images/transition-rate.png)

*钨中空位沿 [111] 一个跳跃在 800 K 到 2400 K 的速率：势垒 1.91 eV，尝试频率 36 THz。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `initial` | `System` | | 初态，能量极小点，周期性，须有 `mass` 或 `element` 列 |
| `saddle` | `System` | | 鞍点，同样原子在同样盒子中，例如带爬坡像点的 [`neb`](neb.md) 能量最高的像点 |
| `calculator` | `Calculator` | | 计算能量和力 |
| `displacement` | float64 | 0.005 | 求能量二阶导数时每个原子沿 x、y、z 正负方向的位移（Å） |

能量二阶导数由力的中心差分得到：两个状态各每个原子六次计算。晶胞中每个原子都移动；周期晶胞的三个刚性平移不计。

## 结果 { #results }

`vineyard_rate` 返回 `VineyardResult`。

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `barrier` | float64 | 鞍点能量减去初态能量，eV |
| `prefactor` | float64 | 尝试频率，THz |
| `initial` | (3N − 3,) float64 | 初态的频率（THz），升序 |
| `saddle` | (3N − 4,) float64 | 鞍点稳定模式的频率（THz），升序 |
| `unstable` | float64 | 鞍点不稳定模式的频率（THz），即虚频的大小 |
| `rate(temperature)` | float64 或 (T,) float64 | 在以 K 为单位的温度下的速率（1/s） |

该速率是从此初态经此鞍点的事件的速率。bcc 晶体中的空位有八个这样的跳跃（对称等价，到它的八个最近邻）；它们的速率相加。

## 错误 { #errors }

如果某状态不在每个方向周期、两状态的原子数、元素、类型、质量（原子顺序无关）或盒子不同、原子既无元素也无质量、原子少于两个、位移不为正、计算器不计算能量和力、初态有负曲率模式，或鞍点不恰好有一个，`vineyard_rate` 抛出 `InvalidParameter`。温度不为正时 `rate` 抛出 `InvalidParameter`。

## 定义 { #definition }

在简谐过渡态理论中，温度 T 下事件的速率为

$$
k = \nu^* \exp\left(-\frac{\Delta E}{k_\mathrm{B} T}\right),
\qquad
\nu^* = \frac{\prod_{i=1}^{3N-3} \nu_i}{\prod_{i=1}^{3N-4} \nu_i^\mathrm{saddle}},
$$

其中 ΔE 为势垒，$\nu_i$ 为初态简正模式的频率，$\nu_i^\mathrm{saddle}$ 为鞍点稳定模式的频率，两者都略去周期晶胞的三个刚性平移，鞍点的不稳定模式不进入其乘积 ([Vineyard 1957](../reference/references.md#vineyard1957))。频率是动力学矩阵（能量二阶导数除以两个原子质量的平方根）的频率。

!!! quote "请引用"
    [Vineyard (1957)](../reference/references.md#vineyard1957)。

<!-- translated from c64e868ef13d -->
