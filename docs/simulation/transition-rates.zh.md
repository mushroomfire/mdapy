# 由过渡态理论计算速率

在给定温度下，空位或溶质原子多久跳一次？`mdapy.properties.transport.vineyard_rate(initial, saddle, calculator)` 用简谐过渡态理论计算这类热激活事件的速率。它需要初态和鞍点，鞍点可以用 [`neb`](neb.md) 或 [`dimer`](dimer.md) 找到。根据这两个状态，它算出势垒，以及两个状态各自的简正模式。

温度高时，晶体膨胀，振动也不再是简谐的，这时用 [`free_energy_barrier`](free-energy-barriers.md)。

下面以钨里的一个空位为例，它跳到相邻的位置：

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
result.rate(1500.0)  # 1/s，1.4e7，这是空位八种跳跃中的一种
```

速率与温度的关系符合 Arrhenius 公式，画出来是一条直线：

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

*钨中空位沿 [111] 做某一次跳跃的速率，从 800 K 到 2400 K。势垒是 1.91 eV，尝试频率是 36 THz。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `initial` | `System` | | 初态，是能量的极小点，在每个方向上都是周期的，有 `mass` 或 `element` 列 |
| `saddle` | `System` | | 鞍点，原子和盒子都与初态相同。如果弹性带有爬坡像点，鞍点就是能量最高的像点 |
| `calculator` | `Calculator` | | 计算能量和力 |
| `displacement` | float64 | 0.005 | 计算能量的二阶导数时，每个原子沿 ±x、±y 和 ±z 移动的距离，单位 Å |

二阶导数由力的中心差分得到。两个状态中，每个原子都要计算六次力。晶胞里的原子全部参与计算。

如果势函数的力在截断半径处有跳变，而恰好有一个近邻壳层在那里，尝试频率就与 `displacement` 有关。fcc 金属的 `EAM.zhou` 就是这样：对铜中的空位，位移不超过 0.005 Å 时是 3.1 到 3.3 THz，从 0.04 Å 起是 4.2 到 4.3 THz，后者才是真实温度下的值。可以用两个位移比较一下，如果结果不同，就取与原子振动幅度相当的位移。

## 结果 { #results }

`vineyard_rate` 返回一个 `VineyardResult`。

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `barrier` | float64 | 鞍点的能量减去初态的能量，单位 eV |
| `prefactor` | float64 | 尝试频率，单位 THz |
| `initial` | (3N − 3,) float64 | 初态的频率，单位 THz，按升序排列 |
| `saddle` | (3N − 4,) float64 | 鞍点的稳定模式的频率，单位 THz，按升序排列 |
| `unstable` | float64 | 鞍点的不稳定模式的虚频的大小，单位 THz |
| `rate(temperature)` | float64 或 (T,) float64 | 在一个或多个温度（K）下的速率，单位 1/s |

这是单个事件的速率，从这个初态出发，经过这个鞍点。等价的事件往往有好几个，它们的速率要相加。例如 bcc 晶体中的空位可以跳到八个最近邻中的任意一个，所以总速率是这里的八倍。

## 错误 { #errors }

`vineyard_rate` 在下面几种情况会抛出 `InvalidParameter`：

- 某个状态不是在每个方向上都是周期的，或者有原子既没有元素也没有质量；
- 两个状态的原子数、元素、类型、质量或盒子不同（原子的顺序可以不同）；
- 原子少于两个；
- `displacement` 不为正；
- 计算器不能计算能量和力；
- 初态有曲率为负的模式，或者鞍点的这种模式不是恰好一个。

温度不为正时，`rate` 也会抛出该异常。

## 定义 { #definition }

按照简谐过渡态理论，温度 T 下一个事件的速率是

$$
k = \nu^* \exp\left(-\frac{\Delta E}{k_\mathrm{B} T}\right),
\qquad
\nu^* = \frac{\prod_{i=1}^{3N-3} \nu_i}{\prod_{i=1}^{3N-4} \nu_i^\mathrm{saddle}},
$$

其中 ΔE 是势垒（[Vineyard 1957](../reference/references.md#vineyard1957)）。$\nu_i$ 是初态简正模式的频率，$\nu_i^\mathrm{saddle}$ 是鞍点稳定模式的频率。鞍点的不稳定模式不计入，两个状态中周期晶胞的三个刚性平移也不计入。频率由动力学矩阵算出，这个矩阵的元素是能量的二阶导数除以两个原子质量之积的平方根。

!!! quote "请引用"
    [Vineyard (1957)](../reference/references.md#vineyard1957)。

<!-- translated from 994adc3f69bc -->
