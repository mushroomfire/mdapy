# 正电子寿命

正电子在固体中存活 100 到 500 ps，然后与一个电子湮没。空位等开放体积会吸引正电子，而那里电子较少，所以正电子活得更久。因此，测得的寿命可以说明样品中含有哪些缺陷。`positron_lifetime` 对任何体系的原子计算寿命，`positron_trapping` 给出含有几种缺陷的样品的寿命谱。

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.properties.defects import positron_lifetime, positron_trapping

aluminium = build_crystal("fcc", 4.05, elements="Al")
bulk = positron_lifetime(aluminium)
bulk.lifetime  # 168.6 ps

# 一个空位：从 256 个原子中取走一个
crystal = build_crystal("fcc", 4.05, elements="Al", repeat=(4, 4, 4))
vacancy = positron_lifetime(crystal.filter(np.arange(len(crystal)) > 0))
vacancy.lifetime  # 246.3 ps
vacancy.core  # 0.034 的湮没发生在芯电子上，完整晶体中为 0.083
```

实验值在铝中约为 165 ps，在铝的空位处约为 244 ps。

正电子处于能量最低的态。在完整晶体中，这个态分布在所有原子之间；在有缺陷的体系中，它位于最深的陷阱里。电子取自由原子的电子，放在各原子的位置上（原子叠加法）。该函数不需要电子结构计算，因此也能处理分子动力学中十万个原子以上的晶胞。

## 空位团簇 { #vacancy-clusters }

开放体积越大，寿命越长。下面的示例从晶体中取走越来越多的相邻原子，并画出六个原子的空洞中的正电子：

```python
from mdapy.visualization import plot, render

crystal = build_crystal("fcc", 4.05, elements="Al", repeat=(6, 6, 6))
x = crystal["positions"]
center = x.mean(axis=0) + [0.4, 0.3, 0.2]
nearest = np.argsort(np.linalg.norm(x - center, axis=1))

sizes = [1, 2, 3, 4, 6, 8, 10, 13, 20, 30, 40]
lifetimes = []
for size in sizes:
    keep = np.ones(len(crystal), dtype=bool)
    keep[nearest[:size]] = False
    holed = crystal.filter(keep)
    result = positron_lifetime(holed)
    lifetimes.append(result.lifetime)  # 一个空位 246 ps，40 个空位 498 ps
    if size == 6:
        shares = holed.with_columns(result)  # "annihilation" 列
        cloud = result.density.isosurface(0.1 * result.density.values.max())

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(sizes, lifetimes, "o-")
    ax.axhline(bulk.lifetime, ls="--", color="gray")
    ax.set_xlabel("vacancies in the cluster")
    ax.set_ylabel("positron lifetime (ps)")
    ax.set_ylim(150, 520)
    plot.save(fig, "images/positron-clusters", formats=("png",))

behind = shares["positions"][:, 1] > x[nearest[:6], 1].min() + 0.1
render(shares, "images/positron.png", atoms=behind, color="annihilation",
       value_range=(0, 0.09), legend=True, mesh=cloud, mesh_color="#c8a24a",
       view=(0.25, 1, -0.3), width=700, height=640)  # fmt: skip
```

![铝中六个空位的空洞里的正电子](images/positron.png){ width="49%" }
![正电子寿命随团簇中空位数的变化](images/positron-clusters.png){ width="49%" }

*左：正电子密度为最大值十分之一的曲面（金色），以及它后面的原子，按各原子在湮没中所占的份额着色。右：铝中空位团簇的寿命。虚线为完整晶体。*

在大的空洞中，寿命趋近 500 ps。在聚合物和多孔材料中测得的 1 ns 以上的寿命来自正电子素，即一个电子和一个正电子组成的原子。这种方法不能描述它。

## 选择哪个泛函 { #which-functional }

正电子把电子拉向自己。这使湮没率提高多少、使正电子的能量降低多少，需要用近似来描述，即泛函。两个泛函相差 10 ps 很常见，所以**只能比较同一泛函的寿命**。大多数已发表的寿命使用 Boronski 和 Nieminen 的泛函，即 `functional="bn"`。

完整晶体和未弛豫空位的寿命，单位 ps：

| | `qmc-gga` | `ap-gga` | `bn` | 实验 |
|---|---:|---:|---:|---:|
| Al | 169 | 159 | 168 | 165 |
| Al，空位 | 246 | 230 | 244 | 244 |
| Ti | 152 | 152 | 147 | 150 |
| Fe | 109 | 112 | 102 | 111 |
| Fe，空位 | 183 | 182 | 177 | 175 |
| Ni | 104 | 108 | 96 | 109 |
| Ni，空位 | 173 | 176 | 166 | 180 |
| Cu | 119 | 129 | 108 | 120 |
| Cu，空位 | 182 | 198 | 170 | 180 |
| Mo | 115 | 118 | 109 | 106 |
| Mo，空位 | 206 | 205 | 200 | 170 |
| Ag | 137 | 149 | 125 | 130 |
| Ag，空位 | 217 | 243 | 201 | 208 |
| W | 106 | 107 | 101 | 105 |
| W，空位 | 198 | 195 | 194 | 195 |

实验值由 [Campillo Robles 等 (2007)](../reference/references.md#campillorobles2007) 汇集。不同实验室的数值相差约 10 ps，所以这张表不能说明哪个泛函最好。鉴别缺陷时，请比较缺陷寿命与晶体寿命之比，它对泛函的依赖较小。

半导体和绝缘体对正电子的屏蔽比金属弱。使用 `bn` 和 `bn-gga` 时，请给出电子贡献的介电常数：

```python
silicon = build_crystal("diamond", 5.43, elements="Si")
metal = positron_lifetime(silicon, functional="bn")  # 210 ps
screened = positron_lifetime(
    silicon, functional="bn", high_frequency_dielectric=11.9
)  # 218 ps，实验值 219
```

## 多个陷阱中的一个 { #one-trap-of-several }

正电子进入整个体系中最深的陷阱。要考察另一个陷阱，请把正电子限制在它周围的一个球内。`region` 给出球心和半径，单位 Å。球可以跨过周期性边界，球外的原子仍然计入：

```python
holed = crystal.filter(~np.isin(np.arange(len(crystal)), nearest[:2]) & (x != 0).any(1))
positron_lifetime(holed).lifetime  # 268.7 ps，相邻的两个空位
positron_lifetime(holed, region=((0, 0, 0), 7.0)).lifetime  # 246.5 ps，单个空位
```

半径要足够大，使正电子碰不到球壁：此时再增大半径，寿命不变。真空中的颗粒或薄片也需要在材料内部给出这样的区域。

## 测得的寿命谱 { #a-measured-spectrum }

样品中的正电子通常一部分在晶体中，一部分在陷阱里，寿命谱是几个指数函数之和。在标准捕获模型中，每种陷阱以恒定的速率捕获正电子，速率等于陷阱浓度乘以比捕获率，并且不再释放：

```python
spectrum = positron_trapping(
    bulk.lifetime, [vacancy.lifetime], rates=[2.0]
)  # 每 ns 2 次
spectrum.lifetimes  # 126 和 246 ps：第一个比完整晶体中的短
spectrum.intensities  # 0.48 和 0.52
spectrum.mean  # 188 ps，寿命谱中最可靠的数值
spectrum.trapped  # 0.25 的正电子在空位处湮没
```

捕获速率由您给出，MDAPY 不计算它们。

## 结构应包含什么 { #what-the-structure-must-contain }

**弛豫。** 不含正电子的势函数或 DFT 会使空位的近邻向内移动，而正电子又把它们推出去：有正电子时，铝的空位比理想晶体中的大 9 %，没有时小 5 %（[Makkonen 和 Puska 2007](../reference/references.md#makkonen2007)）。因此，对金属中的空位，理想位置往往是更好的选择。两者的差别不小：用 EAM 势弛豫后，铝的空位给出 232 ps，而不是 246 ps。

**晶胞的尺寸。** 正电子不能触及其陷阱的周期性镜像。铝的空位在 32、108、256 和 500 个格位的晶胞中，寿命为 242.2、246.1、246.3 和 246.4 ps。

**原子的运动。** 在分子动力学的一帧中，正电子感受到的是偏离平衡位置的原子。300 K 的铝在 256 个原子的晶胞中，晶体的寿命增加 6 ps。在更大的完整晶体晶胞中还会略有增加，因为能量最低的态会聚集在原子恰好相距最远的地方。请对多帧取平均。

**没有真空。** 在表面以外，正电子会离开材料。如果很大一部分正电子位于横穿盒子的空层中，MDAPY 会给出警告。材料内部的空洞不会引起警告。

## 参数 { #parameters }

`positron_lifetime(system, ...)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 原子，带有 `element` 列，H 到 Lr；除非给出 `region`，盒子须在所有方向上是周期性的 |
| `functional` | str | `"qmc-gga"` | | `qmc-gga` 来自量子 Monte Carlo（[Drummond 等 2011](../reference/references.md#drummond2011)），带 [Zhang 等 (2015)](../reference/references.md#zhang2015positron) 的梯度修正；`qmc` 不带梯度修正。`ap-gga`（[Barbiellini 等 1995](../reference/references.md#barbiellini1995)），以及不带梯度的 `ap`。`bn`（[Boroński 和 Nieminen 1986](../reference/references.md#boronski1986)），以及带有 `ap-gga` 的梯度修正的 `bn-gga` |
| `high_frequency_dielectric` | float64 | None | | 仅由电子贡献的介电常数，用于半导体或绝缘体中的 `bn` 和 `bn-gga` |
| `region` | (3,) float64, float64 | None | Å | 限制正电子的球的球心和半径 |
| `spacing` | float64 | 0.25 | Å | 网格点的最大间距。默认值收敛到约 0.1 ps。对大多数金属，0.35 Å 已经足够 |
| `device` | str | `"cpu"` | | `"cuda"` 使用 NVIDIA 或 AMD 的 GPU |
| `precision` | str | `"mixed"` | | `"mixed"` 用单精度求态，`"double"` 用双精度。两者的寿命相差不超过 0.001 ps |
| `progress`, `cancel` | | None | | 函数 `progress(done, most)`，以及 [`CancelToken`](../getting-started/learn/cheat-sheet.md) |

`positron_trapping(bulk, traps, rates)`

| 名称 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `bulk` | float64 | ps | 没有陷阱的晶体中的寿命 |
| `traps` | (K,) float64 | ps | 每种陷阱中的寿命 |
| `rates` | (K,) float64 | 1/ns | 每种陷阱的捕获速率 |

## 结果 { #results }

`PositronLifetimeResult`

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `lifetime`, `rate` | float64 | ps, 1/ns | 寿命和湮没率 |
| `elements` | dict | | 每种元素在湮没中所占的份额。富集在陷阱周围的元素，其份额比在晶体中大 |
| `core` | float64 | | 芯电子所占的份额，随原子序数增大，随开放体积减小 |
| `atoms` | (N,) float64 | | 每个原子所占的份额。`system.with_columns(result)` 把它添加为 `annihilation` 列 |
| `density` | `VolumetricField` | 1/Å³ | 正电子的密度，带有 `isosurface`、`at` 和 `integral` |
| `energy` | float64 | eV | 态的能量，用于比较同一次计算中的态 |
| `functional` | str | | 泛函 |

`PositronTrappingResult`

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `lifetimes`, `intensities` | (K + 1,) float64 | ps, 1 | 寿命谱的各成分。第一个是自由正电子的成分 |
| `mean` | float64 | ps | 平均寿命 |
| `trapped` | (K,) float64 | | 在每种陷阱中湮没的正电子所占的比例 |

!!! warning "不适用于能量"

    自由原子对电子密度的描述足以计算寿命。能量则取决于电子如何流入缺陷，而自由原子的电子不会流动。请不要用两个 `energy` 之差作为正电子与缺陷的结合能。

## 错误 { #errors }

`positron_lifetime` 在以下情况抛出 `InvalidParameter`：

- 体系没有原子或没有 `element` 列，或者含有 Lr 之后的元素；
- 盒子不是在所有方向上周期性的，也没有给出 `region`；
- `region` 不是一个点和一个正的半径，或者它附近没有原子；
- `functional`、`device` 或 `precision` 未知，或者 `spacing` 不是正数；
- `high_frequency_dielectric` 小于 1，或者与不使用它的泛函一起给出。

态不收敛时抛出 `CalculationFailed`，使用了 `cancel` 时抛出 `Cancelled`，网格放不进 GPU 的内存时抛出 `MemoryError`，此时可以增大 `spacing` 或给出 `region`。当寿命不是正数、速率为负、速率与陷阱的数目不同，或者某个陷阱的寿命恰好等于第一个成分的寿命时，`positron_trapping` 抛出 `InvalidParameter`。

## 定义 { #definition }

一个正电子处于下式能量最低的态 $\psi_+$，采用 Hartree 原子单位：

$$
\Big[-\tfrac12 \nabla^2 + \sum_i V_i(|\mathbf r - \mathbf R_i|)
+ V_\text{corr}(n_-, \nabla n_-)\Big] \psi_+ = E\, \psi_+
$$

其中 $V_i$ 是自由原子 $i$ 的静电势，对正电子是排斥的；$n_-$ 是包括芯电子在内的各自由原子密度之和；$V_\text{corr}$ 是与电子的关联能（[Puska 和 Nieminen 1983](../reference/references.md#puska1983)）。自由原子为球形、中性，处于原子的基态电子组态，由局域密度近似下的 Dirac 方程得到。晶体中的原子可以有不同的组态：对铂，用 $5d^{10}$ 代替自由原子的 $5d^9 6s^1$，寿命在 `bn` 下增加 1 ps，在 `ap-gga` 下增加 5 ps。

湮没率为

$$
\frac1\tau = \pi r_0^2 c \int |\psi_+|^2\, n_-\, \gamma(n_-, \nabla n_-)\, d\mathbf r ,
$$

其中 $r_0$ 是经典电子半径，$\gamma$ 是正电子处电子密度的增强因子。梯度的作用为

$$
\gamma = 1 + (\gamma_0 - 1)\, e^{-\alpha\epsilon}, \qquad
V_\text{corr} = V_0\, e^{-\alpha\epsilon/3}, \qquad
\epsilon = \frac{|\nabla n_-|^2}{(n_-\, q_\text{TF})^2},
$$

其中 $\gamma_0$ 和 $V_0$ 是均匀电子气的值，$q_\text{TF}$ 是 Thomas–Fermi 屏蔽长度的倒数，$\alpha$ 在 `qmc-gga` 中为 0.063，在 `ap-gga` 和 `bn-gga` 中为 0.22。计算一个原子或芯电子的份额时，用它的密度代替 $n_-$，而 $\gamma$ 不变。

在捕获速率为 $\kappa_j$ 的捕获模型中，寿命和强度为

$$
\frac{1}{\tau_1} = \frac{1}{\tau_b} + \sum_j \kappa_j, \qquad
I_j = \frac{\kappa_j}{1/\tau_1 - 1/\tau_j}, \qquad I_1 = 1 - \sum_j I_j ,
$$

其中 $\tau_b$ 是晶体中的寿命，$\tau_j$ 是陷阱 $j$ 中的寿命（[Tuomisto 和 Makkonen 2013](../reference/references.md#tuomisto2013)）。

!!! quote "请引用"

    原子叠加法请引用 [Puska 和 Nieminen (1983)](../reference/references.md#puska1983)，并引用所用泛函的论文，见[参数](#parameters)。

<!-- translated from 902ad0db995b -->
