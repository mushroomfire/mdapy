# 交换相互作用

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#exchange-interactions)</p>

`exchange` 把铁磁体的磁矩转成过 Γ 点波矢网格上的平面[自旋螺旋](spin-spirals.md)。由它们的能量给出一个原子与各近邻星之间的交换相互作用 J、自旋波刚度，以及平均场近似和无规相近似下的居里温度。每个螺旋只需单原子晶胞的一次自洽场。这样得到的交换相互作用是这些螺旋所描绘的经典 Heisenberg 模型的参数，即磁体的自旋-晶格模型或 Monte Carlo 所需的输入：

<!-- skip-test -->
```python
import numpy as np

import mdapy
from mdapy.calculators import DFT
from mdapy.properties.magnetism import exchange
from mdapy.visualization import plot

# 单原子原胞的 bcc 铁
a = 2.84  # Å
cell = a / 2 * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])
iron = mdapy.System(np.zeros((1, 3)), mdapy.Box(cell), elements=["Fe"])
dft = DFT(1200.0, kpoints=(16, 16, 16), smearing="gaussian", sigma=0.1,
          tolerance=1e-8, magmoms={"Fe": 2.2}, pseudopotentials="pseudo-dojo")  # fmt: skip
result = exchange(iron, dft, mesh=8, log="exchange.log")

print(result.shells.head(4))  # 前四个星的 J，meV
print(result.stiffness[0, 0], "meV Å²")
print(result.curie_mean_field, result.curie_rpa, "K")

# 沿 Γ-H-N-Γ-P 的自旋波
path = np.array(
    [[0, 0, 0], [-0.5, 0.5, 0.5], [0, 0, 0.5], [0, 0, 0], [0.25, 0.25, 0.25]]
)
steps = np.linspace(0.0, 1.0, 41)[:, None]
q = np.concatenate([p + steps * (r - p) for p, r in zip(path[:-1], path[1:])])
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(result.magnons(q))
    ax.set_xticks(41 * np.arange(5) - [0, 0, 0, 0, 1], ["Γ", "H", "N", "Γ", "P"])
    ax.set_ylabel("spin-wave energy (meV)")
    plot.save(fig, "images/exchange-iron", formats=("png",))
```

![铁的自旋波](images/exchange-iron.png)

*由 8 × 8 × 8 波矢网格上的平面螺旋得到的 PBE 下 bcc 铁的自旋波，网格点的能量用交换相互作用插值。朝 H 方向螺旋的磁矩缩小（见[结果](#results)），那里的能量是这些螺旋的能量，而不是可测量的自旋波能量。*

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `system` | System | | 含一个磁性原子的原胞 |
| `calculator` | DFT | | 铁磁体的计算器，`magmoms` 为数值或矢量，不带 `spin_spiral` |
| `mesh` | int32 或 (3,) int32 | | 沿每个倒格矢的螺旋波矢数，过 Γ 点的网格 |
| `stiffness` | bool | True | 是否也计算小 q 螺旋以求自旋波刚度 |
| `log` | str、路径或流 | None | 每个螺旋一行并即时写出，铁磁体在先：波矢、能量、磁矩和步数 |

每个螺旋保持 `magmoms` 磁矩的大小，在垂直于 z 的平面内转动它。先计算铁磁体，以磁矩位于该平面内的旋量计算，使它与螺旋具有相同的能带数以及相同的交换关联。全部计算使用同一个密度截断能（最长螺旋的那个），不用对称性，冷启动。其他设置取计算器的设置，计算结束后计算器保持不变。

k 点网格沿每个矢量必须是螺旋网格的偶数倍，例如螺旋网格为 8 时取 16。这样每个螺旋波矢的一半是一个 k 点，每个螺旋对与铁磁体相同的态取样。螺旋能量在 meV/原子量级，需要像各向异性那样密的网格。只计算晶体操作无法联系起来的螺旋：bcc 的 8 × 8 × 8 网格 512 个中只有 29 个。

设置 `stiffness` 时，还沿晶体操作无法联系起来的方向添加小 q 螺旋：立方晶体中为 [100] 和 [110]。每个方向六个螺旋，直到最短倒格矢的 0.15，给出沿该方向的刚度。刚度张量取与所有这些方向及其像上的刚度最接近的对称张量。立方晶体中它是一个数，沿 [100] 和 [110] 的刚度应相同：两者之差计入 `stiffness_error`。

波矢 **q** 的螺旋中两种自旋位于 **k** − **q**/2 和 **k** + **q**/2。对网格上的螺旋，**q**/2 是一个 k 点。于是每种自旋在自己的波矢处取截断能以内的平面波，在整个网格上就是铁磁体的平面波，螺旋与其[超胞](verification.md#spin-spirals)完全一致。对用于刚度的螺旋，**q**/2 不是 k 点。那样取平面波就与铁磁体的不同，每当某个平面波越过截断能时能量会跳变。这时两种自旋都取 **k** 本身的平面波，使任意 **q** 的螺旋都具有铁磁体的平面波和 k 点，其能量从铁磁体平滑地增长。

螺旋能量是很小的差值。应给自洽场设 1e-8 eV 的容差。刚度对截断能的要求也比交换相互作用高：两种自旋都用 **k** 的平面波时，平面波未能收敛的能量部分会抬高 D。[验证方法](verification.md#exchange-interactions)给出铁的数值；应提高 `encut` 直到 D 不再变化。它对 k 点的要求也更高：铁的 D 在 16³ k 点时为 216 meV Å²，24³ 时为 200，32³ 时为 201，而 J 和居里温度变化最多 2 %。`stiffness_error` 是拟合误差，不包含 k 点不足造成的误差。

D 要除以磁矩，而 PseudoDojo 的模守恒铁赝势磁矩偏大：D 比用 PAW 低 5 到 8 %。周期为八层原子面的螺旋，其能量[几乎不变](verification.md#iron-with-other-pseudopotentials-and-with-elk)；决定最近邻 J 和居里温度的较短螺旋没有做过比较。

## 结果 { #results }

`exchange` 返回一个 `Exchange`，其数组是只读的：

| 名称 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `spirals` | polars.DataFrame | | 每个计算过的螺旋一行：`q1`、`q2`、`q3`（分数），`qx`、`qy`、`qz`（1/Å），`energy`（meV 每磁性原子，相对铁磁体），`moment`（Bohr 磁子，磁性原子球内磁矩的大小），`weight`（其星在网格中所占的份额，网格外为 0）和 `iterations` |
| `shells` | polars.DataFrame | | 每个近邻星一行，由近到远：`n1`、`n2`、`n3`（int32，星中一个矢量的晶格坐标），`x`、`y`、`z`（Å），`distance`（Å），`count`（int32），`J`（meV），`pair_energy`（2 J，meV）和 `inside` |
| `stiffness` | (3, 3) float64 或 None | meV Å² | 自旋波刚度 D：小 **q** 自旋波的能量为 **q** · D **q** |
| `stiffness_error` | float64 或 None | meV Å² | 不同拟合范围和阶数之间 D 沿某方向的最大变化；若张量沿某方向对 D 的偏差更大，则取该偏差 |
| `curie_mean_field` | float64 | K | 平均场近似下的居里温度 |
| `curie_rpa` | float64 或 None | K | 无规相近似下的居里温度；当网格上某个螺旋或它们之间的插值能量等于或低于铁磁体时为 None，并给出警告 |
| `moment` | float64 | Bohr 磁子 | 铁磁体的磁化强度，按每个磁性原子计 |
| `moment_change` | float64 | | 网格上各螺旋中磁性原子磁矩的最大变化，以铁磁体磁矩的分数表示 |
| `mesh` | (3,) int32 | | 螺旋网格 |
| `cell` | (3, 3) float64 | Å | 晶胞矢量（按行） |
| `vectors` | (V, 3) int32 | | 各星中的每个晶格矢量，晶格坐标 |
| `couplings` | (V,) float64 | meV | 每个矢量的 J |

`energy(q)` 给出任意波矢（分数）平面螺旋的能量（meV 每磁性原子）：在网格点上与网格值完全一致，之间用交换相互作用插值。`magnons(q)` 给出自旋波能量 4 `energy(q)` / `moment`（meV）。

交换相互作用由网格能量经 Fourier 求和得到。沿某矢量取 N 个波矢的网格确定 N 倍晶胞超胞内的相互作用。超胞以外的相互作用折叠到内部：一个星的 J 是它按该超胞矢量平移的各个像的 J 之和。位于超胞 Wigner–Seitz 胞边界上的星把其 J 均分给各像，`inside` 为 False。折叠保持所有 J 之和，即网格能量的平均值，它给出平均场居里温度：不同网格之间变化很小，铁的 4 × 4 × 4 螺旋为 1588 K，8 × 8 × 8 为 1583 K。在金属中 J 衰减缓慢且变号，因此较远星的 J 随网格变化。在解读第三个星及更远者之前，应比较两个网格（如 6 和 8）。刚度来自它专用的螺旋，而不是来自 J R² 之和（该和在金属中不收敛）。

螺旋的磁矩大小会弛豫。在 PBE 的铁中，球内磁矩从铁磁态的 2.3 Bohr 磁子降到 N 处的 1.8 和 H 处的 1.3。因此这里的交换相互作用是磁矩弛豫后的平面螺旋能量对应的值（[Rosengaard and Johansson (1997)](../reference/references.md#rosengaard1997) 也从 DFT 螺旋得到它们），而不是铁磁体磁矩小角度转动对应的值，后者由 [Pajda et al. (2001)](../reference/references.md#pajda2001) 的 Green 函数方法给出。`moment_change` 说明相差多少，超过 10 % 时给出警告。

`spiral_energies(system, calculator, q)` 是其下一层：任意波矢（倒格矢分数）平面螺旋相对铁磁体的能量。它的晶胞可以含多个磁性原子，每个按其位置 **x** 转过 2π **q** · **x**。**q**/2 为 k 点的螺旋中，每种自旋用自己的平面波，其他螺旋两种自旋都用 **k** 的平面波，如上。它返回一个 `SpiralEnergies`，包含 `waves`、`cartesian`（1/Å）、`energies`（meV 每磁性原子）、`moments`（每个螺旋中各原子磁矩的大小，Bohr 磁子）、`ferromagnet`（铁磁体的相应值）、`magnetization`（每磁性原子）、`magnetic`（bool，赋了磁矩的原子）和 `iterations`。

## 错误 { #errors }

`exchange` 和 `spiral_energies` 对非 DFT 的计算器以及螺旋不支持的设置抛出 `InvalidParameter`：自旋轨道耦合、DFT+U、`"r2scan"`、`"hse"`、超软或 PAW 赝势、混合精度、约束或弛豫磁矩。没有 `magmoms` 以及波矢形状不是 (Q, 3) 时也抛出。`exchange` 还在晶胞没有磁性原子或多于一个时、网格不是一个或三个正整数（且不能全为 1）时、k 点不是网格的偶数倍时抛出。不收敛的螺旋抛出 `CalculationFailed`。当某个螺旋低于铁磁体时给出警告：此时铁磁体不是这些螺旋的基态，无规相近似不给出居里温度。当仅仅是网格螺旋之间的插值能量低于铁磁体时给出另一个警告：应尝试更密的网格。

## 定义 { #definition }

模型是磁矩单位矢量 **e** 上的经典 Heisenberg 模型，每对计两次，磁矩大小包含在 J 中，J > 0 为铁磁（[Pajda et al. (2001)](../reference/references.md#pajda2001)）：

$$
H = -\sum_{i \neq j} J_{ij}\, \mathbf e_i \cdot \mathbf e_j .
$$

一对的能量为 2J。波矢 **q** 的平面螺旋每磁性原子的能量代价为

$$
\Delta E(\mathbf q) = J(0) - J(\mathbf q), \qquad
J(\mathbf q) = \sum_{\mathbf R \neq 0} J(\mathbf R) \cos(\mathbf q \cdot \mathbf R),
$$

在 $N_q$ 个波矢的网格上，相互作用为

$$
J(\mathbf R) = -\frac{1}{N_q} \sum_{\mathbf q} \Delta E(\mathbf q) \cos(\mathbf q \cdot \mathbf R),
\quad \mathbf R \neq 0 .
$$

自旋波的能量为 $\hbar\omega(\mathbf q) = 4\,\Delta E(\mathbf q) / m$，$m$ 是以 Bohr 磁子为单位的磁矩（[Halilov et al. (1998)](../reference/references.md#halilov1998)），小 q 时 $\hbar\omega = \mathbf q \cdot D\, \mathbf q$。沿每个方向的 D 是把 $D q^2 + b q^4 + c q^6$ 拟合到沿该方向的六个螺旋得到的。居里温度是经典自旋的值：

$$
k_B T_C^{\mathrm{MFA}} = \frac{2}{3} \bigl\langle \Delta E(\mathbf q) \bigr\rangle, \qquad
k_B T_C^{\mathrm{RPA}} = \frac{2}{3} \Bigl\langle \frac{1}{\Delta E(\mathbf q)} \Bigr\rangle^{-1},
$$

平均取遍布里渊区。第一式是网格螺旋能量的平均值。对第二式，ΔE 插值到沿每个矢量 32、64 和 128 个波矢、不含 Γ 的网格上，再外推到无限密网格。不计算每个晶胞含多个磁性原子的情形、锥形螺旋以及固定大小磁矩的情形，也不计算无规相近似以外的居里温度修正。自旋轨道耦合带来的 [Dzyaloshinskii–Moriya 相互作用](dmi.md)有单独的页面。

<!-- translated from 65aebfb1a6ce -->
