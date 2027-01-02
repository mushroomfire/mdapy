# 交换相互作用

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#exchange-interactions)</p>

`exchange` 计算铁磁体的交换相互作用 J，晶胞中只能有一个磁性原子。结果可以用作[自旋-晶格模型](../simulation/spin-lattice.md)或[自旋蒙特卡洛](../simulation/spin-monte-carlo.md)模拟的输入：`SpinHamiltonian(result, cutoff)`。`exchange` 还返回自旋波的刚度，以及用平均场和无规相近似两种方法得到的居里温度。反铁磁体和晶胞中有几个磁性原子的其他磁体，请用 [`pair_exchange`](pair-exchange.md)。

为得到 J，`exchange` 把磁矩转成平面[自旋螺旋](spin-spirals.md)，在经过 Γ 点的波矢网格上计算它们的能量。如果一个经典 Heisenberg 模型具有相同的能量，它的相互作用就是 J。对称性等价的一组近邻称为一个近邻星（star），每个近邻星有一个 J。每个自旋螺旋需要对原胞做一次自洽计算：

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

print(result.shells.head(4))  # 前四个近邻星的 J，meV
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

*用 PBE 计算的 bcc 铁的自旋波，由 8 × 8 × 8 波矢网格上的平面自旋螺旋得到。网格点之间由交换相互作用插值。靠近 H 点时，自旋螺旋的磁矩变小（见[磁矩大小的变化](#moments-that-change-size)），所以那里的能量属于自旋螺旋，而不是实验可以测到的自旋波。*

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `system` | System | | 原胞，含一个磁性原子 |
| `calculator` | DFT | | 用于铁磁体的计算器，`magmoms` 为数值或矢量，不设置 `spin_spiral` |
| `mesh` | int32 或 (3,) int32 | | 自旋螺旋的波矢沿每个倒格矢的个数；网格包含 Γ 点 |
| `stiffness` | bool | True | 同时计算小 **q** 的自旋螺旋，以得到自旋波刚度 |
| `log` | str、路径或输出流 | None | 日志写到哪里。每个自旋螺旋一行，铁磁体在最前面，写有波矢、能量、磁矩和步数；每行立即写出 |

## 选择参数 { #choosing-the-settings }

**k 点。** 沿每个矢量，k 点网格必须是自旋螺旋网格的偶数倍，例如自旋螺旋网格为 8 时取 16。这样，每个自旋螺旋波矢的一半都是 k 点，每个自旋螺旋采样的态与铁磁体相同。自旋螺旋的能量只有几 meV/原子，所以需要与计算磁各向异性同样密的网格。

**收敛标准。** 这些能量是很小的差值，所以计算器的 `tolerance` 应取 1e-8 eV。

**刚度。** 刚度 D 的要求比 J 和居里温度更高：

- 需要更高的 `encut`，因为截断能没有收敛时 D 偏大。应提高 `encut`，直到 D 不再变化。铁的数据见[验证方法](verification.md#exchange-interactions)；
- 需要更多 k 点。铁的 D 在 16³ 个 k 点时为 216 meV Å²，24³ 时为 200，32³ 时为 201，而 J 和居里温度最多只变化 2%。`stiffness_error` 只是拟合的误差，不包括 k 点引起的误差。

**铁的赝势。** PseudoDojo 的模守恒铁赝势使磁矩偏大。D 要除以磁矩，所以比 PAW 的结果低 5% 到 8%。周期为八层原子的自旋螺旋，能量[几乎不变](verification.md#iron-with-other-pseudopotentials-and-with-elk)。最近邻的 J 和居里温度由更短的自旋螺旋决定，这些还没有比较过。

## 自旋螺旋怎样计算 { #how-the-spirals-are-computed }

`exchange` 先计算铁磁体，使用旋量，磁矩位于垂直于 z 的平面内。自旋螺旋的磁矩也在这个平面内转动，初始大小都取 `magmoms` 给定的值。因此铁磁体和自旋螺旋使用同一类能带、同样的交换关联。所有计算都不用对称性，从自由原子开始，并使用同一个密度截断能：如果你设置了 `ecutrho` 就用这个值，否则取最长波矢所需的值。其他设置与你的计算器相同，`exchange` 不会修改这个计算器。

只计算在晶体对称操作下互不等价的自旋螺旋。以 bcc 为例，8 × 8 × 8 网格的 512 个波矢只需计算 29 个，其中一个是 Γ 点处的铁磁体。

**用于刚度的自旋螺旋。** 设置 `stiffness` 时，`exchange` 沿每个互不等价的方向增加六个小 **q** 的自旋螺旋。立方晶体的这些方向是 [100] 和 [110]。它们的长度最大为最短倒格矢的 0.15 倍，由此得到沿该方向的刚度。张量 D 是最符合所有这些方向及其等价方向的对称张量。立方晶体的 D 只有一个数值，[100] 和 [110] 的刚度应当相同，两者的差别会计入 `stiffness_error`。

**平面波。** 自旋螺旋的两种自旋，波矢分别为 **k** − **q**/2 和 **k** + **q**/2。

- 对网格上的自旋螺旋，**q**/2 是 k 点。每种自旋使用自己波矢处截断能以内的平面波。就整个网格而言，这些平面波与铁磁体相同，自旋螺旋的结果与相应的[超胞](verification.md#spin-spirals)严格一致。
- 对用于刚度的自旋螺旋，**q**/2 不是 k 点。如果仍这样选取，每当有平面波越过截断能，能量就会跳变。因此两种自旋都使用 **k** 本身的平面波。这样自旋螺旋的 k 点和平面波与铁磁体相同，能量从铁磁体的值开始平滑增加。

## 结果 { #results }

`exchange` 返回一个 `Exchange`，其中的数组是只读的：

| 名称 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `spirals` | polars.DataFrame | | 每个计算过的自旋螺旋一行：`q1`、`q2`、`q3`（分数），`qx`、`qy`、`qz`（1/Å），`energy`（相对于铁磁体，meV/磁性原子），`moment`（Bohr 磁子，磁性原子球内磁矩的大小），`weight`（它的等价波矢占网格的比例，不在网格上时为 0）和 `iterations` |
| `shells` | polars.DataFrame | | 每个近邻星一行，由近到远：`n1`、`n2`、`n3`（int32，星内一个矢量的晶格坐标），`x`、`y`、`z`（Å），`distance`（Å），`count`（int32），`J`（meV），`pair_energy`（2 J，meV）和 `inside`（bool，见[下文](#the-range-of-j)） |
| `stiffness` | (3, 3) float64 或 None | meV Å² | 自旋波刚度 D：小 **q** 的自旋波能量为 **q** · D **q** |
| `stiffness_error` | float64 或 None | meV Å² | 取下面两者中较大的：改变拟合范围或阶数时，D 沿某一方向的最大变化；张量与某一方向的 D 之间的最大差别 |
| `curie_mean_field` | float64 | K | 平均场近似的居里温度 |
| `curie_rpa` | float64 或 None | K | 无规相近似的居里温度。如果网格上某个自旋螺旋的能量，或者网格点之间插值得到的能量，不高于铁磁体，则为 None 并发出警告 |
| `moment` | float64 | Bohr 磁子 | 铁磁体中平均每个磁性原子的磁化强度 |
| `moment_change` | float64 | | 网格的各个自旋螺旋中，磁性原子磁矩的最大变化，以它在铁磁体中的磁矩为 1 |
| `mesh` | (3,) int32 | | 自旋螺旋的网格 |
| `cell` | (3, 3) float64 | Å | 晶胞矢量，每行一个 |
| `vectors` | (V, 3) int32 | | 所有近邻星的全部格矢，以晶格坐标表示 |
| `couplings` | (V,) float64 | meV | `vectors` 中每个格矢的 J |

有两个方法可以计算任意波矢处的结果，波矢以倒格矢的分数表示：

- `energy(q)` 返回平面自旋螺旋的能量，单位 meV/磁性原子。它在网格点上是精确的，在网格点之间由交换相互作用插值。
- `magnons(q)` 返回自旋波的能量，即 4 `energy(q)` / `moment`，单位 meV。想看磁矩在其中怎样运动，可以制作[自旋波的视频](../analysis/visualization/vibrations-and-moments.md#spin-waves)。要加上各向异性或磁场，或计算中子的强度，把结果传给 [`spin_waves`](../properties/spin-waves.md)。

### J 的作用范围 { #the-range-of-j }

J 由网格上的能量经傅里叶求和得到。沿某个矢量有 N 个波矢的网格，只能分辨 N 个晶胞的超胞以内的相互作用。更远的相互作用会折叠到超胞以内：一个近邻星的 J，是它在各个超胞中的镜像的 J 之和。如果一个近邻星正好落在超胞 Wigner–Seitz 原胞的边界上，J 就平均分给它的各个镜像，`inside` 为 False。

金属的 J 随距离衰减很慢，而且会变号，所以较远近邻星的 J 与网格有关。在使用第三个或更远的近邻星的 J 之前，应比较两种网格，例如 6 和 8。

折叠时，原子与它自身在各超胞中的镜像之间的 J 会丢失，除此之外，所有 J 之和保持不变。剩下的这个和等于网格上能量的平均值，由它得到平均场的居里温度。所以这个温度随网格变化很小：铁在 4 × 4 × 4 网格上为 1588 K，在 8 × 8 × 8 网格上为 1583 K。刚度由专门的自旋螺旋得到，不是由 J R² 求和得到，因为金属的这个求和不收敛。

### 磁矩大小的变化 { #moments-that-change-size }

自旋螺旋中磁矩的大小没有固定，会发生变化。以 PBE 计算的铁为例，球内的磁矩在铁磁体中为 2.3 Bohr 磁子，在 N 点降到 1.8，在 H 点降到 1.3。`exchange` 得到的 J 描述的是磁矩大小可以弛豫的平面自旋螺旋的能量。[Rosengaard 和 Johansson (1997)](../reference/references.md#rosengaard1997) 的 J 也由 DFT 计算的自旋螺旋得到。如果让铁磁体的磁矩只转动很小的角度，得到的是另一种 J，与 `exchange` 的不同。[`pair_exchange`](pair-exchange.md#why-exchange-gives-other-numbers) 和 [Pajda 等 (2001)](../reference/references.md#pajda2001) 的格林函数方法计算的是那一种。`moment_change` 表示变化有多大，超过 10% 时 `exchange` 会发出警告。

## 单个自旋螺旋的能量 { #energies-of-single-spirals }

`spiral_energies(system, calculator, q)` 是 `exchange` 内部调用的函数。它返回任意波矢的平面自旋螺旋相对于铁磁体的能量，**q** 以倒格矢的分数表示。晶胞可以有几个磁性原子，位于 **x** 的原子转过 2π **q** · **x**。[平面波](#how-the-spirals-are-computed)的选取方法与上面相同，取决于 **q**/2 是不是 k 点。

结果是一个 `SpiralEnergies`，包含：

- `waves`，以及以 1/Å 为单位的 `cartesian`；
- `energies`，单位 meV/磁性原子；
- `moments`，每个自旋螺旋中每个原子磁矩的大小；`ferromagnet`，铁磁体中磁矩的大小。单位都是 Bohr 磁子；
- `magnetization`，铁磁体中平均每个磁性原子的磁化强度；
- `magnetic`，每个原子一个 bool，表示这个原子是否设置了磁矩；
- `iterations`。

## 错误 { #errors }

在以下情况下，`exchange` 和 `spiral_energies` 会抛出 `InvalidParameter`：

- 计算器不是 `DFT`，或者没有设置 `magmoms`；
- 计算器使用了自旋螺旋不支持的设置：自旋轨道耦合、DFT+U、`"r2scan"`、`"hse"`、超软或 PAW 赝势、混合精度、`total_magnetization`、约束磁矩或弛豫磁矩；
- `spiral_energies` 的波矢形状不是 (Q, 3)。

`exchange` 在以下情况下也会抛出 `InvalidParameter`：

- 晶胞中没有磁性原子，或者多于一个；
- 网格不是一个或三个正整数，或者三个都是 1；
- k 点数不是网格的偶数倍。

有自旋螺旋不收敛时，两个函数都会抛出 `CalculationFailed`。

如果某个自旋螺旋的能量低于铁磁体，`exchange` 会发出警告。这说明铁磁体不是基态，无规相近似得不到居里温度。如果只是网格点之间插值得到的能量低于铁磁体，它也会发出警告，这时应换用更密的网格。

## 定义 { #definition }

所用模型是磁矩单位矢量 **e** 的经典 Heisenberg 模型。每个原子对计入两次，磁矩的大小包含在 J 中，J > 0 为铁磁耦合（[Pajda 等 2001](../reference/references.md#pajda2001)）：

$$
H = -\sum_{i \neq j} J_{ij}\, \mathbf e_i \cdot \mathbf e_j .
$$

所以一个原子对的耦合为 2J。波矢为 **q** 的平面自旋螺旋，平均每个磁性原子的能量为

$$
\Delta E(\mathbf q) = J(0) - J(\mathbf q), \qquad
J(\mathbf q) = \sum_{\mathbf R \neq 0} J(\mathbf R) \cos(\mathbf q \cdot \mathbf R),
$$

在有 $N_q$ 个波矢的网格上，相互作用为

$$
J(\mathbf R) = -\frac{1}{N_q} \sum_{\mathbf q} \Delta E(\mathbf q) \cos(\mathbf q \cdot \mathbf R),
\quad \mathbf R \neq 0 .
$$

自旋波的能量为 $\hbar\omega(\mathbf q) = 4\,\Delta E(\mathbf q) / m$，其中 $m$ 是以 Bohr 磁子为单位的磁矩（[Halilov 等 1998](../reference/references.md#halilov1998)）。**q** 很小时，$\hbar\omega = \mathbf q \cdot D\, \mathbf q$。为得到某个方向的 D，用 $D q^2 + b q^4 + c q^6$ 拟合沿这个方向的六个自旋螺旋的自旋波能量。居里温度是经典自旋的结果：

$$
k_B T_C^{\mathrm{MFA}} = \frac{2}{3} \bigl\langle \Delta E(\mathbf q) \bigr\rangle, \qquad
k_B T_C^{\mathrm{RPA}} = \frac{2}{3} \Bigl\langle \frac{1}{\Delta E(\mathbf q)} \Bigr\rangle^{-1},
$$

其中的平均对布里渊区进行。第一个平均取自网格上的自旋螺旋。第二个平均则把 ΔE 插值到沿每个矢量有 32、64 和 128 个波矢的网格上，不含 Γ 点，再外推到无限密的网格。

`exchange` 不支持每个晶胞有几个磁性原子、锥形自旋螺旋，也不支持固定磁矩的大小；除无规相近似外，它不对居里温度做其他修正。由自旋轨道耦合引起的 [Dzyaloshinskii–Moriya 相互作用](dmi.md)另有一页。

<!-- translated from fe84a6df9d2d -->
