# 所有磁性原子之间的交换作用

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#exchange-between-all-magnetic-atoms)</p>

`pair_exchange` 计算晶胞中所有磁性原子之间的交换相互作用 J。磁体可以是反铁磁体、亚铁磁体、合金或铁磁体。所有 J 都由磁性晶胞的一次自洽计算得到，不需要超胞，也不需要[自旋螺旋](spin-spirals.md)。

结果可以用于计算[自旋波](../properties/spin-waves.md)、对磁矩做[蒙特卡洛模拟](../simulation/spin-monte-carlo.md)，或做[自旋-晶格动力学](../simulation/spin-lattice.md)。

下面以 MnO 为例。低于 120 K 时，它的锰磁矩形成反铁磁体：磁矩相互平行的原子面沿 [111] 交替排列，同时晶体沿这个方向略微压缩：

<!-- skip-test -->
```python
import numpy as np

import mdapy
from mdapy.calculators import DFT, SpinHamiltonian
from mdapy.properties.magnetism import pair_exchange, spin_waves
from mdapy.visualization import plot

# MnO 的磁性晶胞：两个磁矩相反的锰原子
squeeze = (np.eye(3) - 0.005) / 0.985 ** (1 / 3)  # 沿 [111]，体积不变
cell = 4.445 * np.array([[1, 0.5, 0.5], [0.5, 1, 0.5], [0.5, 0.5, 1]]) @ squeeze  # Å
places = np.array([[0, 0, 0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]])
crystal = mdapy.System(places @ cell, mdapy.Box(cell), elements=["Mn", "Mn", "O", "O"])
dft = DFT(1200.0, kpoints=(6, 6, 6), smearing="gaussian", sigma=0.05, tolerance=1e-8,
          magmoms=[5, -5, 0, 0], hubbard={"Mn": ("3d", 4.0)}, pseudopotentials="pseudo-dojo")  # fmt: skip
result = pair_exchange(crystal, dft, mesh=3, log="exchange.log")

print(result.shells.select("first", "second", "distance", "count", "J", "J_bare"))

# 自旋波
model = SpinHamiltonian(result, cutoff=7.0)
waves = spin_waves(result.system, model)
path = [[("Γ", (0, 0, 0)), ("Z", (0.5, 0.5, 0.5)), ("F", (0.5, 0.5, 0)),
         ("Γ", (0, 0, 0)), ("L", (0.5, 0, 0))]]  # fmt: skip
with plot.style():
    fig, ax = plot.figure("single")
    plot.band_structure(waves.band_structure(path), ax=ax)
    plot.save(fig, "images/pair-exchange-mno", formats=("png",))
```

表的前几行如下，单位为 meV：

| `first` | `second` | `distance` (Å) | `count` | `J` | `J_bare` |
|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 3.127 | 6 | −4.21 | −3.71 |
| 0 | 0 | 3.159 | 6 | −3.45 | −2.78 |
| 1 | 1 | 3.159 | 6 | −3.45 | −2.78 |
| 0 | 1 | 4.445 | 6 | −2.84 | −3.12 |
| 0 | 0 | 5.399 | 6 | −0.03 | 0.00 |

![MnO 的自旋波](images/pair-exchange-mno.png)

*MnO 的自旋波，由 PBE、U = 4 eV 的 J 得到。每条线是两个重合的波，分别对应两种磁矩方向。结构取自 [Jacobsson 等 (2013)](../reference/references.md#jacobsson2013)。*

`first` 和 `second` 是 `result.system` 的行号，这个体系只包含磁性原子。原子 0 和 1 的磁矩相反。J 为负时，磁矩倾向于反平行。

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `system` | System | | 磁性晶胞 |
| `calculator` | DFT | | 计算这种磁序的计算器，`magmoms` 为数值。在其中有磁矩的原子就是磁性原子 |
| `mesh` | int32 或 (3,) int32 | | 沿每个倒格矢的波矢个数，必须能整除 k 点数 |
| `follow` | str 或 str 的元组 | `()` | 磁矩由其他原子[感应](#atoms-that-are-not-held)产生的元素 |
| `bands` | int32 | `None` | 每种自旋的能带数。默认是占据能带数的十倍，且至少 100 |
| `log` | str、路径或输出流 | `None` | 日志写到哪里。每个波矢一行，每行立即写出 |

## J 与 J_bare { #j-and-j_bare }

能量采用经典 Heisenberg 模型的形式，**e** 是沿实际磁矩方向的单位矢量。每对原子计算两次，磁矩的大小包含在 J 中，J > 0 为铁磁：

$$
E = -\sum_{i \ne j} J_{ij}\, \mathbf{e}_i \cdot \mathbf{e}_j
$$

`pair_exchange` 对每对原子给出两个数值，它们回答两个不同的问题。

- **`J`**：把各原子的磁矩固定在与轴成小角度的方向上，其他电子都跟随，直到能量最低。这就是磁矩转动小角度的能量，也是 [`constrain_moments`](constraints.md) 得到的能量。[`SpinHamiltonian`](../simulation/spin-lattice.md#parameters) 和 `spin_waves` 使用这个 J。
- **`J_bare`**：每个原子内的场整体转动，其他一切都不跟随。这就是磁力定理，大多数用 DFT 计算交换相互作用的论文使用它（[Solovyev (2021)](../reference/references.md#solovyev2021) 讨论了这两种 J）。与这些论文的数值比较时，请用它。

两者可能相差很大：

| 晶体 | 原子对 | `J` (meV) | `J_bare` (meV) |
|---|---|---:|---:|
| 铁，LDA | 最近邻 | 14.3 | 15.2 |
| | 次近邻 | 11.4 | 8.7 |
| 铁，PBE | 最近邻 | 9.0 | 13.9 |
| | 次近邻 | 15.8 | 11.1 |
| FeCo，LDA | Fe–Co，最近邻 | 38.8 | 25.2 |
| | Fe–Fe，次近邻 | −3.1 | 2.4 |

两者在长波处也不同。用 LDA 计算铁时，波矢为 (0 0 ⅛) 的波，按 `J` 算每个原子的能量是 16.1 meV，按 `J_bare` 算是 19.0 meV。原子内部的磁化并不完全作为一个整体转动：它的变化还包含一个小的偶极分量，随波矢增大。`J` 允许这个分量跟随变化，`J_bare` 不允许，所以两者给出的自旋波刚度也不同。

对于高能量的自旋波，哪一种更接近实验测量，目前还没有定论，MDAPY 也没有与这样的实验比较过。如果要使用 `J_bare`，请自己传入各个键：

<!-- skip-test -->
```python
bonds = result.bonds
vectors = bonds.select("x", "y", "z").to_numpy()  # Å
types = bonds.select("first", "second").to_numpy() + 1
couplings = 1e-3 * bonds["J_bare"].to_numpy()  # eV
bare = SpinHamiltonian((vectors, couplings, types), cutoff=7.0)
```

!!! warning "论文使用别的约定"
    许多论文写作 E = Σ J **S** · **S**，其中 S 是自旋，每对原子只计算一次，符号也相反。它们的 J 换算到这里是 −J S² / 2。如果每对原子计算两次，则是 −J S²。

### 为什么 `exchange` 给出不同的数值 { #why-exchange-gives-other-numbers }

[`exchange`](exchange.md) 把磁矩转过很大的角度，相邻原子之间最大可达 180°，磁矩的大小也随之变化。`pair_exchange` 则从你计算的磁序出发，只转动无穷小的角度。如果磁体严格符合 Heisenberg 模型，两者应当相同。铁并不是这样：

| 波矢 | `exchange`，自旋螺旋 (meV) | 由 `J` 得到 (meV) | 由 `J_bare` 得到 (meV) |
|---|---:|---:|---:|
| (0 0 ⅛) | 15.6 | 16.7 | 21.6 |
| (0 0 ¼) | 79.0 | 47.1 | 68.4 |
| (0 0 ½)，N | 240.8 | 159.4 | 181.4 |
| (½ ½ −½)，H | 504.4 | 127.4 | 207.6 |

*bcc 铁的平面自旋螺旋平均每个原子的能量，PBE，16³ 个 k 点：分别由 `exchange` 直接计算，以及由 `pair_exchange` 的相互作用得到。*

只有对最长的波，即相邻原子之间最多转过 45° 时，由 `J` 得到的能量才与自旋螺旋大致相同。在 N 点和 H 点的自旋螺旋中，铁的磁矩还分别缩小 21% 和 43%。

因此，J 只属于计算它时的磁序。不要把铁磁体的 J 用于同一晶体的反铁磁体。对于加了 +U 的 MnO，模型更符合实际：每个磁性晶胞中，铁磁体比反铁磁体高 158 meV，由反铁磁体的 J 预测的是 163 meV。

## 不固定磁矩的原子 { #atoms-that-are-not-held }

**非磁性原子**，例如 MnO 中的氧，在 `magmoms` 中不给磁矩。它们没有 J。它们的电子跟随磁性原子的磁矩，经过它们的超交换作用已包含在 J 中。

**感应磁矩。** FePt 中的铂有磁矩，只是因为铁使它极化。应在 `magmoms` 中给它磁矩，并在 `follow` 中写上这种元素：

<!-- skip-test -->
```python
a, c = 2.726, 3.793  # Å
alloy = mdapy.System(
    np.array([[0, 0, 0], [a / 2, a / 2, c / 2]]),
    mdapy.Box(np.diag([a, a, c])),
    elements=["Fe", "Pt"],
)
dft = DFT(1200.0, kpoints=(12, 12, 8), smearing="gaussian", sigma=0.1, tolerance=1e-8,
          magmoms={"Fe": 3.0, "Pt": 0.4}, pseudopotentials="pseudo-dojo")  # fmt: skip
result = pair_exchange(alloy, dft, mesh=4, follow="Pt")
```

这时铂随铁原子的转动而转动，它的那部分能量包含在铁原子之间的 J 中，它的磁矩在 `result.system` 中加到铁的磁矩上。如果某个被固定的原子磁矩小于 0.3 μ<sub>B</sub>，`pair_exchange` 会发出警告。

## 选择参数 { #choosing-the-settings }

**网格和 k 点。** 沿某个矢量有 N 个波矢的网格，只能分辨 N 个晶胞的超胞以内的 J。更远的 J 会折叠到超胞以内的 J 上。绝缘体需要的波矢很少，金属需要很多：在使用第二近邻以外的 J 之前，应比较两种网格。k 点数必须是网格的倍数。金属所需的 k 点与计算[磁各向异性](magnetic-anisotropy.md)时一样密。

**能带。** 默认的能带数使近邻 J 的误差小于 2%。能带越多，所需的时间和内存越多。具体数值见[验证方法](verification.md#how-the-defaults-were-chosen)。

**球。** 磁矩固定在原子周围的球内，与 `constrain_moments` 使用的球相同。计算器的 `moment_radius` 可以改变球的半径。

**时间和内存。** 上面的例子在 NVIDIA V100 上需要 6 分钟，几乎全部用于对称性留下的六个波矢。晶胞中只有一个原子的铁，16³ 个 k 点、网格为 8 时需要 5 分钟。时间随 k 点数和波矢数增加，并随晶胞增大而迅速增加。每个 k 点都要把平面波的整个矩阵对角化，所以平面波超过约 10 000 个的晶胞需要显存很大的 GPU。

## 结果 { #results }

`pair_exchange` 返回一个 `PairExchange`，其中的数组是只读的：

| 名称 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `system` | System | | 磁性原子。`magmoms` 是它们的磁矩，由整个空间划分给各原子得到，总和是晶胞的磁化强度。每个原子有自己的 `type` |
| `shells` | polars.DataFrame | | 每组对称性等价的键一行，由近到远：其中一个键的 `first`、`second`、`n1`、`n2`、`n3`、`x`、`y`、`z`、`distance`，以及 `count`（int32，`first` 有多少个这样的键）、`J`、`J_bare`、`pair_energy`（2 J）和 `inside`（bool，见下文） |
| `bonds` | polars.DataFrame | | 每个键，两个方向都有：`first`、`second`（int32，`system` 的行号），`n1`、`n2`、`n3`（int32，第二个原子所在的晶胞），`x`、`y`、`z`（Å，指向第二个原子的矢量），`distance`（Å），`J` 和 `J_bare`（meV） |
| `moments` | (N,) float64 | Bohr 磁子 | 球内的磁矩，即被固定的磁矩 |
| `waves` | (Q, 3) float64 | | 波矢，以倒格矢的分数表示 |
| `matrices` | (Q, N, N) complex128 | meV | `J` 在 `waves` 中每个波矢处的傅里叶和 |
| `sum_rule` | float64 | meV | 所有磁矩一起转动时，能量偏离零的大小。没有计入的能带所缺少的部分，主要是每个原子与自身的作用，它不属于任何 J |
| `bands`、`mesh` | int32、(3,) int32 | | 所用的每种自旋的能带数和网格 |

如果一个键正好落在网格的超胞边界上，它的 J 就平均分给距离相同的各个镜像，`inside` 为 False。

## 错误 { #errors }

以下情况 `pair_exchange` 抛出 `InvalidParameter`：

- 计算器不是 `DFT`，没有 `magmoms`，或有不支持的设置：自旋轨道耦合、矢量磁矩、自旋螺旋、`"r2scan"`、`"hse"`、超软或 PAW 赝势、`constrain_moments`、`relax_moments`、`total_magnetization`、`charge`、`electron_temperature`、激发，以及 `"methfessel-paxton"` 和 `"marzari-vanderbilt"` 展宽；
- 盒子没有在所有方向上都取周期性边界；
- 网格不能整除 k 点数；
- `follow` 中有没有磁矩的元素，或包含了所有磁性元素；
- 能带数太少，容纳不下电子，或 GPU 的显存放不下这些能带。

如果磁矩转动一个小角度会使能量降低，它会发出警告。这时对这些相互作用来说，该磁序不是基态，`spin_waves` 会拒绝它。结果仍会返回，因为从它的 J 可以看出磁矩倾向于哪种磁序。

## 计算方法 { #how-it-is-computed }

MDAPY 在共线计算的势场中计算能带，再由能带得到：场有微小变化时，磁化强度在垂直于轴的方向上如何响应。同一个原子内，电子转过的角度可以随位置变化。这种变化用光滑函数描述，所含的球谐函数最高到 l = 4。对于 PBE 和 PBEsol，交换关联场的变化包含梯度项，与[非共线计算](noncollinear.md)相同。使用 `hubbard` 时，轨道的占据也随之转动。`J` 是磁矩固定时由响应得到的，方法由 [Solovyev (2021)](../reference/references.md#solovyev2021) 提出；`J_bare` 与 [Durhuus 等 (2023)](../reference/references.md#durhuus2023) 一样在平面波中计算。

<!-- translated from aadbd8072b99 -->
