# 缺陷的激发态

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#excited-states)</p>

色心是能吸收和发射光的缺陷：一个电子在它位于带隙中的两个能级之间跃迁。`DFT(excitation=...)` 用 delta-SCF 方法计算这个电子跃迁之后的晶胞。轨道及其占据数由你指定。MDAPY 使密度和能带与这些占据数自洽，再返回激发态的能量、力和维里。

由此可以得到吸收和发射的能量、缺陷吸收光之后弛豫到的结构，以及零声子线。

## 指定空穴和电子 { #naming-the-hole-and-the-electron }

`excitation` 是一个字典，键是轨道，值是占据数的变化。一个轨道写成自旋和一个编号，编号从基态中该自旋的最高占据能带算起：

| 轨道 | 能带 |
|---|---|
| `("down", 0)` | 自旋向下的最高占据能带 |
| `("down", 1)`, `("down", 2)` | 最低的空带和它上面的一条 |
| `("down", -1)` | 最高占据能带下面的一条 |

`{("down", 0): -1, ("down", 1): 1}` 把自旋向下的电子从最高占据能带移到最低空带。各变化之和必须为零，变化之后每个轨道的占据数必须在 0 到 1 之间。在 `"down"` 和 `"up"` 之间移动一个电子，磁矩改变 2。

编号所依据的基态中，每种自旋都填满各自最低的能带。因此必须设置 `smearing="fixed"` 和 `total_magnetization=M`（[固定总磁矩](fixed-moment.md)）。`total_magnetization` 始终是基态的磁矩。激发态的磁矩在 `last["magnetization"]` 中。

## 氮-空位色心 { #the-nitrogen-vacancy-centre }

金刚石中带负电的氮-空位色心，基态是三重态。它在带隙中有一个占满的能级 a₁ 和一个二重简并的能级 e，后者有两个自旋向上的电子。光把自旋向下的电子从 a₁ 激发到 e。例子使用有 64 个格点的立方晶胞，并多加一个电子（[带电晶胞](charged-cells.md)）：

<!-- skip-test -->
```python
import numpy as np

from mdapy import System
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.simulation import minimize

diamond = build_crystal("diamond", 3.567, elements="C", repeat=(2, 2, 2))  # 64 个原子
distance = np.linalg.norm(diamond["positions"] - 3.567, axis=1)  # 到中间原子的距离
crystal = diamond.filter(distance > 0.1)  # 63 个原子
near = np.flatnonzero(distance[distance > 0.1] < 1.6)  # 空位周围
elements = np.full(len(crystal), "C")
elements[near[0]] = "N"
center = System(crystal["positions"], crystal.box, elements=list(elements))
moments = np.zeros(len(center))
moments[near[1:]] = 0.7  # 在空位周围的三个碳原子上

options = dict(
    kpoints=(1, 1, 1),
    smearing="fixed",
    charge=-1,
    total_magnetization=2,
    magmoms=moments,
    restart=True,
)
ground = DFT(800.0, **options)
at_ground = minimize(center, ground, max_force=0.01).system
lowest = ground.compute(at_ground).energy

halves = {("down", 0): -1, ("down", 1): 0.5, ("down", 2): 0.5}
excited = DFT(800.0, excitation=halves, **options)
excited.compute(at_ground)
excited.last["excitation_energy"]  # 1.887 eV，垂直吸收

at_excited = minimize(at_ground, excited, max_force=0.01).system
highest = excited.compute(at_excited).energy
highest - lowest  # 1.750 eV，零声子线
highest - ground.compute(at_excited).energy  # 1.624 eV，垂直发射
```

![氮-空位色心的能级和能量](images/excited-states-nv.png)

*两个态的能量，沿弛豫后的基态（0）到弛豫后的激发态（0.41 Å amu<sup>1/2</sup>，每个原子按质量的平方根加权）的连线变化。光在第一个结构处被吸收，在第二个结构处发射。*

| PBE，eV | 吸收 | 零声子线 | 发射 |
|---|---|---|---|
| 63 个原子，两个 e 轨道各半个电子 | 1.887 | 1.750 | 1.624 |
| 63 个原子，电子在一个 e 轨道中 | 1.914 | 1.747 | 1.599 |
| 512 个格点的晶胞（[Gali 等 2009](../reference/references.md#gali2009)） | 1.910 | 1.706 | 1.534 |
| 实验值，引自该文 | 2.180 | 1.945 | 1.760 |

64 个格点的晶胞只是一个一分钟就能算完的例子，结果没有收敛。在这个晶胞中，缺陷周围的弛豫与它的周期镜像周围的弛豫连在一起。文献中的晶胞大八倍，得到的零声子线低 0.04 eV，发射能量低 0.09 eV。

这里的零声子线是两个能量极小值之差。实验测得的谱线还包含两个态的零点能之差，这里没有计算。谱线旁边的声子边带见[缺陷发光](../properties/luminescence.md)。

## 简并能级的两个伙伴态 { #the-two-partners-of-a-degenerate-level }

二重简并的能级由两个能量相同的轨道组成，它们互为伙伴态。电子有两种放法，分别回答不同的问题：

- **每个伙伴态各放半个电子**，`{("down", 0): -1, ("down", 1): 0.5, ("down", 2): 0.5}`。密度保持缺陷的对称性，而且无论能带恰好是伙伴态的哪种组合，结果都相同。在对称结构处计算垂直吸收，以及做保持对称性的弛豫时，用这种放法。
- **整个电子放在一个伙伴态中**，`{("down", 0): -1, ("down", 1): 1}`。这时密度的对称性低于缺陷，原子也随之移动，这就是 Jahn-Teller 畸变。在对称结构处，畸变的方向是任意的，所以弛豫之前应让原子稍微偏离。在上面的晶胞中，畸变使能量降低 31 meV。

占据数相同的轨道作为一个空间一起跟踪。因此伙伴态之间相互混合不会改变任何结果。

整个电子放在一个伙伴态中时，两个能级很接近，并会随原子的移动而交叉。在交叉点附近，势的微小变化就会使两条能带混合，密度在相邻两步之间可能变化很大。因此，如果有能带与所跟踪的轨道相差不到 0.14 eV（0.005 hartree），MDAPY 就先固定轨道的方向，让密度稳定下来，再继续转动轨道，直到它不再转动。这样，能量会降到最佳伙伴态的能量。在对称结构处，这大约需要四十步，而每个伙伴态各放半个电子时需要十步。在弛豫的后续各步中，它所需的步数几乎不比各放半个电子时多。

## 如何跟踪轨道 { #how-an-orbital-is-followed }

**为什么需要跟踪。** 能级被清空时，能量下降；被填充时，能量上升。原因是电子与自身的相互作用，对局域的能级，它可达一个电子伏特中相当大的一部分。能带的顺序随之改变。到了下一步，编号相同的能带可能已经是另一个轨道，空穴就会在轨道之间跳动。

**MDAPY 的做法。** MDAPY 让占据数跟随轨道。每一步中，与初始轨道重叠最大的能带取你指定的占据数，其他电子填充其余能带中最低的那些。这就是采用固定参考的最大重叠方法（[Gilbert 等 2008](../reference/references.md#gilbert2008)；[Barca 等 2018](../reference/references.md#barca2018)），应用于你指定的轨道。

**参考轨道的来源。** `compute` 先在相同的原子位置计算基态，用它的能带作参考。设置 `restart=True` 后，下一次计算同一个激发时（例如在弛豫中或沿一条路径），使用上一次的轨道，不再计算基态。如果晶胞改变了，有原子移动超过 0.25 Å，或者从上一次的轨道出发不收敛，就重新从基态开始。

`last["excitation"]` 是一个列表，每个轨道对应一个字典：

| 键 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `spin`, `orbital`, `change` | str, int32, float64 | | 与 `excitation` 中相同 |
| `occupation` | float64 | | 轨道的占据数，0 到 1 |
| `band` | int32 | | 计算结束时对应能带的索引，从 0 算起 |
| `energy` | float64 | eV | 这条能带的能量 |
| `overlap` | float64 | | 这条能带在所跟踪轨道中的权重，最大为 1 |

只跟踪一个轨道时，最多只有一条能带的重叠能超过二分之一。如果重叠低于这个值，MDAPY 会发出警告。这时空穴或电子已经与其他能带混合，例如能级落入价带后与价带混合，得到的态不再是你指定的态。更大的晶胞可能有帮助，HSE06 也可能有帮助，因为它在这些能级周围的带隙更宽。

**HSE06 需要更多步。** 如果空穴和电子位于同样的几个原子上，而且能级接近，由上一步能带得到的精确交换可能校正过头，计算就会在两个态之间来回变化。因此 MDAPY 每次只采用新交换的一部分，比例由最近两次的变化估计（[Irons 和 Tuck 1969](../reference/references.md#irons1969)）。计算结束时，交换由最终的能带决定，与其他计算一样。

这样的计算需要更多步。对 63 个原子的金刚石中带负电的氮-空位色心，整个电子放在两个 e 轨道之一时需要 30 到 277 步，其中在基态的对称位置处最多；每个轨道各放半个电子时需要 16 步。因此 HSE06 最多可以用 `max_iterations` 三倍的步数，默认为 300 步。如果到最后密度的变化仍在减小，应增大 `max_iterations`。

如果密度的变化不再减小，无论 `max_iterations` 是多少，计算都以 `CalculationFailed` 结束。目前知道一个这样的例子：甲醛的最低激发，其空穴和电子相差 0.26 eV。它在基态的原子位置附近收敛，但 C–O 键长增加 0.03 Å 后就不收敛。

只要同一次调用计算了相同位置处的基态，`last` 中还有 `ground_energy` 和 `excitation_energy`（eV）。

## 能量的含义 { #what-the-energy-is }

这里的能量，是各能带按指定的占据数 f 形成的密度的能量。在该密度的哈密顿量的本征矢处，能量取驻值，但不是极小值。因此与基态一样，力和维里是能量的导数，而一个轨道的 dE/df 就是它的本征值（[Janak 1978](../reference/references.md#janak1978)）。

有三点限制需要注意：

- **单个行列式。** 这种方法描述由单个行列式构成的态，例如氮-空位色心 S<sub>z</sub> = 1 的三重激发态 <sup>3</sup>E。它不能描述这个色心的单重态，因为每个单重态都是几个行列式的混合。如果翻转电子的自旋，得到的一般是单重态与三重态混合的能量。
- **泛函。** 泛函的误差仍然存在。对这个色心，PBE 的零声子线低于实验值，HSE06 则与实验值接近（[Gali 等 2009](../reference/references.md#gali2009)）。
- **晶胞。** 在小晶胞中，缺陷与它的镜像只隔几个键长。缺陷能级展宽成能带，而 Γ 只是其中一个点。应使用更大的晶胞检查能量。

MDAPY 根据你指定的最高轨道决定能带数，并留有余量。如果需要更多能带，应设置 `bands`。

## 适用范围 { #what-it-takes-and-what-it-refuses }

`excitation` 支持模守恒赝势、超软赝势和 PAW 赝势，支持 LDA、PBE、r2SCAN 和 HSE06，也支持 DFT+U、`charge`、混合精度和多块 GPU。计算不利用晶体的对称性，因为激发态的对称性可能更低。

以下情况抛出 `InvalidParameter`，并说明原因：

- `smearing` 不是 `"fixed"`，设置了 `electron_temperature`，或没有设置 `total_magnetization`；
- 非共线自旋、自旋轨道耦合、自旋螺旋和约束磁矩，它们不能与 `total_magnetization` 同时使用；
- 多于一个 k 点。k 点网格描述由许多晶胞组成的晶体，每个晶胞中都会有一个电子被激发；
- `symmetry=True`；
- `rescue`，因为重新开始的计算可能跟踪别的轨道；
- `basis_correction=True`，因为其他截断能下的计算不会跟踪这些轨道。可以改为把基态得到的导数作为数值设置；
- 各变化之和不为零，或使某个轨道的占据数小于 0 或大于 1。要从晶胞中移走一个电子，应使用 [`charge`](charged-cells.md)。

可以计算激发态的[电子结构](electronic-structure.md)，但它的一些方法会抛出 `InvalidParameter`：`cohp`、`mesh_error`、`dielectric`、`dielectric_function`、`phonons` 和 `electron_phonon`。[Hessian 标签](hessian-labels.md)和[电子阻止](electronic-stopping.md)也不支持激发态。

<!-- translated from 37d8641f0312 -->
