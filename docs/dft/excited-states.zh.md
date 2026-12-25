# 缺陷的激发态

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#excited-states)</p>

色心通过在带隙中两个能级间移动一个电子来吸收和发射光。`DFT(excitation=...)` 用 delta-SCF 计算电子移动后的晶胞：给定所指定轨道的占据数，让密度和能带与之自洽，所得的能量、力和维里就是激发态的能量、力和维里。由此得到吸收和发射能量、缺陷吸收光后弛豫到的结构以及零声子线。

## 指定空穴和电子 { #naming-the-hole-and-the-electron }

`excitation` 把轨道映射到其占据数的变化量。一个轨道由一种自旋和一个位置组成，位置从基态中该自旋的最高占据能带起计：

| 轨道 | 能带 |
|---|---|
| `("down", 0)` | 自旋向下的最高占据能带 |
| `("down", 1)`、`("down", 2)` | 最低空带及其上一条 |
| `("down", -1)` | 最高占据能带下面一条 |

`{("down", 0): -1, ("down", 1): 1}` 把自旋向下的电子从最高占据能带移到最低空带。各变化量之和为零，变化后每个轨道含 0 到 1 个电子。在 `"down"` 与 `"up"` 之间移动一个电子使磁矩改变 2。

基态是 `smearing="fixed"` 且 `total_magnetization=M` 的基态，它填充每种自旋的最低能带（[固定总磁矩](fixed-moment.md)）；两者缺一不可，否则没有任何能带是其自旋的最高占据带。`total_magnetization` 始终是基态的磁矩，`last["magnetization"]` 给出激发态的磁矩。

## 氮-空位色心 { #the-nitrogen-vacancy-centre }

金刚石的带负电氮-空位色心有三重态基态。带隙中，a₁ 能级是满的，二重简并的 e 能级含两个自旋向上电子；光把自旋向下的电子从 a₁ 移到 e。在含 64 个位点的立方胞中，多一个电子（[带电晶胞](charged-cells.md)）：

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

![氮-空位色心的能级与能量](images/excited-states-nv.png)

两个态的能量沿从弛豫基态（0）到弛豫激发态（0.41 Å amu<sup>1/2</sup>，每个原子按其质量的平方根加权）连线的变化。光在第一个结构处吸收，在第二个结构处发射。

| PBE，eV | 吸收 | 零声子线 | 发射 |
|---|---|---|---|
| 63 个原子，每个 e 轨道半个电子 | 1.887 | 1.750 | 1.624 |
| 63 个原子，电子在一个 e 轨道中 | 1.914 | 1.747 | 1.599 |
| 512 个位点的晶胞（[Gali et al. 2009](../reference/references.md#gali2009)） | 1.910 | 1.706 | 1.534 |
| 实验值，见同一文献 | 2.180 | 1.945 | 1.760 |

64 个位点的晶胞是一个一分钟就能跑完的示例，而非收敛结果：缺陷及其镜像周围的弛豫贯穿整个晶胞，而文献中大八倍的晶胞给出的零声子线低 0.04 eV、发射低 0.09 eV。

这里的零声子线是两个能量极小值之差。实验测得的线还包含两个态零点能之差，此处未计算。含声子的线两侧的谱带见[缺陷发光](../properties/luminescence.md)页面。

## 简并能级的两个伙伴态 { #the-two-partners-of-a-degenerate-level }

移入二重简并能级的电子可以占其中任一伙伴态。两种写法回答两个问题：

- **两者各半**，`{("down", 0): -1, ("down", 1): 0.5, ("down", 2): 0.5}`：密度保持缺陷的对称性，结果与能带恰好给出哪一组伙伴态无关。这是对称结构处的态，用于垂直吸收以及保持对称性的弛豫。
- **一个整电子放入其中之一**，`{("down", 0): -1, ("down", 1): 1}`：密度的对称性低于缺陷，原子随之移动，即 Jahn-Teller 畸变。在对称结构本身，畸变方向是任意的；弛豫前应让原子稍微偏离该结构。在上述晶胞中，该畸变使能量降低 31 meV。

以相同占据数指定的轨道作为一个整体空间来追踪，因此伙伴态之间相互旋转不改变任何结果。

当一个电子放入一个伙伴态时，两个能级很接近，随原子运动而交叉，能带在极小的变化下就会相互转换。因此对与某一被追踪轨道的能量相差在 0.14 eV（0.005 hartree）以内的能带，MDAPY 让轨道保持原有的方向，让密度稳定下来，再进一步转动它，直到不再转动；能量降到最优伙伴态的能量。在对称结构处这需要约四十步，而各放半个电子只需十步；在弛豫的后续步中则几乎不比各半多。

## 如何追踪轨道 { #how-an-orbital-is-followed }

被清空的能级下沉，被填充的能级上升，幅度是电子对自身的作用能，对局域能级可达一个电子伏特的相当大一部分。能带顺序随之改变，因此“同一位置的能带”在下一步可能已是另一个轨道，空穴就会跳走。MDAPY 改为让占据数跟随轨道：每一步中，与起始轨道重叠最大的能带带有给定的占据数，其他电子填充其余能带中最低的。这就是对所指定轨道采用固定参考的最大重叠方法（[Gilbert et al. 2008](../reference/references.md#gilbert2008)；[Barca et al. 2018](../reference/references.md#barca2018)）。

参考是相同位置处基态的能带，`compute` 会先求出它。设置 `restart=True` 时，对同一激发的第二次计算（如弛豫或路径的下一步）取上一次的轨道，并略去基态。若从这些轨道出发自洽场不收敛、某原子离原位置超过 0.25 Å，或晶胞改变了，则重新从基态开始。

`last["excitation"]` 说明每个轨道的结局：

| 键 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `spin`、`orbital`、`change` | str、int32、float64 | | 如输入所给 |
| `occupation` | float64 | | 它所含的电子数，0 到 1 |
| `band` | int32 | | 结束时它所在的能带，从 0 起计 |
| `energy` | float64 | eV | 该能带的能量 |
| `overlap` | float64 | | 该能带在所追踪轨道中的权重，最大为 1 |

超过一半的重叠只能属于一条能带。低于一半时 MDAPY 发出警告：空穴或电子已与其他能带混合（例如能级下沉进入的价带中的那些），该态不再是指定的态。更大的晶胞，或能把能级置于更宽带隙中的 HSE06，可以使它恢复。

使用 HSE06 时，若空穴和电子位于同样几个原子上且能级接近，由最后一组能带构造的精确交换可能过冲，使自洽场在两个态之间摆动。此时 MDAPY 每次只取新交换的一部分，取多少由最近两次变化决定（[Irons and Tuck 1969](../reference/references.md#irons1969)）；结束时的交换就是能带自身的交换，与其他自洽场一样。这样的自洽场步数更多：63 个原子金刚石中带负电氮-空位色心、整个电子放在两个 e 轨道之一时需 30 到 277 步（以基态对称位置处最多），而各放半个电子时为 16 步。HSE06 可走三倍 `max_iterations` 步，默认 300 步；当末尾时密度变化仍在下降，应增大 `max_iterations`。若不再下降，则无论 `max_iterations` 多大，计算都以 `CalculationFailed` 结束。已知一个这样的情形：甲醛的最低激发（空穴与电子相距 0.26 eV）在基态位置附近收敛，但把 C–O 键拉长 0.03 Å 就不收敛。

只要同时计算了基态（在相同位置），就有 `last["ground_energy"]` 和 `last["excitation_energy"]`（eV）。

## 能量的含义 { #what-the-energy-is }

给定占据数 f 时，能量是按这些占据数填充的能带的密度所对应的能量，在该密度的 Hamilton 量的本征矢处取驻值而非最小值。因此力和维里像基态中一样是能量的导数，一个轨道的 dE/df 就是其本征值（[Janak 1978](../reference/references.md#janak1978)）。

该态是单个行列式。氮-空位色心 S<sub>z</sub> = 1 的三重激发态 <sup>3</sup>E 就是一个单行列式，可以描述；它的各个单重态则不能，因为它们每个都是若干行列式的混合，而把一个电子自旋翻转得到的能量一般是单重态和三重态混合的能量。泛函的误差依然存在：PBE 给出的该色心零声子线低于实验值，HSE06 则接近实验值（[Gali et al. 2009](../reference/references.md#gali2009)）。

能带数跟随所指定的最高轨道并留有余量；需要更多时给出 `bands`。在小晶胞中缺陷以几个键长的距离重复，其能级展宽为能带，Γ 只是其中一点：应用更大的晶胞核对能量。

## 支持什么与拒绝什么 { #what-it-takes-and-what-it-refuses }

支持模守恒、超软和 PAW 赝势；LDA、PBE、r2SCAN 和 HSE06；DFT+U；`charge`；混合精度；多 GPU。不利用晶体对称性，因为激发态的对称性可能更低。以下情形拒绝，各抛出 `InvalidParameter` 并说明原因：

- `"fixed"` 以外的 `smearing`、`electron_temperature`，或没有 `total_magnetization`（这也就排除了非共线自旋、自旋轨道耦合、自旋螺旋和约束磁矩）；
- 多于一个 k 点：网格代表由许多晶胞组成的晶体，每个晶胞中都会激发一个电子；
- `symmetry=True`；
- `basis_correction=True`：其在其他截断能下的自洽场不会跟踪这些轨道；可以改为直接给出基态的导数值；
- 变化量之和不为零，或使某个轨道少于零个或多于一个电子。从晶胞中取走电子属于[电荷](charged-cells.md)。

激发态的[电子结构](electronic-structure.md)中，`cohp` 被拒绝，因为它的积分按单一能级填充能带。

<!-- translated from c0d34bf19d24 -->
