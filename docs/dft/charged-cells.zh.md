# 带电晶胞

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#charged-cells)</p>

半导体或绝缘体中的点缺陷可以从晶体俘获电子，也可以向晶体释放电子。例如金刚石中的空位既可以是电中性的，也可以多带一个电子，氮-空位色心也是如此。用 `DFT(charge=q)` 可以计算这样的电荷态：它的能量、弛豫后的结构和势垒。

## 设置电荷 { #the-charge }

`charge` 以元电荷为单位，拿走电子时为正。晶胞中的电子数等于各原子的价电子数减去电荷，所以 `charge=-1` 增加一个电子，`charge=1` 拿走一个电子。电荷不必是整数。

带净电荷的周期性晶胞没有有限的能量。因此，与所有平面波程序一样，晶胞中会填入均匀的反号背景电荷，使晶胞保持电中性。

下面的例子用 64 个格点的立方晶胞计算金刚石中多带一个电子的空位。空位周围的四个原子设有初始磁矩：

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.visualization import render

diamond = build_crystal("diamond", 3.567, elements="C", repeat=(2, 2, 2))  # 64 个原子
distance = np.linalg.norm(diamond["positions"] - 3.567, axis=1)  # 到中间原子的距离
vacancy = diamond.filter(distance > 0.1)  # 63 个原子
near = distance[distance > 0.1] < 1.6  # 它的四个近邻
dft = DFT(
    800.0, kpoints=(1, 1, 1), sigma=0.05, charge=-1, magmoms=np.where(near, 1.0, 0.0)
)
result = dft.compute(vacancy)
result.energy  # -10288.408 eV
np.linalg.norm(result.forces, axis=1).max()  # 2.82 eV/Å，在四个近邻上
dft.last["charge"], dft.last["electrons"]  # -1.0, 253.0
dft.last["magnetization"]  # 3.0 Bohr 磁子：V⁻ 的四重态
m = electronic_structure(vacancy, dft).magnetization()  # μB/Å³
render(
    vacancy,
    "images/charged-vacancy.png",
    radius=0.25,
    mesh=m.isosurface(0.06),
    mesh_color="#d32b48",
)
```

![金刚石中带负电空位的自旋密度](images/charged-vacancy.png){ width="60%" }

*金刚石中多带一个电子的空位，图中画出磁化密度为 0.06 μB/Å³ 的等值面。三个未成对电子位于晶胞中央空位周围四个原子的悬挂键上。*

计算器的用法与电中性晶胞相同。用 [`minimize`](../simulation/minimize.md) 弛豫原子，用 [`neb`](../simulation/neb.md) 和 [`dimer`](../simulation/dimer.md) 计算这个电荷态下跳跃的势垒。训练集的标签包含能量和力。电荷记录在 `last["charge"]` 和 `last["electrons"]` 中，也写入[日志](logs.md)的参数和 `save` 保存的文件。

自旋态的选择也与电中性晶胞相同：用[初始磁矩](magnetism.md)选择，或用 [`total_magnetization`](fixed-moment.md) 固定。设置 `DFT(charge=q, total_magnetization=M)` 时，自旋向上的电子有 (N − q + M) / 2 个，自旋向下的有 (N − q − M) / 2 个，其中 N 是各原子的价电子总数。上面四重态的 253 个电子中，128 个自旋向上，125 个自旋向下。

## 能量包含什么 { #what-the-energy-is }

能量是离子、电子和背景电荷的总能量，MDAPY 不加任何修正。各部分这样处理：

- Hartree 能不含 G = 0 的项，与电中性晶胞相同，因为三种电荷加起来没有这一项。
- 局域赝势中不属于库仑势的部分，通过它在晶胞中的平均值作用于电子，即 “alpha Z” 项。这一项与实际的电子数成正比，背景电荷不受它的作用。
- Ewald 能量是离子在与自身电荷相抵的背景中的能量，与电中性晶胞相同。

这与 Quantum ESPRESSO 的 `tot_charge` 采用同样的约定。

**势的零点。** Hartree 势在晶胞中的平均值为零。能量、能级、费米能级以及[电子结构](fields.md)的 `electrostatic_potential` 都使用这个零点。如果另一个程序的零点不同，能量就会相差电荷乘以一个常数。所以，只有约定相同时，才能比较不同程序的带电晶胞能量。用 MDAPY 计算的各个电荷态，只要截断能、k 点和晶胞相同，就可以相互比较，计算形成能时正需要这样比较。

**晶胞的大小。** 电荷与它的周期镜像和背景电荷相互作用。设电荷 q 局域得很好，处在边长为 L 的立方体中，没有屏蔽，则能量与孤立电荷相差 −αq²/(2L)，其中 α = 2.8373，下一项与 L⁻³ 成正比（[Makov 和 Payne 1995](../reference/references.md#makov1995)）。在晶体中，第一项要除以介电常数。

`DFT` 返回的能量没有做这项修正。计算形成能或电荷跃迁能级时，既需要这项修正，也需要对齐势的零点，两者都由 [`finite_size_correction`](../properties/charged-defects.md) 计算。如果比较的是同一晶胞中电荷相同的几个态，例如一次跳跃的两个端点和鞍点，修正就没有那么重要，因为第一项对各个态都相同，可以抵消。

## 力与应力 { #forces-and-stress }

力和维里是晶胞电荷不变时能量的导数，与能量的差分一致。力不需要修正。

带电晶胞的应力不等于缺陷的应力。晶胞发生应变时，背景电荷的密度随体积变化，势的零点也随之变化，而零点只是一种约定。所以压强取决于这种约定。实际的缺陷与周围的晶体交换电子，它的压强还包含这些电子的能级随应变的变化（[Bruneval 等 2015](../reference/references.md#bruneval2015)），`DFT` 没有加上这一部分。

实际计算时：

- 弛豫带电缺陷的原子时，使用完美晶体的晶胞，体积和形状保持不变。
- 不要弛豫晶胞，也不要由带电晶胞的应力推算弛豫体积。
- 弹性常数和有限位移法的声子可以用于带电晶胞，因为它们只是调用计算器。其中需要让晶胞发生应变的计算，存在与应力相同的问题。

## 弛豫带自旋的缺陷 { #relaxing-a-defect-with-spin }

一个缺陷可能有几个能量接近的自旋态，原子移动时，能量最低的态可能改变。例如在小晶胞中，V⁻ 的四重态在弛豫过程中会变成二重态。在这样的交叉点附近，同样的原子位置对应自洽方程的几个解。

**`restart=True` 的作用。** 设置 `restart=True` 弛豫时，只要当前的态仍是一个解，计算就一直沿着它走，即使另一个态的能量已经更低。之后计算转到另一个态，能量和力发生突变。这时计算或者自行收敛到那个态，或者不收敛，从自由原子重新开始。遇到以下情况，计算器发出警告：

- 计算不得不从自由原子重新开始；
- 元素和设置都没有变，总磁矩的变化却超过 1 个 Bohr 磁子，并且超过绝对磁化强度的十分之一。

每个计算器只警告一次，但日志中每次都有一行说明。如果当前的态只是不再是能量最低的态，则没有警告。

**寻找能量最低的态。** 不用 `restart` 的计算也不是可靠的参照，因为它同样可能停在高于最低态的解上。我们用含 V⁻ 的 7 原子金刚石晶胞，沿四重态到二重态的路径作了检验。空位的四个近邻从相同的磁矩开始时，得到的能量最多比找到的最低态高 0.06 eV。用 `restart` 跟随二重态沿路径往回走时，能量还要再高，最多再高 0.17 eV。

因此，对弛豫得到的最后一个结构，要不用 `restart` 计算几次，每次从不同的初始磁矩开始，取能量最低的结果。先用原来设置的磁矩，再依次把其中一个近邻的磁矩反向。在这个 7 原子晶胞中，原子 3 到 6 是空位的近邻，所以共有五组初始磁矩。在路径的每一点，这五组中都有一组找到了最低态：

<!-- skip-test -->
```python
# relaxed：弛豫的最后一个结构
trials = {}
for turned in (None, 3, 4, 5, 6):  # 空位的四个近邻
    moments = [0.0] * 3 + [1.0] * 4
    if turned is not None:
        moments[turned] = -1.0
    dft = DFT(800.0, kpoints=(1, 1, 1), sigma=0.1, charge=-1, magmoms=moments)
    trials[turned] = dft.compute(relaxed).energy, dft.last["magnetization"]
lowest = min(trials, key=lambda turned: trials[turned][0])
print(lowest, trials[lowest])
```

**停留在一个自旋态。** 计算势垒，或者弛豫某个特定的自旋态时，自始至终都要处在同一个自旋态。为此应固定磁矩，设置 `DFT(..., total_magnetization=3)`（[固定总磁矩](fixed-moment.md)）。这样计算就不会变到磁矩不同的态，由此引起的突变和不收敛也就不会发生。磁矩相同但占据轨道不同的态仍然可能交叉。

用 `restart=True` 做 NEB 计算时，给每个像点单独的计算器。如果一个计算器轮流计算各个像点，原子离上一次的位置太远，每次都会从自由原子开始。

## 不能使用的功能 { #what-is-refused }

以下情况会抛出 `InvalidParameter`：

- 电荷与 `dipole_correction` 同时使用。带电平板模型处在均匀背景中时，真空中有电场，偶极的锯齿势不能描述它。
- `ElectronicStructure` 的 `dielectric()`、`dielectric_function()`、`phonons()` 和 `electron_phonon()`，以及 `DFT(hessian=True)` 和 `electronic_stopping`。它们描述的会是整个晶胞连同背景电荷中的电子，而不是缺陷的电子。
- `ElectronicStructure` 的 `work_function()`，因为有背景电荷时，真空中的势不是平的。
- 用 `DFT(start=...)` 读取另一种电荷的基态文件，因为其中密度的电子数不同。如果设置了 `restart=True` 又改变 `charge`，下一次计算从自由原子开始。
- 电荷太大，晶胞中没有电子。

## 可以使用的功能 { #what-works-with-a-charge }

以下设置都可以计算带电晶胞的能量、力和维里：

- LDA、PBE、r2SCAN 和 HSE06 泛函。HSE06 的屏蔽交换在 G = 0 处不发散，所以没有与电荷有关的项；
- 不考虑自旋、共线和非共线自旋、自旋轨道耦合和自旋螺旋；
- 模守恒、超软和 PAW 赝势；
- 对称性、DFT+U、约束磁矩、电子温度、混合精度和多块 GPU。

使用 `smearing="fixed"` 且不考虑自旋时，奇数个电子不能填满整数条能带。这时要设置 `magmoms`，或者使用展宽。

<!-- translated from 2c48fcb1e150 -->
