# 带电晶胞

<p class="runs-on" markdown>**运行于** NVIDIA GPU，或配合 ROCm 的 AMD GPU · [验证方法](verification.md#charged-cells)</p>

半导体或绝缘体中的点缺陷会从晶体获得电子，或把电子交给晶体：金刚石的空位有中性和多一个电子两种状态，氮-空位色心有中性和带负电两种状态。`DFT(charge=q)` 计算带该电荷的晶胞，从而得到各电荷态的能量、弛豫结构和势垒。

## 电荷 { #the-charge }

`charge` 以基本电荷为单位，移走电子时为正：晶胞中的电子数等于其原子的价电子数减去该电荷，因此 `charge=-1` 增加一个电子，`charge=1` 移走一个。它不必是整数。带净电荷的周期性晶胞没有有限的能量，因此像所有平面波程序一样，用电荷相反的均匀背景填充晶胞使其呈电中性。在含 64 个位点的立方胞中，多一个电子的金刚石空位，周围四个原子各赋一个初始磁矩：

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

![金刚石负电空位的自旋密度](images/charged-vacancy.png){ width="60%" }

*多一个电子的金刚石空位磁化强度为 0.06 μB/Å³ 的位置：其四重态的三个未配对电子位于晶胞中部空位周围四个原子的悬挂键上。*

结果的用法与中性晶胞相同：[`minimize`](../simulation/minimize.md) 弛豫原子，[`neb`](../simulation/neb.md) 和 [`dimer`](../simulation/dimer.md) 求该电荷态下跳跃的势垒，训练集的标签包含能量和力。`last["charge"]` 和 `last["electrons"]`、[日志](logs.md)中的参数以及 `save` 写出的文件都记录电荷。自旋态的选择与中性晶胞相同，用[初始磁矩](magnetism.md)，或用 [`total_magnetization`](fixed-moment.md) 固定：`DFT(charge=q, total_magnetization=M)` 给出自旋向上电子 (N − q + M) / 2 个、向下 (N − q − M) / 2 个，N 是原子的价电子数，例如这里 V⁻ 四重态为 16 和 13 个。

## 能量的含义 { #what-the-energy-is }

能量是离子、电子和背景三者合在一起的能量，没有加减任何项：

- 与中性晶胞一样，Hartree 能略去 G = 0 项：三种电荷合起来没有净电荷；
- 电子按其实际数目感受局域赝势中的非 Coulomb 部分（它在晶胞上的平均值，即 “alpha Z” 项），背景不感受它；
- Ewald 能是离子处于与其自身电荷相抵的背景中的能量，与中性晶胞中相同。

这是 Quantum ESPRESSO 的 `tot_charge` 的约定。势的零点与能级和费米能级所用的相同（[电子结构](fields.md)的 `electrostatic_potential`）：Hartree 势的平均值为零。零点取法不同的程序给出的能量相差电荷乘以一个常数，因此只有约定一致时，带电晶胞的原始能量才能在程序之间比较；在此处计算的各电荷态之间，相同的截断能、k 点和晶胞使它们可以按形成能所需的方式比较。

**不做晶胞尺寸修正。** 电荷与其周期镜像以及背景相互作用。对边长 L 的立方胞中局域良好、无屏蔽的电荷 q，能量与单个电荷的能量相差 −αq²/(2L)（α = 2.8373），其后是一个 L⁻³ 项（[Makov and Payne 1995](../reference/references.md#makov1995)）；在晶体中第一项要除以介电常数。MDAPY 给出的就是该晶胞的能量：形成能或电荷跃迁能级需要修正以及势的对齐，由 [`finite_size_correction`](../properties/charged-defects.md) 给出。比较同一晶胞中同一电荷的各个状态（如一次跳跃的两端和鞍点）时，第一项对所有状态相同，相互抵消。

## 力与应力 { #forces-and-stress }

力和维里是该能量在晶胞电荷下的导数，与能量差分一致。力不需要修正。

应力需要小心。晶胞发生应变时，背景的密度随体积变化，作为约定的势零点也随之移动。因此带电晶胞的压强是依赖于该约定的能量的导数，它不是与周围晶体交换电子的缺陷的压强（[Bruneval et al. 2015](../reference/references.md#bruneval2015)）：后者还要计入电子能级随应变的变化，这里没有添加。实践中：在完美晶体的晶胞中、体积和形状固定的条件下弛豫带电缺陷的原子，不要弛豫晶胞，也不要用带电晶胞的应力求弛豫体积。带电晶胞用有限位移法算的弹性常数和声子可以运行，因为它们只调用计算器；其中对晶胞施加应变的那些同样要注意上述问题。

## 弛豫带自旋的缺陷 { #relaxing-a-defect-with-spin }

缺陷可能有几个能量接近的自旋态，能量最低者可能随原子运动而改变：在小晶胞中，V⁻ 的四重态沿弛豫过程变为二重态。在这种交叉点附近，同一组原子位置上自洽场的解不止一个。`restart=True` 的弛豫跟随当前所在的态，直到它不再是解，即使另一个态的能量已经更低。之后它转到另一个态，能量和力随之跳变：自洽场要么自行收敛到那里，要么不收敛而从自由原子重新开始。在电子数和设置都不变、总磁矩的变化超过1 个 Bohr 磁子且超过绝对磁化的十分之一时，或在这样重新开始时，计算器会警告一次，日志则每次都有一行说明。如果当前的态只是不再是最低态，则没有任何警告能指出这一点。

不用 `restart` 的计算也不是可靠的参考：从一组初始磁矩出发，它同样可能停在高于最低态的解上。在含 V⁻ 的 7 原子金刚石晶胞中，沿从四重态到二重态的路径，四个近邻取相同初始磁矩的这种计算最多比找到的最低态高 0.06 eV，而用 `restart` 跟随二重态往回走时，能量又比这些计算最多高 0.17 eV。因此，请对最后的结构不用 `restart`，从几组初始磁矩出发分别计算：给定的磁矩，以及把其中一个近邻的磁矩反向后的各组，然后取能量最低者。在该路径的每一点上，这五个起点中都有一个找到了最低态：

<!-- skip-test -->
```python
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

其中 `relaxed` 是最后的结构，它的原子 3 到 6 是空位的近邻。要停留在某个自旋态上（该态的势垒或弛豫正是指这个），就固定其磁矩：`DFT(..., total_magnetization=3)`（[固定总磁矩](fixed-moment.md)），此时没有交叉，每一步都收敛。用 `restart=True` 做微动弹性带时，给每个像点各配一个计算器，因为在像点间轮换的单个计算器会发现原子离上一次太远而冷启动。

## 哪些会被拒绝 { #what-is-refused }

以下各项都抛出 `InvalidParameter` 并说明原因：

- 带电荷时的 `dipole_correction`：均匀背景中的带电平板自身就有跨越真空层的电场，偶极的锯齿势描述不了它。
- `ElectronicStructure.dielectric()` 和 `phonons()`：带电晶胞的电子响应是含背景的晶胞的响应，不是缺陷的响应；采用同样响应的 `electron_phonon()` 以及 `electronic_stopping` 同样拒绝。
- `ElectronicStructure.work_function()`：有背景时，真空中的势没有平坦的能级。
- 用另一电荷的基态文件做 `DFT(start=...)`：其密度含有别的电子。用 `restart` 时，改变 `charge` 之后的计算从头开始。
- 使晶胞中没有电子的电荷。

自洽场在其他所有设置下都支持带电：PBE、LDA、r2SCAN 和 HSE06（屏蔽交换在 G = 0 处没有发散，因此其中没有任何项依赖电荷）；无自旋、共线和非共线自旋、自旋轨道耦合和自旋螺旋；模守恒、超软和 PAW 赝势；对称性；DFT+U；约束磁矩；电子温度；混合精度；多 GPU。`smearing="fixed"` 且无自旋时，奇数个电子填不满整条能带：应给出 `magmoms` 或展宽。

<!-- translated from aab9cfd7bdec -->
