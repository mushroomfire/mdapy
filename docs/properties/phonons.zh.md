# 声子

晶体中的原子在各自的位置附近振动，振动以波的形式在晶体中传播，这些波就是声子。`phonons` 在简谐近似下计算声子：它使超胞中的原子产生微小位移，由作用在所有原子上的力得到力常数。由力常数可以得到任意波矢处的频率、声子谱、态密度和热力学性质。

下面的示例中，`potential` 是铜的 EAM 势函数，但任意[计算器](../simulation/potentials/calculators.md)都可以使用：

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.properties.phonons import phonons, primitive_cell
from mdapy.simulation import minimize

crystal = minimize(
    build_crystal("fcc", 3.615, elements="Cu"), potential, cell="full", max_stress=1e-4
).system
cell = primitive_cell(crystal)  # 一个原子
result = phonons(cell, potential)

result.frequencies([0.5, 0.5, 0.5])  # X 处的 THz
bands = result.band_structure("fcc")  # Γ–X–U|K–Γ–L–W–X
bands = result.band_structure("auto", connected=True)  # 任意晶体，用 seekpath
dos = result.dos(20)  # 每原子每 THz 的态数
thermal = result.thermal([100, 300, 600])  # 每原子的 F、E、S、C_V

from mdapy.visualization import plot

with plot.style():
    fig, (left, right) = plot.figure(
        "single", ncols=2, sharey=True, width_ratios=[3, 1]
    )
    plot.band_structure(bands, ax=left)
    plot.phonon_dos(dos, ax=right)
    plot.save(fig, "images/phonons", formats=("png",))
```

![铜的声子](images/phonons.png)

*左：使用 EAM 势函数得到的铜沿 Γ–X–U|K–Γ–L–W–X 的声子谱。右：同一频率轴上的态密度。*

!!! warning "先弛豫晶体"
    计算声子之前，请像示例那样弛豫原子位置和盒子。原子上残留的力或盒子上的应力会改变频率。如果晶体不在能量极小值处，有些频率可能是虚数。

## 参数 { #parameters }

`phonons(system, calculator, *, supercell=None, displacement=0.01, symmetry=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 晶体的晶胞，各方向都周期，或[二维薄片](sheets.md)的晶胞。需要有 `element` 或 `mass` 列。用原胞最省时间 |
| `calculator` | `Calculator` | | | 计算力 |
| `supercell` | int32、(3,) int32 或 (3, 3) int32 | | | 晶胞沿各矢量重复多少次，或一个整数矩阵。矩阵的各行乘以晶胞矢量就是超胞的矢量。默认取接近立方体的超胞，它在每个方向上的厚度至少为计算器截断半径的两倍 |
| `displacement` | float64 | 0.01 | Å | 原子位移的大小 |
| `symmetry` | bool 或 `None` | `None` | | 是否利用由 [spglib](../analysis/space-group.md) 找到的晶体对称操作来减少位移的数目。`None` 等同于 `True` |

**超胞。** 力常数的作用范围为超胞的一半。默认超胞包含截断半径以内的所有直接相互作用。在 EAM 等多体势中，两个原子还通过它们之间的原子相互作用，范围可达截断半径的两倍，因此更大的超胞可能使频率略有变化。默认超胞与晶胞的形状无关：截断半径为 5.5 Å 时，fcc 铜的原胞和立方晶胞都给出 4 × 4 × 4 个立方晶胞。

**力的计算次数。** 不利用对称性时，MDAPY 使晶胞中的每个原子沿 x、y 和 z 各向前和向后移动一次，每个原子需要六次计算。利用对称性时，几个等价的原子只移动其中一个，移动的轴也尽可能少；如果某个对称操作使该轴反向，就省去向后的移动。这样 fcc 和 bcc 只需一次计算，hcp 需要两次，L1<sub>2</sub> 需要三次。没有对称性的结构（例如特殊准随机结构）得不到任何节省。

如果对称操作把 x、y、z 轴互相变换，如立方晶体，那么利用与不利用对称性得到的力常数在舍入误差内一致。在 hcp 等晶体中，对称操作使坐标轴转动 60°，两者相差有限差分的误差，量级为位移的平方。

**磁矩。** 只有把每个原子都变到磁矩相同的原子上的对称操作才会使用。磁矩取自体系的 `magmoms` 列，或 [`DFT`](../dft/dft.md) 的 `magmoms`。例如，立方晶体中的磁矩逐层反铁磁排列时，对称性只有四方。如果磁矩是矢量，或者 `DFT` 设了 `spin_orbit=True`，旋转时还必须转动磁矩。这时 MDAPY 只使用磁矩相同的原子之间的平移，计算时间也更长。结果的 `cell` 带有 `magmoms` 列，其中是 `DFT` 的磁矩。

**质量。** 同一种元素的原子可以在 `mass` 列中有不同的质量。力常数与质量无关，对称性不变；[群速度](#group-velocities)的对称性则考虑质量。

使用计算器 [`DFT`](../dft/dft.md) 时，还可以不用超胞，由电子对每个声子的响应得到力常数，见 [`ElectronicStructure.phonons`](../dft/dfpt.md)。

### 原胞 { #primitive-cell }

`primitive_cell(system, *, tolerance=1e-4)` 返回重复后能得到同一晶体的最小晶胞，其盒子矢量较短，原点不变。如果盒子已经是原胞，原样返回 `system`。两个原子的元素、类型、质量和磁矩（`magmoms`）都一致时，才算相同的原子。`tolerance` 是原子可以偏离晶体平移所给出的位置多远，单位 Å。这个函数也适用于[二维薄片](sheets.md)。

## 结果 { #results }

`phonons` 返回 `Phonons`。传给其方法的波矢以晶胞的倒格矢为单位。$\mathbf q = (h, k, l)$ 表示 $h\mathbf b_1 + k\mathbf b_2 + l\mathbf b_3$，其中倒格矢 $\mathbf b_j$ 与晶胞矢量 $\mathbf a_i$ 满足 $\mathbf a_i\cdot\mathbf b_j = 2\pi\delta_{ij}$，$\delta_{ij}$ 在 $i = j$ 时为 1，否则为 0。

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `cell` | `System` | 传入的晶胞 |
| `supercell` | (3, 3) int64 | 超胞的矩阵，只读 |
| `force_constants` | (n, nS, 3, 3) float64 | 晶胞中每个原子与超胞中每个原子之间的力常数 $\Phi$，单位 eV/Å²，只读。超胞含 S 个晶胞，第一个就是晶胞本身。[`ForceConstants`](force-constants.md) 可以把它写成 phonopy 的文件 |
| `frequencies(q, *, direction=None)` | (3n,) 或 (K, 3n) float64 | 一个或 K 个波矢处的频率，单位 THz，按升序排列。虚频以负数表示。`direction` 只在[极性晶体](#polar-crystals)的 Γ 处起作用 |
| `modes(q, *, direction=None)` | float64 和 complex128 数组的元组 | 频率，以及每个模式的极化矢量，形状为 (3n, n, 3) 或 (K, 3n, n, 3) |
| `infrared_intensities(born_charges)` | (3n,) float64 | Γ 处每个模式的[红外强度](#infrared-intensities)，单位 e²/amu，顺序与频率相同 |
| `group_velocities(q, *, symmetry=None)` | (3n, 3) 或 (K, 3n, 3) float64 | 每个模式的[群速度](#group-velocities)，单位 Å/ps，顺序与频率相同 |
| `band_structure(path, *, points=51, connected=False, parts=False)` | `BandStructure` | 沿[路径](#band-structures)的频率 |
| `mode_parts(q)` | `ModeParts` | [每个模式中是什么在动](#mode-parts)：各原子的占比、纵向占比和参与率 |
| `dos(mesh=20, *, frequencies=None, sigma=None, projected=False)` | `PhononDOS` | [态密度](#densities-of-states) |
| `thermal(temperatures, *, mesh=20)` | `ThermalProperties` | 振动的[热力学性质](#thermodynamic-properties) |
| `gruneisen(q, *, smaller, larger)` | (3n,) 或 (K, 3n) float64 | [模式 Grüneisen 参数](#mode-gruneisen-parameters)，由较小体积和较大体积下的声子得到 |
| `thermal_displacements(temperatures, *, mesh=20)` | (T, n, 3, 3) float64 | 每个原子沿每对坐标轴的[位移](#thermal-displacements)之积的平均值，单位 Å² |
| `unfold(primitive, path, *, points=51)` | `UnfoldedPhonons` | 把大晶胞（例如合金）的声子[反折叠到小晶胞的路径上](phonon-unfolding.md) |
| `irreps(q)` | `PhononIrreps` | 一个波矢处各模式的[不可约表示](#irreducible-representations)，在 Γ 处还有标记 |
| `displace(q, mode, amplitude, *, phase=0.0, supercell=None)` | `System` | [原子沿一个模式位移](#displaced-supercells)后的超胞 |
| `with_dielectric(epsilon, born_charges)` | `Phonons` | 同样的声子，加上[极性晶体](#polar-crystals)的修正 |
| `epsilon`、`born_charges` | (3, 3) 和 (n, 3, 3) float64 或 `None` | 上述修正所用的介电张量和 Born 有效电荷 |

### 声子谱 { #band-structures }

`path` 可以是：

- `"auto"`：晶体对称性对应的标准路径，由 [seekpath](https://seekpath.readthedocs.io) 找到（[Hinuma 等 (2017)](../reference/references.md#hinuma2017)）。它适用于任意取向的任意晶体。
- `"sc"`、`"fcc"`、`"bcc"` 或 `"hexagonal"`：该晶格的标准路径。fcc 的路径与 seekpath 相同，其他路径来自 [Setyawan 和 Curtarolo (2010)](../reference/references.md#setyawan2010)。立方晶体的晶轴必须沿 x、y 和 z；六方晶体必须 a 沿 x、c 沿 z，与 `build_crystal` 构建的相同。晶胞可以是原胞，也可以不是。
- 自定义路径：由若干段组成的列表，每一段是用直线相连的带标记的波矢的列表，`[[("Γ", (0, 0, 0)), ("X", (0.5, 0.5, 0.5))], ...]`。

自定义路径中的波矢以所给晶胞的矢量为准。在 `primitive_cell` 给出的 fcc 原胞中，X 是 (0.5, 0.5, 0.5)，而不是教科书中的 (0.5, 0, 0.5)，因为教科书选用的原胞矢量不同。因此，从表格中抄来的路径可能是错的，而按名称给出的路径不会错。

`points` 是每条直线上的波矢数。默认情况下，每个波矢处的频率按升序排列，因此两个分支相交时会在该处互换所在的列。使用 `connected=True` 时，每一列跟随一个分支穿过交点。为此，MDAPY 比较相邻波矢的极化矢量。如果几个分支的频率相同（许多特殊点处就是如此），它们的极化矢量会混合，此时每个分支用到达该点之前的极化矢量继续跟踪。

使用 `parts=True` 时，还可以得到[每个模式中是什么在动](#mode-parts)，`plot.band_structure(bands, color_by="longitudinal")` 可以据此[给声子谱着色](../analysis/visualization/vibrations-and-moments.md#bands-colored-by-what-moves)。

| 属性 | 类型 | 含义 |
|---|---|---|
| `q` | (P, 3) float64 | 波矢 |
| `distances` | (P,) float64 | 波矢沿路径的距离，单位 1/Å |
| `frequencies` | (P, 3n) float64 | 频率，单位 THz，按升序排列；使用 `connected` 时每列为一个分支 |
| `labels` | (float64, str) 的元组 | 每个特殊点的距离和标记。路径跳跃处的两个标记合在一起，如 `"U\|K"` |
| `parts` | `ModeParts` 或 `None` | 每个模式中是什么在动，顺序与 `frequencies` 相同 |
| `write(path)` | | 按 phonopy 的 `band.dat` 格式写出声子谱 |

**与其他计算比较。** `BandStructure.write` 写出的文件与 phonopy 的 `band.dat` 相同，因此两个程序的文件可以用同样的方法绘制。文件中的距离不含因子 2π。`read_band_structure(path)` 读取这样的文件，并把这个因子乘回去。文件中没有波矢，因此 `q` 为 NaN。

晶格常数不同的两个计算，其路径长度也不同。要把一个画在另一个上面，需要把路径的每一段拉伸到相同的长度：

<!-- skip-test -->
```python
import numpy as np
from mdapy.properties.phonons import read_band_structure

dft = read_band_structure("band.dat")  # 来自 phonopy
ends = [d for d, _ in dft.labels]
x = np.interp(dft.distances, ends, [d for d, _ in bands.labels])
ax = plot.band_structure(bands)
ax.plot(x, dft.frequencies, color="k", lw=0.8)
```

### 模式中是什么在动 { #mode-parts }

`mode_parts` 说明每个模式中哪些原子在动，以及它们是沿波的方向运动，还是垂直于波的方向运动。`result` 来自第一个例子：

<!-- skip-test -->
```python
parts = result.mode_parts([0.25, 0, 0.25])
parts.longitudinal  # 纵波为 1，横波为 0
parts.element("Cu")  # 铜原子的占比，这里是 1
```

占比指的是在动能中的占比。结果是一个 `ModeParts`；如果给出多个波矢，各数组的第一个轴对应波矢：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `frequencies` | (3n,) 或 (K, 3n) float64 | 频率，单位 THz，按升序排列 |
| `projected` | (3n, n) 或 (K, 3n, n) float64 | 晶胞中每个原子在模式中的占比，总和为 1 |
| `element(name)` | (3n,) 或 (K, 3n) float64 | 一种元素的所有原子的占比 |
| `longitudinal` | (3n,) 或 (K, 3n) float64 | 沿波矢方向的运动的占比，其余为横向。在 Γ 处波没有方向，这个值为 NaN |
| `participation_ratio` | (3n,) 或 (K, 3n) float64 | 参与率：晶胞中所有原子的占比都相同时为 1，只有一个原子运动时为 1/n |
| `elements` | str 的元组或 `None` | 晶胞中每个原子的元素 |

**频率相同的模式**可以任意混合。因此，频率相差不超过 1e-4 THz 的模式都取它们的平均值，结果与混合方式无关。

**波的方向。** 纵向占比以你给出的波矢为准。给 **q** 加上一个倒格矢，模式不变，但 **q** 的方向变了，纵向占比也随之改变。请取第一布里渊区内的 **q**。

[振动与磁结构](../analysis/visualization/vibrations-and-moments.md)用这些值给声子谱着色，并用参与率找出缺陷的[局域模](../analysis/visualization/vibrations-and-moments.md#localized-modes)。

### 态密度 { #densities-of-states }

`dos` 在波矢网格上计算模式，沿每个倒格矢有 `mesh` 个波矢，网格包含 Γ。态密度默认用线性四面体方法计算。如果给出 `sigma`，每个模式变为以它为宽度（THz）的高斯函数。

`frequencies` 指定要在哪些频率处计算态密度，默认为从 0 到略高于最高频率的 501 个值。如果晶体不稳定，出现虚频，虚频以负频率表示，默认范围从略低于最低频率处开始。使用 `projected=True` 还可以得到晶胞中每个原子的贡献。

| 属性 | 类型 | 含义 |
|---|---|---|
| `frequencies` | (F,) float64 | 频率，单位 THz |
| `dos` | (F,) float64 | 每 THz、每个原子的态数，积分为 3 |
| `projected` | (F, n) float64 或 `None` | 晶胞中每个原子的态密度，各自的积分为 3。它们的平均值就是 `dos` |

### 热力学性质 { #thermodynamic-properties }

`thermal` 对网格上的模式求和，给出每个原子的热力学性质。它不计入低于 1e-3 THz 的模式，这些模式是整个晶体的平移。如果网格上有明显的虚频，`thermal` 抛出错误，因为这样的模式没有简谐自由能。

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `temperatures` | (T,) float64 | K | 温度 |
| `free_energy` | (T,) float64 | eV | 振动的 Helmholtz 自由能 $F$，含零点能 |
| `energy` | (T,) float64 | eV | 振动的能量 $E$，含零点能 |
| `entropy` | (T,) float64 | eV/K | 振动的熵 $S$ |
| `heat_capacity` | (T,) float64 | eV/K | 振动的定容热容 $C_V$ |

### 群速度 { #group-velocities }

群速度是模式传递能量的速度，等于其角频率对波矢的导数：

<!-- skip-test -->
```python
result.group_velocities([0.25, 0, 0.25])  # (3, 3) Å/ps
```

默认情况下，群速度对保持该波矢不变的晶体对称操作取平均，因此具有晶体的对称性。使用 `symmetry=False` 时不取平均。

频率相差不超过 1e-4 THz 的模式可以任意混合，其群速度取决于混合方式。MDAPY 与 [phonopy](https://phonopy.github.io/phonopy/) 一样，选择使动力学矩阵沿 (1, 2, 3) 的导数为对角矩阵的混合方式。低于 1e-4 THz 的模式（例如 Γ 处的平移）群速度取为零。

### 极性晶体 { #polar-crystals }

在离子晶体中，振动的离子通过偶极子发生长程相互作用。在 Γ 附近，这使纵光学模（原子沿 **q** 运动）的频率高于横光学模。有限超胞中的力不包含这种 LO-TO 劈裂。`with_dielectric` 由 Born 有效电荷和高频介电张量加上它。这两个量可以用 MDAPY 的 [DFT](../dft/electronic-structure.md#results) 计算，也可以取自其他程序：

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import phonons, primitive_cell

cell = primitive_cell(build_crystal("zincblende", 4.36, elements=["Si", "C"]))
dft = DFT(800.0, kspacing=0.2, smearing="fixed")
response = electronic_structure(cell, dft).dielectric(10)
polar = phonons(cell, dft, supercell=3).with_dielectric(
    response.epsilon, response.born_charges
)
bands = polar.band_structure("auto")  # 在 Γ 处每条线段取其自身的方向
polar.frequencies([0, 0, 0])  # 仅横向模
polar.frequencies([0, 0, 0], direction=[1, 0, 0])  # 沿 a* 的 LO
```

在 Γ 处，频率取决于 **q** 从哪个方向趋近。不给 `direction` 时，`frequencies` 返回没有劈裂的频率；给出时，返回该方向的频率。在声子谱中，每条直线有自己的方向，因此在两条直线之间的 Γ 处可以看到两组频率。群速度也包含这一修正。

电荷要按晶胞中原子的顺序给出。晶胞内的电荷之和应为零，这称为声学求和规则。MDAPY 不检查这一点。

所用方法来自 [Gonze 和 Lee (1997)](../reference/references.md#gonze1997)，它也是 phonopy 的默认方法。先在与超胞相容的波矢处从力常数中减去偶极子的相互作用，再在每个 **q** 处加回来。因此，在超胞的波矢处，结果与原来的力常数给出的结果相同。

**二维薄片。** 在[二维薄片](sheets.md)中，纵光学模和横光学模在 Γ 处相交，劈裂随 |**q**| 线性增长。MDAPY 把偶极子当作真空中单个薄片的偶极子处理（[Sohier 等 2017](../reference/references.md#sohier2017)），与 Quantum ESPRESSO 的 `matdyn.x` 使用 `loto_2d` 时相同。`epsilon` 应给出这样一个盒子的介电张量：它在所有方向都周期，矢量与薄片的盒子相同；对这个盒子做 DFT 计算就能得到。只有 `epsilon` 和电荷中对应面内电场的分量起作用。

薄片的周期镜像也会影响超胞中的力。真空层的厚度不小于超胞的宽度时，这种影响很小。[用 DFT 计算](sheets.md#with-dft)说明怎样计算力，因为 `DFT` 不接受二维薄片的盒子。

### 红外强度 { #infrared-intensities }

红外光激发 Γ 处能改变晶胞偶极矩的模式。`infrared_intensities` 由 Born 有效电荷计算激发的强度。`polar` 和 `response` 来自上面的示例：

<!-- skip-test -->
```python
frequencies = polar.frequencies([0, 0, 0])  # THz
intensities = polar.infrared_intensities(response.born_charges)  # e²/amu
```

1 e²/amu 等于 974.9 km/mol，后者是分子常用的单位。这些强度对应没有 LO-TO 劈裂的频率，也就是红外吸收的频率。如果几个模式的频率相同，只有它们的强度之和有意义。如果电荷之和为零，晶体平移的强度为零；因此，平移的强度反映了电荷之和偏离零的程度。

### 不可约表示 { #irreducible-representations }

哪些模式频率相同，哪些能在红外光谱或拉曼光谱中看到，都由对称性决定。`irreps` 按不可约表示（irreducible representation）把一个波矢处的模式分类。下面是有序合金 Cu<sub>3</sub>Au 在 Γ 处的例子：

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.phonons import phonons
from mdapy.simulation import minimize
from mdapy.visualization import plot

eam = EAM.zhou(["Cu", "Au"])
ordered = minimize(
    build_crystal("l1_2", 3.75, elements=["Cu", "Au"]), eam, cell="isotropic"
).system  # Cu3Au
vibrations = phonons(ordered, eam)
irreps = vibrations.irreps([0, 0, 0])
irreps.labels  # ("T1u", "T1u", "T2u", "T1u")
irreps.frequencies  # THz: 0, 3.5, 4.3, 6.7
irreps.dimensions  # 3 modes each
irreps.infrared  # False、True、False、True

path = [[("X", (0, 0.5, 0)), ("Γ", (0, 0, 0)), ("R", (0.5, 0.5, 0.5))]]
bands = vibrations.band_structure(path)
with plot.style():
    fig, ax = plot.figure("single")
    plot.band_structure(bands, ax=ax, color="0.4")
    gamma = bands.labels[1][0]  # its distance along the path
    for label, frequency in zip(irreps.labels, irreps.frequencies):
        ax.annotate(label, (gamma, frequency), (4, 4), textcoords="offset points")
    plot.save(fig, "images/phonon-irreps", formats=("png",))
```

![有序铜金合金的声子谱和 Γ 处各模式的标记](images/phonon-irreps.png)

*L1<sub>2</sub> 结构的 Cu<sub>3</sub>Au 的声子谱，图中标出了 Γ 处每组三个模式的标记。红外光能激发上面的两组 T1u，不能激发 T2u。频率为零的 T1u 是晶体的平移。*

`irreps` 返回一个 `PhononIrreps`。表中 I 是表示的个数，G 是保持波矢不变的对称操作数：

| 属性 | 类型 | 含义 |
|---|---|---|
| `q` | (3,) float64 | 波矢 |
| `frequencies` | (I,) float64 | 每个表示的频率，单位 THz，按升序排列 |
| `dimensions` | (I,) int64 | 每个表示包含几个模式，对称性使这些模式频率相同 |
| `first` | (I,) int64 | 这些模式中的第一个在 `frequencies(q)` 中的索引，其余的紧随其后 |
| `labels` | str 的元组或 `None` | Γ 处的 Mulliken 标记，例如 `"T1u"` |
| `infrared`、`raman` | (I,) bool 或 `None` | 对称性是否允许红外光激发这些模式，是否允许它们散射光（拉曼）。只在 Γ 处给出。晶体的平移两者都不算 |
| `characters` | (I, G) complex128 | 每个表示对每个操作的特征标 |
| `point_group` | str | 保持波矢不变的旋转所构成的群，用 Hermann–Mauguin 符号表示 |
| `rotations` | (G, 3, 3) float64 | 这些旋转，用笛卡尔坐标表示 |
| `translations` | (G, 3) float64 | 每个旋转所带的平移，单位 Å |

**标记。** 字母 A 和 B 表示一个模式，E 表示两个，T 表示三个。哪些模式叫 B1，哪些叫 B2，取决于坐标轴的选择。MDAPY 采用国际晶体学表的坐标轴，选择与 phonopy 相同。如果晶体有主轴，下标为 1 的模式在垂直于主轴的二次轴下不变号；如果群中没有这样的轴，则在包含主轴的镜面下不变号。这样的轴或镜面有两类时，看沿 **a** 的轴，或垂直于 **a** 的镜面。在正交晶体中，B1、B2 和 B3 分别在沿 **c**、**b** 和 **a** 的二次轴下不变号；在 mm2 群中，B1 在垂直于 **b** 的镜面下不变号。有些论文中这些标记是对调的。

**其他波矢。** 在 Γ 以外，可以得到特征标和维数，但没有标记。如果晶体有螺旋轴或滑移面，布里渊区边界上的特征标包含分数平移的相位。时间反演可能使两个表示的频率相同，这时它们作为两项列出。

**“允许”的含义。** 对称性只说明一个模式能不能有活性。它吸收得多强，要由 [Born 有效电荷](#infrared-intensities)计算。

晶胞必须是[原胞](#primitive-cell)，原子要位于对称的位置上，误差不超过 1e-5 Å。MDAPY 先把动力学矩阵对所有对称操作取平均，消除有限差分的微小误差，再给模式分类。因此这里的频率可能与 `frequencies` 的略有不同。如果带有[极性晶体](#polar-crystals)的修正，Γ 处的模式不含 LO-TO 劈裂。

### 让原子沿一个模式位移 { #displaced-supercells }

虚频说明，原子沿这个模式移动时能量会降低。要找到更稳定的结构，可以让原子沿它位移，再弛豫。`displace` 返回原子位移后的超胞。下面的例子中，bcc 镍在布里渊区的 N 点不稳定：

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.phonons import phonons, primitive_cell
from mdapy.simulation import minimize
from mdapy.visualization import plot

eam = EAM.zhou(["Ni"])
crystal = build_crystal("bcc", 2.8, elements="Ni")
bcc = primitive_cell(minimize(crystal, eam, cell="isotropic").system)
unstable = phonons(bcc, eam)
n = [0.5, 0, 0]  # bcc 布里渊区的 N 点
unstable.frequencies(n)  # THz: -2.4, 5.5, 9.2

amplitudes = np.linspace(-0.3, 0.3, 31)  # Å
moved = [unstable.displace(n, 0, x) for x in amplitudes]  # 每个有两个原子
energies = np.array([eam.compute(s, ("energy",)).energy / 2 for s in moved])
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(amplitudes, 1000 * (energies - energies[15]), "o-")
    ax.set_xlabel("amplitude (Å)")
    ax.set_ylabel("energy (meV per atom)")
    plot.save(fig, "images/phonon-displace", formats=("png",))

lower = minimize(moved[20], eam, cell="full", max_steps=5000).system  # hcp
```

![bcc 镍的能量随不稳定模式的变化](images/phonon-displace.png)

*bcc 镍的原子沿 N 点的不稳定模式位移时的能量，以未位移的晶体为零点。位移增大到 0.18 Å 时，能量降低 10 meV/原子。如果盒子也弛豫，晶体变成 hcp，能量比 bcc 低 67 meV/原子。*

| 参数 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `q` | (3,) 或 (K, 3) float64 | | | 模式的波矢，或 K 个模式各自的波矢 |
| `mode` | int32 或 (K,) int32 | | | 模式在 `frequencies(q)` 中的索引，从 0 开始。不稳定的模式排在最前面 |
| `amplitude` | float64 或 (K,) float64 | | Å | 运动幅度最大的原子的位移 |
| `phase` | float64 或 (K,) float64 | 0.0 | rad | 振动的相位。从 0 到 2π，原子经历一个周期，波逆着 **q** 传播。从 0 到 −2π，波沿 **q** 传播 |
| `supercell` | int32、(3,) int32 或 (3, 3) int32 | | | 超胞，写法与 [`phonons`](#parameters) 相同，必须含整数个波。默认沿每个矢量重复晶胞，次数取满足这个要求的最小值，至多 24 |

超胞中的原子按晶胞依次排列，每个晶胞内的顺序与原晶胞相同，并保留所有列。新增的 `displacement` 列，(N, 3) float64，是每个原子偏离原位的位移，单位 Å，`render` 可以把它[画成箭头](../analysis/visualization/vibrations-and-moments.md)。

**多个模式。** 给每个模式各写一个值，原子就沿这些模式之和位移，例如 `displace([[0.5, 0, 0], [0, 0.5, 0]], [0, 0], [0.1, 0.1])`。只写一个值时，它对所有模式都适用。

**频率相同的模式**可以任意混合。MDAPY 这样选取混合方式：在模式允许的范围内，运动幅度最大的原子在第一个模式中沿 x 移动，在下一个中沿 y，在第三个中沿 z。结果不随机器而变。

**振幅。** 原子沿直线或椭圆运动。在 Γ 或 N 等波矢处，所有原子在相位为 0 时达到最大位移。在其他波矢处波是行进的，在给定的相位下，可能没有原子正好处于最大位移。

**动画。** 要展示原子怎样振动，可以计算一个周期中的各帧，写入文件用 OVITO 查看，或制作成[视频](../analysis/visualization/vibrations-and-moments.md#a-movie-of-a-wave)：

```python
frames = [
    unstable.displace(n, 2, 0.3, phase=-2 * np.pi * k / 20, supercell=4)
    for k in range(20)
]
```

### 模式 Grüneisen 参数 { #mode-gruneisen-parameters }

Grüneisen 参数 γ = −(V/ω) dω/dV 说明晶体膨胀时一个模式的频率降低多少。计算它需要体积略小和略大（例如 ±1 %）时的声子，原子的顺序要相同：

<!-- skip-test -->
```python
def scaled(cell, volume):
    s = volume ** (1 / 3)
    return cell.with_box(cell.box.matrix * s).with_columns(
        positions=cell["positions"] * s
    )


smaller = phonons(scaled(cell, 0.99), potential, supercell=result.supercell)
larger = phonons(scaled(cell, 1.01), potential, supercell=result.supercell)
result.gruneisen([0.5, 0.5, 0.5], smaller=smaller, larger=larger)  # 在 X 处
```

如果晶体中的原子可以在晶胞内移动而不破坏对称性，请在每个体积下固定盒子并弛豫原子。低于 1e-3 THz 的模式没有这个参数，值为 NaN。

### 热位移 { #thermal-displacements }

`thermal_displacements` 计算原子偏离各自位置的程度，用沿两个轴的位移之积的平均值 ⟨u<sub>α</sub>u<sub>β</sub>⟩ 表示，包含零点运动。对角元是沿 x、y 和 z 的均方位移：

<!-- skip-test -->
```python
u = result.thermal_displacements([300.0], mesh=20)  # (1, n, 3, 3) Å²
isotropic = np.trace(u, axis1=2, axis2=3) / 3
```

由沿散射矢量的均方位移可以得到 X 射线和中子衍射的 Debye–Waller 因子，B = 8π² ⟨u<sup>2</sup>⟩。对使用 `EAM.zhou` 的铜，300 K 时沿每个轴的均方位移为 0.0067 Å²，因此 B = 0.53 Å²。与 `thermal` 一样，不计入低于 1e-3 THz 的模式。

## 错误 { #errors }

以下情况 `phonons` 抛出 `InvalidParameter`：

- 盒子既不是各方向都周期，也不是[二维薄片](sheets.md)的盒子，或没有原子；
- 某个原子既没有元素也没有质量；
- 计算器不能计算力；
- `supercell` 不是由正整数组成，或不是行列式为正的整数矩阵；
- `displacement` 不为正。

`primitive_cell` 对同样的盒子抛出该异常。

以下情况 `Phonons` 的方法抛出 `InvalidParameter`：

- 波矢不是由三个数组成；
- `path` 是未知的晶格、晶胞不是上述取向的该晶格、某一段少于两个波矢，或 `points` 小于 2；
- `mesh` 或 `sigma` 不为正；
- 温度为负，或 `thermal`、`thermal_displacements` 的网格上有低于 −0.01 THz 的虚频。这说明晶体不稳定，或超胞太小；
- `smaller` 或 `larger` 的原子数不同，或它们的体积不是分别小于和大于这些声子的体积；
- `epsilon` 的形状不是 (3, 3)，或 `born_charges` 的形状不是 (n, 3, 3)；
- 给 `irreps` 传入了多个波矢，或晶胞不是原胞；
- `ModeParts.element` 的元素在晶胞中不存在；
- 在 `displace` 中，`mode` 不是 0 到 3n − 1 的整数，波矢、模式、振幅和相位的个数不匹配，振幅或相位不是有限值，超胞不含整数个波，或沿某个矢量重复 24 次以内的超胞都不含整数个波。

`unfold` 的错误列在[它的页面](phonon-unfolding.md#errors)上。

如果文件不是 `band.dat` 的格式，`read_band_structure` 抛出 `FileFormatError`。

## 定义 { #definition }

**力常数。** 第一个晶胞中的原子 $a$ 沿笛卡尔方向 $\beta$ 移动 $\pm\Delta$（`displacement`）。力常数是超胞中各原子 $j$ 受力 $\mathbf F$ 的中心差分：

$$
\Phi_{a\beta, j\gamma} = -\frac{F_{j\gamma}(+\Delta) - F_{j\gamma}(-\Delta)}{2\Delta},
$$

其中 $F_{j\gamma}(\pm\Delta)$ 是原子 $j$ 受力的 $\gamma$ 分量。MDAPY 随后使力常数对称，即 $\Phi_{a\beta,(b,\mathbf L)\gamma} = \Phi_{b\gamma,(a,-\mathbf L)\beta}$，其中 $(b, \mathbf L)$ 是原子 $b$ 在平移了晶格矢量 $\mathbf L$ 的晶胞中的副本。MDAPY 还使力常数对 $j$ 求和为零，这样平移整个晶体不改变能量。

**动力学矩阵。** 对晶胞中质量为 $m_a$ 和 $m_b$ 的原子 $a$ 和 $b$，波矢 $\mathbf q$ 处的动力学矩阵为

$$
D_{a\beta, b\gamma}(\mathbf q) = \frac{1}{\sqrt{m_a m_b}} \sum_{j \in b}
\Phi_{a\beta, j\gamma}\, \frac{1}{N_j} \sum_{\mathbf T}
e^{i\mathbf q\cdot(\mathbf r_j + \mathbf T - \mathbf r_a)}.
$$

第一个求和遍及超胞中作为 $b$ 的副本的原子 $j$。第二个求和遍及使 $j$ 离 $a$ 最近的 $N_j$ 个超胞平移 $\mathbf T$；如果有几个同样近，就都计入。$\mathbf r_a$ 和 $\mathbf r_j$ 是原子的位置，指数中的 $i$ 是虚数单位（[Born 和 Huang (1954)](../reference/references.md#born1954)）。

本征值为 $\omega^2$，$\omega$ 是角频率。频率 $\nu = \omega/2\pi$ 的符号与本征值相同。本征矢量 $\mathbf e$ 就是极化矢量。在平移了晶格矢量 $\mathbf R$ 的晶胞中，原子 $b$ 随时间 $t$ 的运动为 $\mathbf e_b\, e^{i\mathbf q\cdot(\mathbf R + \mathbf r_b) - i\omega t}/\sqrt{m_b}$，其中 $\mathbf e_b$ 是 $\mathbf e$ 中属于原子 $b$ 的三个分量。

**态密度。** 设网格上有 $K$ 个波矢，晶胞中有 $n$ 个原子，每个原子的态密度为

$$
g(\nu) = \frac{1}{Kn}\sum_{\mathbf q, s} \delta(\nu - \nu_{\mathbf q s}),
$$

其中 $\nu_{\mathbf q s}$ 是波矢 $\mathbf q$ 处分支 $s$ 的频率，分支共有 $3n$ 个。在四面体方法中，δ 函数 $\delta$ 展开到网格的每个四面体各顶点的频率之间（[Blöchl 等 (1994)](../reference/references.md#blochl1994)）。使用 `sigma` 时，用高斯函数代替它。在原子 $a$ 的投影态密度中，每个模式的权重为 $|\mathbf e_a|^2$，对四面体的各顶点取平均。

**模式中是什么在动。** 极化矢量的长度为 1。原子 $a$ 在模式中的占比、纵向占比 $l$ 和参与率 $p$ 为

$$
P_a = |\mathbf e_a|^2, \qquad
l = \sum_a \left| \frac{\mathbf q}{|\mathbf q|} \cdot \mathbf e_a \right|^2, \qquad
p = \frac{1}{n \sum_a P_a^2},
$$

其中 $\mathbf q$ 取笛卡尔坐标。对频率相同的模式，$P_a$ 和 $l$ 取它们的平均值，$p$ 由平均后的 $P_a$ 得到。

**热力学性质。** 设 $h$ 为 Planck 常数，$k_B$ 为 Boltzmann 常数，$T$ 为温度，$x = h\nu/k_B T$。频率为 $\nu$ 的模式对自由能 $F$、能量 $E$、熵 $S$ 和定容热容 $C_V$ 的贡献为

$$
F = \frac{h\nu}{2} + k_BT\ln(1 - e^{-x}),\quad
E = h\nu\left(\frac12 + \frac{1}{e^x - 1}\right),\quad
S = k_B\left[\frac{x}{e^x - 1} - \ln(1 - e^{-x})\right],\quad
C_V = k_B\frac{x^2 e^x}{(e^x - 1)^2}.
$$

对 $3nK$ 个模式求和后除以 $nK$。

**红外强度。** Γ 处模式 $s$ 的强度为

$$
I_s = \sum_\alpha \left| \sum_{a\beta} Z^*_{a,\alpha\beta}\,
\frac{e_{a\beta}(s)}{\sqrt{m_a}} \right|^2,
$$

其中 $Z^*_{a,\alpha\beta}$ 是原子 $a$ 沿 $\beta$ 移动时晶胞偶极矩沿 $\alpha$ 的变化率（[Gonze 和 Lee (1997)](../reference/references.md#gonze1997)）。

**不可约表示。** 晶体的一个对称操作把点 $\mathbf r$ 移到 $R\mathbf r + \mathbf t$，把原子 $a$ 移到位置 $\mathbf r'$，那里有原子 $b$ 的一个副本。如果这个操作保持波矢不变，即 $R\mathbf q = \mathbf q$，至多相差一个倒格矢，它对极化矢量的作用为

$$
\mathbf e'_b = R\,\mathbf e_a\, e^{i\mathbf q\cdot(\mathbf r_a - \mathbf r')} .
$$

同一频率的各个模式构成这些操作的一个表示，特征标就是表示矩阵的迹。平移一个晶格矢量 $\mathbf l$ 对应因子 $e^{-i\mathbf q\cdot\mathbf l}$（[Maradudin 和 Vosko (1968)](../reference/references.md#maradudin1968)）。如果不同表示的模式碰巧频率相同，MDAPY 会把它们分开。在 Γ 处极化矢量为实数，两个互为复共轭的表示算作一个，标记为 E。

在 Γ 处，如果一个模式的表示包含在矢量的表示中，这个模式就有红外活性；如果包含在二阶对称张量的表示中，就有拉曼活性。

**位移后的原子。** 在晶格矢量 $\mathbf R$ 处的晶胞中，原子 $b$ 的位移为

$$
\mathbf u_b(\mathbf R) = A\,\mathrm{Re}\left[
\frac{\mathbf w_b}{\sqrt{m_b}}\, e^{i(\mathbf q\cdot\mathbf R + \varphi)}\right],
\qquad \mathbf w_b = \mathbf e_b\, e^{i\mathbf q\cdot\mathbf r_b},
$$

其中 $\varphi$ 是 `phase`，对沿 $\mathbf q$ 传播的波，它相当于 $-\omega t$。因子 $A$ 使运动幅度最大的原子在一个周期中的最大位移等于 `amplitude`。位移很小时，能量升高 $\frac12\omega^2\sum m u^2$，对超胞中的所有原子求和。

**模式 Grüneisen 参数。** 对晶胞体积 $V$ 下本征值为 $\omega^2$、极化矢量为 $\mathbf e$ 的模式，有

$$
\gamma = -\frac{V}{\omega}\frac{\partial \omega}{\partial V}
= -\frac{V}{2\omega^2}\, \mathbf e^\dagger \frac{D(V_+) - D(V_-)}{V_+ - V_-} \mathbf e ,
$$

其中 $D(V_-)$ 和 $D(V_+)$ 是 `smaller` 和 `larger` 在同一波矢处的动力学矩阵，$\mathbf e^\dagger$ 是 $\mathbf e$ 的共轭转置。与 phonopy 一样，如果几个模式的本征值相差小于 1e-4 eV/(Å² amu)，MDAPY 取使 $D$ 的变化为对角矩阵的混合方式。

**热位移。** 温度 $T$ 下，原子 $a$ 沿笛卡尔方向 $\alpha$ 和 $\beta$ 的位移 $u_{a\alpha}$ 与 $u_{a\beta}$ 之积的平均值为

$$
\langle u_{a\alpha} u_{a\beta} \rangle = \frac{1}{K m_a} \sum_{\mathbf q, s}
\frac{\hbar}{\omega_{\mathbf q s}}\left(n_{\mathbf q s} + \frac12\right)
\mathrm{Re}\, e_{a\alpha}(\mathbf q s)\, e^*_{a\beta}(\mathbf q s),
$$

其中 $\hbar$ 是约化 Planck 常数，$\omega_{\mathbf q s}$ 是 $\mathbf q$ 处分支 $s$ 的角频率，$n_{\mathbf q s} = 1/(e^{\hbar\omega_{\mathbf q s}/k_BT} - 1)$ 是它的 Bose–Einstein 占据数。$e_{a\alpha}(\mathbf q s)$ 是原子 $a$ 极化矢量的 $\alpha$ 分量，$e^*$ 是它的复共轭，$\mathrm{Re}$ 表示实部。

**极性晶体。** 偶极子在动力学矩阵中增加下面这一项，还要除以两个质量的平方根：

$$
C_{ij}(\mathbf q) = \frac{4\pi e^2}{4\pi\varepsilon_0\,\Omega}\Big[\sum_{\mathbf G}
\frac{(\mathbf K \cdot Z_i)(\mathbf K \cdot Z_j)^{\mathsf T}}{\mathbf K\cdot\varepsilon\mathbf K}
e^{-\mathbf K\cdot\varepsilon\mathbf K/4\Lambda^2} e^{2\pi i \mathbf G\cdot(\mathbf r_i - \mathbf r_j)}
- \delta_{ij} \sum_{j'}\sum_{\mathbf G \ne 0} (\ldots)_{\mathbf q = 0}\Big],
\qquad \mathbf K = \mathbf q + \mathbf G,
$$

其中 $Z_i$ 是原子 $i$ 的 Born 有效电荷，$\varepsilon$ 是介电张量，$\Omega$ 是晶胞体积。这个公式中的波矢不含因子 2π。求和遍及一个球内的倒格矢，球中约有 300 个倒格矢；Λ 的取值使高斯函数在球面上降到 1e-10。在 Γ 处，**K** = 0 的项为 $\hat{\mathbf d}\hat{\mathbf d}^{\mathsf T}/\hat{\mathbf d}\cdot\varepsilon\hat{\mathbf d}$，$\hat{\mathbf d}$ 是趋近 Γ 的方向。

在超胞的各波矢处从力常数中减去 $C$，每个波矢先移入第一布里渊区。对布里渊区边界上的点，MDAPY 的选择与 phonopy 相同。

**极性二维薄片。** 对面积为 $A$ 的薄片，这一项是真空中单个薄片的贡献（[Sohier 等 2017](../reference/references.md#sohier2017)）：

$$
C_{ij}(\mathbf q) = \frac{4\pi^2 e^2}{4\pi\varepsilon_0\,A}\Big[\sum_{\mathbf G}
\frac{(\mathbf K \cdot Z_i)(\mathbf K \cdot Z_j)^{\mathsf T}}
{|\mathbf K| + 2\pi\,\mathbf K\cdot r\,\mathbf K}
e^{-|\mathbf K|^2/4\Lambda^2} e^{2\pi i \mathbf G\cdot(\mathbf r_i - \mathbf r_j)}
- \delta_{ij} \sum_{j'}\sum_{\mathbf G \ne 0} (\ldots)_{\mathbf q = 0}\Big],
\qquad r = \frac{c}{2}(\varepsilon_\parallel - 1).
$$

其中 $\mathbf G$ 和 $\mathbf K$ 在面内，位于一个圆内，圆中约有 300 个这样的矢量。$\varepsilon_\parallel$ 是高度为 $c$ 的周期盒子的介电张量的面内分量，$r$ 是薄片的屏蔽长度，它不依赖于 $c$。**K** = 0 的项为零，因此 Γ 处的频率不依赖于方向。

<!-- translated from b0dfaa2573df -->
