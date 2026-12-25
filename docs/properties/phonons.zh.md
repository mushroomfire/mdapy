# 声子

`mdapy.properties.phonons.phonons(system, calculator, *, supercell=None,
displacement=0.01, symmetry=None)` 由超胞中原子位移后受到的力给出晶体的简谐振动：任意波矢处的频率和极化矢量、能带结构、态密度以及振动的热力学性质。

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

*用 EAM 势函数的铜沿 Γ–X–U|K–Γ–L–W–X 的声子色散，旁边是态密度。*

!!! warning "先弛豫晶体"
    力常数属于原子当前所在的位置。应如上先弛豫位置和盒子：原子上残留的力或盒子上的应力会改变频率，偏离能量极小值的晶体可能有虚频。

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 晶体的晶胞（每个方向都周期）或[二维薄片](sheets.md)的晶胞，带 `element` 或 `mass` 列；最好用其原胞 |
| `calculator` | `Calculator` | | | 计算力 |
| `supercell` | int32、(3,) int32 或 (3, 3) int32 | | | 晶胞沿其各矢量的重复数，或整数矩阵，其各行乘以晶胞矢量即超胞矢量；默认为在每个方向上厚度至少为计算器截断半径两倍、最接近立方体的超胞 |
| `displacement` | float64 | 0.01 | Å | 原子的位移 $\Delta$ |
| `symmetry` | bool 或 `None` | `None` | | 只移动不能由对称性彼此联系的原子，并只沿不能由对称性彼此联系的轴移动，对称操作由 [spglib](../analysis/space-group.md) 找到：`True` 或 `False`；默认的 `None` 表示 `True` |

计算器对晶胞中每个原子在超胞上计算六次力，因此原胞开销最小：fcc 铜的一个原子需 6 次计算，其四原子立方胞需 24 次。利用晶胞对称性时（通过把超胞映射到自身的操作），每组等价原子中只移动一个原子，沿最少的几个轴移动，这些轴在保持该原子不动的操作下的像张满整个空间；并且仅当没有这样的操作能把某轴反向时才另外移动 $-\Delta$：无论立方胞还是原胞，fcc 和 bcc 只需一次计算，hcp 需 2 次，L1<sub>2</sub> 需 3 次；其他位移的力是这些力的像。当对称操作把坐标轴变为坐标轴时（如立方晶体），力常数在舍入误差内相同；当操作把轴旋转 60° 时（如 hcp），两者之差即有限差分的误差，量级为 $\Delta^2$。没有对称性的晶体（如特殊准随机结构）得不到任何好处。默认超胞的构造与晶胞形状无关：对截断半径 5.5 Å，fcc 的原胞给出 4 × 4 × 4 个立方胞的立方体，与立方胞给出的超胞相同。超胞的力常数范围达到其尺寸的一半；默认超胞包含截断半径以内的相互作用，而 EAM 等多体相互作用的作用范围是两倍，因此更大的超胞可能使频率略有变化。

使用计算器 [`DFT`](../dft/dft.md) 时，不需要超胞即可得到相同的力常数，方法是由电子对超胞所重复的各波矢位移的响应得到：[`ElectronicStructure.phonons`](../dft/dfpt.md)。

**磁矩和质量。** 对称操作必须把每个原子变到磁矩相同的原子上，磁矩由体系的 `magmoms` 列或 [`DFT`](../dft/dft.md) 的 `magmoms` 给出：磁矩逐层反向的立方反铁磁体是四方的。磁矩为矢量，或 `DFT` 使用 `spin_orbit=True` 时，只利用磁矩相同的原子之间的平移，因为旋转还必须同时转动磁矩，此时计算时间更长。声子的晶胞以 `magmoms` 列记录 `DFT` 的磁矩。同一元素在 `mass` 列中有不同质量时，力常数的对称性不变，而群速度的对称性要考虑质量。

`primitive_cell(system, *, tolerance=1e-4)` 给出晶体的最小晶胞：一个原胞的原子，处在由晶体的短晶格矢量构成、原点相同的盒子中。元素、类型、质量和磁矩（`magmoms`）都相同的原子视为同类；`tolerance` 是一个原子与另一原子的像之间允许的最大距离（Å）。已经是原胞的盒子原样返回。

## 结果 { #results }

`phonons` 返回一个 `Phonons`。波矢以晶胞的倒格矢为单位：$\mathbf q = (h, k, l)$ 即 $h\mathbf b_1 + k\mathbf b_2 + l\mathbf b_3$，其中 $\mathbf b_j$ 是晶胞晶格矢量 $\mathbf a_i$ 的倒格矢，$\mathbf a_i\cdot\mathbf b_j = 2\pi\delta_{ij}$，$\delta_{ij}$ 在 $i = j$ 时为 1，否则为 0。

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `cell` | `System` | 这些振动所属的晶体 |
| `supercell` | (3, 3) int64 | 超胞矩阵；只读 |
| `force_constants` | (n, nS, 3, 3) float64 | 晶胞中各原子与超胞中各原子之间的力常数 $\Phi$（eV/Å²）（S 个晶胞，晶胞本身排在最前）；只读；[`ForceConstants`](force-constants.md) 可为 phonopy 写出它们 |
| `frequencies(q, *, direction=None)` | (3n,) 或 (K, 3n) float64 | 一个或 K 个波矢处的频率（THz），升序；虚频为负；带非解析修正时，Γ 处为沿趋近方向的值 |
| `modes(q)` | float64 和 complex128 数组的元组 | 频率，以及各模式的 (3n, n, 3) 或 (K, 3n, n, 3) 复极化矢量 |
| `infrared_intensities(born_charges)` | (3n,) float64 | Γ 处各模式的红外强度（e²/amu），顺序同频率（[见下文](#results)） |
| `group_velocities(q, *, symmetry=None)` | (3n, 3) 或 (K, 3n, 3) float64 | 各模式的群速度（Å/ps，即 THz Å），顺序同频率 |
| `band_structure(path, *, points=51, connected=False)` | `BandStructure` | 沿路径的频率 |
| `dos(mesh=20, *, frequencies=None, sigma=None, projected=False)` | `PhononDOS` | 态密度 |
| `thermal(temperatures, *, mesh=20)` | `ThermalProperties` | 振动的热力学性质 |
| `gruneisen(q, *, smaller, larger)` | (3n,) 或 (K, 3n) float64 | 模式 Grüneisen 参数，由较小和较大体积下的声子得到 |
| `thermal_displacements(temperatures, *, mesh=20)` | (T, n, 3, 3) float64 | 晶胞中各原子沿每对坐标轴的位移乘积的平均值（Å²） |
| `with_dielectric(epsilon, born_charges)` | `Phonons` | 带非解析修正的极性晶体的同一套声子（[见下文](#results)） |
| `epsilon`, `born_charges` | (3, 3) 和 (n, 3, 3) float64 或 `None` | 该修正的介电张量和 Born 有效电荷 |

**极性晶体。** 在离子晶体中，运动原子的长程 Coulomb 力使动力学矩阵依赖于 **q** 趋近 Γ 的方向：原子沿 **q** 运动的纵光学模高于横光学模（LO-TO 分裂），有限超胞的力无法包含这一点。`with_dielectric` 根据 Born 有效电荷和高频介电张量把这一分裂加进来，做法同 phonopy 的默认方式（[Gonze and Lee 1997](../reference/references.md#gonze1997)）：把在倒格子上求和的偶极-偶极力从超胞各波矢处的力常数中扣除，再在每个 **q** 处加回，使得在这些波矢处动力学矩阵仍是力常数给出的矩阵。电荷和张量来自 MDAPY 的 [DFT](../dft/electronic-structure.md#results)（`ElectronicStructure.dielectric`）或任何代码：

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

在 Γ 点本身，频率依赖于方向：不带 `direction` 的 `frequencies` 给出横向模以及力常数的纵声学模，给出该参数时则是从该方向趋近的频率；能带结构取每条线段的方向，因此两条线段之间的 Γ 可能显示两组频率。群速度也对该修正求导。电荷在晶胞上之和必须为零（声学求和规则），原子顺序与晶胞一致。

对[二维薄片](sheets.md)，偶极子是真空中薄片的偶极子，仅由薄片自身屏蔽：纵光学模从 Γ 起随 |**q**| 线性地高于横光学模，两者在 Γ 处无论沿哪个方向趋近都相合，与 Quantum ESPRESSO 中带 `loto_2d` 的 `matdyn.x` 给出的一致（[Sohier et al. 2017](../reference/references.md#sohier2017)）。此时 `epsilon` 是在每个方向都周期、盒子矢量与薄片盒子相同的盒子中薄片的介电张量，即该周期盒子的 DFT 计算所给的值：它的面内分量减 1 再乘以盒子高度的一半，就是薄片的屏蔽长度，它与盒子高度无关。介电张量和电荷中只有属于面内场的部分起作用。超胞的力中包含上下薄片的影响，真空层越厚影响越小：真空层厚度不小于超胞宽度即可使它很小。

**红外强度。** 光激发 Γ 处改变晶胞偶极矩的模式。`infrared_intensities` 由 Born 有效电荷给出每个模式的强度，其中 `polar` 和 `response` 来自上文：

<!-- skip-test -->
```python
frequencies = polar.frequencies([0, 0, 0])  # THz
intensities = polar.infrared_intensities(response.born_charges)  # e²/amu
```

1 个 e²/amu 等于 974.9 km/mol，即分子光谱中的单位。这些模式是横向模，红外吸收所显示的就是它们的频率。同一频率的多个模式中，只有强度之和有意义。当电荷在晶胞上之和为零时，平移模式的强度为零；它们显示出的数值是该求和的误差。

**群速度。** 模式的速度是其角频率对波矢的导数，由动力学矩阵的导数得到。频率相同（相差 1e-4 THz 以内）的模式张成一个空间，其中任何基都同样有效；它们的速度取使动力学矩阵沿方向 (1, 2, 3) 的导数成对角形的那组基，做法同 [phonopy](https://phonopy.github.io/phonopy/)。使用 `symmetry` 时，速度在由 spglib 找到的、保持该波矢本身不变的晶体旋转上取平均，使这类模式的速度保持晶体的对称性。低于 1e-4 THz 的模式（Γ 处的平移）没有速度。

<!-- skip-test -->
```python
result.group_velocities([0.25, 0, 0.25])  # (3, 3) Å/ps
```

**能带结构。** `path` 为以下之一：

- `"auto"`：由晶体对称性得到的标准路径，适用于任意取向的任意晶体，由 [seekpath](https://seekpath.readthedocs.io) 给出（[Hinuma et al. (2017)](../reference/references.md#hinuma2017)）；其特殊点换算为该晶胞的波矢；
- `"sc"`、`"fcc"`、`"bcc"` 或 `"hexagonal"`：该晶格的标准路径，sc、bcc 和 hexagonal 用 [Setyawan and Curtarolo (2010)](../reference/references.md#setyawan2010) 的路径，fcc 用 seekpath 的路径，适用于其惯用胞坐标轴沿 x、y、z，或 a 沿 x、c 沿 z 的晶胞（即 `build_crystal` 所构建的取向）；
- 手动给出的路径各段，每段是由直线相连的带标签波矢列表，`[[("Γ", (0, 0, 0)), ("X", (0.5, 0.5, 0.5))], ...]`，各波矢以所给晶胞的倒格矢表示。它们依赖于晶胞：在 `primitive_cell` 得到的 fcc 晶格原胞中，X 是 (0.5, 0.5, 0.5)，而不是教科书中的 (0.5, 0, 0.5)（教科书的原胞基矢不同），因此从表格中照抄的路径可能是错的；对 `build_crystal` 所给取向的任何晶胞（无论是否原胞），命名路径都是正确的。

`points` 是每条线段上的波矢数。每个波矢处频率按升序排列，因此两支交叉时在交叉处交换所在的列；用 `connected` 时，每一列根据极化矢量从一个波矢到下一个波矢跟踪一支，穿过交叉点。在几支频率相同的点（如特殊点处），它们的极化矢量会混合，因此每一支用它此前的矢量穿过这些点进行跟踪；在某段起点处，频率相同的各支按它们在下一个波矢处的顺序区分。

| 属性 | 类型 | 含义 |
|---|---|---|
| `q` | (P, 3) float64 | 波矢 |
| `distances` | (P,) float64 | 沿路径的距离（1/Å） |
| `frequencies` | (P, 3n) float64 | 频率（THz），升序；连接时每列为一支 |
| `labels` | (float64, str) 的元组 | 各特殊点的距离和标签；路径断开处两个标签合并，如 `"U\|K"` |
| `write(path)` | | 按 phonopy 写 `band.dat` 的方式写出能带结构 |

`BandStructure.write` 写出 phonopy 的 `band.dat` 格式：先是各线段端点的距离，然后逐支逐段写出，距离不含因子 2π，与 phonopy 一致；MDAPY 的文件和 phonopy 的文件（例如来自 VASP 计算）绘图方式相同。`read_band_structure(path)` 把这种文件读入一个 `BandStructure`，距离带因子 2π，但没有波矢，因为文件中不保存波矢。要把另一计算的能带结构沿同一路径画到 MDAPY 的能带结构上，可逐段把其距离移到 MDAPY 的距离上，两者的差别随晶格常数而异：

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

**态密度。** 沿每个倒格矢取 `mesh` 个波矢、过 Γ 点的网格上的模式给出态密度，用线性四面体法，或对每个模式用宽度为 `sigma` THz 的 Gauss 函数。`frequencies` 是给出态密度的频率点，默认为从 0 到略高于最高频率的 501 个点。不稳定晶体的虚频显示为负值，此时默认频率从略低于最低频率处开始。用 `projected` 时，晶胞中各原子有自己的分量。

| 属性 | 类型 | 含义 |
|---|---|---|
| `frequencies` | (F,) float64 | 频率（THz） |
| `dos` | (F,) float64 | 每原子每 THz 的态数，积分为 3 |
| `projected` | (F, n) float64 或 `None` | 晶胞中各原子的态密度，各自积分为 3，其平均值为 `dos` |

**热力学性质。** 对网格上的模式求和，按每原子计；低于 1e-3 THz 的模式（晶体的平移）不计入。虚频模式没有简谐自由能：沿该模式能量下降，因此含这类模式的晶体不存在热力学性质。

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `temperatures` | (T,) float64 | K | 温度 |
| `free_energy` | (T,) float64 | eV | 振动的 Helmholtz 自由能 $F$，含零点能 |
| `energy` | (T,) float64 | eV | 振动能量 $E$，含零点能 |
| `entropy` | (T,) float64 | eV/K | 振动熵 $S$ |
| `heat_capacity` | (T,) float64 | eV/K | 定容热容 $C_V$ |

**模式 Grüneisen 参数。** 晶体膨胀时各模式频率下降多少，γ = −(V/ω) dω/dV，由同一晶体在较小和较大体积下（原子顺序相同）的声子得到，例如把晶胞按体积缩放 ±1 %；有自由坐标的晶体，其原子应先在每个体积下固定盒子弛豫。两个体积间动力学矩阵的变化除以体积变化，给出各模式的 dω/dV；频率几乎相同的模式（其频率平方之差小于 1e-4 eV/(Å² amu)，判据同 phonopy）在使该变化矩阵成对角形的基中分开。低于 1e-3 THz 的模式（平移）没有该参数：NaN。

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

**热位移。** 各原子位移（含零点运动）的乘积平均值 ⟨u<sub>α</sub>u<sub>β</sub>⟩，由网格上的模式求和得到；低于 1e-3 THz 的模式（平移）不计入。对角元是沿 x、y、z 的均方位移；各向同性值是迹的三分之一，X 射线和中子衍射的 Debye–Waller 因子是 B = 8π² ⟨u<sup>2</sup>⟩，沿散射矢量取值。用 `EAM.zhou` 的铜在 300 K 时沿每个轴的均方位移为 0.0067 Å²，因此 B = 0.53 Å²。

<!-- skip-test -->
```python
u = result.thermal_displacements([300.0], mesh=20)  # (1, n, 3, 3) Å²
isotropic = np.trace(u, axis1=2, axis2=3) / 3
```

## 错误 { #errors }

在下列情况 `phonons` 抛出 `InvalidParameter`：盒子既非每个方向都周期也不是[二维薄片](sheets.md)的盒子，或没有原子；原子既无元素也无质量；计算器不计算力；超胞不是正整数或行列式为正的整数矩阵；位移不为正。`primitive_cell` 在盒子非周期时抛出该异常。`frequencies`、`modes`、`group_velocities` 和 `gruneisen` 在有波矢不是三个数时抛出它；`gruneisen` 在声子属于其他原子、或体积并非一小一大时抛出它；`band_structure` 在晶格未知、晶胞不是该晶格的标准取向、某段少于两个波矢或点数少于两个时抛出它；`dos`、`thermal` 和 `thermal_displacements` 在网格或 `sigma` 不为正时抛出它，`thermal` 和 `thermal_displacements` 还在温度为负、以及网格上有低于 −0.01 THz 的虚频时抛出它（这意味着晶体不稳定或超胞太小）。张量不是 (3, 3) 或电荷不是 (n, 3, 3) 时，`with_dielectric` 抛出 `InvalidParameter`；`infrared_intensities` 对这样的电荷也抛出该异常。

## 定义 { #definition }

力常数是当第一个晶胞中原子 $a$ 沿笛卡尔方向 $\beta$ 移动 $\pm\Delta$（`displacement`）时，超胞中原子 $j$ 所受力 $\mathbf F$ 的中心差分：

$$
\Phi_{a\beta, j\gamma} = -\frac{F_{j\gamma}(+\Delta) - F_{j\gamma}(-\Delta)}{2\Delta},
$$

其中 $F_{j\gamma}(\pm\Delta)$ 是原子 $j$ 所受力的分量 $\gamma$。将它们对称化，$\Phi_{a\beta,(b,\mathbf L)\gamma} = \Phi_{b\gamma,(a,-\mathbf L)\beta}$，其中 $(b, \mathbf L)$ 是晶胞中原子 $b$ 在经晶格平移 $\mathbf L$ 后的晶胞中的副本，并使其对 $j$ 求和为零，从而整体移动晶体不耗能。晶胞中质量为 $m_a$ 和 $m_b$ 的原子 $a$ 和 $b$ 的动力学矩阵为

$$
D_{a\beta, b\gamma}(\mathbf q) = \frac{1}{\sqrt{m_a m_b}} \sum_{j \in b}
\Phi_{a\beta, j\gamma}\, \frac{1}{N_j} \sum_{\mathbf T}
e^{i\mathbf q\cdot(\mathbf r_j + \mathbf T - \mathbf r_a)},
$$

其中 $\mathbf q$ 为波矢，$i$ 为虚数单位，$\mathbf r_a$ 和 $\mathbf r_j$ 为原子位置，求和遍及超胞中作为 $b$ 副本的原子 $j$，$\mathbf T$ 遍及超胞的 $N_j$ 个平移，这些平移使 $j$ 离 $a$ 最近且距离都相等（[Born and Huang (1954)](../reference/references.md#born1954)）。其本征值为 $\omega^2$，$\omega$ 为角频率，频率 $\nu = \omega/2\pi$ 取本征值的符号；其本征矢量 $\mathbf e$ 是极化矢量，因而在晶格平移 $\mathbf R$ 处晶胞中的原子 $b$ 随时间 $t$ 按 $\mathbf e_b\, e^{i\mathbf q\cdot(\mathbf R + \mathbf r_b) - i\omega t}/\sqrt{m_b}$ 运动，$\mathbf e_b$ 为 $\mathbf e$ 中原子 $b$ 的三个分量。

Γ 处模式 $s$ 的红外强度为

$$
I_s = \sum_\alpha \left| \sum_{a\beta} Z^*_{a,\alpha\beta}\,
\frac{e_{a\beta}(s)}{\sqrt{m_a}} \right|^2,
$$

$Z^*_{a,\alpha\beta}$ 为原子 $a$ 沿 $\beta$ 移动时晶胞偶极矩沿 $\alpha$ 的变化（[Gonze and Lee (1997)](../reference/references.md#gonze1997)）。

含 $n$ 个原子的晶胞在 $K$ 个波矢上的每原子态密度为

$$
g(\nu) = \frac{1}{Kn}\sum_{\mathbf q, s} \delta(\nu - \nu_{\mathbf q s}),
$$

其中 $\nu_{\mathbf q s}$ 是网格波矢 $\mathbf q$ 处支 $s$（$3n$ 支之一）的频率，$\delta$ 为 Dirac delta 函数，每个 delta 函数在网格的四面体上于顶点频率之间展开（[Blöchl et al. (1994)](../reference/references.md#blochl1994)），或用 Gauss 函数。原子 $a$ 的投影态密度在每个四面体的顶点上用 $|\mathbf e_a|^2$ 对每个模式加权。

本征值为 $\omega^2$、极化矢量为 $\mathbf e$ 的模式在晶胞体积 $V$ 处的模式 Grüneisen 参数为

$$
\gamma = -\frac{V}{\omega}\frac{\partial \omega}{\partial V}
= -\frac{V}{2\omega^2}\, \mathbf e^\dagger \frac{D(V_+) - D(V_-)}{V_+ - V_-} \mathbf e ,
$$

其中 $D(V_-)$ 和 $D(V_+)$ 是体积 $V_-$ 和 $V_+$ 下声子 `smaller` 和 `larger` 在同一波矢处的动力学矩阵，$\mathbf e^\dagger$ 是 $\mathbf e$ 的共轭转置。

原子 $a$ 的热位移为

$$
\langle u_{a\alpha} u_{a\beta} \rangle = \frac{1}{K m_a} \sum_{\mathbf q, s}
\frac{\hbar}{\omega_{\mathbf q s}}\left(n_{\mathbf q s} + \frac12\right)
\mathrm{Re}\, e_{a\alpha}(\mathbf q s)\, e^*_{a\beta}(\mathbf q s),
$$

即温度 $T$ 下原子 $a$ 沿笛卡尔方向 $\alpha$ 和 $\beta$ 的位移 $u_{a\alpha}$ 与 $u_{a\beta}$ 之积的平均值，其中 $\hbar$ 为约化 Planck 常数，$\omega_{\mathbf q s}$ 为 $\mathbf q$ 处支 $s$ 的角频率，$n_{\mathbf q s} = 1/(e^{\hbar\omega_{\mathbf q s}/k_BT} - 1)$ 为其 Bose–Einstein 占据数，$k_B$ 为 Boltzmann 常数，$e_{a\alpha}(\mathbf q s)$ 为其极化矢量中原子 $a$ 的分量 $\alpha$，$e^*$ 为复共轭，$\mathrm{Re}$ 为实部。

记 $h$ 为 Planck 常数、$k_B$ 为 Boltzmann 常数、温度 $T$ 下 $x = h\nu/k_B T$，频率为 $\nu$ 的每个模式对自由能 $F$、能量 $E$、熵 $S$ 和定容热容 $C_V$ 的贡献为

$$
F = \frac{h\nu}{2} + k_BT\ln(1 - e^{-x}),\quad
E = h\nu\left(\frac12 + \frac{1}{e^x - 1}\right),\quad
S = k_B\left[\frac{x}{e^x - 1} - \ln(1 - e^{-x})\right],\quad
C_V = k_B\frac{x^2 e^x}{(e^x - 1)^2},
$$

对 $3nK$ 个模式求和后除以 $nK$。

极性晶体的非解析修正（同 phonopy 的默认方式，即方法 `"gonze"`）向质量加权的动力学矩阵中加入偶极-偶极项

$$
C_{ij}(\mathbf q) = \frac{4\pi e^2}{4\pi\varepsilon_0\,\Omega}\Big[\sum_{\mathbf G}
\frac{(\mathbf K \cdot Z_i)(\mathbf K \cdot Z_j)^{\mathsf T}}{\mathbf K\cdot\varepsilon\mathbf K}
e^{-\mathbf K\cdot\varepsilon\mathbf K/4\Lambda^2} e^{2\pi i \mathbf G\cdot(\mathbf r_i - \mathbf r_j)}
- \delta_{ij} \sum_{j'}\sum_{\mathbf G \ne 0} (\ldots)_{\mathbf q = 0}\Big],
\qquad \mathbf K = \mathbf q + \mathbf G,
$$

$Z_i$ 为原子 $i$ 的 Born 有效电荷，$\varepsilon$ 为介电张量，$\Omega$ 为晶胞体积；这里的波矢不含 2π。求和遍及一个包含约 300 个倒格矢的球内的倒格矢，Λ 使 Gauss 函数在球面上为 1e-10；**K** = 0 项在趋近方向 $\hat{\mathbf d}$ 下为 $\hat{\mathbf d}\hat{\mathbf d}^{\mathsf T}/\hat{\mathbf d}\cdot\varepsilon\hat{\mathbf d}$，没有方向时为零。在做 Fourier 求和之前，力常数在超胞各波矢处扣除 $C$，每个波矢取在第一 Brillouin 区内（在其边界上的等价点中按 phonopy 的方式选取）。

对面积为 $A$ 的薄片，该项是真空中自我屏蔽薄片的项（[Sohier et al. 2017](../reference/references.md#sohier2017)），

$$
C_{ij}(\mathbf q) = \frac{4\pi^2 e^2}{4\pi\varepsilon_0\,A}\Big[\sum_{\mathbf G}
\frac{(\mathbf K \cdot Z_i)(\mathbf K \cdot Z_j)^{\mathsf T}}
{|\mathbf K| + 2\pi\,\mathbf K\cdot r\,\mathbf K}
e^{-|\mathbf K|^2/4\Lambda^2} e^{2\pi i \mathbf G\cdot(\mathbf r_i - \mathbf r_j)}
- \delta_{ij} \sum_{j'}\sum_{\mathbf G \ne 0} (\ldots)_{\mathbf q = 0}\Big],
\qquad r = \frac{c}{2}(\varepsilon_\parallel - 1),
$$

其中 $\mathbf G$ 和 $\mathbf K$ 在面内，取在包含约 300 个矢量的圆内，$\varepsilon_\parallel$ 是高度为 $c$ 的周期盒子介电张量的面内分量，$r$ 是薄片的屏蔽长度。**K** = 0 项为零，因此 Γ 处没有方向问题。

<!-- translated from a82e5867c39b -->
