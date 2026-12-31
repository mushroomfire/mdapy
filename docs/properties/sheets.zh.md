# 二维材料

对石墨烯这样的二维材料，调用的函数与块体晶体相同：[弹性常数](elastic-constants.md)、[声子](phonons.md)、[准谐近似](quasi-harmonic.md)、[热导率](thermal-conductivity.md)、[由分子动力学计算的弹性常数](md-elastic.md)，以及[分子动力学](../simulation/running.md)本身。本页说明结果有哪些不同。

如果盒子沿 x-y 平面内的两个矢量周期，而沿第三个矢量不周期，且第三个矢量沿 z，MDAPY 就把体系当作二维薄片，不需要其他设置。示例使用石墨烯多晶中的[碳的 NEP 模型](../examples/graphene-polycrystal.md#the-boundaries-settle)。请先把 [`nep.txt`](../examples/carbon/nep.txt) 下载到工作目录：

<!-- skip-test -->
```python
import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import NEP
from mdapy.properties.elastic import elastic_constants
from mdapy.properties.phonons import phonons
from mdapy.simulation import minimize

potential = NEP("nep.txt")
crystal = build_crystal("graphene", 2.46, c=20.0, elements="C")
sheet = crystal.with_box(mdapy.Box(crystal.box.matrix, pbc=(True, True, False)))
sheet = minimize(sheet, potential, cell="full", max_stress=1e-3).system

elastic = elastic_constants(sheet, potential)
elastic.constants  # (3, 3) N/m：359、51 和 154
elastic.young_modulus(), elastic.poisson_ratio()  # 352 N/m，0.14

result = phonons(sheet, potential)
bands = result.band_structure("hexagonal")  # Γ-M-K-Γ
dos = result.dos(100)  # 网格为 100 x 100 x 1
thermal = result.thermal([100, 300, 1000], mesh=100)  # 每原子的 F、E、S、C_V
```

绘制石墨烯声子的调用与晶体相同：

<!-- skip-test -->
```python
from mdapy.visualization import plot

with plot.style():
    fig, (left, right) = plot.figure(
        "single", ncols=2, sharey=True, width_ratios=[3, 1]
    )
    plot.band_structure(bands, ax=left)
    plot.phonon_dos(dos, ax=right)
    plot.save(fig, "images/sheets", formats=("png",))
```

![石墨烯的声子](images/sheets.png)

*使用碳的 NEP 模型得到的石墨烯的声子谱和态密度。在 Γ 附近，最低的分支是二次的，对应原子垂直于薄片的运动。它上面的两个分支是线性的。*

盒子的高度不影响结果，也不需要在原子周围留真空层，因为薄片沿 z 没有周期镜像。有些计算器，例如 [VASP](../simulation/potentials/vasp.md)，总是把盒子当作周期的。使用它们时，盒子要足够高，使薄片与其镜像没有相互作用。

## 用 DFT 计算 { #with-dft }

[`DFT`](../dft/dft.md) 只接受各方向都周期的盒子，对二维薄片的盒子抛出 `InvalidParameter`，因此本页的函数不能调用它。对于声子，可以自己在沿 z 也周期的盒子中计算力，再用这些力拟合薄片的[力常数](force-constants.md)。请先在这样的盒子中弛豫薄片，然后把晶胞换回二维薄片的盒子，也就是这里的 `sheet`：

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.properties.phonons import displaced_supercells, force_constants

dft = DFT(500.0, kspacing=0.2)
frames = []
for supercell in displaced_supercells(sheet, supercell=5):
    box = mdapy.Box(supercell.box.matrix, origin=supercell.box.origin)
    closed = supercell.with_box(box)  # 沿 z 也周期
    forces = dft.compute(closed, ("forces",)).forces
    frames.append(closed.with_columns(forces=forces))
result = force_constants(sheet, frames).phonons()
```

## 弹性常数 { #elastic-constants }

`elastic_constants` 只沿 xx、yy 和 xy 使薄片产生应变。它的[参数](elastic-constants.md)与晶体相同，返回 `SheetElasticResult`。弹性常数按面积而不是体积计算，单位 N/m，因此不需要选定厚度。

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `constants` | (3, 3) float64 | 弹性常数 $C$，单位 N/m，按 xx、yy、xy 的顺序，只读 |
| `young_modulus(axis="x")` | float64 | 沿 `"x"` 或 `"y"` 的杨氏模量，单位 N/m |
| `poisson_ratio(axis="x")` | float64 | 沿 `"x"` 或 `"y"` 拉伸时的泊松比：薄片横向的收缩除以拉伸 |
| `shear_modulus()` | float64 | 剪切模量，单位 N/m |
| `area_modulus()` | float64 | 面积模量，单位 N/m：面积发生单位相对变化所需的张力 |

各模量由柔度 $S = C^{-1}$ 得到，其下标 1、2 和 3 分别是 xx、yy 和 xy。$E_x$ 和 $E_y$ 是杨氏模量，$\nu_x$ 和 $\nu_y$ 是沿 x 和 y 拉伸时的泊松比，$G$ 是剪切模量，$K$ 是面积模量：

$$
E_x = \frac{1}{S_{11}}, \quad E_y = \frac{1}{S_{22}}, \quad
\nu_x = -\frac{S_{12}}{S_{11}}, \quad \nu_y = -\frac{S_{12}}{S_{22}}, \quad
G = \frac{1}{S_{33}}, \quad K = \frac{1}{S_{11} + S_{22} + 2 S_{12}}.
$$

## 声子 { #phonons }

`phonons` 返回与晶体相同的 `Phonons`，有以下不同：

- `supercell` 只在面内重复晶胞。给一个整数时，它用于面内的两个矢量；给三个整数时，最后一个必须是 1。默认取接近正方形的超胞，宽度至少为计算器截断半径的两倍。
- `dos` 和 `thermal` 的 `mesh` 为一个整数时，用于面内；为三个整数时，最后一个必须是 1。由于垂直于薄片的振动，热力学性质随网格收敛得很慢，可以从 100 的网格开始。
- `band_structure` 的 `"auto"` 和 `"hexagonal"` 路径只包含面内的各段，六方薄片为 Γ-M-K-Γ。

`primitive_cell` 返回面内的原胞，盒子高度不变。

## 准谐近似 { #quasi-harmonic-approximation }

`quasi_harmonic` 在几个面积下计算薄片的声子，盒子高度保持不变。它返回 `SheetQuasiHarmonicResult`：

<!-- skip-test -->
```python
from mdapy.properties.thermodynamics import quasi_harmonic

qha = quasi_harmonic(sheet, potential, [0, 100, 300], mesh=100)
qha.area  # 每原子 Å²：2.594、2.593、2.590，弛豫薄片为 2.581
qha.thermal_expansion  # 1/K：0、-4.4e-6、-6.3e-6，薄片收缩
qha.area_modulus  # N/m：194、191、183
```

这里 `volumes` 是面积，以与 `sheet` 面积之比表示。`pressures` 和 `pressure` 作用在面内，单位 N/m。张力是负的压强。

**面积。** 默认取 1 到 1.04 的 9 个面积，不小于 1，因为在面内受压的薄片会弯曲。这时垂直于薄片的振动有虚频，`quasi_harmonic` 抛出 `InvalidParameter`。

这也限制了温度。石墨烯受热收缩，只有平衡面积大于弛豫后薄片的面积时才能计算。使用这个模型时，零点振动使薄片伸展 0.5 %，温度上限约为 950 K。施加张力（用负的 `pressure`）可以计算更高的温度。

| 属性 | 类型 | 含义 |
|---|---|---|
| `temperatures` | (T,) float64 | 温度，单位 K |
| `pressure` | float64 | 面内的压强，单位 N/m |
| `area` | (T,) float64 | 每个原子的平衡面积，单位 Å² |
| `gibbs_energy` | (T,) float64 | 每个原子的 Gibbs 能，单位 eV：静态能量、振动自由能以及压强与面积之积的总和 |
| `entropy` | (T,) float64 | 每个原子的熵，单位 eV/K |
| `area_modulus` | (T,) float64 | 等温面积模量，单位 N/m |
| `thermal_expansion` | (T,) float64 | 面积的热膨胀系数，单位 1/K |
| `heat_capacity` | (T,) float64 | 每个原子的定压热容，单位 eV/K |
| `areas`、`energies` | (A,) float64 | 计算声子的各个面积，按每个原子计，单位 Å²；以及各面积下每个原子的静态能量，单位 eV |
| `free_energies` | (A, T) float64 | 每个面积和温度下每个原子的振动自由能，单位 eV |
| `cells` | `System` 的元组 | 每个面积下弛豫后的晶胞 |

在每个温度 $T$ 下，自由能用 $1/A$ 的三次多项式拟合，其中 $A$ 是每个原子的面积。这是三阶 Birch–Murnaghan 方程的二维形式。设每个原子的 Gibbs 能为 $G$，熵为 $S$，则面积模量为 $K = A\, \partial^2 G / \partial A^2$，面积的热膨胀系数为 $\alpha = (\partial S/\partial A)/K$。面内压强恒定时的热容为 $C_\sigma = C_A + T A K \alpha^2$，其中 $C_A$ 是面积恒定时的热容。

## 热导率 { #thermal-conductivity }

[`thermal_conductivity`](thermal-conductivity.md) 计算声子在薄片面内传导的热量。参数与晶体相同，可以在 CPU 上计算，也可以在 [GPU](thermal-conductivity.md#on-a-gpu) 上计算，只有以下不同：

- 薄片本身没有确定的体积，因此要用 `thickness` 选定一个厚度，单位 Å，热流按这个厚度计算。石墨烯可以取石墨的层间距 3.35 Å。热导率与厚度成反比，比较两个结果时，要确认它们用的是同一个厚度。乘积 `result.kappa * thickness * 1e-10` 与厚度无关，它是一块正方形薄片的热导，单位 W/K。
- `mesh` 为一个整数时，用于面内；为三个整数时，最后一个必须是 1。
- `kappa` 中涉及 z 方向的分量都是零。

下面的例子用 [Lindsay 和 Broido (2010)](../reference/references.md#lindsay2010) 的 Tersoff 势计算石墨烯，考虑天然同位素，样品尺寸为 10 µm：

```python
from pathlib import Path

import mdapy
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import Tersoff
from mdapy.properties.phonons import displaced_supercells, force_constants
from mdapy.properties.transport import thermal_conductivity
from mdapy.simulation import minimize

Path("C.tersoff").write_text(
    "C C C 3.0 1.0 0.0 38049 4.3484 -0.93 0.72751 1.5724e-7 2.2119 430.0 "
    "1.95 0.15 3.4879 1393.6\n"
)
carbon = Tersoff("C.tersoff")
crystal = build_crystal("graphene", 2.49, c=20.0, elements="C")
layer = crystal.with_box(mdapy.Box(crystal.box.matrix, pbc=(True, True, False)))
layer = minimize(layer, carbon, cell="full", max_stress=1e-6, max_force=1e-8).system
moved = displaced_supercells(
    layer, supercell=5, method="random", displacement=0.003, count=4, seed=1
)
frames = [s.with_columns(forces=carbon.compute(s, ("forces",)).forces) for s in moved]
constants = force_constants(layer, frames, cutoff_third=2.7)

temperatures = np.arange(200.0, 801.0, 100.0)
options = dict(mesh=48, thickness=3.35, boundary=1e5, mass_variances=True)
relaxed = thermal_conductivity(constants, temperatures, **options)
direct = thermal_conductivity(constants, temperatures, method="direct", **options)
relaxed.kappa[1, 0, 0], direct.kappa[1, 0, 0]  # 300 K 时为 606 和 2910 W/(m K)
```

```python
from mdapy.visualization import plot

_, vectors = constants.phonons().modes(direct.q)
height = (np.abs(vectors[..., 2]) ** 2).sum(axis=-1)  # 沿 z 运动时为 1

with plot.style():
    fig, (left, right) = plot.figure("single", ncols=2)
    left.plot(temperatures, direct.kappa[:, 0, 0], marker="o", label="direct")
    left.plot(temperatures, relaxed.kappa[:, 0, 0], marker="o", label="relaxation")
    left.set(xlabel="Temperature (K)", ylabel="κ (W/(m K))", ylim=(0, None))
    left.legend()
    for modes, label in ((height > 0.5, "out of plane"), (height <= 0.5, "in plane")):
        right.scatter(
            direct.frequencies[modes], direct.gamma[1][modes], s=4, label=label
        )
    right.set(xlabel="Frequency (THz)", ylabel="Γ/2π at 300 K (THz)", ylim=(0, None))
    right.legend()
    plot.save(fig, "images/sheets-conductivity", formats=("png",))
```

![石墨烯的热导率](images/sheets-conductivity.png)

*用 Tersoff 势计算的石墨烯。左：直接求解和弛豫时间近似得到的热导率。右：300 K 时三声子散射引起的每个模式线宽的一半，分为垂直于薄片运动的模式和面内运动的模式。*

计算石墨烯应使用 [`method="direct"`](heat-transport.md#direct-solution)。石墨烯中的大多数碰撞会把热量传下去，弛豫时间近似却把它们当作损失。300 K 时，直接求解的结果几乎是弛豫时间近似的五倍（[Lindsay 等 (2010)](../reference/references.md#lindsay2010b)）。垂直于薄片运动的模式散射最弱，因为平的薄片与自己的镜像相同，只有包含偶数个这类模式的碰撞才能发生。直接求解时，300 K 下 79 % 的热量由它们携带。

**力常数。** 薄片不受应力时，最低分支的频率在 Γ 附近与波矢的平方成正比。力常数即使只有小误差，也会首先影响这个分支。

- 像上面那样充分弛豫薄片的晶胞。薄片受张力时，最低分支是线性的；受压时会出现虚频。
- 随机位移要小。MDAPY 使力常数在整个薄片平移时保持不变，但没有对整体转动施加这种约束，因此位移较大时，最低分支会受到干扰。把位移从 0.003 Å 改为 0.03 Å，这个分支在 Γ 附近就出现虚频，网格为 36 时热导率降低 6 %。也可以给出 `cutoff_fourth`，同时拟合四阶力常数。
- `cutoff` 和 `cutoff_third` 不能小于力的作用范围。对这个势函数，2.49 Å 处的第二近邻也在范围内。如果三阶力常数不包含它们，热导率会偏大十倍以上。

虚频在 `result.frequencies` 中显示为负数。这些模式不计入热导率，因此请检查除 Γ 以外没有虚频。

**网格收敛。** 薄片的热导率收敛得很慢，因为很大一部分热量由长波声子携带。请用 `boundary` 给出样品的尺寸。不给时，石墨烯直接求解的结果在下表最细的两个网格之间仍然增加 5 %。表中是考虑天然同位素时 300 K 的热导率，单位 W/(m K)：

| 网格 | 弛豫时间近似，10 µm | 直接求解，1 µm | 直接求解，10 µm | 直接求解，无边界 |
|---|---|---|---|---|
| 24 | 597 | 1521 | 2389 | 2574 |
| 48 | 606 | 1649 | 2910 | 3249 |
| 72 | 608 | 1683 | 3113 | 3557 |
| 96 | 609 | 1691 | 3201 | 3719 |

在 10 核的 Apple M5 上，直接求解在网格为 48 时约需 2 s，网格为 96 时约需半分钟。

波长很长时，石墨烯面内模式的频率趋于零，线宽却保持有限（[Bonini 等 (2012)](../reference/references.md#bonini2012)）。两者相近时，这样的模式不再是有确定寿命的声子，Boltzmann 方程也就不能描述它。使用很细的网格之前，请先比较 `result.gamma` 与 `result.frequencies`。

!!! warning "平整薄片中的四声子散射"
    `four_phonons=True` 也可以用于薄片，但结果不一定随网格收敛。用这个势函数计算石墨烯时，四声子散射引起的线宽与网格数成正比地增大，300 K 时弛豫时间近似的热导率从网格为 8 时的 427 W/(m K) 降到网格为 24 时的 329 和网格为 32 时的 300。原因在于最低分支是二次的：它的长波声子太多，这一阶微扰论没有有限的极限。如果这个分支在 Γ 附近是线性的，线宽就会收敛。四声子散射对石墨烯热导率的影响有多大，目前仍有争议（[Feng 和 Ruan (2018)](../reference/references.md#feng2018)、[Han 和 Ruan (2023)](../reference/references.md#han2023)）。

[`line_shapes`](phonon-line-shapes.md) 同样接受薄片，`mesh` 也只在面内。它不需要厚度。

## 由分子动力学计算弹性常数 { #elastic-constants-from-molecular-dynamics }

`md_elastic_constants` 返回 `SheetElasticResult`，单位 N/m，标准误差在 `errors` 中。它先求出薄片在 `pressure` 下的平均形状，然后默认由该形状下应力的涨落计算弹性常数。与[分子动力学](#molecular-dynamics)一样，`pressure` 的单位是 GPa，按盒子的高度计算；恒压器只在面内改变薄片。

<!-- skip-test -->
```python
from mdapy.properties.elastic import md_elastic_constants
from mdapy.transform import replicate

hot = md_elastic_constants(
    replicate(sheet, (16, 16, 1)), potential, 300.0, timestep=0.0005,
    equilibration=20000, production=1000000,
)  # fmt: skip
hot.constants, hot.errors  # (3, 3) N/m
```

**为什么用涨落。** 对晶体默认使用应变方法，但薄片受压时会起皱而不是缩短，抵抗变形的能力比受拉时弱。`method="strain"` 对 +1 % 和 −1 % 的应变取平均，把两种情况混在一起。对 100 K 的 16 × 16 个石墨烯晶胞，它给出的 C11 沿 x 为 298 N/m，沿 y 为 247 N/m，而按对称性两者应相等。涨落方法给出的两者都是 349 N/m。接近 0 K 时，石墨烯几乎没有起伏，应变方法仍然可用。

**运行多久。** 垂直于薄片的振动很慢，因此涨落方法需要长时间运行。对 512 个原子，一百万步、每步 0.5 fs，误差为 1 到 3 N/m。自由薄片的弹性常数还依赖于它的尺寸，因为薄片越大，起伏越大。[石墨烯的弹性常数](../examples/graphene-elastic.md)在 100 到 1000 K 之间比较了分子动力学与准谐近似，薄片有 128 到 2048 个原子。

## 换算成 GPa { #in-gigapascals }

要把薄片与块体材料比较，必须选定厚度 $h$，例如石墨的层间距 3.35 Å。这时 $C[\mathrm{GPa}] = 10\, C[\mathrm{N/m}] / h[\text{Å}]$。对石墨烯，359 N/m 换算为 1072 GPa。

## 分子动力学 { #molecular-dynamics }

[`MolecularDynamics`](../simulation/running.md) 运行薄片时不需要其他设置。恒压器在面内改变薄片，盒子高度保持不变。`"iso"` 和 `"xy"` 使两个方向按同一因子缩放，`"aniso"` 使两个方向各自缩放，`"tri"` 还可以改变两个矢量之间的夹角：

<!-- skip-test -->
```python
from mdapy.simulation import MolecularDynamics

with MolecularDynamics(sheet, potential) as md:
    md.velocities(600.0, seed=1)
    md.run(20000, ensemble="npt", temperature=300.0, pressure=0.0, barostat="xy")
```

压强按整个盒子的体积计算，包括真空层。要施加 $\sigma$（N/m）的张力，把压强设为 $-10\, \sigma / h$ GPa，其中 $h$ 是盒子的高度，单位 Å。压强为零时，高度不影响结果。

## 错误 { #errors }

- 盒子既不是各方向都周期，也不是二维薄片的盒子时，`elastic_constants`、`md_elastic_constants`、`quasi_harmonic`、`phonons`、`thermal_conductivity`、`line_shapes` 和 `primitive_cell` 抛出 `InvalidParameter`。对这样的盒子使用恒压器时，`MolecularDynamics.run` 抛出该异常。
- `supercell` 使晶胞在垂直于薄片的方向上重复时，`phonons` 抛出该异常；`mesh` 沿 z 多于一个波矢时，`dos` 和 `thermal` 抛出该异常。
- `axis` 不是 `"x"` 或 `"y"`，或弹性常数不可逆时，`SheetElasticResult` 的方法抛出该异常。
- 没有给出 `thickness` 时，`thermal_conductivity` 抛出该异常；`mesh` 沿 z 多于一个波矢时，它和 `line_shapes` 都抛出该异常。
- 薄片在某个面积下有虚频，或平衡面积在给出的面积范围之外时，`quasi_harmonic` 抛出该异常。
- 如果把薄片放在沿 z 也周期、带真空层的盒子中交给 `elastic_constants`，得到的是晶体的 `ElasticResult`。它的各模量抛出 `InvalidParameter`，因为其弹性常数不可逆。

<!-- translated from 17d5da5f6f63 -->
