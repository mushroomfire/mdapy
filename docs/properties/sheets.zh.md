# 二维材料

石墨烯等二维材料使用与体相晶体相同的调用：[弹性常数](elastic-constants.md)、[声子](phonons.md)、[准谐近似](quasi-harmonic.md)、[由分子动力学计算弹性常数](md-elastic.md)和[分子动力学](../simulation/running.md)。本页说明它们结果上的不同。在 x-y 平面内沿两个矢量周期、而沿 z 的第三个矢量不周期的盒子，使体系成为二维薄片；调用方式没有任何其他变化。这里石墨烯采用石墨烯多晶示例中的[碳的 NEP 模型](../examples/graphene-polycrystal.md#the-boundaries-settle)：把 [`nep.txt`](../examples/carbon/nep.txt) 下载到工作目录。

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

石墨烯的声子，绘图调用与晶体相同：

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

*用碳的 NEP 模型的石墨烯。Γ 附近最低的一支（垂直于薄片的振动）呈二次色散；其上两支呈线性色散。*

盒子的高度无关紧要，原子周围不需要真空层：二维薄片沿 z 没有周期镜像。总是把盒子当作周期性的计算器（如 [VASP](../simulation/potentials/vasp.md)）需要足够高的盒子，使薄片的各镜像彼此不接触。

## 弹性常数 { #elastic-constants }

`elastic_constants` 只沿 xx、yy 和 xy 对薄片施加应变，返回按薄片单位面积计的 `SheetElasticResult`，因此无需选定厚度。参数同 [`elastic_constants`](elastic-constants.md)。

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `constants` | (3, 3) float64 | 弹性常数 $C$（N/m），顺序为 xx、yy、xy；只读 |
| `young_modulus(axis="x")` | float64 | 沿 `"x"` 或 `"y"` 的杨氏模量（N/m） |
| `poisson_ratio(axis="x")` | float64 | 沿 `"x"` 或 `"y"` 拉伸时横向收缩与拉伸之比 |
| `shear_modulus()` | float64 | 剪切模量（N/m） |
| `area_modulus()` | float64 | 面积模量（N/m）：张力除以面积的相对变化量 |

记柔度 $S = C^{-1}$，其指标 1、2、3 为 xx、yy、xy，则杨氏模量 $E_x$ 和 $E_y$、沿 x 和 y 拉伸的泊松比 $\nu_x$ 和 $\nu_y$、剪切模量 $G$ 和面积模量 $K$ 为：

$$
E_x = \frac{1}{S_{11}}, \quad E_y = \frac{1}{S_{22}}, \quad
\nu_x = -\frac{S_{12}}{S_{11}}, \quad \nu_y = -\frac{S_{12}}{S_{22}}, \quad
G = \frac{1}{S_{33}}, \quad K = \frac{1}{S_{11} + S_{22} + 2 S_{12}}.
$$

## 声子 { #phonons }

`phonons` 接受与晶体相同的参数并返回 `Phonons`，不同之处为：

- `supercell` 只沿薄片平面重复晶胞：一个整数表示两个矢量都如此，三个整数时以 1 结尾；默认是宽度至少为计算器截断半径两倍、最接近正方形的超胞；
- `dos` 和 `thermal` 中单个整数的 `mesh` 表示平面内的网格，三个整数时以 1 结尾。垂直于薄片的振动使热学性质随网格收敛得很慢，因此网格取 100 是一个好的起点；
- `band_structure` 的路径 `"auto"` 和 `"hexagonal"` 只保留平面内的段：六方薄片为 Γ-M-K-Γ。

`primitive_cell` 接受薄片，给出其平面的原胞，盒子高度不变。

## 准谐近似 { #quasi-harmonic-approximation }

`quasi_harmonic` 在几个面积下计算薄片的声子（盒子高度保持不变），返回 `SheetQuasiHarmonicResult`：

<!-- skip-test -->
```python
from mdapy.properties.thermodynamics import quasi_harmonic

qha = quasi_harmonic(sheet, potential, [0, 100, 300], mesh=100)
qha.area  # 每原子 Å²：2.594、2.593、2.590，弛豫薄片为 2.581
qha.thermal_expansion  # 1/K：0、-4.4e-6、-6.3e-6，薄片收缩
qha.area_modulus  # N/m：194、191、183
```

`volumes` 给出面积（与 `sheet` 面积之比），`pressures` 和 `pressure` 是面内的量（N/m）：张力为负压强。默认面积是从 1 到 1.04 的 9 个值，因为面内受压的薄片会弯曲：其垂直于平面的振动（随波矢呈二次关系）在网格能分辨的任何压缩下都有虚频，此时 `quasi_harmonic` 抛出 `InvalidParameter`。因此，像石墨烯这样受热收缩的薄片，只能在其平衡面积大于弛豫薄片面积时追踪：用这个模型可追踪到约 950 K，因为零点振动使它伸展了 0.5 %。通过 `pressure` 施加张力可使它保持拉伸状态。

| 属性 | 类型 | 含义 |
|---|---|---|
| `temperatures` | (T,) float64 | 温度（K） |
| `pressure` | float64 | 面内压强（N/m） |
| `area` | (T,) float64 | 每原子平衡面积（Å²） |
| `gibbs_energy` | (T,) float64 | 每原子 Gibbs 能量（eV）：静态、振动以及压强乘以面积 |
| `entropy` | (T,) float64 | 每原子熵（eV/K） |
| `area_modulus` | (T,) float64 | 等温面积模量（N/m） |
| `thermal_expansion` | (T,) float64 | 面积的热膨胀系数（1/K） |
| `heat_capacity` | (T,) float64 | 每原子定压热容（eV/K） |
| `areas`, `energies` | (A,) float64 | 声子计算所用的每原子面积（Å²）和各面积下的静态能量（eV） |
| `free_energies` | (A, T) float64 | 各面积和温度下每原子的振动自由能（eV） |
| `cells` | `System` 的元组 | 各面积下弛豫后的晶胞 |
| `electronic_free_energies` | (A, T) float64 或 `None` | 给出 `electrons` 时，各面积和温度下每原子激发电子的自由能（eV） |

在每个温度 $T$ 下，自由能用 $1/A$ 的三次多项式拟合，$A$ 为每原子面积，即二维三阶 Birch–Murnaghan 方程的形式。记 $G$ 为每原子 Gibbs 能量、$S$ 为每原子熵，则面积模量 $K = A\, \partial^2 G / \partial A^2$，面积热膨胀系数 $\alpha = (\partial S/\partial A)/K$，面内定压热容 $C_\sigma = C_A + T A K \alpha^2$，其中 $C_A$ 为定面积热容。

## 由分子动力学计算弹性常数 { #elastic-constants-from-molecular-dynamics }

`md_elastic_constants` 接受薄片，返回单位为 N/m 的 `SheetElasticResult`，标准误差在 `errors` 中：先求薄片在面内 `pressure` 下的平均形状，然后默认由该形状下的应力涨落计算。`pressure` 以 GPa 为单位，按盒子高度计，与下文的分子动力学相同；控压器只在薄片平面内改变它。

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

薄片采用涨落法，因为压缩它的应变会使它起皱：薄片宁愿弯出平面也不缩短，其抵抗力比拉伸时小。用 `method="strain"` 时，+1 % 和 −1 % 的应变把两种响应平均在一起。在 100 K 的 16 × 16 个石墨烯晶胞上，应变法给出沿 x 的 C11 为 298 N/m、沿 y 为 247 N/m，而对称性要求两者相等；涨落法则两者都是 349 N/m。在 0 K 附近，薄片几乎不起伏，应变法仍然适用。

由于垂直于薄片的振动变化缓慢，涨落法需要长时间运行：512 个原子上 0.5 fs 步长运行一百万步，误差为 1 到 3 N/m。自由薄片的常数依赖于其尺寸，因为其起伏随尺寸增大；[石墨烯的弹性常数](../examples/graphene-elastic.md)在 100 到 1000 K 以及 128 到 2048 个原子的薄片上比较了分子动力学与准谐近似。

## 换算为吉帕 { #in-gigapascals }

二维薄片本身没有厚度，因此其常数以 N/m 为单位。按惯例选定厚度 $h$（如石墨层间距 3.35 Å）后，该厚度材料的常数为 $C[\mathrm{GPa}] = 10\, C[\mathrm{N/m}]
/ h[\text{Å}]$：359 N/m 即 1072 GPa。

## 分子动力学 { #molecular-dynamics }

[`MolecularDynamics`](../simulation/running.md) 直接运行薄片。其控压器在薄片平面内改变它并保持盒子高度：`"iso"` 和 `"xy"` 沿两个矢量同样改变，`"aniso"` 沿各矢量分别改变，`"tri"` 在平面内任意改变，包括两矢量间的夹角：

<!-- skip-test -->
```python
from mdapy.simulation import MolecularDynamics

with MolecularDynamics(sheet, potential) as md:
    md.velocities(600.0, seed=1)
    md.run(20000, ensemble="npt", temperature=300.0, pressure=0.0, barostat="xy")
```

LAMMPS 用整个盒子的体积（含真空层）计算压强。因此 $\sigma$（N/m）的张力对应压强 $-10\, \sigma / h$ GPa，盒子高度 $h$ 以 Å 计；零压时高度无关紧要。

## 错误 { #errors }

当盒子并非每个方向都周期且不是二维薄片的盒子时，`elastic_constants`、`md_elastic_constants`、`quasi_harmonic`、`phonons` 和 `primitive_cell` 抛出 `InvalidParameter`；`MolecularDynamics.run` 对这样的盒子使用控压器时抛出该异常。超胞超出平面时 `phonons` 抛出它；沿 z 多于一个波矢的网格使 `dos` 和 `thermal` 抛出它。`SheetElasticResult` 的方法在轴不是 `"x"` 或 `"y"` 以及常数不可逆时抛出它。

在薄片有虚频的面积处（例如受压缩时），以及其平衡面积超出所给面积范围时，`quasi_harmonic` 抛出该异常。对放在带真空层的周期盒子中的薄片，`ElasticResult` 的各模量抛出 `InvalidParameter`，因为其常数不可逆。

<!-- translated from d0024ad1aae9 -->
