# 电场梯度

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#electric-field-gradients)</p>

许多原子核不是球形的，例如 ¹⁴N、¹⁷O、²⁷Al 和 ⁶³Cu。它们带有电四极矩，原子核处的电场梯度（electric field gradient）会使它们的能级分裂。核磁共振（NMR）、核四极共振和穆斯堡尔谱测量的就是这种分裂。它强烈依赖于原子的最近邻，因此可以用来区分不同的位点和结构。

`field_gradients` 根据使用 PAW 数据集的自洽计算得到的密度，计算每个原子核处的电场梯度。它是 `ElectronicStructure` 的方法，这个对象由 [`electronic_structure(system, dft)`](electronic-structure.md) 返回。

下面以金红石 TiO₂ 为例：

<!-- skip-test -->
```python
import numpy as np

from mdapy import System
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.transform import replicate
from mdapy.visualization import render

u = 0.305
sites = np.array([
    [0, 0, 0], [0.5, 0.5, 0.5],  # Ti
    [u, u, 0], [1 - u, 1 - u, 0], [0.5 + u, 0.5 - u, 0.5], [0.5 - u, 0.5 + u, 0.5],
])  # fmt: skip
cell = np.diag([4.594, 4.594, 2.959])
rutile = System(sites @ cell, cell, elements=["Ti"] * 2 + ["O"] * 4)
files = {
    "Ti": "Ti.pbe-spn-kjpaw_psl.1.0.0.UPF",  # PAW，来自 pslibrary
    "O": "O.pbe-n-kjpaw_psl.1.0.0.UPF",
}
dft = DFT(600.0, pseudopotentials=files, kpoints=(4, 4, 6), smearing="fixed")
structure = electronic_structure(rutile, dft)
v = structure.field_gradients()
v.principal[0], v.asymmetry[0]  # Ti：8.8, 16.7, −25.4 V/Å²，0.31
v.principal[2], v.asymmetry[2]  # O：−1.2, −21.4, 22.6 V/Å²，0.89
v.isotopes[0], v.coupling[0]  # 47Ti，−18.6 MHz
v.isotopes[2], v.coupling[2]  # 17O，−1.40 MHz

# 沿每个张量的 z 轴画一根短棒，长度表示 V_zz 的大小，颜色表示符号
gray = np.repeat([[0.35] * 3, [0.8] * 3] * 2, [2, 4] * 2, axis=0)  # Ti 深灰，O 浅灰
half = np.tile(0.04 * np.abs(v.principal[:, 2])[:, None] * v.axes[:, 2], (2, 1))
double = replicate(rutile, (1, 1, 2))  # 沿 c 方向取两个晶胞
render(
    double,
    "images/field-gradients-rutile.png",
    radius=([0.35] * 2 + [0.25] * 4) * 2,
    color=gray,
    bonds=2.1,
    bond_radius=0.06,
    lines=np.stack([double["positions"] - half, double["positions"] + half], axis=1),
    line_radius=0.12,
    line_color=["#d32b48" if z > 0 else "#015ba6" for z in v.principal[:, 2]] * 2,
    view=(1.0, -0.35, 0.3),
)
```

![金红石中每个原子核处电场梯度的主轴](images/field-gradients-rutile.png){ width="60%" }

*金红石的两个晶胞中，每个原子核处电场梯度的主轴。深灰色为钛，浅灰色为氧。短棒的长度与 V<sub>zz</sub> 的绝对值成正比，蓝色为负，红色为正。钛处的轴沿 c 方向，即图中的竖直方向。氧处的轴垂直于 c，沿着氧与三个近邻钛原子之一的键。*

原子核处的张量有三个主值，分别沿三个互相垂直的轴。三个主值之和为零，因此用两个数就能描述：绝对值最大的主值 V<sub>zz</sub>，以及不对称参数 η = (V<sub>xx</sub> − V<sub>yy</sub>)/V<sub>zz</sub>，它在 0 和 1 之间。由于对称性，原子核位于三重、四重或六重轴上时 η 为零，位于立方对称的位点上时整个张量为零。

## 缺陷中的原子核 { #a-nucleus-of-a-defect }

金刚石中氮-空位色心的氮原子，核自旋为 1。研究这种色心的文献把 Hamilton 量中的四极项写作 P I<sub>z</sub>²，其中 P = 3C<sub>Q</sub>/4。色心与[超精细张量](hyperfine.md)一页相同，但晶胞较小。原子经过弛豫：

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.simulation import minimize

diamond = build_crystal("diamond", 3.567, elements="C", repeat=(2, 2, 2))  # 64 个原子
distance = np.linalg.norm(diamond["positions"] - 3.567, axis=1)  # 到某一个原子的距离
cell = diamond.filter(distance > 0.1)  # 空位周围的 63 个原子
near = np.flatnonzero(distance[distance > 0.1] < 1.6)  # 它的四个近邻
elements = ["C"] * 63
elements[near[0]] = "N"
center = System(cell["positions"], cell.box, elements=elements)
moments = np.zeros(63)
moments[near[1:]] = 0.7  # 在三个碳原子的悬挂键上
files = {"C": "C.pbe-n-kjpaw_psl.1.0.0.UPF", "N": "N.pbe-n-kjpaw_psl.1.0.0.UPF"}
dft = DFT(
    600.0, pseudopotentials=files, kpoints=(1, 1, 1), smearing="fixed",
    charge=-1, total_magnetization=2, magmoms=moments,
)  # fmt: skip
relaxed = minimize(center, dft, max_force=0.02).system
v = electronic_structure(relaxed, dft).field_gradients()
v.coupling[near[0]]  # −7.17 MHz，η = 0
0.75 * v.coupling[near[0]]  # P = −5.38 MHz
```

| MHz | P |
|---|---:|
| PBE，63 个原子，氮用 pslibrary 的数据集 | −5.38 |
| PBE，63 个原子，数据集多两个 l = 2 的投影子 | −5.55 |
| PBE，215 个原子，pslibrary 的数据集 | −5.24 |
| PBE，511 个原子，VASP（[Thiering 和 Gali 2025](../reference/references.md#thiering2025)） | −5.37 |
| 测量值（[Pfender 等 2017](../reference/references.md#pfender2017)） | −4.945 |

PBE 把这个耦合高估了 6 到 12 %。两个晶胞相差 3 %，两个数据集也相差 3 %。目前还不知道哪一个数据集更接近 PBE 的精确结果。

## 同位素 { #isotopes }

默认情况下，每种元素取有四极矩的同位素中丰度最高的一种来计算耦合。实际使用的同位素见 `v.isotopes`。要换用别的同位素，或者使用自己的四极矩（单位 barn），就按元素指定：

<!-- skip-test -->
```python
structure.field_gradients({"Ti": "49Ti"}).coupling[0]  # −15.2 MHz
structure.field_gradients({"O": -0.026}).coupling[2]  # −1.42 MHz
```

核四极矩采用 [Stone (2021)](../reference/references.md#stone2021) 推荐的值。其中一些有百分之几的不确定度，推荐值也会更新。因此，与已发表的耦合比较之前，先核对两边使用的四极矩。有些元素的天然同位素自旋都是 0 或 1/2，例如碳、硅和磷，它们有电场梯度，但没有四极耦合。

对铁和锡，使用的是穆斯堡尔谱线激发态的四极矩：⁵⁷Fe 的 14.4 keV 和 ¹¹⁹Sn 的 23.9 keV。`splitting` 给出两条谱线的间距，单位 mm/s。

## 结果 { #results }

`field_gradients(isotopes=None)` 返回一个 `FieldGradients`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `tensor` | (N, 3, 3) float64 | V/Å² | 每个原子核处静电势的二阶导数，直角坐标，对称，迹为零 |
| `principal` | (N, 3) float64 | V/Å² | V<sub>xx</sub>、V<sub>yy</sub> 和 V<sub>zz</sub>，按绝对值从小到大 |
| `axes` | (N, 3, 3) float64 | | 主轴 x、y、z，每行一个，构成右手系的单位矢量组 |
| `asymmetry` | (N,) float64 | | η；V<sub>zz</sub> 小于 1e-3 V/Å² 时为 0 |
| `coupling` | (N,) float64 | MHz | 四极耦合常数（quadrupole coupling constant）C<sub>Q</sub> = eQV<sub>zz</sub>/h；没有四极矩的元素为 NaN |
| `splitting` | (N,) float64 | mm/s | 铁和锡的穆斯堡尔谱线的四极分裂，符号与 QV<sub>zz</sub> 相同；其他元素为 NaN |
| `quadrupole_moments` | (N,) float64 | barn | 原子核的 Q；没有时为 NaN |
| `isotopes` | str 的元组 | | 同位素，例如 `"17O"`；如果指定的是四极矩，或者该元素没有可用的同位素，则只有元素名 |

`columns()` 返回 `field_gradient`（即 V<sub>zz</sub>）、`asymmetry` 和 `quadrupole_coupling`，可作为 `System` 的原子列。1 V/Å² 等于 10²⁰ V/m²，1 个原子单位等于 97.17 V/Å²。

**符号。** MDAPY 与 VASP 一样，计算静电势的导数，因此 z 轴上的正电荷使 V<sub>zz</sub> 为正。Gaussian、CP2K 等程序使用相反的符号（[Derevianko 等 2026](../reference/references.md#derevianko2026)）。许多实验只能测出绝对值。

## 选择数据集 { #datasets }

精度常常受 PAW 数据集限制。电场梯度用 1/r³ 对密度加权，所以取决于数据集的分波能否很好地描述靠近原子核处的轨道，而总能量几乎反映不出这一点。下表比较 V<sub>zz</sub>（单位 V/Å²）：第一列用 pslibrary 1.0.0 的数据集，第三列是改动数据集后的同样计算，最后一列用全电子程序 Elk：

| 原子核 | pslibrary | 改动 | 改动后的数据集 | Elk |
|---|---:|---|---:|---:|
| TiO₂ 中的 O | 22.48 | O 加两个 d 投影子 | 23.92 | 24.27 |
| TiO₂ 中的 Ti | −25.28 | 同上，并且 Ti 加第三个 p 投影子 | −22.30 | −22.65 |
| hcp Ti | 18.95 | 加第三个 p 投影子 | 17.69 | 17.66 |
| hcp Zn | 34.22 | 把 3s 和 3p 当作价电子 | 36.46 | 36.79 |
| Cu₂O 中的 Cu | −49.81 | 把 3s 和 3p 当作价电子 | −56.20 | −54.71 |

因此：

- 选用把价电子下面一个壳层也包含在内的数据集，例如 pslibrary 中文件名带 `spn` 或 `spnl` 的数据集；
- 优先选用带有更高一级角动量投影子的数据集，对碳、氮、氧就是 d 投影子；
- 换用另一个库的数据集再算一次，两次结果之差反映不确定度。

## 适用条件 { #what-it-takes }

- **赝势。** 每种元素都要用 PAW 数据集。模守恒和超软赝势不包含原子核附近的真实轨道，使用它们会报错。
- **自旋。** 支持无自旋、共线自旋、非共线自旋和自旋轨道耦合的计算。
- **泛函。** 支持 LDA、PBE、PBEsol、r2SCAN、HSE06 和 DFT+U。泛函的影响不小：对 Cu₂O 中的铜，PBE 的电场梯度只有测量值的一半左右。
- **k 点和截断能。** 金属需要很多 k 点。对锌，k 点从 24 × 24 × 12 增加到 36 × 36 × 18 时，V<sub>zz</sub> 变化 2 %。截断能在 600 到 1200 eV 之间变化时，金红石和锌的值变化不到 1 %。
- **结构。** 电场梯度随近邻原子的位置变化很快。应使用测量的原子位置，或者先弛豫原子。
- **带电晶胞。** 带电晶胞的均匀背景对电场梯度没有贡献。
- **耗时。** 对本页的例子，这个方法用时不到 1 s；500 个原子时为几秒。

## 未计入的内容 { #what-it-leaves-out }

- **芯的响应。** 芯轨道保持自由原子中的样子。在含碳、氮、氧的分子中，这使电场梯度改变 1 到 3 %。
- **原子的运动，** 它使电场梯度平均化，并随温度变化。

## 定义 { #definition }

设原子核位于原点，$V$ 是它周围的静电势，不包括这个原子核自身的势。电子密度为 $n$，其他原子核 $Z_J$ 位于 $\mathbf R_J$，则

$$
V_{ab}=\frac{e}{4\pi\varepsilon_0}\left[\sum_J Z_J\frac{3R_{J,a}R_{J,b}-\delta_{ab}R_J^2}{R_J^5}
-\int n(\mathbf r)\,\frac{3r_ar_b-\delta_{ab}r^2}{r^5}\,\mathrm d\mathbf r\right].
$$

自旋为 $I$ 的原子核的 Hamilton 量为

$$
H=\frac{eQ}{2I(2I-1)}\,\mathbf I\cdot\mathbf V\cdot\mathbf I
=\frac{hC_Q}{4I(2I-1)}\left[3I_z^2-I(I+1)+\eta\,(I_x^2-I_y^2)\right].
$$

因此，没有磁场时，自旋为 1 的原子核的谱线位于 $C_Q(3\pm\eta)/4$ 和 $C_Q\eta/2$，自旋为 3/2 的只有一条谱线，位于 $\tfrac12C_Q\sqrt{1+\eta^2/3}$。穆斯堡尔谱线分裂的能量也是这个值，换算成源的速度时乘以 $c/E_\gamma$。

电场梯度由三部分组成：

- **平面波。** 光滑密度加上补偿电荷，贡献为 4π (G<sub>a</sub>G<sub>b</sub>/G² − δ<sub>ab</sub>/3) n(**G**)。
- **离子。** 其他原子核连同冻结的芯是球对称的，相当于点电荷，它们的贡献是一个 Ewald 求和。
- **球内。** 在该原子的球内，加上分波给出的全电子密度，再减去赝密度和补偿电荷。

[Petrilli 等 (1998)](../reference/references.md#petrilli1998) 最早用 PAW 方法计算电场梯度。

## 错误 { #errors }

出现以下情况时，`field_gradients` 抛出 `InvalidParameter`：

- 有赝势不是 PAW 数据集；
- `isotopes` 中的元素在体系中不存在，或者同位素不在四极矩表中；
- 四极矩不是有限值。

<!-- translated from 3c001210385e -->
