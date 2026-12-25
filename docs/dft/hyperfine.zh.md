# 超精细张量

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#hyperfine-tensors)</p>

缺陷或自由基中的未配对电子带有自旋，这个自旋与周围原子核的磁矩相互作用，使磁共振谱线分裂。每个原子核都有自己的超精细张量 **A**，由自旋 Hamilton 量中的 $\mathbf S\cdot\mathbf A\cdot\mathbf I$ 一项定义。从这些张量可以看出自旋分布在哪些原子上，实验上就是这样从谱线中认出一种缺陷的。

`hyperfine` 根据自洽计算得到的自旋密度，计算所有原子核的张量，需要使用 PAW 数据集。它是 `ElectronicStructure` 的方法，这个对象由 [`electronic_structure(system, dft)`](electronic-structure.md) 返回。

下面的例子计算金刚石中带负电的氮-空位色心，它是三重态，立方晶胞有 216 个位点：

<!-- skip-test -->
```python
import numpy as np

from mdapy import System
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.simulation import minimize
from mdapy.visualization import render

diamond = build_crystal("diamond", 3.567, elements="C", repeat=(3, 3, 3))  # 216 个原子
distance = np.linalg.norm(diamond["positions"] - 3.567, axis=1)  # 到某一个原子的距离
cell = diamond.filter(distance > 0.1)  # 空位周围的 215 个原子
near = np.flatnonzero(distance[distance > 0.1] < 1.6)  # 它的四个近邻
elements = ["C"] * 215
elements[near[0]] = "N"
center = System(cell["positions"], cell.box, elements=elements)
moments = np.zeros(215)
moments[near[1:]] = 0.7  # 在三个碳原子的悬挂键上
files = {
    "C": "C.pbe-n-kjpaw_psl.1.0.0.UPF",  # PAW，来自 pslibrary
    "N": "N.pbe-n-kjpaw_psl.1.0.0.UPF",
}
dft = DFT(
    600.0, pseudopotentials=files, kpoints=(1, 1, 1), smearing="fixed",
    charge=-1, total_magnetization=2, magmoms=moments,
)  # fmt: skip
relaxed = minimize(center, dft, max_force=0.02).system
a = electronic_structure(relaxed, dft).hyperfine()
a.principal[near[0]]  # 14N：−2.18, −2.18, −1.83 MHz
a.principal[near[1]]  # 空位旁的 13C：87.1, 86.8, 166.8 MHz
a.isotropic[near[1]], a.core[near[1]]  # 113.6 MHz，其中芯部分 −29.3
size = np.abs(a.isotropic)
render(
    relaxed.filter(size > 1.0),  # 超过 1 MHz 的 52 个原子核
    "images/hyperfine-nv.png",
    radius=0.45,
    bonds=1.8,
    color=np.log10(size[size > 1.0]),
    view=(1.0, -0.35, 0.25),
)
```

![氮-空位色心周围碳原子的各向同性超精细耦合](images/hyperfine-nv.png){ width="60%" }

*各向同性耦合超过 1 MHz 的 52 个原子核。颜色按对数标度表示耦合的大小，从 1 MHz（深色）到 113.6 MHz（黄色）。空位旁的三个碳原子耦合最大。*

下表把沿张量轴向和垂直于轴向的值与 [Felton et al. (2009)](../reference/references.md#felton2009) 的测量值作比较：

| MHz | ¹⁴N，沿轴向 | ¹⁴N，垂直于轴向 | 空位旁的 ¹³C，沿轴向 | ¹³C，垂直于轴向 |
|---|---:|---:|---:|---:|
| PBE，215 个原子 | −1.83 | −2.18 | 166.8 | 87 |
| PBE，63 个原子 | −2.41 | −2.34 | 149 | 68 |
| 测量值 | −2.14 | −2.70 | 199.7 | 120.3 |

PBE 把自旋分散到过多的原子上，最近的几个原子分到的自旋就偏少。[HSE06](functionals.md#the-hse06-hybrid) 得到的自旋更集中在空位附近。张量还随晶胞尺寸和原子结构变化，因此要比较几个逐渐增大的晶胞，而且每个晶胞都要弛豫。

## 同位素 { #isotopes }

默认情况下，每种元素取有核自旋的同位素中丰度最高的一种，例如 ¹H、¹³C、¹⁴N、¹⁷O、²⁹Si 或 ³¹P。实际使用的同位素见 `a.isotopes`。要换用别的同位素，或者使用自己的 g 因子，就按元素指定：

<!-- skip-test -->
```python
s = electronic_structure(relaxed, dft)
s.hyperfine({"N": "15N"}).principal[near[0]]  # 3.06, 3.06, 2.56 MHz
s.hyperfine({"C": 1.4048})  # 原子核的 g 因子 μ / (μ_N I)
```

核磁矩采用 [Stone (2025)](../reference/references.md#stone2025) 推荐的值，直到铋。对重原子核，不同数据表中的磁矩最多相差 0.7 %。同一元素两种同位素的张量之比等于它们的 g 因子之比。

## 结果 { #results }

`hyperfine(isotopes=None)` 返回一个 `HyperfineTensors`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `tensor` | (N, 3, 3) float64 | MHz | 每个原子核的 **A**，直角坐标，对称 |
| `isotropic` | (N,) float64 | MHz | Fermi 接触项，即迹的三分之一，包含芯的贡献 |
| `core` | (N,) float64 | MHz | `isotropic` 中来自极化芯电子的部分 |
| `dipolar` | (N, 3, 3) float64 | MHz | 张量的其余部分，迹为零 |
| `principal` | (N, 3) float64 | MHz | 沿 x、y、z 的主值；沿 z 的主值离 `isotropic` 最远，沿 x 的最近 |
| `axes` | (N, 3, 3) float64 | | 主轴 x、y、z，每行一个，构成右手系的单位矢量组 |
| `g_factors` | (N,) float64 | | 原子核的 g 因子 |
| `isotopes` | str 的元组 | | 同位素，例如 `"13C"`；如果指定的是 g 因子，则只有元素名 |
| `spin` | float64 | | S，两种自旋的电子数之差的一半 |

`columns()` 返回 `hyperfine_iso`、`hyperfine_x`、`hyperfine_y` 和 `hyperfine_z`，可作为 `System` 的原子列。对轴对称的张量，A∥ 是沿 z 的值，A⊥ 是另外两个值。取 g = 2.0023 时，把以 MHz 为单位的耦合除以 28.025，就换算成以 mT 为单位的值。

## 适用条件 { #what-it-takes }

- **自旋。** 自旋必须是共线的，并且至少有半个未配对电子。计算分子或缺陷时，设置 [`total_magnetization`](fixed-moment.md) 和 `smearing="fixed"` 来固定自旋。
- **赝势。** 每种元素都要用 PAW 数据集。接触项由原子核处的自旋密度决定，而赝轨道在那里与真实轨道完全不同。只有 PAW 数据集同时包含这两种轨道，因此使用模守恒或超软赝势会报错。
- **泛函和 k 点。** 支持 LDA、PBE、PBEsol、HSE06 和 DFT+U，k 点任意。还不支持 r2SCAN。
- **截断能。** 轻原子的数据集只含价电子，500 到 600 eV 就够了，这时 ¹³C 的张量已收敛到 1 MHz。
- **耗时。** 与自洽计算相比，`hyperfine` 的耗时很少：215 和 511 个原子时为 10 到 20 s。

## 精度如何 { #how-good-it-is }

**数据集。** 对一些小自由基，我们把张量与使用同一泛函的全电子计算作了比较（[具体数值](verification.md#hyperfine-tensors)）。偶极部分相差在 1 到 3 % 以内。接触项的差别不超过：

- ¹H：1 MHz；
- ¹⁴N：3 MHz；
- ¹³C：0.4 到 8 MHz，其中 8 MHz 对应的接触项为 505 MHz；
- ¹⁷O：6 MHz。

剩下的差别来自 PAW 数据集。极化会改变原子核附近的真实轨道，而数据集只有两个 s 轨道，不能完整描述这种变化。当接触项只来自极化，而且各部分相互抵消时，这个误差影响最大。例如自由氮原子，计算得到的接触项是 −9 MHz，全电子的值是 −1 MHz。使用 HSE06 时差别更大，¹³C 可达 10 MHz，因为数据集是用 PBE 生成的。

**泛函** 的影响更大。碳原子的接触项，PBE 和杂化泛函相差 4 到 20 %。

**振动。** 测量值对应的是运动着的原子。CH₃ 是平面结构，其中碳原子的接触项只来自极化，振动使它增大 44 %（[Adam et al. 2015](../reference/references.md#adam2015)）。

## 芯 { #the-core }

PAW 数据集的芯轨道是冻结的，没有自旋。在真实的原子中，未配对电子使自旋向上和自旋向下的芯轨道略有不同。1s 壳层在原子核处的密度很大，所以这点差别在那里很重要。对 CH₃ 中的 ¹³C，芯贡献 −97 MHz，价电子贡献 +163 MHz。

因此，`hyperfine` 在每个原子核周围，取价电子自旋密度的球对称部分，分别求解两种自旋的芯轨道，再加上它们的贡献。使用 HSE06 时，芯轨道的交换有四分之一是精确交换。

一些已发表的 PBE 结果没有计入芯的贡献，这一遗漏抵消了泛函的一部分误差（[Körner et al. 2021](../reference/references.md#korner2021)，依据 Szász et al. 2013）。要与这些结果比较，用 `isotropic - core`。

## 盒子 { #the-box }

偶极部分是整个周期性晶体的结果，每个原子核也受到其他晶胞中自旋的作用。距离 10 Å 的一个自旋 1/2，沿两者连线方向对 ¹H 贡献 0.16 MHz，对 ¹³C 贡献 0.04 MHz。

在立方盒子中，靠近自旋的原子受到的这些场相互抵消。对晶胞边界附近的原子，它们不能忽略，因为这些原子自身的张量也同样小。远处原子核的张量，要用更大的晶胞计算，或者用点偶极子计算。

## 未计入的内容 { #what-it-leaves-out }

- **轨道部分，** 它来自自旋轨道耦合。对轻原子很小，对过渡金属和更重的元素则不小。
- **相对论对偶极部分的影响。** 接触项是标量相对论的，原子核看作一个点。
- **芯的非球对称极化，** 以及极化的芯对价电子的作用。在氮中，后者不到接触项的 1 %。
- **原子的运动。**

## 定义 { #definition }

原子核位于原点，设 $m=n_\uparrow-n_\downarrow$ 为它周围的自旋密度，$2S=N_\uparrow-N_\downarrow$。张量为

$$
A_{ab}=\frac{\mu_0}{4\pi h}\,\frac{g_e\mu_B\,g_N\mu_N}{2S}\int m(\mathbf r)\left[
\frac{8\pi}3\delta_{ab}\,\delta_T(\mathbf r)+\frac{3r_ar_b-\delta_{ab}r^2}{r^5}\right]
\mathrm d\mathbf r .
$$

在点状原子核处，相对论性 s 电子的密度发散。因此 $\delta_T$ 是经相对论效应展宽的 δ 函数（[Blügel et al. 1987](../reference/references.md#blugel1987)），

$$
\delta_T(r)=\frac1{4\pi r^2}\,\frac{r_T/2}{(r+r_T/2)^2},\qquad r_T=\frac{Z}{c^2}
$$

这里用 hartree 单位制。对碳，$r_T$ 为 0.0003 bohr。如果生成数据集时没有考虑相对论，就改用原子核处的值。

积分分为三部分：

- **平面波。** 光滑的自旋密度连同补偿电荷，贡献为 −4π (G<sub>a</sub>G<sub>b</sub>/G² − δ<sub>ab</sub>/3) m(**G**)。
- **原子球。** 在每个球内，MDAPY 加上分波的全电子密度，减去分波的赝密度，两者都按分波的占据数计算（[Blöchl 2000](../reference/references.md#blochl2000)）。
- **芯。** 每种自旋的芯轨道由 [Koelling and Harmon (1977)](../reference/references.md#koelling1977) 的标量相对论方程求得，所用的交换关联势由价电子和芯共同产生。方程反复求解，直到芯的自旋密度不再变化。[Yazyev et al. (2005)](../reference/references.md#yazyev2005) 和 [Bahramy et al. (2007)](../reference/references.md#bahramy2007) 以一阶近似表明，使用赝势时芯的贡献很重要。

## 错误 { #errors }

遇到以下情况，`hyperfine` 抛出 `InvalidParameter`：

- 自洽计算没有自旋，或者用了非共线自旋或自旋轨道耦合；
- 未配对电子少于半个；
- 有赝势不是 PAW 数据集；
- 泛函是 r2SCAN；
- `isotopes` 中有体系不含的元素，或者 MDAPY 不认识的同位素；
- g 因子不是有限值；
- 某种元素在核磁矩表中没有带自旋的同位素，例如氩或铈，而又没有指定 g 因子。

如果某种元素的芯自旋密度不收敛，则抛出 `CalculationFailed`。

<!-- translated from 81ef4a0c27c4 -->
