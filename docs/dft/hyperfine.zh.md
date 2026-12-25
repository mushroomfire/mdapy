# 超精细张量

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#hyperfine-tensors)</p>

缺陷或自由基中未配对电子的自旋作用于周围原子核的磁矩，使其磁共振谱线分裂。每个原子核都有自己的张量 **A**（自旋 Hamilton 量 $\mathbf S\cdot\mathbf A\cdot\mathbf I$ 中），它们的分布说明哪些原子携带自旋：缺陷就是靠它来识别的。`hyperfine` 用 PAW 数据集从自洽场的自旋密度计算全部原子核的张量。它是 `ElectronicStructure` 的方法，后者是 [`electronic_structure(system, dft)`](electronic-structure.md) 的结果。

含 216 个位点的立方胞中金刚石带负电的氮-空位色心（三重态）：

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

*各向同性耦合超过 1 MHz 的 52 个原子核，按其大小在对数标度上着色，从 1 MHz（深色）到 113.6 MHz（黄色，即空位旁的三个碳原子）。*

实验值为：¹⁴N 沿色心轴方向和垂直于轴的方向分别为 −2.14 和 −2.70 MHz，¹³C 为 199.7 和 120.3 MHz（[Felton et al. 2009](../reference/references.md#felton2009)）。PBE 把自旋弥散到过多原子上，最近邻原子上分得的偏少；[HSE06](functionals.md#the-hse06-hybrid) 使自旋更集中。张量随晶胞尺寸和结构变化：63 个原子时空位旁的碳为 149 和 68 MHz。应比较尺寸递增、各自弛豫的晶胞。

## 同位素 { #isotopes }

张量对应每种元素丰度最高且有自旋的同位素 `a.isotopes`：¹H、¹³C、¹⁴N、¹⁷O、²⁹Si、³¹P。其他同位素或 g 因子按元素给出：

<!-- skip-test -->
```python
s = electronic_structure(relaxed, dft)
s.hyperfine({"N": "15N"}).principal[near[0]]  # 3.06, 3.06, 2.56 MHz
s.hyperfine({"C": 1.4048})  # 原子核的 g 因子 μ / (μ_N I)
```

磁矩取 [Stone (2025)](../reference/references.md#stone2025) 的推荐值，直到铋；不同表格对重核的差别最大为 0.7 %。同一元素各同位素的张量之比等于其 g 因子之比。

## 结果 { #results }

`hyperfine(isotopes=None)` 返回一个 `HyperfineTensors`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `tensor` | (N, 3, 3) float64 | MHz | 每个原子核在 Cartesian 坐标下的 **A**，对称 |
| `isotropic` | (N,) float64 | MHz | Fermi 接触项，迹的三分之一，含芯的贡献 |
| `core` | (N,) float64 | MHz | `isotropic` 中来自极化芯电子的部分 |
| `dipolar` | (N, 3, 3) float64 | MHz | 张量的其余部分，无迹 |
| `principal` | (N, 3) float64 | MHz | 沿 x、y、z 的主值；z 离 `isotropic` 最远，x 最近 |
| `axes` | (N, 3, 3) float64 | | 主轴 x、y、z（按行），右手系单位矢量组 |
| `g_factors` | (N,) float64 | | 原子核的 g 因子 |
| `isotopes` | str 的元组 | | 同位素，如 `"13C"` |
| `spin` | float64 | | S，两种自旋电子数之差的一半 |

`columns()` 为 `System` 的原子给出 `hyperfine_iso`、`hyperfine_x`、`hyperfine_y` 和 `hyperfine_z`。对轴对称张量，A∥ 是 z 值，A⊥ 是另外两个值。以 MHz 为单位的耦合除以 28.025 即以 mT 为单位（g = 2.0023）。

## 适用条件 { #what-it-takes }

- 未配对电子数为半个或以上的共线自旋。对分子或缺陷，[`total_magnetization`](fixed-moment.md) 加 `smearing="fixed"` 可固定自旋。
- 每种元素都用 PAW 数据集。接触项是原子核处的自旋密度，赝轨道在那里完全不反映真实轨道；PAW 数据集两者兼有。模守恒和超软文件则没有，会被拒绝。
- LDA、PBE、PBEsol 或 HSE06，DFT+U，任意 k 点。耗时相对自洽场很小：215 和 511 个原子时为 10 到 20 s。
- 含轻原子价电子的数据集在 500 到 600 eV 收敛，对 ¹³C 收敛到 1 MHz。

## 精度如何 { #how-good-it-is }

与小自由基上同一泛函的全电子计算相比（[数值](verification.md#hyperfine-tensors)），偶极部分符合到 1 到 3 %，接触项对 ¹H 符合到 1 MHz，¹⁴N 到 3 MHz，¹³C 到 0.4 至 8 MHz（8 MHz 出现在大小为 505 MHz 的接触项上），¹⁷O 到 6 MHz。余下的差别来自 PAW 数据集：其两个 s 轨道不足以描述极化如何改变原子核附近的真实轨道。当接触项全部来自极化且各部分相互抵消时，这一点影响最大，例如自由氮原子（应为 −1 MHz，得到 −9 MHz）。使用 HSE06 时差别更大，¹³C 可达 10 MHz，因为数据集是用 PBE 生成的。

泛函的影响更大。PBE 和杂化泛函给出的碳原子接触项相差 4 到 20 %。而且实测值是运动原子的值：在 CH₃ 中，其平面碳的接触项完全来自极化，振动使它增加 44 %（[Adam et al. 2015](../reference/references.md#adam2015)）。

## 芯 { #the-core }

数据集的芯轨道是冻结且不带自旋的。在未配对电子的场中，自旋向上和向下的芯轨道略有不同；在原子核处 1s 壳层密度很大，因此这一点很重要：CH₃ 中 ¹³C 的芯贡献为 −97 MHz，而价电子贡献为 +163。`hyperfine` 在价电子自旋密度的球对称部分中，对每个原子核求解每种自旋的芯轨道，并加上其贡献。一些已发表的 PBE 值略去了这部分，略去后抵消了泛函误差的一部分（[Körner et al. 2021](../reference/references.md#korner2021)，依据 Szász et al. 2013）；`isotropic - core` 就是那个值。使用 HSE06 时，芯带有四分之一的精确交换。

## 盒子 { #the-box }

偶极部分是周期晶体的：每个原子核也感受到其他晶胞中的自旋。距离 10 Å 处的自旋 1/2，沿连线方向给 ¹H 0.16 MHz、给 ¹³C 0.04 MHz。在立方盒子中，这些场对靠近自旋的原子相互抵消，对远离自旋、靠近晶胞边界的原子则重要，而这些原子自身的张量同样很小。远处原子核的张量应取自更大的晶胞或点偶极子。

## 未计入的内容 { #what-it-leaves-out }

- 自旋轨道耦合带来的轨道部分：对轻原子很小，对过渡金属或更重的元素则不然。
- 相对论对偶极部分的改变。接触项是标量相对论的，原子核视为点。
- 芯的非球对称极化，以及极化芯对价电子的作用（在氮中低于接触项的 1 %）。
- 原子运动。

## 定义 { #definition }

取原子核位于原点，$m=n_\uparrow-n_\downarrow$，$2S=N_\uparrow-N_\downarrow$：

$$
A_{ab}=\frac{\mu_0}{4\pi h}\,\frac{g_e\mu_B\,g_N\mu_N}{2S}\int m(\mathbf r)\left[
\frac{8\pi}3\delta_{ab}\,\delta_T(\mathbf r)+\frac{3r_ar_b-\delta_{ab}r^2}{r^5}\right]
\mathrm d\mathbf r .
$$

相对论 s 电子的密度在点状原子核处发散，$\delta_T$ 是经相对论展宽的 δ 函数（[Blügel et al. 1987](../reference/references.md#blugel1987)），

$$
\delta_T(r)=\frac1{4\pi r^2}\,\frac{r_T/2}{(r+r_T/2)^2},\qquad r_T=\frac{Z}{c^2}
$$

以 hartree 单位制表示，对碳为 0.0003 bohr；对生成时未考虑相对论的数据集，取原子核处的值。该积分是光滑自旋密度在平面波上的积分（含补偿电荷），即 −4π (G<sub>a</sub>G<sub>b</sub>/G² − δ<sub>ab</sub>/3) m(**G**)，再加上每个球内分波按其占据数算出的全电子密度减赝密度（[Blöchl 2000](../reference/references.md#blochl2000)）。此外还要加上芯的自旋密度：由 [Koelling and Harmon (1977)](../reference/references.md#koelling1977) 的标量相对论方程对每种自旋求解，在价电子及芯自身的交换关联势中迭代至稳定。[Yazyev et al. (2005)](../reference/references.md#yazyev2005) 和 [Bahramy et al. (2007)](../reference/references.md#bahramy2007) 已在赝势计算中以一阶近似表明，芯的贡献不可忽略。

## 错误 { #errors }

遇到以下情况 `hyperfine` 抛出 `InvalidParameter`：没有自旋的自洽场、非共线自旋或自旋轨道耦合、未配对电子少于半个、赝势不是 PAW 数据集、`isotopes` 中给出体系没有的元素或它不认识的同位素、g 因子非有限值，以及表中没有核自旋的元素（氩、铈）未给出 g 因子。当某元素芯的自旋密度不收敛时抛出 `CalculationFailed`。

<!-- translated from 105157316659 -->
