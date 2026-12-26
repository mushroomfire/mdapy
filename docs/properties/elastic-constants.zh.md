# 弹性常数

`mdapy.properties.elastic.elastic_constants(system, calculator, *, strain=1e-3,
relax=True, max_force=1e-4, max_steps=5000, symmetry=None)` 由周期性晶体在小应变下的应力给出其弹性常数。

<!-- skip-test -->
```python
from mdapy.properties.elastic import elastic_constants
from mdapy.simulation import minimize

relaxed = minimize(crystal, potential, cell="full", max_stress=1e-4).system
result = elastic_constants(relaxed, potential)
result.constants  # (6, 6) GPa
result.bulk_modulus(), result.shear_modulus("voigt")
```

!!! warning "先弛豫盒子"
    弹性常数属于所给定的盒子。应先把它弛豫到零应力（如上），否则这些常数属于受力状态下的晶体。

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 晶体，每个方向都周期，或[二维薄片](sheets.md)；位置需要弛豫时带 `mass` 或 `element` 列 |
| `calculator` | `Calculator` | | | 计算维里，位置弛豫时还计算能量和力 |
| `strain` | float64 | 1e-3 | | 应变幅度 $\delta$ |
| `relax` | bool | `True` | | 位置在每个应变盒子中是否弛豫（弛豫离子常数），否则固定不动（固定离子常数） |
| `max_force` | float64 | 1e-4 | eV/Å | 每次弛豫的收敛判据，同 `minimize`：剩余的最大力，若应变产生的最大力的 10<sup>−4</sup> 更小则取后者，但不小于 10<sup>−3</sup> `max_force` |
| `max_steps` | int32 | 5000 | | 每次弛豫的最大步数 |
| `symmetry` | bool 或 `None` | `None` | | 当某对称操作由一个应变得到另一个应变时，把后者下的应力取为前者应力的像，对称操作由 [spglib](../analysis/space-group.md) 找到：`True` 或 `False`；默认的 `None` 表示 `True` |

立方晶体只需 3 个应变而非 12 个：正反两个方向的拉伸和一个剪切。磁矩会降低对称性，磁矩为矢量时没有可用的对称性，同 [`phonons`](phonons.md)。

用 [DFT](../dft/dft.md) 时，每个应变晶胞都沿用所给晶体的 k 点网格，即使 `kspacing` 会给它另一套网格；`VASP` 没有这一规则，因此应给它 `kpoints`。使用 `kspacing` 时，应变晶胞从原子和 `magmoms` 出发，而非从计算器的上一个场出发，即使 `restart=True` 也如此；要从它已达到的磁性状态继续，应给出 `kpoints` 和 `restart=True`。金属的弹性常数需要[密的网格](../dft/convergence.md#elastic-constants-of-a-metal)。

在截断半径处不平滑地趋于零的势函数，当有近邻位于截断半径处时，其弹性常数可能依赖于 `strain`：fcc 金属的 [Zhou 势函数](../simulation/potentials/eam.md#potentials-of-zhou-johnson-and-wadley)就是如此。

仅在 x-y 平面内沿两个矢量周期的盒子，使体系成为[二维薄片](sheets.md)，其常数单位为 N/m。

## 沿各个方向 { #along-directions }

晶体沿某些方向比沿其他方向更硬。结果可给出沿任一方向（或多个方向中的每一个）的杨氏模量和线压缩率、任一平面上沿任一方向的剪切模量、任一拉伸及其横向方向的泊松比，以及用一个数表示的各向异性（各向同性晶体为零）。[`plot.elastic_surface`](../analysis/visualization/plots.md) 绘出某量沿所有方向的曲面，`plot.elastic_section` 绘出沿一个平面内各方向的曲线；[铜和钛的弹性各向异性](../examples/elastic-anisotropy.md)详细解读这些结果：

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.elastic import elastic_constants
from mdapy.simulation import minimize
from mdapy.visualization import plot


def constants(structure, a, element, repeat, c=None):
    potential = EAM.zhou([element])
    crystal = build_crystal(structure, a, c=c, elements=element, repeat=repeat)
    relaxed = minimize(crystal, potential, cell="full", max_stress=1e-4).system
    return elastic_constants(relaxed, potential)


copper = constants("fcc", 3.615, "Cu", (3, 3, 3))
titanium = constants("hcp", 2.95, "Ti", (4, 4, 3), c=4.68)  # c 沿 z
print(copper.young_modulus([[1, 0, 0], [1, 1, 0], [1, 1, 1]]))  # GPa
print(copper.universal_anisotropy(), titanium.universal_anisotropy())
print(titanium.linear_compressibility([[1, 0, 0], [0, 0, 1]]))  # 1/GPa

with plot.style():
    fig, (left, right) = plot.figure(
        "double", nrows=1, ncols=2, subplot_kw={"projection": "3d"}
    )
    plot.elastic_surface(copper, ax=left)
    plot.elastic_surface(titanium, ax=right)
    plot.panel_label(left, "a")
    plot.panel_label(right, "b")
    fig.savefig("images/elastic-surfaces.png", dpi=200)
```

```text
[ 66.63540948 130.30363359 191.19854312]
1.8275734112530406 0.3528895390792597
[0.00347453 0.00256451]
```

![铜和钛沿各个方向的杨氏模量](images/elastic-surfaces.png)

*沿各个方向的杨氏模量，用 Zhou 等人的 EAM 势函数。a：铜，立方，沿 ⟨111⟩ 最硬、沿 ⟨100⟩ 最软。b：钛，六方，沿其 c 轴最硬，绕该轴的各方向相同。*

方向以盒子的坐标轴表示：用 `orientation` 构建的晶体，其方向随之转动。

## 定义 { #definition }

盒子和原子按应变 Voigt 顺序 xx、yy、zz、yz、xz、xy 的六个分量 $k$ 各施加 $\pm\delta$，剪切分量按工程应变（每个非对角元各占一半），常数是应力 $\sigma$（拉伸为正）按同一顺序的中心差分：

$$
C_{jk} = \frac{\sigma_j(+\delta\, \mathbf e_k) - \sigma_j(-\delta\, \mathbf e_k)}{2\delta},
$$

其中 $\delta$ 为 `strain`，$\mathbf e_k$ 为仅分量 $k$ 的单位应变，$\sigma_j(\pm\delta\, \mathbf e_k)$ 为应变并弛豫后晶体应力的分量 $j$；$j$ 和 $k$ 遍历六个 Voigt 分量。

记柔度 $S = C^{-1}$，其元素 $S_{jk}$ 与 $C$ 的元素 $C_{jk}$ 按从 1 到 6 的 Voigt 分量编号，则多晶体的体积模量 $K$ 和剪切模量 $G$ 是 Voigt (V) 和 Reuss (R) 界及其平均值，即 Hill (H) 平均（[Hill (1952)](../reference/references.md#hill1952)）：

$$
\begin{aligned}
K_\mathrm V &= \tfrac19\left[C_{11} + C_{22} + C_{33} + 2(C_{12} + C_{13} + C_{23})\right], &
K_\mathrm R &= \left[S_{11} + S_{22} + S_{33} + 2(S_{12} + S_{13} + S_{23})\right]^{-1}, \\
G_\mathrm V &= \tfrac1{15}\left[C_{11} + C_{22} + C_{33} - (C_{12} + C_{13} + C_{23}) + 3(C_{44} + C_{55} + C_{66})\right], &
G_\mathrm R &= 15\left[4(S_{11} + S_{22} + S_{33}) - 4(S_{12} + S_{13} + S_{23}) + 3(S_{44} + S_{55} + S_{66})\right]^{-1}, \\
K_\mathrm H &= \tfrac12 (K_\mathrm V + K_\mathrm R), &
G_\mathrm H &= \tfrac12 (G_\mathrm V + G_\mathrm R).
\end{aligned}
$$

沿单位矢量 $\mathbf n$，杨氏模量 $E$（沿 $\mathbf n$ 拉伸且横向无应力时应力与应变之比）和线压缩率 $\beta$（单位静水压强下沿 $\mathbf n$ 的相对缩短）为

$$
E(\mathbf n) = \left(s_{ijkl}\, n_i n_j n_k n_l\right)^{-1}, \qquad
\beta(\mathbf n) = s_{ijkk}\, n_i n_j,
$$

对重复指标求和，柔度张量 $s_{ijkl}$ 是 $S$ 中按指标对 $ij$ 和 $kl$ 的 Voigt 顺序的元素，两者中每一个为剪切时就减半一次（[Nye (1985)](../reference/references.md#nye1985)）。普适各向异性指数（[Ranganathan and Ostoja-Starzewski (2008)](../reference/references.md#ranganathan2008)）

$$
A^\mathrm U = 5\,\frac{G_\mathrm V}{G_\mathrm R} + \frac{K_\mathrm V}{K_\mathrm R} - 6
$$

对各向同性晶体为零，对其他晶体为正。在法向为 $\mathbf n$ 的平面上沿与之垂直的 $\mathbf m$，剪切模量 $G$，以及对沿 $\mathbf n$ 的拉伸的泊松比 $\nu$（沿 $\mathbf m$ 的收缩与拉伸之比）为

$$
G(\mathbf n, \mathbf m) = \left(4\, s_{ijkl}\, n_i m_j n_k m_l\right)^{-1}, \qquad
\nu(\mathbf n, \mathbf m) = -\frac{s_{ijkl}\, n_i n_j m_k m_l}{s_{ijkl}\, n_i n_j n_k n_l}.
$$

晶粒取向遍及所有方向的多晶体是各向同性的，其体积模量 $K$ 和剪切模量 $G$ 取某种平均值，且

$$
E = \frac{9KG}{3K + G}, \qquad \nu = \frac{3K - 2G}{2(3K + G)}.
$$

## 结果 { #results }

返回一个 `ElasticResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `constants` | (6, 6) float64 | 弹性常数 $C$（GPa），Voigt 顺序；只读 |
| `bulk_modulus(average="hill")` | float64 | 体积模量（GPa）：`"voigt"`、`"reuss"` 或 `"hill"` 平均 |
| `shear_modulus(average="hill", *, normal=None, direction=None)` | float64 或 (N,) float64 | 同样几种平均的剪切模量（GPa）；给出 `normal` 和 `direction` 时，为晶体在以 `normal` 为法向的平面上沿与之垂直的 `direction` 剪切时的值，对一对 (3,) float64 或每一对 (N, 3) float64 |
| `young_modulus(direction=None, *, average="hill")` | float64 或 (N,) float64 | 沿方向 (3,) float64（以盒子坐标轴表示，长度任意）或方向组 (N, 3) float64 中每一个的杨氏模量（GPa）；不给方向时为由 `average` 的体积模量和剪切模量得到的多晶体值 |
| `poisson_ratio(direction=None, transverse=None, *, average="hill")` | float64 或 (N,) float64 | 沿 `direction` 拉伸、沿与之垂直的 `transverse` 收缩的泊松比，对一对或每一对；不给时为多晶体的值 |
| `linear_compressibility(direction)` | float64 或 (N,) float64 | 线压缩率（1/GPa），方向的给法同 `young_modulus` |
| `universal_anisotropy()` | float64 | 普适各向异性指数 $A^\mathrm U$ |
| `errors` | (6, 6) float64 或 `None` | 来自[分子动力学](md-elastic.md)的标准误差（GPa）；此处为 None |

当盒子并非每个方向都周期且不是[二维薄片](sheets.md)的盒子、`strain` 不为正、计算器缺少所需的物理量，或弛豫在 `max_steps` 内不收敛时，`elastic_constants` 抛出 `InvalidParameter`。各方法在下列情况抛出该异常：`average` 未知；给出方向时还给了 `average`；一对方向只给了一个；方向形状不同、为零、非有限值，或成对的两个方向不垂直、形状不一致；以及弹性常数不可逆。

<!-- translated from 30cb0af8ad66 -->
