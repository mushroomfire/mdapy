# 弹性常数

弹性常数说明晶体受到应变时会产生多大的应力。`elastic_constants` 计算 0 K 的弹性常数：沿每个方向使晶体产生微小应变，弛豫原子，再测量应力。由结果可以得到体积模量、剪切模量和杨氏模量，既可以是多晶的，也可以沿晶体的任意方向。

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
    这个函数不弛豫盒子。如果盒子受到应力，得到的是有应变的晶体的弹性常数，因此请像上面那样先把盒子弛豫到零应力。

压强下的弹性常数和三阶弹性常数见[压强下的弹性常数](elastic-pressure.md)。某一温度下的弹性常数见[准谐近似](thermal-elastic.md)或[分子动力学](md-elastic.md)。

## 沿不同方向 { #along-directions }

晶体沿某些方向的刚度比沿其他方向更大。结果的各个方法接受一个方向或一组方向，返回

- 沿一个方向的杨氏模量和线压缩率；
- 在一个面上沿一个方向的剪切模量；
- 沿一个方向拉伸、沿另一个方向收缩时的泊松比；
- 用一个数表示的各向异性，各向同性晶体为零。

[`plot.elastic_surface`](../analysis/visualization/plots.md) 绘制一个量沿所有方向的值，`plot.elastic_section` 绘制它沿一个平面内各方向的值。示例[铜和钛的弹性各向异性](../examples/elastic-anisotropy.md)详细解释这类结果。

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

![铜和钛沿各方向的杨氏模量](images/elastic-surfaces.png)

*沿各方向的杨氏模量，用 Zhou 等人的 EAM 势函数计算。a：铜是立方晶体，沿 ⟨111⟩ 刚度最大，沿 ⟨100⟩ 刚度最小。b：钛是六方晶体，沿 c 轴刚度最大，绕该轴的各方向模量相同。*

方向以盒子的 x、y、z 轴表示。如果用 `orientation` 构建晶体，晶体的晶向也相应转动。

## 参数 { #parameters }

`elastic_constants(system, calculator, *, strain=1e-3, relax=True, max_force=1e-4, max_steps=5000, symmetry=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 各方向都周期的晶体，或[二维薄片](sheets.md)。要弛豫原子位置，需要有 `mass` 或 `element` 列 |
| `calculator` | `Calculator` | | | 计算维里；弛豫原子位置时还计算能量和力 |
| `strain` | float64 | 1e-3 | | 应变的大小 $\delta$ |
| `relax` | bool | `True` | | 原子在每个有应变的盒子中弛豫（离子弛豫的弹性常数），还是保持在盒子中的相对位置（离子固定的弹性常数） |
| `max_force` | float64 | 1e-4 | eV/Å | 每次弛豫结束时剩余的最大力。如果应变产生的最大力的 10<sup>−4</sup> 小于 `max_force`，就以它为限，但不会低于 `max_force` 的 10<sup>−3</sup> |
| `max_steps` | int32 | 5000 | | 每次弛豫的最大步数 |
| `symmetry` | bool 或 `None` | `None` | | 是否利用由 [spglib](../analysis/space-group.md) 找到的晶体对称操作来减少要计算的应变。`None` 等同于 `True` |

利用对称性时，立方晶体只需要 3 个应变而不是 12 个：一个拉伸、一个压缩和一个剪切。磁矩会降低对称性；如果磁矩是矢量，就没有对称性可以利用，与 [`phonons`](phonons.md) 相同。

如果盒子只沿 x-y 平面内的两个矢量周期，体系就是[二维薄片](sheets.md)，其弹性常数的单位为 N/m。

**用 DFT 计算。** 金属的弹性常数需要[很密的 k 点网格](../dft/convergence.md#elastic-constants-of-a-metal)。所有有应变的晶胞必须使用同一个网格：

- [`DFT`](../dft/dft.md) 对所有应变都沿用无应变晶体的网格，设置 `kspacing` 时也是如此。
- `VASP` 不会这样做，因此要给它 `kpoints`。
- 使用 `kspacing` 时，`DFT` 对每个有应变的晶胞都从原子及其 `magmoms` 开始计算，即使 `restart=True` 也是如此。如果计算器已经达到某个磁性状态，并且要从该状态继续，请给出 `kpoints` 和 `restart=True`。

**使用在截断半径处突然截断的势函数时**，弹性常数可能依赖于 `strain`，因为截断半径附近的近邻会进入或离开截断范围。使用 [Zhou 势函数](../simulation/potentials/eam.md#potentials-of-zhou-johnson-and-wadley)的 fcc 金属就是如此。

## 结果 { #results }

`elastic_constants` 返回 `ElasticResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `constants` | (6, 6) float64 | 弹性常数 $C$，单位 GPa，按 Voigt 顺序 xx、yy、zz、yz、xz、xy；只读 |
| `bulk_modulus(average="hill")` | float64 | 体积模量，单位 GPa，取 `"voigt"`、`"reuss"` 或 `"hill"` 平均 |
| `shear_modulus(average="hill", *, normal=None, direction=None)` | float64 或 (N,) float64 | 剪切模量，单位 GPa，平均方式同上。给出 `normal` 和 `direction` 时，是在垂直于 `normal` 的面上沿 `direction` 剪切的模量。两者必须垂直，各为 (3,) float64；要计算 N 对方向，则各为 (N, 3) float64 |
| `young_modulus(direction=None, *, average="hill")` | float64 或 (N,) float64 | 沿一个方向（(3,) float64，长度任意）或沿 (N, 3) float64 中每个方向的杨氏模量，单位 GPa。不给方向时，是多晶的杨氏模量，由 `average` 的体积模量和剪切模量得到 |
| `poisson_ratio(direction=None, transverse=None, *, average="hill")` | float64 或 (N,) float64 | 沿 `direction` 拉伸、沿 `transverse` 收缩时的泊松比，两个方向必须垂直，可以是一对或 N 对。不给方向时，是多晶的泊松比 |
| `linear_compressibility(direction)` | float64 或 (N,) float64 | 沿一个或 N 个方向的线压缩率，单位 1/GPa |
| `universal_anisotropy()` | float64 | 通用各向异性指数 $A^\mathrm U$ |
| `sound_velocities(system, direction)` | (3,) 或 (N, 3) float64 | 沿一个或 N 个方向的三个声波的速度，单位 km/s，从最软的波到最硬的波。密度取自 `system`，即具有这些弹性常数的晶体，需要有 `mass` 或 `element` 列。如果晶体对某个波不稳定，对应的值为 NaN |
| `strain_modes()` | (6,) float64、(6, 3, 3) float64 | 弹性常数的特征值，单位 GPa，从小到大排列，以及每个特征值的应变张量。沿其中一个应变推动晶体，产生的应力也沿同一个应变 |
| `is_stable()` | bool | 晶体对任何微小应变是否都稳定，即六个特征值是否都为正 |
| `errors` | (6, 6) float64 或 `None` | 弹性常数来自[分子动力学](md-elastic.md)时的标准误差，单位 GPa；这里为 `None` |

对二维薄片，返回 [`SheetElasticResult`](sheets.md)。

## 定义 { #definition }

盒子和原子按应变的六个分量 $k$ 分别产生 $\pm\delta$ 的应变，按 Voigt 顺序 xx、yy、zz、yz、xz、xy。剪切采用工程应变，每个非对角元取一半。弹性常数是应力 $\sigma$（拉伸为正）的中心差分：

$$
C_{jk} = \frac{\sigma_j(+\delta\, \mathbf e_k) - \sigma_j(-\delta\, \mathbf e_k)}{2\delta}.
$$

其中 $\delta$ 是 `strain`，$\mathbf e_k$ 是只有分量 $k$ 的单位应变，$\sigma_j(\pm\delta\, \mathbf e_k)$ 是有应变并弛豫后的晶体的应力的第 $j$ 个分量。$j$ 和 $k$ 都取遍六个 Voigt 分量。

如果晶体处在压强下，得到的是应力-应变系数，计算模量、声速和稳定性用的正是它们（[详细说明](elastic-pressure.md#which-constants-these-are)）。如果应力不是静水压强，矩阵就不对称，不应使用结果的各个方法。

**多晶的模量。** 设 $S = C^{-1}$ 为柔度，$S_{jk}$ 和 $C_{jk}$ 的下标按 Voigt 顺序从 1 到 6 编号。Voigt（V）平均和 Reuss（R）平均是体积模量 $K$ 和剪切模量 $G$ 的界限，Hill（H）平均是两者的平均值（[Hill (1952)](../reference/references.md#hill1952)）：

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

如果多晶中的晶粒具有各种取向，多晶就是各向同性的。它的杨氏模量和泊松比由其中一种平均的 $K$ 和 $G$ 得到：

$$
E = \frac{9KG}{3K + G}, \qquad \nu = \frac{3K - 2G}{2(3K + G)}.
$$

**沿一个方向。** 沿单位矢量 $\mathbf n$ 的杨氏模量 $E$，是沿 $\mathbf n$ 拉伸晶体而横向可以自由收缩时应力与应变之比。线压缩率 $\beta$ 是单位静水压强引起的沿 $\mathbf n$ 的相对缩短。对重复下标求和，有

$$
E(\mathbf n) = \left(s_{ijkl}\, n_i n_j n_k n_l\right)^{-1}, \qquad
\beta(\mathbf n) = s_{ijkk}\, n_i n_j.
$$

柔度张量 $s_{ijkl}$ 等于 $S$ 中与下标对 $ij$ 和 $kl$ 的 Voigt 分量对应的元素，其中每有一对是剪切分量，就除以 2（[Nye (1985)](../reference/references.md#nye1985)）。

剪切模量 $G$ 对应垂直于 $\mathbf n$ 的面和该面内的方向 $\mathbf m$。泊松比 $\nu$ 是沿 $\mathbf m$ 的收缩除以沿 $\mathbf n$ 的拉伸：

$$
G(\mathbf n, \mathbf m) = \left(4\, s_{ijkl}\, n_i m_j n_k m_l\right)^{-1}, \qquad
\nu(\mathbf n, \mathbf m) = -\frac{s_{ijkl}\, n_i n_j m_k m_l}{s_{ijkl}\, n_i n_j n_k n_l}.
$$

**各向异性。** 通用各向异性指数（[Ranganathan 和 Ostoja-Starzewski (2008)](../reference/references.md#ranganathan2008)）

$$
A^\mathrm U = 5\,\frac{G_\mathrm V}{G_\mathrm R} + \frac{K_\mathrm V}{K_\mathrm R} - 6
$$

对各向同性晶体为零，对其他晶体为正。

## 错误 { #errors }

以下情况 `elastic_constants` 抛出 `InvalidParameter`：

- 盒子既不是各方向都周期，也不是[二维薄片](sheets.md)的盒子；
- `strain` 不为正；
- 计算器不能计算所需的量；
- 弛豫在 `max_steps` 步内不收敛。

以下情况结果的方法抛出该异常：

- `average` 未知，或与方向同时给出；
- 两个方向只给了一个，或两者不垂直，或形状不同；
- 方向为零、不是有限值，或形状不是 (3,) 或 (N, 3)；
- 弹性常数不可逆。

<!-- translated from 47043c880ad1 -->
