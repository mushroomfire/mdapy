# 漫散射 { #diffuse-scattering }

在 Bragg 峰之间和周围，晶体偏离完美晶格的地方也产生散射，只是较弱。这种漫散射显示合金的化学短程有序、反相畴，以及原子偏离格点的位移。

在 MDAPY 中，`DiffuseScattering` 类计算倒易空间中你所选的一点周围一个立方体内的散射强度。立方体中的点是周期性盒子的波矢，它们的坐标 (h, k, l) 以盒子中立方晶胞的倒易点阵单位（r.l.u.）表示。原子按它们的 X 射线形状因子、中子散射长度，或你为每种元素给出的权重加权，例如对有序合金的两类原子分别取 +1 和 −1。如果只需要对 q 的所有方向的平均，请用[全散射](total-scattering.md)。

下面的例子是等原子比的 NbMoTaW 晶体，其中有 B2 结构两种变体的畴。Mo 和 W 偏好一个亚晶格，Nb 和 Ta 偏好另一个。B2 有序在 H = (1 0 0) 处有一个超结构峰，例子计算它周围的散射：

```python
import numpy as np
from mdapy.analysis import DiffuseScattering
from mdapy.build import build_crystal

a = 3.24
crystal = build_crystal("bcc", a, repeat=24)
x = np.asarray(crystal["positions"])
rng = np.random.default_rng(0)
# 每个原子取 80 个随机中心中最近者的变体
centers = rng.random((80, 3)) * crystal.box.lengths
step = x[:, None, :] - centers
step -= np.round(step / crystal.box.lengths) * crystal.box.lengths
variant = np.argmin((step**2).sum(axis=-1), axis=1) % 2 == 0
corner = np.rint(x[:, 0] / (a / 2)).astype(int) % 2 == 0
element = np.where(
    variant == corner,
    rng.choice(["Mo", "W"], len(x)),
    rng.choice(["Nb", "Ta"], len(x)),
)
alloy = crystal.with_columns(element=element)

# B2 有序：Mo 和 W 为 +1，Nb 和 Ta 为 -1，取 H 周围半宽 0.5 的立方体
spin = {"Mo": 1.0, "W": 1.0, "Nb": -1.0, "Ta": -1.0}
analysis = DiffuseScattering(
    a, weights=spin, center=(1, 0, 0), laue=True, symmetrize="cubic"
)
order = analysis.compute(alloy)
order.method  # "fft"：原子位于格点上
order.at(1, 0, 0)  # 1.1：各畴在 H 处相互抵消
distance, shell = order.radial()  # H 周围各球壳上的平均值
_, along_100 = order.directional([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
_, along_111 = order.directional([[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1]])

# 原子随机偏离格点，沿每个轴 0.1 Å
moved = alloy.with_columns(positions=x + rng.normal(scale=0.1, size=x.shape))
displaced = analysis.compute(moved)
displaced.method  # "nufft"
_, displaced_shell = displaced.radial()
```

```python
from mdapy.visualization import plot

with plot.style():
    fig, (left, right) = plot.figure("double", 65, ncols=2)
    image = left.imshow(
        np.log10(order.section("l", 0.0).T),
        origin="lower",
        extent=(order.h[0], order.h[-1], order.k[0], order.k[-1]),
        vmin=-1,
    )
    left.set_xlabel("h (r.l.u.)")
    left.set_ylabel("k (r.l.u.)")
    fig.colorbar(image, ax=left, label="log$_{10}$ I (Laue units)")
    right.semilogy(distance, shell, label="shell")
    right.semilogy(distance, along_100, label=r"$\langle 100 \rangle$")
    right.semilogy(distance, along_111, label=r"$\langle 111 \rangle$")
    right.semilogy(distance, displaced_shell, "--", label="shell, displaced")
    right.set_xlabel("|q − H| (r.l.u.)")
    right.set_ylabel("I (Laue units)")
    right.legend()
    plot.save(fig, "images/diffuse-scattering", formats=("png",))
```

![B2 畴在 H 周围的漫散射](images/diffuse-scattering.png)

*左：过 H 的 (h k 0) 平面内的强度。右：H 周围各球壳上的平均强度，以及沿 ⟨100⟩ 和 ⟨111⟩、与这些方向的夹角在 15° 以内的平均强度。在 H 处强度为 N η²，其中 η 是整个晶体的有序度。它很小，因为两种变体的畴相互抵消。它们之间的反相畴界把强度散布到 H 周围，范围约为 a / d = 0.18 r.l.u.。这里 d = 18 Å 是畴的尺寸，即盒子的体积除以 80 再开立方。原子随机位移后，H 附近的强度按 Debye–Waller 因子 exp(−|H|² σ²) = 0.963 下降，其中 |H| = 2π/a，σ = 0.1 Å。在更远处，位移自身又增加一部分散射。*

X 射线几乎看不到这种有序，因为 Mo 和 W 只比它们在元素周期表中的邻居 Nb 和 Ta 多一个电子。`DiffuseScattering(a, "xray", ...)` 得到约 1 个 Laue 单位。这是 Mo 与 W 之间、Nb 与 Ta 之间的散射，它们在畴内随机混合；在 H 附近还有畴的一点痕迹。

## 粉末衍射图 { #powder-patterns }

以原点为中心的立方体包含盒子中直到其半宽的所有波矢，也包括 Bragg 峰。由这样的立方体可以分两步计算粉末的衍射图：

1. `powder()` 像粉末那样把强度对所有方向取平均。它返回强度分布（profile），其中有 Bragg 峰之间各球壳上的平均强度，以及每一族 Bragg 峰的总和。
2. `pattern()` 把这个强度分布变成某一波长的粉末衍射图，单位与 [`PowderDiffraction`](powder-diffraction.md) 相同。

衍射图需要全部强度，所以计算立方体时要用 `subtract_mean=False`，并且不用 `laue`。如果减去平均值，强度分布的各球壳只显示短程有序。

用 `partials=True` 时，结果还保存每种元素的振幅。这样 `weighted()` 就能给出另一种辐射的强度分布（总是全部强度），而不必重新计算立方体。

**内存。** 强度在立方体的每个点占 8 B。振幅对每个点和每种元素占 16 B。对于下一个例子的 217³ 个点和四种元素，它们分别是 0.08 GB 和 0.65 GB。

```python
from mdapy.analysis import PowderDiffraction

# |h| = 4.5 r.l.u. 以内的全部波矢，Bragg 峰与其余部分一起，
# 以及每种元素的振幅
cube = DiffuseScattering(
    a, "xray", half_width=4.5, subtract_mean=False, partials=True
).compute(moved)
profile = cube.powder()  # 1/24 r.l.u. 的球壳，Bragg 峰族
lab = profile.pattern(1.5406, (20, 120), 5000, broadening=0.05)

# 30 keV 同步辐射 X 射线（f' 和 f'' 取自 Henke et al. (1993)）
# 和中子，由同样的偏强度分布得到
synchrotron = profile.weighted(
    "xray",
    anomalous={"Nb": (0.10, 1.75), "Mo": (0.04, 1.89),
               "Ta": (-0.44, 2.63), "W": (-0.46, 2.72)},
).pattern(0.413, (5, 33), 5000, polarization=None, broadening=0.01)  # fmt: skip
neutrons = profile.weighted("neutron").pattern(1.5406, (20, 120), 5000,
                                               broadening=0.05)  # fmt: skip

check = PowderDiffraction(1.5406, (20, 120), 5000, broadening=0.05).compute(moved)
lab.intensity.sum() / check.intensity.sum()  # 0.99999
```

```python
with plot.style():
    fig, ax = plot.figure("double", 60)
    top = check.intensity.max()
    ax.semilogy(check.two_theta, check.intensity / top, color="0.7", lw=2,
                label="PowderDiffraction")  # fmt: skip
    ax.semilogy(lab.two_theta, lab.intensity / top, label="powder().pattern()")
    ax.semilogy(lab.two_theta, lab.diffuse / top, "--", label="its diffuse part")
    ax.set_xlabel("2θ (degrees)")
    ax.set_ylabel("Intensity / max")
    ax.set_ylim(1e-6, 2)
    ax.legend(loc="lower right")
    plot.save(fig, "images/diffuse-powder", formats=("png",))
```

![原子位移后的 B2 畴的粉末衍射图](images/diffuse-powder.png)

*原子位移后的畴对 Cu Kα1 X 射线的粉末衍射图，一条由强度分布得到，另一条由对盒子的每个波矢求和的 `PowderDiffraction` 得到。两者的总和相差在 1e-5 以内。在峰之间，`PowderDiffraction` 统计落入每个区间的波矢，这个数目在平均值附近涨落。强度分布则用每个球壳的平均强度乘以其中波矢的平均数目，得到大晶体的衍射图。Bragg 峰是位于精确角度处的高斯峰，峰之间的部分与 `PowderDiffraction` 一样展宽。*

对于这个有 217³ 个点和四种元素的立方体，计算在 4 个线程上用了 6 s，内存最多 2.0 GB。强度分布用了 0.8 s，每张衍射图用几毫秒。

**该用哪一个。** `PowderDiffraction` 对任意形状的盒子给出同样的衍射图，并且不需要振幅。如果需要许多波长、辐射或晶格常数，或者需要把衍射图的漫散射部分与峰分开，强度分布就有用。在这个例子中，B2 的超结构峰 (100) 淹没在畴的漫散射之下。对于 X 射线，这一族的总和只有 (110) 族总和的 7e-7。

`powder(width=None)` 返回 `PowderProfile`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `h` | (bins,) float64 | 各球壳的中点，单位为 r.l.u.，从 0 到立方体的半宽，间距为 `width`；默认的宽度是网格的一步 |
| `diffuse` | (bins,) float64 | 每个球壳中不是 Bragg 峰的点上每个原子的平均强度；没有这样的点的球壳为 NaN |
| `counts` | (bins,) int64 | 这些点的数目 |
| `families` | (F,) int64 | 每一族 Bragg 峰的 h² + k² + l²，其中 h、k 和 l 是整数，直到最后一个球壳的外缘 |
| `multiplicity` | (F,) int64 | 每一族中 Bragg 峰的数目 |
| `bragg` | (F,) float64 | 每一族的各个峰上每个原子的强度之和 |
| `cells`、`a` | (3,) int64，(3,) float64 | 盒子的晶胞数和晶格常数 |
| `radiation` | str 或 None | `"xray"`、`"neutron"`，为每种元素都给出权重时为 `None` |
| `subtract_mean`、`laue` | bool | 是否减去了平均权重，强度是否以 Laue 单位表示，与立方体相同；由 `weighted` 得到时为 `False` |
| `partial_diffuse`、`partial_bragg` | 字典或 None | 每对元素 `(s, t)` 的偏强度的 `diffuse` 和 `bragg`，按原子序数 `s` 不在 `t` 之后；没有振幅时为 `None` |
| `weighted(radiation=None, *, weights=None, anomalous=None)` | `PowderProfile` | 另一种辐射的全部强度的强度分布，由偏强度分布得到，权重取每个球壳中点处和每一族处的值 |
| `pattern(wavelength=1.5406, two_theta=(10, 90), bins=1600, *, lattice_constant=None, lorentz=True, polarization="unpolarized", broadening=None)` | `PowderDiffractionResult` | 全部强度的粉末衍射图，单位与 `PowderDiffraction` 相同，并有 `diffuse` 和 `bragg` 两部分，见[下文](#definition) |

`pattern` 的参数与 `PowderDiffraction` 相同，只有两个例外：

- `lattice_constant` 决定角度，|q| = 2π |h| / a，例如可以取测量的晶格常数。不给出时用盒子的平均晶格常数。强度分布和它的权重不变。
- `broadening` 是高斯分布的半高全宽，单位为度。每一族 Bragg 峰成为位于精确角度处的这样一个高斯峰。峰之间的部分逐个区间展宽，与 `PowderDiffraction` 相同。两者描述同一台仪器。

MDAPY 不把衍射图归一到某个峰，也不扣除背景。`powder` 需要立方晶胞，因为球壳和峰族只用一个晶格常数。

## 参数 { #parameters }

`DiffuseScattering(a, radiation=None, *, weights=None, center=(0, 0, 0), half_width=0.5, subtract_mean=True, laue=False, symmetrize=None, tolerance=1e-6, anomalous=None, partials=False)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `a` | float64 | | Å | 近似的晶格常数；沿每个轴，MDAPY 把盒子划分为整数个立方晶胞，这个整数最接近盒子长度除以 `a` |
| `radiation` | str | `None` | | `"xray"` 用中性原子在 \|q\| 处的形状因子，`"neutron"` 用天然元素的相干散射长度，`None` 则用 `weights` 给每种元素加权 |
| `weights` | str 到 float64 的字典 | `None` | | 对某些元素代替辐射权重的权重；没有辐射时是所有元素的权重 |
| `center` | (3,) float64 | (0, 0, 0) | r.l.u. | 立方体中心的点；乘以沿每个轴的晶胞数后必须是整数 |
| `half_width` | float64 | 0.5 | r.l.u. | 立方体棱长的一半，沿每个轴舍入到整数步 |
| `subtract_mean` | bool | `True` | | 从每个原子的权重中减去平均权重，见[下文](#definition) |
| `laue` | bool | `False` | | 以 Laue 单位给出强度，即除以权重的方差 |
| `symmetrize` | str | `None` | | `"cubic"` 对立方体的 48 个旋转和反射取平均；这时盒子沿每个轴的晶胞数必须相同。平均同时包括 q 和 −q，因此会消除反常散射项在两者之间造成的差别 |
| `tolerance` | float64 | 1e-6 | | 非均匀变换的相对容差，从 1e-14 到 0.1 |
| `anomalous` | str 到 float64 元组的字典 | `None` | 电子数 | 某些元素的反常散射项 f′ 和 f″，它们的形状因子变为 f(q) + f′ + i f″；只用于 X 射线，并且只用于没有给出权重的元素。[Henke, Gullikson and Davis (1993)](../reference/references.md#henke1993) 这样的表按能量列出它们，其中 f₁ 为 Z + f′ |
| `partials` | bool | `False` | | 同时保存每种元素的振幅，用于元素对的偏强度和 `PowderProfile.weighted`；不能与 `symmetrize` 一起使用 |

`compute(system, *, progress=None, cancel=None)` 的 `progress` 和 `cancel` 与[其他分析](index.md#parameters)相同。体系需要 `element` 列。盒子必须沿 x、y 和 z 都是周期性的，棱沿这些轴，它们也是晶体的立方轴。

## 结果 { #results }

`compute` 返回 `DiffuseScatteringResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `h`、`k`、`l` | (2m + 1,) float64 | 立方体的点沿每个轴的坐标，单位为 r.l.u.，其中 m 是半宽中的步数 |
| `intensity` | (len(h), len(k), len(l)) float64 | 每个点处每个原子的强度，单位为权重单位的平方，或 Laue 单位 |
| `center` | (3,) float64 | 中心，单位为 r.l.u. |
| `cells` | (3,) int64 | 盒子沿 x、y 和 z 的立方晶胞数；相邻点的间距是 1 除以这个数 |
| `a` | (3,) float64 | 沿每个轴的晶格常数，单位为 Å，即盒子的长度除以晶胞数 |
| `method` | str | 原子在格点上时为 `"fft"`，否则为 `"nufft"`，见[下文](#computation) |
| `radiation` | str 或 None | `"xray"`、`"neutron"`，为每种元素都给出权重时为 `None` |
| `amplitudes` | str 到三维 complex128 的字典，或 None | 用 `partials` 时，对每种元素，每个点处它的原子的 $e^{i\mathbf q\cdot\mathbf r_j}$ 之和除以 $\sqrt N$；否则为 `None` |
| `subtract_mean`、`laue` | bool | 计算强度时的选项 |
| `at(h, k, l)` | float64 | 立方体中一个点的强度 |
| `section(axis, value)` | 二维 float64 | 立方体中垂直于 `"h"`、`"k"` 或 `"l"`、位于给定值处的平面内的强度，另外两个轴按顺序排列 |
| `radial(width=None)` | 两个 (bins,) float64 | 中心周围各球壳的中点，从 0 到立方体的半宽，间距为 `width`（默认一步），以及每个球壳中的平均强度；空球壳为 NaN |
| `directional(directions, within=15.0, width=None)` | 两个 (bins,) float64 | 同上，但只取与某个方向或其反方向的夹角在 `within` 度以内的点 |
| `partial(s, t)` | 三维 float64 | 元素 `s` 和 `t` 的偏强度，即它们的振幅的 Re(A<sub>s</sub> A<sub>t</sub>\*)，见[下文](#definition) |
| `powder(width=None)` | `PowderProfile` | 以原点为中心的立方体的粉末平均，见[上文](#powder-patterns) |

## 错误 { #errors }

遇到下面的情况，构造函数会抛出 `InvalidParameter`：

- `a` 或 `half_width` 不是正的有限数，或者 `tolerance` 不在 1e-14 到 0.1 之间；
- `radiation` 或 `symmetrize` 未知；
- `center` 不是三个有限数，或者某个权重不是有限数；
- 反常散射项不是两个有限数，或者没有用 X 射线，或者所属的元素还给出了权重；
- `partials` 与 `symmetrize` 一起使用。

体系没有 `element` 列时，`compute` 抛出 `MissingProperty`。遇到下面的情况，它抛出 `InvalidParameter`：

- 体系没有原子，或者某种元素没有权重；
- 盒子在 x、y、z 三个方向上不都是周期性的，棱不沿这些轴，或者短得放不下一个立方晶胞；
- `center` 不在盒子的网格上；
- 使用了 `symmetrize="cubic"`，而沿各轴的晶胞数不同；
- 使用了 `laue`，而所有原子的权重相同；
- 使用 X 射线时，立方体超出 75.40 1/Å，形状因子到此为止。

遇到下面的情况，结果的方法会抛出 `InvalidParameter`：

- 点或平面不在立方体的网格上；
- 球壳比立方体的半宽还宽；
- 某个方向为零，或者 `within` 不是大于 0 且不超过 90 度；
- 没有振幅时调用 `partial`，或者体系中没有所给的元素；
- 立方体不以原点为中心，或者各晶格常数之差超过平均值的 1e-3 时，调用 `powder`。对这样的盒子请用 `PowderDiffraction`。

没有偏强度分布，或者权重对 `DiffuseScattering` 来说也不允许时，`PowderProfile.weighted` 抛出它。遇到下面的情况，`PowderProfile.pattern` 抛出它：

- 减去了平均权重，或者强度以 Laue 单位表示；请用 `subtract_mean=False, laue=False` 计算立方体；
- 波长、区间数、晶格常数或展宽不为正；
- 2θ 的范围不是递增的，不在 0 到 180 度之间，或者超出强度分布的球壳；
- 偏振方式未知。

## 定义 { #definition }

**波矢。** 长度为 $L_x, L_y, L_z$ 的盒子沿每个轴 $e$ 包含 $n_e = \mathrm{round}(L_e / a)$ 个立方晶胞，晶格常数为 $a_e = L_e / n_e$。它的波矢是

$$
\mathbf q = 2\pi \left( \frac{h}{a_x}, \frac{k}{a_y}, \frac{l}{a_z} \right),
\qquad h n_x,\; k n_y,\; l n_z \text{ whole numbers},
$$

其中 (h, k, l) 以倒易点阵单位表示。沿一个轴相邻点的间距是 1 除以晶胞数。

**强度。** 设 $w_j(q)$ 是原子 $j$ 在 $q = |\mathbf q|$ 处的权重。它是 [Waasmaier and Kirfel (1995)](../reference/references.md#waasmaier1995) 的形状因子 $f(q)$、[Rauch and Waschkowski (2003)](../reference/references.md#rauch2003) 的散射长度 $b$，或者你给出的权重。元素 $a$ 的比例为 $x_a$ 时，平均权重是 $\langle w \rangle = \sum_a x_a w_a$。用 `subtract_mean` 时，位于 $\mathbf r_j$ 的 $N$ 个原子中每个原子的强度是

$$
I(\mathbf q) = \frac{1}{N} \Big| \sum_{j=1}^{N} \big[ w_j(q) - \langle w \rangle(q) \big]\,
e^{i \mathbf q \cdot \mathbf r_j} \Big|^2
$$

不用 `subtract_mean` 时，求和中只有 $w_j$。

实数权重在 $\mathbf q$ 和 $-\mathbf q$ 处给出相同的强度。有反常散射项时权重为 $w = f(q) + f' + i f''$，没有对称中心的晶体在这两处的散射不同。指数的符号是晶体学中使用的符号。

**Laue 单位。** 用 `laue` 时，强度除以 $\sigma^2(q) = \sum_a x_a \big|w_a(q) - \langle w \rangle(q)\big|^2$。这样，随机放在晶格格点上的原子平均散射为 1。如果原子在间距为 $a_e / 2$ 的网格上，每个点至多一个原子，并且权重不依赖于 q，就有一条精确的规则。用 `subtract_mean` 时，$I / \sigma^2$ 在网格的一个周期（h、k 和 l 各跨 2 的范围）内的平均值恰好为 1，无论原子怎样排列。

**平均值包含什么。** 不用 `subtract_mean` 时，对原子的求和分成平均原子的散射和差异的散射两部分，$\langle w \rangle S_0 + S_1$，其中 $S_0 = \sum_j e^{-i\mathbf q\cdot\mathbf r_j}$，$S_1 = \sum_j (w_j - \langle w \rangle) e^{-i\mathbf q\cdot\mathbf r_j}$。这时强度有三项：

$$
N I = \langle w \rangle^2 |S_0|^2 + |S_1|^2
+ 2 \langle w \rangle\, \mathrm{Re}\big(S_0^* S_1\big).
$$

- 第一项包含平均晶格的 Bragg 峰，它们因原子的位移而减弱。在峰的周围，它包含这些位移引起的 Huang 漫散射和热漫散射。
- 第二项是化学有序：各原子在其位置上的差异所产生的散射。
- 第三项是尺寸效应，位移与原子种类有关时就会出现。它使漫散射峰不对称（[Warren, Averbach and Roberts 1951](../reference/references.md#warren1951)）。

`subtract_mean=True` 只保留第二项。`subtract_mean=False` 保留全部三项，与实验所测的一样。原子填满晶格的格点时，在盒子的所有波矢处，除 Bragg 峰外 $S_0$ 都为零，两种选择在其他各处一致。

**立方对称性。** 用 `symmetrize="cubic"` 时，每个点的强度是它在立方体的 48 个旋转和反射下的像的平均值，这些像就是 (h, k, l) 的各种排列，符号任意：

$$
I_\text{sym}(\mathbf q) = \frac{1}{48} \sum_{g} I(g\,\mathbf q).
$$

MDAPY 围绕中心的每个像计算一个立方体，但相反的两个像只计算一个，因为每种元素在 $\mathbf q$ 处的和也给出 $-\mathbf q$ 处的和。对 H = (1 0 0)，这是三个立方体。

**偏强度。** 用 `partials` 时，每种元素的振幅是 $A_s(\mathbf q) = \sum_{j \in s} e^{i\mathbf q\cdot\mathbf r_j} / \sqrt N$，偏强度是 $P_{st} = \mathrm{Re}(A_s A_t^*)$。不减去平均值时，权重为 $w_s$ 的强度是

$$
\frac{I(\mathbf q) + I(-\mathbf q)}{2} = \sum_{s,t} \mathrm{Re}(w_s w_t^*)\, P_{st}(\mathbf q),
$$

对实数权重，它就是 $I(\mathbf q)$ 本身。复数权重给 $I(\mathbf q)$ 加上 $-\sum_{s,t} \mathrm{Im}(w_s w_t^*)\, \mathrm{Im}(A_s A_t^*)$。这一项从 $\mathbf q$ 到 $-\mathbf q$ 变号，因此在粉末中抵消，因为粉末的球壳和峰族同时包含两者。

**粉末强度分布。** `powder` 把以原点为中心的立方体的点分成两类。h、k 和 l 不全是整数的点归入球壳 $i w \le |\mathbf h| < (i + 1) w$。其余的点是 Bragg 峰。$m = h^2 + k^2 + l^2 > 0$ 相同的归为一族，$\sqrt m$ 直到最后一个球壳的外缘。这些族的 h、k、l 都不超出立方体。

`weighted` 按上面的公式对偏强度分布求和。权重取 $q = 2\pi |\mathbf h| / a$ 处的值，其中 $a$ 是平均晶格常数，$|\mathbf h|$ 是每个球壳的中点或每一族的 $\sqrt m$。

**粉末衍射图。** `pattern` 在 $|\mathbf h| = 2a \sin\theta / \lambda$ 处计算 2θ 的每个区间，区间的宽度为 $\Delta$，中点为 $2\theta$。设 $\bar I$ 是那里的球壳的平均强度，在各球壳中点之间按 2θ 线性插值。它乘以这个区间中盒子的点的平均数目：

$$
I_\text{bin} = \bar I(|\mathbf h|)\, n_x n_y n_z\, 4\pi |\mathbf h|^2 \frac{d|\mathbf h|}{d(2\theta)}\, \Delta\, L(\theta) P(\theta),
$$

其中 $n_x n_y n_z$ 是每 r.l.u.³ 的点数。$L = 1/(\sin^2\theta\cos\theta)$ 和 $P = 1 + \cos^2 2\theta$ 是 `PowderDiffraction` 使用的因子。这一部分与展宽的高斯函数做卷积，与 `PowderDiffraction` 相同。每一族在它的角度处加上它的总和 $I_m$ 乘以 $L P$，或者放入该角度所在的区间，或者成为面积为 $I_m L P$ 的高斯峰。

各区间之和与 `PowderDiffraction` 的相同，只是 `PowderDiffraction` 统计每个球壳中实际的点数。在大盒子中，这个差别平均掉了。

**中心周围的球壳。** `radial` 的球壳包含满足 $i w \le |\mathbf q - \mathbf q_c| < (i + 1) w$ 的点，单位为 r.l.u.，其中 $\mathbf q_c$ 是中心。编号 $i$ 从 0 起，只要 $(i + 1) w$ 不超过立方体的半宽。`directional` 只保留与某个给定方向 $\pm\mathbf d$ 的夹角小于 `within` 的点。

## 计算方法 { #computation }

MDAPY 在两种方法之间选择。

**原子在格点上。** 当所有原子到间距为 $a_e / 2$ 的网格的距离都在 $10^{-9}$ 步以内时，例如在 bcc、fcc 或简单立方晶体的格点上，这些和就是权重在这个 $2n_x \times 2n_y \times 2n_z$ 点的网格上的离散傅里叶变换。它由 `numpy.fft` 计算，在盒子的任意波矢处都精确到舍入误差。

**原子有位移。** 否则 MDAPY 使用第一类非均匀快速傅里叶变换，与 finufft 相同（[Barnett, Magland and af Klinteberg 2019](../reference/references.md#barnett2019)）。它用原子的分数坐标 $\mathbf s_j$，在相对于立方体中心 $\mathbf k_0 = (h n_x, k n_y, l n_z)$ 的偏移 $\mathbf m$ 处计算这些和，$F(\mathbf m) = \sum_j c_j e^{-2\pi i \mathbf k_0\cdot\mathbf s_j}\, e^{-2\pi i \mathbf m\cdot\mathbf s_j}$。

每个强度乘以其相位后，先分布到一个周期网格上，网格沿每个轴的点数至少是立方体的两倍。核函数是

$$
\phi(z) = e^{\beta \left(\sqrt{1 - z^2} - 1\right)}, \qquad |z| \le 1,
$$

它沿每个轴覆盖 $w = \max\big(2, \lceil \log_{10}(10 / \text{tolerance}) \rceil\big)$ 个点。其中 $z$ 是距离除以这个宽度的一半，$\beta = 2.30\, w$（w = 2、3 和 4 时为 2.20、2.26 和 2.38）。然后 `numpy.fft` 对网格做变换，每个模式再沿每个轴除以核函数的变换，后者由 Gauss–Legendre 求积得到。这样得到的振幅与直接求和之差，相对于最大的振幅，约在 `tolerance` 以内。

沿某个轴超过 191 个点的立方体分块计算，每块沿每个轴至多 191 个点。每块围绕自己的中点做变换，因此一块的网格至多占 0.9 GB。

两种方法求的都是 $e^{-i\mathbf q\cdot\mathbf r_j}$ 的和，而定义中是 $e^{i\mathbf q\cdot\mathbf r_j}$。因此 MDAPY 使用权重的共轭。这样得到定义中各个和的共轭，它们的模的平方相同。

分布到网格的步骤把网格沿 x 切成薄片并行进行，先处理相间的薄片，再处理它们之间的薄片。在一个薄片内，原子的顺序是固定的，因此结果与线程数无关。

**开销。** X 射线对每种元素需要一次变换，因为每种元素在每个 $|\mathbf q|$ 处有自己的形状因子。`partials` 也是每种元素一次。不依赖于 q 的权重，即中子的或你自己给出的，对整个体系只需要一次变换。下面是四种元素的 980 万个原子在 10 个线程上所用的时间，立方体以 H 为中心，半宽 0.5 r.l.u.，有 171³ 个点，并使用立方对称性：

| 原子 | 权重 | 时间 |
|---|---|---|
| 在格点上 | 不依赖于 q | 1.4 s |
| 有位移 | 不依赖于 q | 3.4 s（三次变换） |
| 有位移 | X 射线 | 14 s |

内存最多用了 3.3 GB。

!!! quote "请引用"
    非均匀变换请引用 [Barnett, Magland and af Klinteberg (2019)](../reference/references.md#barnett2019)，权重请引用 [Waasmaier and Kirfel (1995)](../reference/references.md#waasmaier1995) 或 [Rauch and Waschkowski (2003)](../reference/references.md#rauch2003)。使用反常散射项时，还请引用它们所来自的表，例如 [Henke, Gullikson and Davis (1993)](../reference/references.md#henke1993)。

## 另见 { #see-also }

- [粉末衍射](powder-diffraction.md)计算任意形状盒子的粉末衍射图。
- [全散射](total-scattering.md)对 q 的方向取平均。
- [亚晶格有序](sublattice-order.md)在实空间中找出合金的 B2 畴。

<!-- translated from 764cce5ce33b -->
