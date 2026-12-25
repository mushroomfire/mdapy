# 漫散射 { #diffuse-scattering }

`mdapy.analysis.DiffuseScattering(a, radiation=None, *, weights=None,
center=(0, 0, 0), half_width=0.5, subtract_mean=True, laue=False,
symmetrize=None, tolerance=1e-6, anomalous=None, partials=False)` 给出晶体在倒易空间中某点周围立方体内（Bragg 峰之间及其周围）散射的强度：化学短程有序、反相畴以及原子偏离格点所产生的漫散射。立方体中的各点是周期盒子的波矢，以盒子所含立方晶胞的倒易点阵单位表示。原子按其 X 射线形状因子、中子散射长度或为元素给定的权重加权，例如对一种有序的两类原子分别取 +1 和 −1；同一批原子的[全散射](total-scattering.md)则是对 q 的方向取平均。

一个等原子比的 NbMoTaW 晶体，由两种变体的 B2 畴组成（Mo、W 与 Nb、Ta 分占两个亚晶格），在 H = (1 0 0) 周围发生散射，B2 有序的超结构峰就在此处：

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

*左：过 H 的 (h k 0) 平面。右：H 周围各球壳上的平均强度，以及沿 ⟨100⟩ 和 ⟨111⟩（距这些方向 15° 以内）的强度。在 H 处强度为 N η²，η 为整个晶体的有序度，两种变体的畴使其相互抵消；在 H 周围，反相畴界把它展宽到约 a / d = 0.18 r.l.u. 的范围，其中 d = 18 Å 为畴的尺寸，即盒子体积除以 80 再开立方。原子随机移动后，在 H 附近的散射按 Debye–Waller 因子 exp(−|H|² σ²) = 0.963 减弱，其中 |H| = 2π/a，σ = 0.1 Å，在更远处则叠加上位移引起的散射。*

X 射线几乎看不到这种有序：Mo 和 W 比它们在元素周期表中的邻居 Nb 和 Ta 多一个电子，`DiffuseScattering(a, "xray", ...)` 得到约 1 个 Laue 单位，即 Mo 对 W、Nb 对 Ta 的散射（畴内它们是随机的），在 H 附近带有畴的一点痕迹。

## 粉末衍射图 { #powder-patterns }

以原点为中心的立方体包含盒子中半宽以内的全部波矢，Bragg 峰与其余部分都在其中：`powder()` 像粉末那样对方向取平均，得到 Bragg 峰之间各球壳上的平均强度和每一族 Bragg 峰的总和，`pattern()` 再把它转换为某一波长下的粉末衍射图，单位与[`PowderDiffraction`](powder-diffraction.md)相同。衍射图需要全强度，即用 `subtract_mean=False` 且不带 `laue` 计算；扣除平均权重后强度的球壳平均只反映短程有序。给 `partials=True` 时立方体保留每种元素的振幅，`weighted()` 给出另一种辐射的谱（全强度），而无需重新计算立方体。振幅为每种元素一个 complex128 立方体，在强度（每点 8 B）之外，占 16 B 乘以立方体点数乘以元素数：对下面的 217³ 个点和四种元素为 0.65 GB 和 0.08 GB。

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
# 和中子，由同样的偏谱得到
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

![原子移动后的 B2 畴的粉末衍射图](images/diffuse-powder.png)

*原子移动后的畴，Cu Kα1 X 射线：由谱得到的衍射图，以及对盒子中每个波矢求和的 `PowderDiffraction` 的衍射图。两者总和相差不超过 1e-5。在峰之间，`PowderDiffraction` 统计落入每个分箱的波矢，因而在平均值附近起伏；谱则取每个球壳的平均强度乘以该球壳平均包含的波矢数，即大晶体的衍射图。Bragg 峰是位于其精确角度处的高斯，峰之间的部分按 `PowderDiffraction` 的方式展宽。217³ 个点、四种元素：立方体在 4 个线程上需 6 s，内存至多 2.0 GB；谱需 0.8 s；每张衍射图几毫秒。*

`PowderDiffraction` 能对任意盒子给出同样的衍射图，且无需振幅；谱则可同时用于多种波长、辐射和晶格常数，并把衍射图中的漫散射部分与峰分开显示。B2 超结构峰 (100)（这里对 X 射线其族总和为 (110) 的 7e-7）淹没在畴的漫散射之下。

`powder(width=None)` 返回 `PowderProfile`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `h` | (bins,) float64 | 球壳中点，间距为 `width`（默认一个步长），从 0 到立方体半宽，单位 r.l.u. |
| `diffuse` | (bins,) float64 | 每个球壳中非 Bragg 峰的点的每原子平均强度，没有这类点的球壳为 NaN |
| `counts` | (bins,) int64 | 这些点的个数 |
| `families` | (F,) int64 | 每族 Bragg 峰的 h² + k² + l²（h、k、l 为整数），直到最后一个球壳的外缘 |
| `multiplicity` | (F,) int64 | 每族中 Bragg 峰的个数 |
| `bragg` | (F,) float64 | 每族各峰上每原子强度之和 |
| `cells`, `a` | (3,) int64, (3,) float64 | 盒子的晶胞数和晶格常数 |
| `radiation` | str or None | `"xray"`、`"neutron"`，或在为每种元素给定权重时为 `None` |
| `subtract_mean`, `laue` | bool | 强度是否扣除了平均权重、是否以 Laue 单位表示，与立方体计算时相同；由 `weighted` 得到时为 `False` |
| `partial_diffuse`, `partial_bragg` | dict or None | 由振幅得到的每对元素 `(s, t)`（按原子序数 `s` 不在 `t` 之后）偏强度的 `diffuse` 和 `bragg`；没有振幅时为 `None` |
| `weighted(radiation=None, *, weights=None, anomalous=None)` | `PowderProfile` | 由偏谱得到另一种辐射的谱（全强度），权重取每个球壳中点和每一族处的值 |
| `pattern(wavelength=1.5406, two_theta=(10, 90), bins=1600, *, lattice_constant=None, lorentz=True, polarization="unpolarized", broadening=None)` | `PowderDiffractionResult` | 全强度的粉末衍射图，带其 `diffuse` 和 `bragg` 两部分，单位与 `PowderDiffraction` 相同，[见下文](#definition) |

给了 `lattice_constant`（如实测值）时，`pattern` 由它得到角度，|q| = 2π |h| / a，否则由盒子的平均晶格常数得到；谱及其权重仍是盒子的。它的 `broadening` 是一个高斯的半高全宽（度）：每族 Bragg 峰在其精确角度处取这一高斯，峰之间的部分按 `PowderDiffraction` 的方式逐分箱展宽：两者描述同一台仪器。归一到某个峰、扣除参比等操作由用户自行完成。球壳和峰族采用同一个晶格常数，因此 `powder` 要求立方晶胞；`PowderDiffraction` 接受任意形状的盒子。

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `a` | float64 | | Å | 晶格常数（近似值）：沿每个轴，盒子容纳最接近其长度除以 `a` 的整数个立方晶胞 |
| `radiation` | str | `None` | | `"xray"`，取 \|q\| 处中性原子的形状因子；或 `"neutron"`，天然元素的相干散射长度；`None` 时每种元素按 `weights` 加权 |
| `weights` | dict of str to float64 | `None` | | 替换某些元素（没有辐射时为所有元素）由辐射给出的权重 |
| `center` | (3,) float64 | (0, 0, 0) | r.l.u. | 立方体中心的点；乘以各轴晶胞数后为整数 |
| `half_width` | float64 | 0.5 | r.l.u. | 立方体棱长的一半，沿各轴取整到整数个步长 |
| `subtract_mean` | bool | `True` | | 是否从每个原子的权重中扣除平均权重，[见下文](#definition) |
| `laue` | bool | `False` | | 强度是否以 Laue 单位表示（除以权重的方差） |
| `symmetrize` | str | `None` | | `"cubic"`，对立方体的 48 个旋转和反射取平均；盒子沿每个轴的晶胞数须相同。这些像同时含有 q 和 −q，因此平均后两者没有差别，而反常散射项会造成这种差别 |
| `tolerance` | float64 | 1e-6 | | 非均匀变换的相对容差，从 1e-14 到 0.1 |
| `anomalous` | str 到 float64 元组的 dict | `None` | electrons | 某些元素的反常散射项 f′ 和 f″，其 X 射线形状因子取为 f(q) + f′ + i f″；仅用于 X 射线，且用于没有给定权重的元素。[Henke, Gullikson and Davis (1993)](../reference/references.md#henke1993) 之类的表格按能量给出它们，其 f₁ 为 Z + f′ |
| `partials` | bool | `False` | | 结果是否保留每种元素的振幅，用于原子对的偏强度和 `PowderProfile.weighted`；不能与 `symmetrize` 同用 |

`compute(system, *, progress=None, cancel=None)` 接收[所有分析](index.md#parameters)都有的参数；体系需要 `element` 列，且盒子在 x、y、z 方向周期、棱沿这些方向（即立方轴）。

## 结果 { #results }

返回 `DiffuseScatteringResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `h`, `k`, `l` | (2m + 1,) float64 | 立方体各点沿每个轴的坐标（r.l.u.），m 为半宽所含的步数 |
| `intensity` | (len(h), len(k), len(l)) float64 | 每个点处每原子的强度，单位为权重单位的平方或 Laue 单位 |
| `center` | (3,) float64 | 中心（r.l.u.） |
| `cells` | (3,) int64 | 盒子沿 x、y、z 的立方晶胞数；各点间距为其倒数 |
| `a` | (3,) float64 | 沿每个轴的晶格常数，即盒子长度除以晶胞数（Å） |
| `method` | str | 原子位于格点上时为 `"fft"`，否则为 `"nufft"`，[见下文](#computation) |
| `radiation` | str or None | `"xray"`、`"neutron"`，或在为每种元素给定权重时为 `None` |
| `amplitudes` | dict of str to 3D complex128, or None | 给 `partials` 时，每个点处每种元素原子的 $e^{i\mathbf q\cdot\mathbf r_j}$ 之和除以 $\sqrt N$；否则为 `None` |
| `subtract_mean`, `laue` | bool | 强度计算时的设置 |
| `at(h, k, l)` | float64 | 立方体中某点的强度 |
| `section(axis, value)` | 2D float64 | 立方体中垂直于 `"h"`、`"k"` 或 `"l"` 且取给定值的平面，按另外两轴的顺序排列 |
| `radial(width=None)` | two (bins,) float64 | 中心周围球壳的中点（间距为 `width`，默认一个步长，从 0 到半宽）和每个球壳中的平均强度，空球壳为 NaN |
| `directional(directions, within=15.0, width=None)` | two (bins,) float64 | 同上，但只取与某个方向或其反方向夹角在 `within` 度以内的点 |
| `partial(s, t)` | 3D float64 | 元素 `s` 和 `t` 的偏强度，即它们振幅的 Re(A<sub>s</sub> A<sub>t</sub>\*)，[见下文](#definition) |
| `powder(width=None)` | `PowderProfile` | 以原点为中心的立方体的粉末平均，[见上文](#powder-patterns) |

## 错误 { #errors }

`a`、`half_width`、`tolerance` 或某个权重不是其范围内的有限数，`radiation` 或 `symmetrize` 未知，`center` 不是三个有限数，反常散射项不是两个有限数、不是 X 射线的或属于给定了权重的元素，以及 `partials` 与 `symmetrize` 同用时，`DiffuseScattering` 抛出 `InvalidParameter`。没有 `element` 列时 `compute` 抛出 `MissingProperty`；没有原子、某元素没有权重、盒子不周期或不沿 x、y、z 或容不下一个立方晶胞、中心不在盒子的网格上、各轴晶胞数不同时要求立方对称、权重全部相同时要求 Laue 单位，以及 X 射线超出其形状因子的 75.40 1/Å 范围时，抛出 `InvalidParameter`。结果的方法在以下情况抛出 `InvalidParameter`：点和平面不在立方体网格上、球壳宽于半宽、方向为零、没有振幅或元素不在体系中时调用 `partial`，以及对不以原点为中心的立方体或晶格常数之间相差超过其平均值 1e-3 的晶胞调用 `powder`（这种盒子用 `PowderDiffraction`）。没有偏谱，或权重不符合 `DiffuseScattering` 的要求时，`PowderProfile.weighted` 抛出 `InvalidParameter`；`pattern` 在以下情况抛出该异常：谱是扣除了平均权重或以 Laue 单位表示的强度（它需要用 `subtract_mean=False, laue=False` 计算的立方体），波长、分箱数、晶格常数或展宽不为正，2θ 范围超出 0 到 180 或不递增，偏振方式未知，以及角度超出谱的球壳范围。

## 定义 { #definition }

长度为 $L_x, L_y, L_z$ 的盒子沿每个轴容纳 $n_e = \mathrm{round}(L_e / a)$ 个立方晶胞，晶格常数为 $a_e = L_e / n_e$。其波矢为

$$
\mathbf q = 2\pi \left( \frac{h}{a_x}, \frac{k}{a_y}, \frac{l}{a_z} \right),
\qquad h n_x,\; k n_y,\; l n_z \text{ whole numbers},
$$

(h, k, l) 以倒易点阵单位（r.l.u.）表示，间距为晶胞数的倒数。记 $w_j(q)$ 为原子 $j$ 在 $q = |\mathbf q|$ 处的权重，它是 [Waasmaier and Kirfel (1995)](../reference/references.md#waasmaier1995) 的形状因子 $f(q)$、[Rauch and Waschkowski (2003)](../reference/references.md#rauch2003) 的散射长度 $b$ 或给定的权重；$x_a$ 为元素 $a$ 的比例，$\langle w \rangle = \sum_a x_a w_a$，则位于 $\mathbf r_j$ 的 $N$ 个原子的每原子强度为

$$
I(\mathbf q) = \frac{1}{N} \Big| \sum_{j=1}^{N} \big[ w_j(q) - \langle w \rangle(q) \big]\,
e^{i \mathbf q \cdot \mathbf r_j} \Big|^2
$$

这是给 `subtract_mean` 时的情形，不给时求和中只用 $w_j$。实权重在 $\mathbf q$ 和 $-\mathbf q$ 处的散射相同；带反常散射项时 $w = f(q) + f' + i f''$，没有对称中心的晶体在两处散射不同，指数的符号取晶体学的约定。给 `laue` 时以 Laue 单位表示，即除以 $\sigma^2(q) = \sum_a x_a \big|w_a(q) - \langle w \rangle(q)\big|^2$，使得格点上种类随机的原子平均散射为 1。对间距为 $a_e / 2$ 的网格上的原子（每个点上至多一个）和不依赖于 q 的权重，在给 `subtract_mean` 时，$I / \sigma^2$ 在网格的一个周期（h、k、l 各跨 2 的范围）上的平均值恰为 1，与原子的排列无关。

不扣除平均值时的求和是平均原子的求和与差异部分的求和之和，即 $\langle w \rangle S_0 + S_1$，其中 $S_0 = \sum_j e^{-i\mathbf q\cdot\mathbf r_j}$，$S_1 = \sum_j (w_j - \langle w \rangle) e^{-i\mathbf q\cdot\mathbf r_j}$：

$$
N I = \langle w \rangle^2 |S_0|^2 + |S_1|^2
+ 2 \langle w \rangle\, \mathrm{Re}\big(S_0^* S_1\big).
$$

第一项包含平均晶格的 Bragg 峰（因原子位移而减弱），以及峰周围由这些位移引起的 Huang 漫散射和热漫散射；第二项即化学有序，是各位置上原子之间差异的散射；第三项是依赖于原子种类的位移所产生的尺寸效应，它使漫散射峰不对称（[Warren, Averbach and Roberts 1951](../reference/references.md#warren1951)）。`subtract_mean=True` 只保留第二项，`False` 保留全部三项，与实验测量一致。在填满的晶格格点上，除 Bragg 峰外，$S_0$ 在盒子的每个波矢处都为零，两者在那里一致。

给 `symmetrize="cubic"` 时，每个点的强度是其在立方体 48 个旋转和反射下各个像的平均值，即 (h, k, l) 的带任意符号的全部排列：

$$
I_\text{sym}(\mathbf q) = \frac{1}{48} \sum_{g} I(g\,\mathbf q).
$$

中心的各个像（不计正负号）各计算一次，每种元素在 $\mathbf q$ 处的求和给出 $-\mathbf q$ 处的值：对 H = (1 0 0) 为三个立方体。

给 `partials` 时每种元素的振幅为 $A_s(\mathbf q) = \sum_{j \in s} e^{i\mathbf q\cdot\mathbf r_j} / \sqrt N$，偏强度为 $P_{st} = \mathrm{Re}(A_s A_t^*)$。不扣除平均值时，权重 $w_s$ 的强度为

$$
\frac{I(\mathbf q) + I(-\mathbf q)}{2} = \sum_{s,t} \mathrm{Re}(w_s w_t^*)\, P_{st}(\mathbf q),
$$

实权重时它就是 $I(\mathbf q)$ 本身。复权重会在 $I(\mathbf q)$ 中加上 $-\sum_{s,t} \mathrm{Im}(w_s w_t^*)\, \mathrm{Im}(A_s A_t^*)$，该项从 $\mathbf q$ 到 $-\mathbf q$ 变号，在粉末中抵消，因为其球壳和峰族同时包含两者。

`powder` 把以原点为中心的立方体中非 Bragg 峰的点（h、k、l 不全为整数）分入球壳 $i w \le |\mathbf h| < (i + 1) w$，把 Bragg 峰按相同的 $m = h^2 + k^2 + l^2 > 0$ 分族，其中 $\sqrt m$ 不超过最后一个球壳的外缘，该族中没有任何 h、k、l 超出此范围；`weighted` 按上式对偏谱求和，权重取各球壳中点的 $|\mathbf h|$ 处和 $\sqrt m$ 处的值，即 $q = 2\pi |\mathbf h| / a$ 处，a 为平均晶格常数。`pattern` 给每个 2θ 分箱（宽度 $\Delta$，中点 $2\theta$，$|\mathbf h| = 2a \sin\theta / \lambda$）赋以该处球壳的平均值 $\bar I$（在各球壳中点之间按 2θ 线性插值）乘以该分箱平均包含的盒子点数，

$$
I_\text{bin} = \bar I(|\mathbf h|)\, n_x n_y n_z\, 4\pi |\mathbf h|^2 \frac{d|\mathbf h|}{d(2\theta)}\, \Delta\, L(\theta) P(\theta),
$$

其中 $n_x n_y n_z$ 是每 r.l.u.³ 的点数；然后像 `PowderDiffraction` 那样与展宽高斯做卷积。每一族则以其总和 $I_m$ 乘以其角度处的 $L P$，放入所在分箱，或作为面积为 $I_m L P$ 的上述高斯；其中 $L = 1/(\sin^2\theta\cos\theta)$，$P = 1 + \cos^2 2\theta$，取法与 `PowderDiffraction` 相同：各分箱之和即 `PowderDiffraction` 的总和，差别只在每个球壳中的点数，大盒子会把它平均掉。`radial` 的球壳包含满足 $i w \le |\mathbf q - \mathbf q_c| < (i + 1) w$（r.l.u.，$\mathbf q_c$ 为中心）的点，$i$ 从 0 起，只要 $(i + 1) w$ 不超过立方体半宽；`directional` 只保留与 $\pm\mathbf d$（给定方向之一）夹角小于 `within` 的点。

## 计算方法 { #computation }

当原子距间距为 $a_e / 2$ 的网格在 $10^{-9}$ 个步长以内时（如 bcc、fcc 或简单立方晶体的格点上），求和即为该网格（$2n_x \times 2n_y \times 2n_z$ 个点）上权重的离散傅里叶变换，由 `numpy.fft` 完成：在舍入误差内精确，对盒子的任意波矢都成立。否则求和是原子分数坐标 $\mathbf s_j$ 的第一类非均匀快速傅里叶变换，在相对立方体中心 $\mathbf k_0 = (h n_x, k n_y, l n_z)$ 的偏移 $\mathbf m$ 处，$F(\mathbf m) = \sum_j c_j e^{-2\pi i \mathbf k_0\cdot\mathbf s_j}\, e^{-2\pi i \mathbf m\cdot\mathbf s_j}$，按 finufft 的算法计算（[Barnett, Magland and af Klinteberg 2019](../reference/references.md#barnett2019)）。每个强度乘以其相位后，用下面的核函数扩散到一个周期网格上，网格沿每个轴的点数至少是立方体的两倍

$$
\phi(z) = e^{\beta \left(\sqrt{1 - z^2} - 1\right)}, \qquad |z| \le 1,
$$

沿每个轴覆盖 $w = \max\big(2, \lceil \log_{10}(10 / \text{tolerance}) \rceil\big)$ 个点，$z$ 为距离除以这些点数的一半，$\beta = 2.30\, w$（w = 2、3、4 时分别为 2.20、2.26 和 2.38）。网格由 `numpy.fft` 做傅里叶变换，每个模式再沿每个轴除以核函数的变换（由 Gauss–Legendre 求积给出）。这样得到的振幅与精确求和之差约在 `tolerance` 以内（相对于最大值）。沿某轴超过 191 个点的立方体分块计算，每块沿每个轴至多 191 个点，各自围绕其中点做变换，使每块的网格至多占 0.9 GB。两种变换求的都是 $e^{-i\mathbf q\cdot\mathbf r_j}$ 的和，而定义中是 $e^{i\mathbf q\cdot\mathbf r_j}$；权重取共轭后，得到的是定义中各求和的共轭，其模的平方相同。把原子铺到网格上的步骤沿 x 方向按网格分片并行，先同时处理相间的各片，再处理其余各片，每片内原子顺序固定，因此任意线程数下结果相同。

X 射线按每个 $|\mathbf q|$ 处的形状因子给每种元素加权，因此其求和是每种元素一次变换，与 `partials` 相同；不依赖于 q 的权重（中子的或给定的）对整个体系只需一次变换。对四种元素的 980 万个原子，取 H 周围半宽 0.5 r.l.u.、171³ 个点的立方体并做立方对称化，在 10 个线程上：原子在格点上时 1.4 s，位置偏移时 3.4 s（三次变换），位置偏移的 X 射线 14 s，内存至多 3.3 GB。

!!! quote "请引用"
    非均匀变换引 [Barnett, Magland and af Klinteberg (2019)](../reference/references.md#barnett2019)，权重引 [Waasmaier and Kirfel (1995)](../reference/references.md#waasmaier1995) 或 [Rauch and Waschkowski (2003)](../reference/references.md#rauch2003)，并引所用的反常散射项表格，如 [Henke, Gullikson and Davis (1993)](../reference/references.md#henke1993)。

<!-- translated from 273779507918 -->
