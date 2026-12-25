# 铜和钛的弹性各向异性

弹性常数包含了晶体对小载荷如何响应的全部信息，但 6 × 6 矩阵不易读懂。本页把铜和钛的弹性常数转化为能回答常见问题的数值和图：晶体沿某一方向有多硬，它的多晶表现如何，位错感受到的是哪种剪切，以及拉伸是否会使它在某处变宽。函数本身及其定义见[弹性常数](../properties/elastic-constants.md)，绘图见[绘图](../analysis/visualization/plots.md)。

!!! note "请引用模型和数据"

    16 种金属及其合金的 MIRAP 模型是用 [mirap](https://github.com/mushroomfire/mirap) 在 [Song et al. (2024)](../reference/references.md#song2024) 的数据上训练的。使用时请按 [mirap 的 README](https://github.com/mushroomfire/mirap#citation) 的要求引用该论文和 MIRAP。

<!-- files: high-throughput -->

从 [MIRAP_models](https://github.com/mushroomfire/MIRAP_models) 的 releases 下载模型 [`mirap-m-unep16.txt.xz`](high-throughput/mirap-m-unep16.txt.xz) 到工作目录；[多进程筛选合金](high-throughput.md)使用同一数据训练的更快的模型。

## 铜的弹性常数 { #the-constants-of-copper }

在零应力下弛豫立方晶体，然后计算其弹性常数：

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import MIRAP
from mdapy.properties.elastic import elastic_constants
from mdapy.simulation import minimize

mirap = MIRAP("mirap-m-unep16.txt.xz")


def relaxed(structure, a, element, repeat, **options):
    crystal = build_crystal(structure, a, elements=element, repeat=repeat, **options)
    return minimize(crystal, mirap, cell="full", max_stress=1e-6).system


crystal = relaxed("fcc", 3.63, "Cu", (3, 3, 3))
copper = elastic_constants(crystal, mirap)
print(f"a = {crystal.box.matrix[0, 0] / 3:.3f} Å")
print(np.round(copper.constants, 1))
c = copper.constants
print(f"Zener ratio {2 * c[3, 3] / (c[0, 0] - c[0, 1]):.2f}")
print(f"universal anisotropy {copper.universal_anisotropy():.2f}")
```

```text
a = 3.634 Å
[[173.3 120.6 120.6   0.    0.   -0. ]
 [120.6 173.3 120.6   0.    0.   -0. ]
 [120.6 120.6 173.3   0.    0.    0. ]
 [  0.    0.   -0.   79.4  -0.    0. ]
 [  0.   -0.    0.    0.   79.4  -0. ]
 [  0.   -0.   -0.    0.    0.   79.4]]
Zener ratio 3.02
universal anisotropy 1.62
```

立方晶体有三个独立的弹性常数 $C_{11}$、$C_{12}$ 和 $C_{44}$，即上面矩阵按 Voigt 顺序（xx, yy, zz, yz, xz, xy）排列的元素。各向同性时其 Zener 比 $2C_{44}/(C_{11} - C_{12})$ 为 1；铜的值大于 3，远离各向同性。通用各向异性指数对任何晶体衡量同一件事：各向同性时为零，这里为 1.62。

## 多晶 { #a-polycrystal }

晶粒取向各异的多晶是各向同性的：用一个体积模量和一个剪切模量即可描述，并由它们得到杨氏模量和 Poisson 比。它的模量介于 Voigt 界（每个晶粒应变相同）和 Reuss 界（应力相同）之间；两者的平均即 Hill 平均，是常用的估计：

```python
for average in ("voigt", "reuss", "hill"):
    print(
        f"{average:5s}  K {copper.bulk_modulus(average):5.1f} GPa"
        f"  G {copper.shear_modulus(average):4.1f} GPa"
        f"  E {copper.young_modulus(average=average):5.1f} GPa"
        f"  nu {copper.poisson_ratio(average=average):.3f}"
    )
```

```text
voigt  K 138.2 GPa  G 58.2 GPa  E 153.0 GPa  nu 0.315
reuss  K 138.2 GPa  G 44.0 GPa  E 119.2 GPa  nu 0.356
hill   K 138.2 GPa  G 51.1 GPa  E 136.4 GPa  nu 0.335
```

体积模量没有差别：立方晶体在压力下各方向收缩相同。剪切模量在两个界之间相差近三分之一，因为铜的各向异性体现在剪切上。

## 硬方向与软方向 { #stiff-and-soft-directions }

单晶的杨氏模量取决于受拉的方向：

```python
for direction in ([1, 0, 0], [1, 1, 0], [1, 1, 1]):
    print(direction, f"{copper.young_modulus(direction):.1f} GPa")
```

```text
[1, 0, 0] 74.3 GPa
[1, 1, 0] 140.5 GPa
[1, 1, 1] 199.9 GPa
```

铜沿 ⟨111⟩ 的刚度几乎是沿 ⟨100⟩ 的三倍，而多晶的 136 GPa 介于两者之间。沿各个方向的模量构成一个曲面，绘于[弹性常数](../properties/elastic-constants.md#along-directions)；三个平面上的截面更容易读：

```python
from mdapy.visualization import plot

with plot.style():
    fig, axes = plot.figure("double", nrows=1, ncols=3)
    for ax, normal, name in zip(axes, [(0, 0, 1), (1, 1, 0), (1, 1, 1)], "abc"):
        plot.elastic_section(copper, normal=normal, ax=ax)
        ax.set_title(f"({' '.join(map(str, normal))}) plane")
        plot.panel_label(ax, name)
    fig.savefig("images/elastic-young-sections.png", dpi=200)
```

![铜在 (001)、(110) 和 (111) 面内的杨氏模量](images/elastic-young-sections.png)

*铜沿三个平面内各方向的杨氏模量，距中心的距离等于其数值。a：立方体面，沿立方轴最软。b：(110) 面，经过 ⟨100⟩、⟨110⟩ 和最硬的 ⟨111⟩。c：(111) 面，其中各方向相同，任何立方晶体都是如此。*

## 滑移面上的剪切 { #shear-on-the-slip-planes }

剪切模量需要两个方向：被剪切平面的法线和剪切方向。铜中的位错在 {111} 面上沿 ⟨110⟩ 滑移：

```python
slip = copper.shear_modulus(normal=[1, 1, 1], direction=[1, -1, 0])
cube = copper.shear_modulus(normal=[0, 0, 1], direction=[1, 0, 0])
soft = copper.shear_modulus(normal=[1, 1, 0], direction=[1, -1, 0])
print(f"{{111}}<110> {slip:.1f}  {{100}}<010> {cube:.1f}  {{110}}<1-10> {soft:.1f} GPa")
```

```text
{111}<110> 33.9  {100}<010> 79.4  {110}<1-10> 26.3 GPa
```

立方体面的剪切模量是 $C_{44}$，{110} 面沿 ⟨1-10⟩ 的是 $(C_{11} - C_{12})/2$，滑移系为 33.9 GPa，比多晶的 51.1 GPa 软得多。在 (111) 面上，模量沿任何剪切方向相同。对每个法向 $\mathbf n$，剪切模量随剪切方向在最小值和最大值之间变化；`elastic_surface` 绘出其中任一个：

```python
with plot.style():
    fig, (left, right) = plot.figure(
        "double", nrows=1, ncols=2, subplot_kw={"projection": "3d"}
    )
    plot.elastic_surface(copper, "shear_modulus", ax=left, extreme="min")
    plot.elastic_surface(copper, "shear_modulus", ax=right, extreme="max")
    plot.panel_label(left, "a")
    plot.panel_label(right, "b")
    fig.savefig("images/elastic-shear.png", dpi=200)
```

![铜的最小和最大剪切模量](images/elastic-shear.png)

*铜在垂直于各方向的平面上的剪切模量：a 为各剪切方向中的最小值，b 为最大值。垂直于 ⟨100⟩ 时两者都是 $C_{44}$；垂直于 ⟨111⟩ 时两者相等，因为各方向剪切相同。*

## 使铜变宽的拉伸 { #a-stretch-that-makes-copper-wider }

Poisson 比也需要两个方向：拉伸方向和与之垂直的收缩方向。沿 [110] 拉伸时，铜沿 [001] 强烈变窄，沿 [1-10] 却变宽：

```python
print(f"{copper.poisson_ratio([1, 1, 0], [0, 0, 1]):.3f}")
print(f"{copper.poisson_ratio([1, 1, 0], [1, -1, 0]):.3f}")
print(f"{copper.poisson_ratio([1, 0, 0], [0, 1, 0]):.3f}")
```

```text
0.776
-0.115
0.410
```

立方金属中沿某些方向出现负 Poisson 比很常见（[Baughman et al. (1998)](../reference/references.md#baughman1998)）。沿立方轴拉伸时，铜在每个垂直方向上都按 0.410 变窄。对立方体面内的各拉伸方向作图，最小的比值在 ⟨110⟩ 附近变为负值，该处曲线为虚线：

```python
with plot.style():
    fig, ax = plot.figure()
    plot.elastic_section(copper, "poisson_ratio", ax=ax, extreme="max", label="largest")
    plot.elastic_section(
        copper, "poisson_ratio", ax=ax, extreme="min", label="smallest"
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    fig.savefig("images/elastic-poisson.png", dpi=200)
```

![铜在立方体面内拉伸时的最大和最小 Poisson 比](images/elastic-poisson.png)

*对 (001) 面内的每个拉伸方向，在所有垂直方向上的最大和最小 Poisson 比，距中心的距离等于其大小；负值处为虚线。*

## 钛 { #titanium }

六方钛有五个独立常数。在 `build_crystal` 生成的盒子中，它的 c 轴沿 z：

```python
crystal = relaxed("hcp", 2.94, "Ti", (4, 4, 3), c=4.65)
titanium = elastic_constants(crystal, mirap)
print(np.round(titanium.constants, 1))
print(np.round(titanium.young_modulus([[1, 0, 0], [0, 1, 0], [0, 0, 1]]), 1))
print(np.round(titanium.linear_compressibility([[1, 0, 0], [0, 0, 1]]), 5))
```

```text
[[170.9  85.3  69.7   0.    0.    0. ]
 [ 85.3 170.9  69.7   0.    0.    0. ]
 [ 69.7  69.7 198.7   0.    0.    0. ]
 [ -0.    0.    0.   53.8   0.   -0. ]
 [  0.   -0.   -0.   -0.   53.8   0. ]
 [  0.    0.   -0.    0.    0.   42.8]]
[121.2 121.2 160.8]
[0.00313 0.00283]
```

$C_{66}$ 等于 $(C_{11} - C_{12})/2$，基面内各方向相同：沿 x 和 y 以及两者之间任何方向，杨氏模量都是 121.2 GPa。沿 c 轴为 160.8 GPa，且在压力下晶体沿 c 轴的收缩比垂直于 c 轴少约 10 %。过 c 轴的平面同时显示两者：

```python
with plot.style():
    fig, (left, right) = plot.figure("double", nrows=1, ncols=2)
    plot.elastic_section(titanium, normal=(0, -1, 0), ax=left)
    plot.elastic_section(titanium, "linear_compressibility", (0, -1, 0), ax=right)
    plot.panel_label(left, "a")
    plot.panel_label(right, "b")
    fig.savefig("images/elastic-titanium.png", dpi=200)
```

![过 c 轴的平面内钛的杨氏模量和线压缩率](images/elastic-titanium.png)

*钛沿 x-z 平面内各方向（c 轴向上）：a 为杨氏模量，b 为线压缩率。*

## 另一组坐标轴下的晶体 { #a-crystal-in-other-axes }

弹性常数以及传给这些函数的每个方向，都以盒子的坐标轴为参照。以 [1-10]、[11-2] 和 [111] 沿 x、y 和 z 构建铜，它的弹性常数会改变，因为这是旋转后晶体的常数，但任何物理量都不变：

```python
turned = elastic_constants(
    relaxed(
        "fcc", 3.63, "Cu", (2, 1, 1), orientation=[(1, -1, 0), (1, 1, -2), (1, 1, 1)]
    ),
    mirap,
)
print(np.round(turned.constants, 1))
print(f"{turned.young_modulus([0, 0, 1]):.1f} GPa along z")
print(f"universal anisotropy {turned.universal_anisotropy():.2f}")
```

```text
[[226.4 102.9  85.3 -25.   -0.    0. ]
 [102.9 226.4  85.3  25.    0.   -0. ]
 [ 85.3  85.3 244.1   0.   -0.    0. ]
 [-25.   25.   -0.   44.    0.   -0. ]
 [ -0.   -0.   -0.    0.   44.  -25. ]
 [  0.    0.    0.   -0.  -25.   61.7]]
199.9 GPa along z
universal anisotropy 1.62
```

现在 z 沿 [111]，杨氏模量就是上面 ⟨111⟩ 的值；各向异性指数属于晶体而不属于坐标轴，保持不变。

## 另见 { #see-also }

- [弹性常数](../properties/elastic-constants.md)。
- [MIRAP](../simulation/potentials/mirap.md) 和[能量最小化](../simulation/minimize.md)。
- [绘图](../analysis/visualization/plots.md)。

下一篇：[固态氩的晶格动力学](argon.md)。

<!-- translated from 97cb5a260e65 -->
