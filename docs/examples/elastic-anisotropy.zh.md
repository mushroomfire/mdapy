# 铜和钛的弹性各向异性

弹性常数完整地描述了晶体对小载荷的响应，但 6 × 6 矩阵不易读懂。本页把铜和钛的弹性常数转化为数值和图，回答四个常见的问题：

- 晶体沿给定方向的刚度有多大？
- 它的多晶刚度有多大？
- 位错感受到的是哪个剪切模量？
- 拉伸时，晶体会在某个方向上变宽吗？

函数及其定义见[弹性常数](../properties/elastic-constants.md)，图的绘制见[绘图](../analysis/visualization/plots.md)。

!!! note "请引用模型和数据"

    16 种金属及其合金的 MIRAP 模型是用 [mirap](https://github.com/mushroomfire/mirap) 在 [Song 等 (2024)](../reference/references.md#song2024) 的数据上训练的。使用这些模型时，请按 [mirap 的 README](https://github.com/mushroomfire/mirap#citation) 的要求，引用该论文和 MIRAP。

<!-- files: high-throughput -->

把模型 [`mirap-m-unep16.txt.xz`](high-throughput/mirap-m-unep16.txt.xz) 下载到工作目录。它来自 [MIRAP_models](https://github.com/mushroomfire/MIRAP_models) 的 releases。[多进程筛选合金](high-throughput.md)使用在同一数据上训练的更快的模型。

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

矩阵的行和列按 Voigt 顺序（xx、yy、zz、yz、xz、xy）排列。立方晶体有三个独立的弹性常数 $C_{11}$、$C_{12}$ 和 $C_{44}$。有两个数衡量它的各向异性。对各向同性的晶体，Zener 比 $2C_{44}/(C_{11} - C_{12})$ 为 1。铜的 Zener 比大于 3，因此铜远非各向同性。通用各向异性指数对任何晶体都有定义，对各向同性的晶体为零。铜的这个指数为 1.62。

## 多晶 { #a-polycrystal }

晶粒取向各异的多晶是各向同性的。它由一个体积模量和一个剪切模量描述，杨氏模量和泊松比由这两者得到。这些模量介于两个界限之间。Voigt 界假设每个晶粒的应变相同，Reuss 界假设应力相同。通常取两者的平均作为估计，即 Hill 平均：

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

体积模量的两个界限相等，因为立方晶体在压力下沿各方向的收缩相同。剪切模量的两个界限相差近三分之一，因为铜的剪切是各向异性的。

## 刚度大与刚度小的方向 { #stiff-and-soft-directions }

单晶的杨氏模量取决于拉伸的方向：

```python
for direction in ([1, 0, 0], [1, 1, 0], [1, 1, 1]):
    print(direction, f"{copper.young_modulus(direction):.1f} GPa")
```

```text
[1, 0, 0] 74.3 GPa
[1, 1, 0] 140.5 GPa
[1, 1, 1] 199.9 GPa
```

铜沿 ⟨111⟩ 的刚度几乎是沿 ⟨100⟩ 的三倍，多晶的 136 GPa 介于两者之间。沿所有方向的模量构成一个曲面，绘于[弹性常数](../properties/elastic-constants.md#along-directions)。这个曲面在三个平面上的截面更容易读：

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

*铜沿三个平面内各方向的杨氏模量。曲线到中心的距离是该方向的模量。a：(001) 面，沿立方轴的模量最小。b：(110) 面，包含 ⟨100⟩、⟨110⟩ 和刚度最大的方向 ⟨111⟩。c：(111) 面，模量在各方向相同，所有立方晶体都是如此。*

## 滑移面上的剪切 { #shear-on-the-slip-planes }

剪切模量取决于两个方向：受剪切平面的法线和剪切的方向。铜中的位错在 {111} 面上沿 ⟨110⟩ 滑移：

```python
slip = copper.shear_modulus(normal=[1, 1, 1], direction=[1, -1, 0])
cube = copper.shear_modulus(normal=[0, 0, 1], direction=[1, 0, 0])
soft = copper.shear_modulus(normal=[1, 1, 0], direction=[1, -1, 0])
print(f"{{111}}<110> {slip:.1f}  {{100}}<010> {cube:.1f}  {{110}}<1-10> {soft:.1f} GPa")
```

```text
{111}<110> 33.9  {100}<010> 79.4  {110}<1-10> 26.3 GPa
```

立方体面上的剪切模量是 $C_{44}$，{110} 面上沿 ⟨1-10⟩ 的剪切模量是 $(C_{11} - C_{12})/2$。滑移系的模量为 33.9 GPa，远小于多晶的 51.1 GPa。在 (111) 面上，沿每个剪切方向的模量都相同。

在其他大多数平面上，剪切模量随剪切方向在最小值与最大值之间变化。`elastic_surface` 对平面的每个法线 $\mathbf n$ 绘制其中任意一个：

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

*铜在垂直于各方向的平面上的剪切模量。a：所有剪切方向中的最小值。b：最大值。对垂直于 ⟨100⟩ 的平面，两者都是 $C_{44}$。对垂直于 ⟨111⟩ 的平面，两者也相等，因为模量在每个剪切方向上都相同。*

## 使铜变宽的拉伸 { #a-stretch-that-makes-copper-wider }

泊松比也取决于两个方向：拉伸的方向，以及与之垂直的收缩方向。沿 [110] 拉伸时，铜沿 [001] 强烈收缩，沿 [1-10] 则膨胀：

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

泊松比在某个方向上为负，在立方金属中很常见（[Baughman 等 (1998)](../reference/references.md#baughman1998)）。沿立方轴拉伸铜时，与之垂直的每个方向上的泊松比都是 0.410。下图给出沿立方体面内所有方向拉伸时的最大和最小泊松比。最小泊松比在 ⟨110⟩ 附近为负，那里的曲线为虚线：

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

![铜在立方体面内拉伸时的最大和最小泊松比](images/elastic-poisson.png)

*对 (001) 面内的每个拉伸方向，铜在所有垂直方向中的最大和最小泊松比。曲线到中心的距离是泊松比的大小。泊松比为负时曲线为虚线。*

## 钛 { #titanium }

六方钛有五个独立的弹性常数。在 `build_crystal` 生成的盒子中，它的 c 轴沿 z：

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

$C_{66}$ 等于 $(C_{11} - C_{12})/2$，基面内的所有方向都等价。沿 x、沿 y 以及两者之间的任何方向，杨氏模量都是 121.2 GPa。沿 c 轴为 160.8 GPa。在压力下，晶体沿 c 的收缩比垂直于 c 的收缩少约 10 %。包含 c 轴的平面同时显示这两者：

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

*钛沿 x-z 平面内各方向的性质，c 轴向上。a：杨氏模量。b：线压缩率。*

## 另一组坐标轴下的晶体 { #a-crystal-in-other-axes }

弹性常数，以及传给这些函数的每个方向，都以盒子的坐标轴为准。下面的代码构建 [1-10]、[11-2] 和 [111] 分别沿 x、y 和 z 的铜。由于晶体转动了，它的弹性常数矩阵改变，但物理性质不变：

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

现在 z 轴沿 [111]，沿它的杨氏模量就是上面 ⟨111⟩ 的值。各向异性指数也不变，因为它是晶体的性质，与坐标轴无关。

## 另见 { #see-also }

- [弹性常数](../properties/elastic-constants.md)。
- [MIRAP](../simulation/potentials/mirap.md) 和[能量最小化](../simulation/minimize.md)。
- [绘图](../analysis/visualization/plots.md)。

下一篇：[固态氩的晶格动力学](argon.md)。

<!-- translated from 9f2cab89ba9c -->
