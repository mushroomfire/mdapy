# 用 MDAPY 绘制图表

`mdapy.visualization.plot` 把 MDAPY 的结果画成论文和报告用的图。它提供一套样式、与期刊栏宽相同的图幅、常见结果的绘图，并能保存为 PDF、SVG 和 PNG。本页用 `plot` 和它返回的坐标轴作图，并改变图的外观，从文字大小到线条颜色。这些都不需要导入 matplotlib。[绘图](../analysis/visualization/plots.md)一页介绍了每个函数。

## 数据 { #the-data }

图中画的是铜的径向分布函数。原子随机偏离格点，沿每个坐标轴位移的标准差为 0.05、0.10 和 0.15 Å，就像热振动造成的那样：

```python
import numpy as np
from mdapy.analysis import RadialDistributionFunction
from mdapy.build import build_crystal

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(10, 10, 10))
rng = np.random.default_rng(1)
shakes = (0.05, 0.10, 0.15)
rdfs = []
for shake in shakes:
    shaken = crystal.with_columns(
        positions=crystal["positions"] + rng.normal(0, shake, (len(crystal), 3))
    )
    rdfs.append(RadialDistributionFunction(cutoff=6.0, bins=240).compute(shaken))
```

## 第一张图 { #a-first-figure }

样式对 `with plot.style():` 内创建的每张图都有效。`plot.figure` 创建一张宽度为期刊单栏（88 mm）的图，并返回图和坐标轴。然后用坐标轴的方法绘制：

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    for shake, rdf in zip(shakes, rdfs):
        ax.plot(rdf.r, rdf.g, label=f"{shake:.2f} Å")
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("g(r)")
    ax.legend(title="shaken by")
    plot.save(fig, "images/plotting-first", formats=("png",))
```

![铜的径向分布函数，原子的随机位移有三种幅度](images/plotting-first.png)

*默认样式下的三条径向分布函数。文字为 7 磅，线宽为 1 磅，上边和右边没有边框线，颜色采用 Okabe 和 Ito 的配色，色盲读者也能区分。*

`plot.figure` 的宽度可以是 `"single"`（88 mm）、`"double"`（180 mm）或以 mm 为单位的数值。也可以给出以 mm 为单位的高度，默认为宽度的 3/4。每条线自动使用下一种颜色。

## 图的外观 { #the-look-of-a-figure }

`style` 的选项可以改变文字大小、线宽，以及线条依次使用的颜色。例如，幻灯片需要在更宽的图上使用更大的文字和更粗的线：

```python
with plot.style(font_size=12, line_width=2.0, colors=["#1b9e77", "#d95f02", "#7570b3"]):
    fig, ax = plot.figure(160, 90)
    for shake, rdf in zip(shakes, rdfs):
        ax.plot(rdf.r, rdf.g, label=f"{shake:.2f} Å")
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("g(r)")
    ax.legend(title="shaken by")
    plot.save(fig, "images/plotting-slide", formats=("png",))
```

![用于幻灯片的同一张图，文字更大、线更粗、颜色不同](images/plotting-slide.png)

*同样的数据画在 160 mm × 90 mm 的图上，文字为 12 磅，线宽为 2 磅，使用三种自选颜色。*

| 选项 | 默认值 | 改变什么 |
|---|---|---|
| `font_size` | 7 | 文字大小（磅）：标签和标题用此大小，刻度标签和图例用其 6/7 |
| `line_width` | 1 | 数据线的宽度（磅）；坐标轴保持细线 |
| `colors` | `plot.COLORS` | 线和点依次使用的颜色：一种颜色，如 `"black"`，或多种，可用名称（`"tab:red"`）、十六进制（`"#d95f02"`）或灰度（`"0.5"`） |
| `settings` | | 任何其他设置，用 matplotlib 中的名称 |

`plot.COLORS` 包含八种默认颜色，因此 `colors=plot.COLORS[3:]` 从第四种开始。

## 按名称设置其他内容 { #anything-else-by-its-name }

外观的其他每个部分在 matplotlib 中都有对应的设置，`settings` 按名称接受这些设置。下面的图四边都有朝内的刻度，并有网格和图例边框：

```python
with plot.style(
    settings={
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.grid": True,
        "grid.linewidth": 0.3,
        "legend.frameon": True,
    }
):
    fig, ax = plot.figure("single")
    for shake, rdf in zip(shakes, rdfs):
        ax.plot(rdf.r, rdf.g, label=f"{shake:.2f} Å")
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("g(r)")
    ax.legend(title="shaken by")
    plot.save(fig, "images/plotting-settings", formats=("png",))
```

![刻度朝内、带网格和图例边框的图](images/plotting-settings.png)

*同样的数据，使用这些设置。如果某个设置与 `style` 的其他选项冲突，以该设置为准。*

下面这些设置经常需要改变：

| 设置 | 示例 | 作用 |
|---|---|---|
| `font.family` | `"serif"` | 字体：`"sans-serif"`（默认，Arial 或 Helvetica）、`"serif"` |
| `xtick.direction`、`ytick.direction` | `"in"` | 刻度朝坐标轴内侧 |
| `xtick.top`、`ytick.right` | `True` | 上边和右边也画刻度 |
| `axes.spines.top`、`axes.spines.right` | `True` | 边框的上边线和右边线 |
| `axes.linewidth` | `0.8` | 边框线宽（磅） |
| `axes.grid` | `True` | 网格 |
| `lines.markersize` | `5` | 标记大小（磅） |
| `legend.frameon` | `True` | 图例边框 |
| `savefig.dpi` | `300` | 用 `fig.savefig` 保存图片的分辨率；`plot.save` 以每英寸 300 点写 PNG |

[matplotlib 文档](https://matplotlib.org/stable/users/explain/customizing.html)列出了全部设置。未知的名称或值会抛出 `InvalidParameter`，并附上 matplotlib 的错误信息。

## 让某一条线不同 { #one-line-differently }

样式作用于每条线。如果只改变一条线，就在绘制它的调用中给出选项。坐标轴的方法可以改变图的其余部分：

```python
fit = rdfs[2]
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(fit.r, fit.g, color="0.6", linewidth=2.5, label="0.15 Å")
    ax.plot(rdfs[0].r, rdfs[0].g, linestyle="--", label="0.05 Å")
    peaks = [3.615 / np.sqrt(2), 3.615, 3.615 * np.sqrt(1.5)]
    for d in peaks:
        ax.axvline(d, color="black", linewidth=0.5, linestyle=":")
    ax.annotate("a/√2", (peaks[0], 9.5), xytext=(4, 0), textcoords="offset points")
    ax.set_xlim(2.0, 5.0)
    ax.set_ylim(0, 11)
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("g(r)")
    ax.legend(loc="upper right")
    plot.save(fig, "images/plotting-lines", formats=("png",))
```

![一条灰色粗线、另一条虚线，并标出各壳层距离](images/plotting-lines.png)

*其中两条函数，一条画成灰色粗线，一条画成虚线。点状线标出 fcc 的前三个近邻壳层，位于 a/√2、a 和 a√(3/2)。*

| 要改变 | 调用 |
|---|---|
| 一条线的颜色、宽度、线型、标记 | `ax.plot(x, y, color="0.6", linewidth=2.5, linestyle="--", marker="o")` |
| 点 | `ax.scatter(x, y, s=10)` |
| 坐标轴范围 | `ax.set_xlim(2, 5)`、`ax.set_ylim(0, 11)` |
| 对数坐标轴 | `ax.set_yscale("log")` |
| 标签和标题 | `ax.set_xlabel("r (Å)")`、`ax.set_title("Copper")` |
| 图例的位置和列数 | `ax.legend(loc="upper right", ncols=2)` |
| 横贯的线 | `ax.axhline(1.0)`、`ax.axvline(2.556)` |
| 注释 | `ax.annotate("a/√2", (2.556, 9.5))`、`ax.text(x, y, "text")` |
| 带状区域 | `ax.fill_between(x, low, high, alpha=0.3)` |
| 刻度位置 | `ax.set_xticks([2, 3, 4, 5])` |

## 多个子图 { #several-panels }

`plot.figure` 用 `nrows` 和 `ncols` 创建多个子图，MDAPY 的绘图函数可以画在其中任意一个上。这张图有三个子图：CuNi 合金的偏径向分布函数，共近邻分析在有随机位移的铜中找到的结构，以及纳米颗粒中每个原子的近邻数随它到中心距离的变化。

```python
from mdapy.analysis import CoordinationNumber
from mdapy.build import random_alloy
from mdapy.identify import CommonNeighborAnalysis


def shake(system, amount):
    moved = system["positions"] + rng.normal(0, amount, (len(system), 3))
    return system.with_columns(positions=moved)


alloy = random_alloy(
    build_crystal("fcc", 3.6, repeat=(6, 6, 6)), {"Cu": 1, "Ni": 1}, seed=1
)
partial = RadialDistributionFunction(cutoff=6.0, bins=120).compute(shake(alloy, 0.1))
structures = CommonNeighborAnalysis().compute(shaken)
center = crystal.box.matrix.sum(axis=0) / 2
distance = np.linalg.norm(crystal["positions"] - center, axis=1)
particle = shake(crystal.filter(distance < 14), 0.1)
particle = particle.with_columns(
    **CoordinationNumber(cutoff=3.0).compute(particle).columns(),
    distance=np.linalg.norm(particle["positions"] - center, axis=1),
)

with plot.style():
    fig, (left, middle, right) = plot.figure("double", 55, nrows=1, ncols=3)
    plot.rdf(partial, ax=left, partial=True)
    plot.structure_counts(structures, ax=middle)
    plot.scatter(particle, "distance", "coordination", ax=right)
    right.set_xlabel("distance from the center (Å)")
    for ax, label in zip((left, middle, right), "abc"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/plotting-panels", formats=("png",))
```

![三个子图：偏径向分布函数、结构计数和配位数随距离的变化](images/plotting-panels.png)

*a：CuNi 的偏径向分布函数。b：位移为 0.15 Å 的铜中的结构。大多数原子（83 %）仍被识别为 fcc，其余原子的周围环境畸变过大。c：纳米颗粒中的配位数。内部原子有 12 个近邻，表面原子的近邻较少。*

在 `plot.figure` 中使用 `sharex=True` 或 `sharey=True`，各子图就共用一个坐标轴。`plot.panel_label` 在子图的左上方写一个粗体字母。MDAPY 的每个绘图函数都会设置标签并返回坐标轴，因此可以像其他图那样再叠加自己的线。

## 保存 { #saving }

`plot.save(fig, "figure")` 写出 `figure.pdf`、`figure.svg` 和 `figure.png`。PDF 和 SVG 中的文字仍是文字，可以在 Illustrator 或 Inkscape 中编辑，字体按期刊的要求以 TrueType 嵌入。PNG 为每英寸 300 点。用 `formats` 可以只写出三种中的几种，用 `fig.savefig("figure.tiff", dpi=600)` 可以写出任何其他格式。

样式只在 `with plot.style():` 内有效，因此创建、修改和保存图都要在其中完成。在 notebook 中，图在 `with` 块结束时显示。

## 另见 { #see-also }

- [绘图](../analysis/visualization/plots.md)。
- [径向分布函数](../analysis/rdf.md)、[配位数](../analysis/coordination.md)和[共近邻分析](../analysis/cna.md)。
- [晶体](../structures/build/crystals.md)和[随机合金](../structures/build/alloys.md)。

返回[示例](index.md)。

<!-- translated from a2878b6c5525 -->
