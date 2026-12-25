# 用 MDAPY 绘制图表

`mdapy.visualization.plot` 把 MDAPY 的结果变成论文和报告用的图：一套样式、期刊栏宽的图幅、常见结果的绘图，以及保存为 PDF、SVG 和 PNG。本页用 `plot` 及它返回的坐标轴作图，并改变外观（从文字大小到线条颜色），全程不导入 matplotlib。全部函数见[绘图](../analysis/visualization/plots.md)。

## 数据 { #the-data }

铜的径向分布函数，原子偏离格点 0.05、0.10 和 0.15 Å（如同热运动所致）：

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

`plot.style()` 在作图期间保持样式，`plot.figure` 给出宽度为期刊单栏（88 mm）的图及其坐标轴，坐标轴的方法在图上绘制：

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

![原子位移三种幅度的铜的径向分布函数](images/plotting-first.png)

*期刊样式：7 磅文字、1 磅线宽、无上边框和右边框线，颜色采用色盲读者也能区分的 Okabe 与 Ito 配色。*

`plot.figure` 接受 `"single"`（88 mm）、`"double"`（180 mm）或以 mm 为单位的宽度，以及以 mm 为单位的高度（默认为宽度的 3/4）。每条线自动取下一种颜色。

## 图的外观 { #the-look-of-a-figure }

`style` 的选项可以改变文字大小、线宽以及线条依次使用的颜色。做幻灯片时，在更宽的图上用更大的文字和更粗的线：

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

*160 mm × 90 mm 的图，文字 12 磅，线宽 2 磅，三种自定义颜色。*

| 选项 | 默认值 | 改变什么 |
|---|---|---|
| `font_size` | 7 | 文字大小（磅）：标签和标题用此大小，刻度标签和图例用其 6/7 |
| `line_width` | 1 | 数据线的宽度（磅）；坐标轴保持细线 |
| `colors` | `plot.COLORS` | 线和点依次使用的颜色：一种颜色，如 `"black"`，或多种，可用名称（`"tab:red"`）、十六进制（`"#d95f02"`）或灰度（`"0.5"`） |
| `settings` | | 任何其他设置，用 matplotlib 中的名称 |

`plot.COLORS` 包含默认的八种颜色，因此 `colors=plot.COLORS[3:]` 从第四种开始。

## 按名称设置其他内容 { #anything-else-by-its-name }

外观的其他每个部分在 matplotlib 中都有对应设置，`settings` 按名称接受它们。例如四边刻度朝内、网格以及图例边框：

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

*`settings` 的优先级高于 `style` 的其他选项。*

常改的设置：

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

[matplotlib 的清单](https://matplotlib.org/stable/users/explain/customizing.html)列出了全部设置；未知的名称或值会抛出 `InvalidParameter`，并附 matplotlib 的错误信息。

## 让某一条线不同 { #one-line-differently }

样式作用于每条线；单次调用的选项只作用于一条线。坐标轴的方法用来设置图的其余部分：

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

*fcc 的前三个壳层，位于 a/√2、a 和 a√(3/2)。*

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

`plot.figure` 用 `nrows` 和 `ncols` 给出多个子图，MDAPY 的绘图函数可以画在其中任意一个上：这里依次是 CuNi 合金的偏径向分布函数、位移后的铜按共近邻分析得到的结构，以及纳米颗粒中原子的近邻数随到中心距离的变化。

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

*a：CuNi 的偏分布函数。b：位移后的铜除位移最大的原子外均为 fcc。c：纳米颗粒内部有 12 个近邻，表面处较少。*

`plot.figure` 中的 `sharex=True` 或 `sharey=True` 使各子图共用一个坐标轴，`plot.panel_label` 在每个子图左上方加一个粗体字母。MDAPY 的每个绘图函数都设置好标签并返回坐标轴，因此可以像其他图一样再叠加自己的线。

## 保存 { #saving }

`plot.save(fig, "figure")` 写出 `figure.pdf`、`figure.svg` 和 `figure.png`：PDF 和 SVG 把文字保留为文字（可用 Illustrator 或 Inkscape 修改），字体按期刊要求以 TrueType 嵌入；PNG 为每英寸 300 点。`formats` 从中选择几种，`fig.savefig("figure.tiff", dpi=600)` 可写任何其他格式。

在 notebook 中，图在其 `with plot.style():` 结束时显示，因为样式只在其内部有效：作图、修改和保存都在 `with` 内完成。

## 另见 { #see-also }

- [绘图](../analysis/visualization/plots.md)。
- [径向分布函数](../analysis/rdf.md)、[配位数](../analysis/coordination.md)和[共近邻分析](../analysis/cna.md)。
- [晶体](../structures/build/crystals.md)和[随机合金](../structures/build/alloys.md)。

返回[示例](index.md)。

<!-- translated from 23c6cb74bd21 -->
