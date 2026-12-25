# 3. 从数字到图表

有些分析给出每个原子一个值，如上一课那样。另一些描述整个体系，结果是可以直接绘图的普通 NumPy 数组。本课展示热效应在铜的径向分布函数中是什么样子。

## 晶体和被扰动的晶体 { #a-crystal-and-a-shaken-crystal }

有限温度下原子在平衡位置附近运动，随机位移可以粗略地模拟这一点。记住 `with_columns` 也能替换已有的列，位置列也一样：

```python
import numpy as np
from mdapy.build import build_crystal

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(12, 12, 12))
rng = np.random.default_rng(1)
shaken = crystal.with_columns(
    positions=crystal["positions"] + rng.normal(0, 0.15, (len(crystal), 3))
)
```

## 整个体系的结果 { #a-result-of-the-whole-system }

模式还是你熟悉的那样：先给参数，再 `compute`。这里没有要添加的列，因为所有原子只对应一条曲线：

```python
from mdapy.analysis import RadialDistributionFunction

analysis = RadialDistributionFunction(cutoff=8.0, bins=200)
cold = analysis.compute(crystal)
hot = analysis.compute(shaken)
print(cold.r.shape, cold.g.shape)
print(f"first peak at {hot.r[hot.g.argmax()]:.2f} Å")
```

```text
(200,) (200,)
first peak at 2.58 Å
```

第一个峰靠近 fcc 的最近邻距离 a/√2 = 2.556 Å。

## 绘图 { #a-figure }

`hot.r` 和 `hot.g` 是 NumPy 数组，因此任何绘图库都可以用。`mdapy.visualization.plot` 为期刊图表设置好 matplotlib，`plot.save` 写出文件：

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(hot.r, hot.g, label="shaken by 0.15 Å")
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("g(r)")
    ax.legend()
    plot.save(fig, "images/rdf", formats=("png",))
```

![被扰动铜晶体的径向分布函数](images/rdf.png)

*峰位于 fcc 格点间距处，并因位移而展宽。*

## 现成的绘图函数 { #the-ready-made-plots }

常见结果有专用的绘图函数，坐标轴标签已经设好。一张图可以有多个子图：

```python
from mdapy.identify import CommonNeighborAnalysis

structures = CommonNeighborAnalysis().compute(shaken)

with plot.style():
    fig, (left, right) = plot.figure("double", nrows=1, ncols=2)
    plot.rdf(hot, ax=left)
    plot.structure_counts(structures, ax=right)
    plot.panel_label(left, "a")
    plot.panel_label(right, "b")
    plot.save(fig, "images/panels", formats=("png",))
```

![径向分布函数和各结构的原子数](images/panels.png)

*a：被扰动晶体的 g(r)。b：按结构分类的原子数。*

## 原子的数值 { #values-of-the-atoms }

`Histogram` 给出某一列的分布。这里是每个原子偏离其格点的距离，由两个体系的数组计算得到：

```python
from mdapy.analysis import Histogram

moved = shaken.with_columns(
    moved=np.linalg.norm(shaken["positions"] - crystal["positions"], axis=1)
)
histogram = Histogram("moved", bins=40).compute(moved)

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(histogram.center, histogram.counts)
    ax.set_xlabel("Distance moved (Å)")
    ax.set_ylabel("Atoms")
    plot.save(fig, "images/moved", formats=("png",))
```

![原子移动的距离](images/moved.png)

*三维高斯步长的长度分布。*

## 动手试试 { #try-it }

1. 把晶体扰动 0.3 Å，在同一张图中画出两条曲线。第一个峰的高度有什么变化？
2. 用 `np.savetxt("rdf.txt", np.c_[hot.r, hot.g])` 把曲线保存为文本文件。

??? note "参考答案"

    ```python
    harder = crystal.with_columns(
        positions=crystal["positions"] + rng.normal(0, 0.3, (len(crystal), 3))
    )
    hotter = analysis.compute(harder)
    with plot.style():
        fig, ax = plot.figure("single")
        ax.plot(hot.r, hot.g, label="0.15 Å")
        ax.plot(hotter.r, hotter.g, label="0.3 Å")
        ax.legend()
        plot.save(fig, "images/two", formats=("png",))
    ```

    峰高降到大约一半，峰宽增加到约两倍：它的面积（即近邻数）保持不变。

下一课：[你自己的文件](your-files.md)。[用 MDAPY 绘制图表](../../examples/plotting.md)展示如何改变文字、线条的大小和颜色。另见[绘图](../../analysis/visualization/plots.md)、[径向分布函数](../../analysis/rdf.md)和[直方图](../../analysis/histogram.md)。

<!-- translated from 9bc8d7a0eda8 -->
