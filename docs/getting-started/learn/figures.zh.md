# 3. 从数据到图表

上一课的分析给每个原子一个值。另一些分析描述整个体系，例如给出一条曲线。本课计算这样一条曲线，即铜的径向分布函数，所用的晶体中，原子像受热那样偏离原位，然后把它画出来。

## 晶体和扰动后的晶体 { #a-crystal-and-a-shaken-crystal }

在热的晶体中，原子在格点周围运动。随机位移可以粗略地表示这种情形。`with_columns` 可以像替换其他列那样替换位置：

```python
import numpy as np
from mdapy.build import build_crystal

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(12, 12, 12))
rng = np.random.default_rng(1)
shaken = crystal.with_columns(
    positions=crystal["positions"] + rng.normal(0, 0.15, (len(crystal), 3))
)
```

## 整个体系的结果 { #a-result-for-the-whole-system }

步骤与以前相同：先给出参数，然后 `compute`。这次没有要添加的列，因为结果是所有原子共同的一条曲线。`r` 是距离，`g` 是函数值：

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

第一个峰接近 fcc 中最近邻的距离 a/√2 = 2.556 Å。

## 一张图 { #a-figure }

`hot.r` 和 `hot.g` 是 NumPy 数组，所以可以用任何绘图库画出它们。`mdapy.visualization.plot` 把 matplotlib 设置成适合期刊插图的样子。`plot.figure("single")` 创建一张期刊单栏宽的图，`plot.save` 保存它：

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

![扰动后的铜的径向分布函数](images/rdf.png)

*扰动后的晶体的径向分布函数。峰位于 fcc 格点之间的距离处，位移使它们变宽。*

## 现成的绘图函数 { #ready-made-plots }

常见的结果各有一个函数，可以画出带坐标轴标签的图。一张图也可以有几个子图：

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

*a：扰动后的晶体的径向分布函数。b：其中每种结构的原子数。*

## 一列的分布 { #the-distribution-of-a-column }

`Histogram` 统计某一列的值落在每个区间中的原子有多少。下面的例子由两个体系的位置算出每个原子移动了多远，并画出它的分布：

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

*原子数对移动距离的曲线。这是三维随机位移的长度分布，位移的各分量服从高斯分布。*

## 动手试试 { #try-it }

1. 把晶体扰动 0.3 Å，并把两条曲线画在一张图中。第一个峰的高度怎样变化？
2. 用 `np.savetxt("rdf.txt", np.c_[hot.r, hot.g])` 把曲线保存到文本文件。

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

    第一个峰的高度降到大约一半，峰变宽，并与第二个峰连在一起。峰中的近邻数保持不变。

下一课：[你自己的文件](your-files.md)。[用 MDAPY 绘制图表](../../examples/plotting.md)说明怎样修改文字的大小、线条和颜色。另见[绘图](../../analysis/visualization/plots.md)、[径向分布函数](../../analysis/rdf.md)和[直方图](../../analysis/histogram.md)。

<!-- translated from adeafdea35da -->
