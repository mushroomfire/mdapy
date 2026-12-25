---
hide:
  - toc
---

# 分析

这一部分回答关于结构和轨迹的问题，无论它们来自哪里：MDAPY 自带的运行、LAMMPS 的 dump、VASP 的输出，或 MDAPY 能读取的任何其他文件。一种分析可能给出每个原子的一个值，如其晶体结构或应变，也可能给出整个体系的一个值，如径向分布函数。

**从这里开始：**教程第 [2 课：向原子提问](../getting-started/learn/analyses.md)，然后看[共近邻分析](cna.md)和[径向分布函数](rdf.md)。所有分析的[用法都相同](#how-an-analysis-is-used)。

<div class="grid cards overview" markdown>

-   [![铜多晶：fcc 晶粒为蓝色，以及单独显示的晶界原子](images/cna.png)](#structure-identification)

    **[结构识别](#structure-identification)**

    每个原子周围是哪种晶体？晶粒、孪晶和层错在哪里？

-   [![fcc 原子、bcc 原子以及随机堆积原子的 Voronoi 胞](images/voronoi.png)](#neighbors-and-their-shapes)

    **[近邻及其几何形状](#neighbors-and-their-shapes)**

    距离多远、数目多少、夹角多大？它们构成怎样的胞和环？

-   [![有序合金两种变体的畴，红色和蓝色](images/sublattice-order.png)](#order-and-disorder)

    **[有序与无序](#order-and-disorder)**

    固体还是液体？合金是否有序，有序延伸多远？

-   [![晶体沿两个轴的电子衍射，以及液体的电子衍射](images/electron-diffraction.png)](#scattering-and-diffraction)

    **[散射与衍射](#scattering-and-diffraction)**

    X 射线、中子或电子会看到什么？

-   [![不全位错与其层错，以及一个层错四面体](images/dislocations.png)](#defects-and-deformation)

    **[缺陷与变形](#defects-and-deformation)**

    位错和空位在哪里？每个原子应变多大？

-   [![按所属团簇着色的粒子](images/clusters.png)](#clusters-surfaces-and-molecules)

    **[团簇、表面与分子](#clusters-surfaces-and-molecules)**

    哪些原子属于一体？表面在哪里，体系中有哪些分子？

-   [![铝的动态结构因子，沿声子谱带明亮](images/dynamic-structure-factor.png)](#dynamics)

    **[动力学](#dynamics)**

    原子如何扩散和振动，固体何时熔化？

-   [![周期盒子中原子的运动路径](images/trajectory-lines.png)](#trajectories-and-statistics)

    **[轨迹与统计](#trajectories-and-statistics)**

    各帧上的平均和序列、沿盒子的分布曲线、直方图。

-   [![钛酸锶中钛周围的氧八面体](visualization/images/polyhedra.png)](#pictures-figures-and-fits)

    **[图像、图表与拟合](#pictures-figures-and-fits)**

    光线追踪的图片和视频、绘图、样条、拟合曲线。

</div>

## 结构识别 { #structure-identification }

<div class="features" markdown>

- **[共近邻分析](cna.md)** fcc、hcp、bcc 或二十面体：金属的默认选择。
- **[多面体模板匹配](ptm.md)** 九种结构，并给出每个原子的取向、应变和化学有序。
- **[Ackland–Jones 分析](ackland-jones.md)** 根据键角判断 fcc、hcp、bcc 或二十面体。
- **[中心对称参数](csp.md)** 每个原子的近邻偏离成对对称的程度：完美 fcc 和 bcc 中为零。
- **[共近邻参数](cnp.md)** 完美 fcc、bcc 和金刚石中为零，缺陷和表面处大；适用于任意结构。
- **[金刚石结构](diamond.md)** 硅、锗和碳中的立方或六方金刚石。
- **[CHILL+](chill-plus.md)** 六方或立方冰、笼形水合物、它们的界面，或液态水。
- **[面缺陷](planar-faults.md)** fcc 中的层错和共格孪晶界，及其面积。
- **[晶粒分割](grain-segmentation.md)** 多晶的晶粒、尺寸和取向。
- **[空间群](space-group.md)** 晶体的空间群及其对称操作。

</div>

??? note "该用哪种结构分析"

    | 分析 | 能区分 | 同时给出 | 适用场合 |
    |---|---|---|---|
    | [CNA](cna.md) | fcc、hcp、bcc、二十面体、other | | 金属：默认选择，也是最快的 |
    | [PTM](ptm.md) | fcc、hcp、bcc、二十面体、简单立方、立方和六方金刚石、石墨烯 | 每个原子的取向、弹性应变和化学有序 | 晶粒、受应变的晶体、有序合金 |
    | [Ackland–Jones](ackland-jones.md) | fcc、hcp、bcc、二十面体、other | | 近邻过于分散、CNA 难以处理的晶体 |
    | [中心对称](csp.md) | 不分类型：每个原子一个数 | | fcc 和 bcc 中的位错芯、层错和表面 |
    | [共近邻参数](cnp.md) | 不分类型：每个原子一个数 | | 任意结构中的缺陷 |
    | [金刚石结构](diamond.md) | 立方和六方金刚石及其近邻 | | 硅、锗、碳 |
    | [CHILL+](chill-plus.md) | 六方和立方冰、笼形水合物、界面、液体 | | 水 |

## 近邻及其几何形状 { #neighbors-and-their-shapes }

<div class="features" markdown>

- **[径向分布函数](rdf.md)** g(r)，总的和每对元素的。
- **[配位数](coordination.md)** 截断半径内每个原子的近邻，总数和按元素分的数目。
- **[键角分布](bond-angles.md)** 化学键之间的夹角，按每种元素三元组。
- **[键长分布](bond-lengths.md)** 拓扑中化学键的长度，按每对元素。
- **[Voronoi 分析](voronoi.md)** 每个原子的胞：体积、各个面和指数。
- **[团簇连接](voronoi-connections.md)** 玻璃中的二十面体或其他团簇如何连接：共顶点、共边、共面，或相互穿插。
- **[环统计](rings.md)** 网络中的环，例如二氧化硅、碳或冰。

</div>

## 有序与无序 { #order-and-disorder }

<div class="features" markdown>

- **[Steinhardt 参数](steinhardt.md)** 键取向有序，以及区分类固体原子和类液体原子。
- **[熵指纹](entropy.md)** 每个原子周围的有序程度，无需参考结构。
- **[空间关联函数](spatial-correlation.md)** 某处的性质与一定距离处的性质如何相关。
- **[键取向关联](bond-orientational-correlation.md)** 晶体有序能延伸多远。
- **[Warren–Cowley 参数](warren-cowley.md)** 合金的化学短程有序。
- **[亚晶格有序](sublattice-order.md)** bcc 晶体的长程 B2 有序。

</div>

## 散射与衍射 { #scattering-and-diffraction }

<div class="features" markdown>

- **[结构因子](structure-factor.md)** S(q)，总的和每对元素的。
- **[全散射](total-scattering.md)** X 射线或中子实验给出的 S(q) 和 G(r)。
- **[漫散射](diffuse-scattering.md)** Bragg 峰之间和周围的强度。
- **[粉末衍射](powder-diffraction.md)** X 射线或中子粉末衍射谱。
- **[电子衍射](electron-diffraction.md)** 沿晶带轴的选区衍射花样。

</div>

## 缺陷与变形 { #defects-and-deformation }

<div class="features" markdown>

- **[位错分析](dislocations.md)** 位错线、它们的 Burgers 矢量和结点。
- **[位错芯](dislocation-cores.md)** 位错芯的微分位移、Nye 张量和错排量（disregistry）。
- **[Wigner–Seitz 分析](wigner-seitz.md)** 相对参考晶格的空位和间隙原子。
- **[原子位移](displacement.md)** 每个原子相对参考构型移动了多远。
- **[原子应变](atomic-strain.md)** 每个原子相对参考构型的剪应变和体应变。
- **[弹性应变](elastic-strain.md)** 每个原子处晶格的应变，无需参考构型。

</div>

## 团簇、表面与分子 { #clusters-surfaces-and-molecules }

<div class="features" markdown>

- **[团簇分析](clusters.md)** 由化学键连接的原子组。
- **[表面网格](surface-mesh.md)** 固体的表面、体积和孔隙。
- **[等值面与体素](isosurface.md)** 网格上的场穿过某一数值处的曲面。
- **[化学物种](species.md)** 体系中的分子及其化学式。

</div>

## 动力学 { #dynamics }

<div class="features" markdown>

- **[均方位移](msd.md)** 原子漫游多远，以及扩散系数。
- **[自 Van Hove 函数](van-hove.md)** 所有原子是否运动方式一致，还是一些跳跃、另一些停留。
- **[Lindemann 指数](lindemann.md)** 团簇和纳米颗粒的熔化判据。
- **[原子振动](atomic-vibrations.md)** 每个原子在其位置附近振动的幅度。
- **[速度自相关](velocity-autocorrelation.md)** 振动态密度和扩散。
- **[动态结构因子](dynamic-structure-factor.md)** 中子和 X 射线所测量的量：某温度下的声子、液体和玻璃中的声波与弛豫。
- **[自旋结构因子](spin-structure-factor.md)** 运动磁矩的自旋波。
- **[原子温度](temperature.md)** 每个原子周围有多热。
- **[质心漂移](drift.md)** 扣除整个体系的漂移。

</div>

## 轨迹与统计 { #trajectories-and-statistics }

<div class="features" markdown>

- **[时间平均](time-average.md)** 任意量在各帧上的平均。
- **[时间序列](time-series.md)** 每帧一个数。
- **[帧间差值](frame-difference.md)** 每个原子的某个值相对参考帧的变化。
- **[冻结值](freeze.md)** 把某一帧的值带到其他帧。
- **[轨迹平滑](smooth-trajectory.md)** 平均掉振动，保留缓慢运动。
- **[轨迹线](trajectory-lines.md)** 每个原子的运动路径，用于绘制。
- **[空间分箱](spatial-binning.md)** 沿盒子的分布曲线，以及平面上的分布图。
- **[直方图](histogram.md)** 原子的数值如何分布。
- **[归约](reduce.md)** 一列的均值、总和、极值或其他单个数。

</div>

## 图像、图表与拟合 { #pictures-figures-and-fits }

<div class="features" markdown>

- **[渲染](visualization/rendering.md)** 原子、化学键、表面和位错的光线追踪图片。
- **[原子着色](visualization/colors.md)** 按某列的数值、按类型，或给选定原子单一颜色。
- **[配位多面体](visualization/polyhedra.md)** 选定原子周围的八面体和四面体。
- **[视频](visualization/movies.md)** 用 FFmpeg 把图片写成视频。
- **[绘图](visualization/plots.md)** 按期刊印刷样式绘制 MDAPY 结果的图。
- **[插值](fitting/interpolation.md)** 过直线或网格上数值的样条。
- **[曲线拟合](fitting/curve-fitting.md)** 用最小二乘法拟合多项式、曲面和任意函数。
- **[状态方程](fitting/equation-of-state.md)** 由若干体积下的能量得到体积、能量和体模量。

</div>

## 分析的用法 { #how-an-analysis-is-used }

MDAPY 中所有分析的用法都一样：以所计算内容命名的类接收参数，它的 `compute` 方法接收原子体系并返回结果。

```python
import mdapy as mp
from mdapy.analysis import RadialDistributionFunction
from mdapy.build import build_crystal
from mdapy.identify import CommonNeighborAnalysis

system = build_crystal("fcc", 3.6, elements="Cu", repeat=(4, 4, 4))

result = CommonNeighborAnalysis().compute(system)
result.counts()  # {'other': 0, 'fcc': 256, ...}
system = system.with_columns(result)  # 添加列 cna_structure

nl = mp.NeighborList.build(system, 6.0)  # 一次搜索供多个分析使用
rdf = RadialDistributionFunction(cutoff=6.0).compute(system, neighbors=nl)
```

结构识别位于 `mdapy.identify`；其余所有分析（包括空间群）位于 `mdapy.analysis`。

### 参数 { #parameters }

分析的构造函数接收参数并检查它们，因此错误的值在任何计算开始前就会报错。`compute` 接收：

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `system` | `System` | | 原子，带有分析所需的列，如 `element` 或 `velocities` |
| `neighbors` | `NeighborList` | `None` | 该体系的一个近邻列表，用它代替新的搜索，适用于接受近邻列表的分析 |
| `progress`、`cancel` | | `None` | 进度报告和取消，见[并行](../structures/parallelism.md#progress-and-cancellation) |

轨迹分析（如均方位移和 Lindemann 指数）接收的是原子体系序列 `frames`，而不是 `system`。Voronoi 分析和团簇连接不接收近邻列表：它们按每个胞的需要向外搜索。

以 `neighbors` 传入的近邻列表必须与体系匹配：即用该体系构建的列表，或用盒子和原子位置都相同的任意体系构建的列表。基于截断半径内近邻的分析，需要列表的截断半径不小于该分析的截断半径。基于每个原子 k 个最近邻的分析，接受最近邻列表，或每个原子至少有 k 个近邻的截断半径列表。结果与分析自身搜索得到的一致：对最近邻完全一致，对截断半径仅在数值求和顺序上有差别。

不给 `neighbors` 时，大多数基于截断半径的分析在搜索的同时逐个统计每个原子的近邻而不保存配对，这使大体系的内存占用很小。当多个分析需要相同的近邻时，请传入列表。

### 结果 { #results }

结果是数组只读的不可变对象；它们都派生自 `mdapy.core.Result`。

| 方法 | 返回值 |
|---|---|
| `columns()` | 按列名给出的逐原子数值；对整个体系的结果（如径向分布函数）为空 |

`system.with_columns(result)` 把这些列添加到体系中，例如用于写入文件。

结构识别返回 `StructureResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `structure` | (N,) int8 | 每个原子的类型，是 `names` 中的索引；其列以方法命名，如 `cna_structure` |
| `names` | tuple of str | 每种类型的名称，小写，如 `"fcc"`；类型 0 总是 `"other"` |
| `colors` | tuple of (3,) float64 | 每种类型的默认颜色，取值 0 到 1 |
| `counts()` | dict of str to int64 | 按名称给出的每种类型的原子数 |

### 错误 { #errors }

构造函数对无效参数抛出 [`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter)。对于上述不匹配的近邻列表，`compute` 抛出 `InvalidParameter`；当体系缺少分析所需的列时抛出 [`MissingProperty`](../reference/api/utilities.md#mdapy.errors.MissingProperty)；被取消时抛出 [`Cancelled`](../reference/api/utilities.md#mdapy.errors.Cancelled)。

<!-- translated from 472a9355110c -->
