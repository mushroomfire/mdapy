---
hide:
  - toc
---

# 分析

分析用来回答关于结构或轨迹的问题。原子从哪里来都可以：MDAPY 的模拟、LAMMPS 的 dump、VASP 的输出，或者 MDAPY 能读取的其他任何文件。有些分析为每个原子算出一个值，例如晶体结构或应变。另一些分析为整个体系算出一个结果，例如径向分布函数。

**从这里开始：** 教程的第 [2 课：向原子提问](../getting-started/learn/analyses.md)介绍了分析功能。接着可以看[共近邻分析](cna.md)和[径向分布函数](rdf.md)。几乎所有分析的[用法都一样](#how-an-analysis-is-used)。

<div class="grid cards overview" markdown>

-   [![铜多晶：蓝色的 fcc 晶粒，以及单独画出的晶界原子](images/cna.png)](#structure-identification)

    **[结构识别](#structure-identification)**

    每个原子周围是哪种晶体结构？晶粒、孪晶和层错在哪里？

-   [![fcc 原子、bcc 原子和随机堆积的原子的 Voronoi 胞](images/voronoi.png)](#neighbors-and-their-shapes)

    **[近邻及其几何形状](#neighbors-and-their-shapes)**

    一个原子有多少个近邻，相距多远，夹角多大？它们构成怎样的胞和环？

-   [![有序合金两种变体的畴，分别为红色和蓝色](images/sublattice-order.png)](#order-and-disorder)

    **[有序与无序](#order-and-disorder)**

    是固体还是液体？合金是否有序，有序能延伸多远？

-   [![晶体沿两个轴的电子衍射，以及液体的电子衍射](images/electron-diffraction.png)](#scattering-and-diffraction)

    **[散射与衍射](#scattering-and-diffraction)**

    用 X 射线、中子或电子会看到什么？

-   [![不全位错和它们旁边的层错，以及一个层错四面体](images/dislocations.png)](#defects-and-deformation)

    **[缺陷与变形](#defects-and-deformation)**

    位错和空位在哪里？每个原子的应变有多大？

-   [![按所属团簇着色的粒子](images/clusters.png)](#clusters-surfaces-and-molecules)

    **[团簇、表面与分子](#clusters-surfaces-and-molecules)**

    哪些原子连在一起？表面在哪里，体系中有哪些分子？

-   [![铝的动态结构因子，在声子谱带处发亮](images/dynamic-structure-factor.png)](#dynamics)

    **[动力学](#dynamics)**

    原子怎样扩散和振动，固体什么时候熔化？

-   [![周期盒子中原子的运动路径](images/trajectory-lines.png)](#trajectories-and-statistics)

    **[轨迹与统计](#trajectories-and-statistics)**

    对各帧求平均，跟踪一个量随时间的变化，绘制沿盒子的分布曲线和直方图。

-   [![钛酸锶，以及钛周围的氧八面体](visualization/images/polyhedra.png)](#pictures-figures-and-fits)

    **[图像、图表与拟合](#pictures-figures-and-fits)**

    渲染图片和视频，绘制结果，插值，拟合曲线。

</div>

## 结构识别 { #structure-identification }

<div class="features" markdown>

- **[共近邻分析](cna.md)** 区分 fcc、hcp、bcc 和二十面体原子，是金属的默认选择。
- **[多面体模板匹配](ptm.md)** 识别八种结构，还计算每个原子的取向、弹性变形和化学有序。
- **[Ackland–Jones 分析](ackland-jones.md)** 根据键角区分 fcc、hcp、bcc 和二十面体原子。
- **[中心对称参数](csp.md)** 衡量每个原子的近邻偏离两两相对的程度，在完美的 fcc 和 bcc 中为零。
- **[共近邻参数](cnp.md)** 在缺陷和表面处很大，因此能显示它们。它在完美的 fcc、bcc 和金刚石中为零，对任何结构都有定义。
- **[金刚石结构](diamond.md)** 在硅、锗和碳中区分立方金刚石和六方金刚石。
- **[CHILL+](chill-plus.md)** 把六方冰、立方冰、笼形水合物和它们的界面与液态水区分开。
- **[面缺陷](planar-faults.md)** 找出 fcc 晶体中的层错和共格孪晶界，并计算面积。
- **[晶粒分割](grain-segmentation.md)** 找出多晶的晶粒，以及它们的大小和取向。
- **[空间群](space-group.md)** 求出晶体的空间群和对称操作。

</div>

??? note "该用哪种结构分析"

    | 分析 | 能区分 | 同时给出 | 适合用来 |
    |---|---|---|---|
    | [CNA](cna.md) | fcc、hcp、bcc、二十面体、other | | 分析金属；它是默认选择，在前三种中最快 |
    | [PTM](ptm.md) | fcc、hcp、bcc、二十面体、简单立方、立方和六方金刚石、石墨烯 | 每个原子的取向、弹性应变和化学有序 | 分析晶粒、有应变的晶体、有序合金 |
    | [Ackland–Jones](ackland-jones.md) | fcc、hcp、bcc、二十面体、other | | 与用过它的工作比较 |
    | [中心对称](csp.md) | 不分类型，每个原子一个数 | | 显示 fcc 和 bcc 中的位错芯、层错和表面 |
    | [共近邻参数](cnp.md) | 不分类型，每个原子一个数 | | 显示任何结构中的缺陷 |
    | [金刚石结构](diamond.md) | 立方金刚石、六方金刚石以及它们的近邻 | | 分析硅、锗、碳 |
    | [CHILL+](chill-plus.md) | 六方冰和立方冰、笼形水合物、界面、液体 | | 分析水 |

## 近邻及其几何形状 { #neighbors-and-their-shapes }

<div class="features" markdown>

- **[径向分布函数](rdf.md)** 计算 g(r)，包括总的和每对元素的。
- **[配位数](coordination.md)** 统计每个原子在截断半径内的近邻，包括总数和每种元素的数目。
- **[键角分布](bond-angles.md)** 按三个元素的组合统计键与键之间的夹角。
- **[键长分布](bond-lengths.md)** 按元素对统计拓扑中各个键的长度。
- **[Voronoi 分析](voronoi.md)** 构建每个原子的 Voronoi 胞，计算它的体积、面和指数。
- **[团簇连接](voronoi-connections.md)** 给出玻璃中的二十面体或其他团簇怎样连接：共顶点、共边、共面，或者互相穿插。
- **[环统计](rings.md)** 统计网络中的环，例如二氧化硅、碳或冰。

</div>

## 有序与无序 { #order-and-disorder }

<div class="features" markdown>

- **[Steinhardt 参数](steinhardt.md)** 衡量键取向有序，并区分类固体原子和类液体原子。
- **[熵指纹](entropy.md)** 不用参考结构，衡量每个原子周围的有序程度。
- **[空间关联函数](spatial-correlation.md)** 给出一处的性质与相隔一定距离处的性质有什么关系。
- **[键取向关联](bond-orientational-correlation.md)** 给出晶体的有序能延伸多远。
- **[Warren–Cowley 参数](warren-cowley.md)** 衡量合金的化学短程有序。
- **[亚晶格有序](sublattice-order.md)** 衡量 bcc 晶体的 B2 长程有序。

</div>

## 散射与衍射 { #scattering-and-diffraction }

<div class="features" markdown>

- **[结构因子](structure-factor.md)** 计算 S(q)，包括总的和每对元素的。
- **[全散射](total-scattering.md)** 计算 X 射线或中子实验测得的 S(q) 和 G(r)。
- **[漫散射](diffuse-scattering.md)** 计算 Bragg 峰之间和峰周围的强度。
- **[粉末衍射](powder-diffraction.md)** 计算 X 射线或中子的粉末衍射图。
- **[X 射线探测器图像](xray-detector.md)** 计算平板探测器在 X 射线束中记录的图像：Laue 斑点、粉末环和层错产生的条纹。
- **[EXAFS](exafs.md)** 计算 X 射线吸收边以上的精细结构，它反映某一种元素周围的近邻。
- **[电子衍射](electron-diffraction.md)** 计算沿某个晶带轴的选区衍射花样。
- **[透射电子显微术](electron-microscopy.md)** 计算高分辨像，以及包含多次散射的衍射花样。
- **[扫描透射电子显微术](scanning-microscopy.md)** 计算聚焦探针扫描得到的 HAADF、ABF 和相位像，以及 4D-STEM 数据。
- **[衍射衬度](diffraction-contrast.md)** 计算位错、位错环和层错的明场像、暗场像和弱束像，样品可以有数百万个原子。
- **[原子探针层析](atom-probe.md)** 让针尖的原子逐个蒸发，计算它们在探测器上的击中点，并由模拟或实测的击中点重构样品。

</div>

## 缺陷与变形 { #defects-and-deformation }

<div class="features" markdown>

- **[位错分析](dislocations.md)** 找出位错线、它们的 Burgers 矢量和结点。
- **[位错芯](dislocation-cores.md)** 计算位错芯的微分位移、Nye 张量和错排量。
- **[Wigner–Seitz 分析](wigner-seitz.md)** 与参考晶格比较，找出空位和间隙原子。
- **[原子跳跃](jumps.md)** 在轨迹中追踪每个原子从一个格点到另一个格点，计算跳跃速率和关联因子。
- **[原子位移](displacement.md)** 计算每个原子离开参考构型多远。
- **[原子应变](atomic-strain.md)** 计算每个原子相对参考构型的剪应变和体应变。
- **[弹性应变](elastic-strain.md)** 不用参考构型，计算每个原子处晶格的应变。

</div>

## 团簇、表面与分子 { #clusters-surfaces-and-molecules }

<div class="features" markdown>

- **[团簇分析](clusters.md)** 找出由键连在一起的原子组。
- **[表面网格](surface-mesh.md)** 构建固体的表面，测量它的体积和孔隙。
- **[等值面与体素](isosurface.md)** 找出网格上的场等于某个值的曲面。
- **[化学物种](species.md)** 找出体系中的分子和它们的化学式。

</div>

## 动力学 { #dynamics }

<div class="features" markdown>

- **[均方位移](msd.md)** 给出原子随时间移动多远，并得到扩散系数。
- **[自 Van Hove 函数](van-hove.md)** 可以看出是所有原子的运动都一样，还是一部分原子跳跃，其余的留在原处。
- **[Lindemann 指数](lindemann.md)** 判断团簇或纳米颗粒是否已经熔化。
- **[原子振动](atomic-vibrations.md)** 计算每个原子在平均位置附近的振动幅度。
- **[速度自相关](velocity-autocorrelation.md)** 给出振动态密度和扩散系数。
- **[动态结构因子](dynamic-structure-factor.md)** 计算中子和 X 射线测量的量：一定温度下的声子，以及液体和玻璃中的声波与弛豫。
- **[自旋结构因子](spin-structure-factor.md)** 给出磁矩运动时形成的自旋波。
- **[原子温度](temperature.md)** 计算每个原子周围的温度。
- **[质心漂移](drift.md)** 去掉整个体系的漂移。

</div>

## 轨迹与统计 { #trajectories-and-statistics }

<div class="features" markdown>

- **[时间平均](time-average.md)** 计算任意量对各帧的平均值。
- **[时间序列](time-series.md)** 从每一帧收集一个数。
- **[帧间差值](frame-difference.md)** 计算每个原子的某个值相对参考帧变化了多少。
- **[冻结值](freeze.md)** 把某一帧的值带到其他帧。
- **[平滑轨迹](smooth-trajectory.md)** 平均掉振动，保留缓慢的运动。
- **[轨迹线](trajectory-lines.md)** 跟踪每个原子的路径，可以直接绘制。
- **[空间分箱](spatial-binning.md)** 计算沿盒子的分布曲线和平面上的分布图。
- **[直方图](histogram.md)** 给出原子的数值怎样分布。
- **[归约](reduce.md)** 把一列变成一个数，例如平均值、总和或最大值。

</div>

## 图像、图表与拟合 { #pictures-figures-and-fits }

<div class="features" markdown>

- **[渲染](visualization/rendering.md)** 用光线追踪画出原子、键、表面和位错。
- **[原子着色](visualization/colors.md)** 按某一列的值或按类型给原子着色，或者给选定的原子指定一种颜色。
- **[配位多面体](visualization/polyhedra.md)** 画出选定原子周围的八面体和四面体。
- **[视频](visualization/movies.md)** 用 FFmpeg 把一系列图片写成视频。
- **[振动与磁结构](visualization/vibrations-and-moments.md)** 用图片和视频展示原子在声子中怎样运动，以及磁矩怎样排列。
- **[绘图](visualization/plots.md)** 按期刊的样式绘制结果。
- **[插值](fitting/interpolation.md)** 用样条穿过直线或网格上的值。
- **[曲线拟合](fitting/curve-fitting.md)** 用最小二乘法拟合多项式、曲面和其他任意函数。
- **[状态方程](fitting/equation-of-state.md)** 根据几个体积下的能量，计算平衡体积、能量和体积模量。

</div>

## 分析的用法 { #how-an-analysis-is-used }

MDAPY 的分析几乎都是类，按计算的内容命名。创建时给出参数，然后对一个体系调用 `compute` 方法，它返回结果：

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

结构识别在 `mdapy.identify` 中。其他所有分析，包括空间群，都在 `mdapy.analysis` 中。其中有几个是可以直接调用的函数，例如 `isosurface` 和 `reduce`。

### 参数 { #parameters }

分析的参数在构造函数中给出，构造函数会马上检查它们。因此，如果有错误的值，在计算开始之前就会报错。

大多数分析的 `compute` 都有这些参数：

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `system` | `System` | | 原子，要有分析需要的列，例如 `element` 或 `velocities` |
| `neighbors` | `NeighborList` | `None` | 这个体系的近邻列表，给出后不再重新搜索 |
| `progress`、`cancel` | | `None` | 报告进度和取消计算，见[并行](../structures/parallelism.md#progress-and-cancellation) |

除了 `system`，这些参数都只能用关键字给出。不是每个分析都接受全部参数。例如 Voronoi 分析没有 `neighbors`，因为它对每个胞按需要的范围搜索；很快就能算完的分析没有 `progress` 和 `cancel`。轨迹的分析，例如均方位移和 Lindemann 指数，接收的不是 `system`，而是由多个体系组成的序列 `frames`。每个分析的页面都写明了它的参数。

**什么时候传入近邻列表。** 如果几个分析需要相同的近邻，就传入近邻列表，这样 MDAPY 只搜索一次。不传入时，大多数基于截断半径的分析在搜索的同时统计每个原子的近邻，不保存原子对。这样，体系很大时占用的内存也很小。

**什么样的列表可以用。** 列表必须属于这个体系：它是用这个体系构建的，或者是用盒子和原子位置都相同的另一个体系构建的。它包含的近邻也必须足够：

- 分析截断半径内的近邻时，列表的截断半径不能小于分析的截断半径。
- 分析 k 个最近邻时，列表中每个原子至少要有 k 个近邻。最近邻列表和按截断半径构建的列表都可以。

得到的结果和分析自己搜索时相同。对于最近邻，两者完全相等。对于截断半径，两者只差舍入误差，因为求和的顺序可能不同。

### 结果 { #results }

结果是不可变的对象：它的属性不能改变，数组是只读的。所有结果都派生自 `mdapy.core.Result`，有一个共同的方法：

| 方法 | 返回值 |
|---|---|
| `columns()` | 每个原子的值，按列名给出；如果结果描述的是整个体系，例如径向分布函数，则为空 |

`system.with_columns(result)` 返回添加了这些列的体系，例如可以再把它写入文件。

把原子按结构分类的分析返回 `StructureResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `structure` | (N,) int8 | 每个原子的类型，是 `names` 中的索引；其列以方法命名，如 `cna_structure` |
| `names` | str 的元组 | 每种类型的名称，小写，如 `"fcc"`；类型 0 总是 `"other"` |
| `colors` | (3,) float64 的元组 | 每种类型的默认颜色，取值 0 到 1 |
| `counts()` | dict，从 str 到 int64 | 按名称给出的每种类型的原子数 |

### 错误 { #errors }

如果参数无效，构造函数会抛出 [`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter)。遇到下面的情况，`compute` 会抛出异常：

- 近邻列表不符合上面的要求时，抛出 `InvalidParameter`；
- 体系缺少分析需要的列时，抛出 [`MissingProperty`](../reference/api/utilities.md#mdapy.errors.MissingProperty)；
- 取消计算时，抛出 [`Cancelled`](../reference/api/utilities.md#mdapy.errors.Cancelled)。

<!-- translated from 6d49c31ad78d -->
