# 位错分析 { #dislocation-analysis }

位错分析找出晶体中的位错，用线表示。它给出每条线的 Burgers 矢量，以及几条线相交处的结点，也能找到层错边缘的不全位错。在 MDAPY 中它是 `DislocationAnalysis` 类，使用 OVITO 的位错提取算法（DXA）。

不是位错的缺陷，例如晶界、自由表面和空洞，由一个表面包围起来，这个表面就是缺陷网格。

这个例子分析一块铜晶体，其中有一条刃位错和一条与它相反的刃位错，每条都分解成两个相距 10 Å 的 Shockley 不全位错：

```python
import numpy as np
from mdapy.analysis import DislocationAnalysis
from mdapy.build import dislocation_quadrupole

# 铜中的一条刃位错和一条 Burgers 矢量相反的刃位错，每条分解为两个
# 相距 10 Å 的 Shockley 不全位错
system = dislocation_quadrupole(
    "fcc edge", 3.615, (168.4, 121.4, 75.4), (14, 8, 6), elements="Cu", dissociation=10
)
result = DislocationAnalysis("fcc").compute(system)
len(result.lines)  # 4 条不全位错
line = result.lines[0]
line.family  # 1/6<112>：Shockley 不全位错
line.burgers  # 晶格坐标系中的 [-1/6, -1/3, 1/6]，单位为 a
line.spatial_burgers  # Å，沿盒子各轴为 [-1.278, 0, 0.738]
line.loop, line.infinite  # True, True：笔直地穿过周期性盒子
line.length  # Å，26.6
result.lengths()  # Å，{"1/2<110>": 0, "1/6<112>": 106.3, ..., "other": 0}
result.counts()  # 原子数，{"other": 120, "fcc": 3630, "hcp": 138, ...}
system = system.with_columns(result)  # dxa_structure, dxa_crystal_cluster
```

在下一个例子中，铜的 (111) 面内有一片圆盘形的空位，它坍塌成 Frank 环，再转变为层错四面体。四面体的棱是六条 Shockley 不全位错和六条压杆位错（stair-rod），它们在结点处相交：

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize

copper = build_crystal(
    "fcc",
    3.615,
    elements="Cu",
    orientation=[(1, -1, 0), (1, 1, -2), (1, 1, 1)],
    repeat=(14, 8, 4),
)
p = copper["positions"] - copper.box.matrix.diagonal() / 2
plane = p[np.argmin(np.abs(p[:, 2])), 2]  # 穿过中部的 (111) 面
disc = (np.abs(p[:, 2] - plane) < 0.3) & (np.linalg.norm(p[:, :2], axis=1) < 10)
relaxed = minimize(copper.filter(~disc), EAM.zhou(["Cu"]), max_force=1e-2).system

tetrahedron = DislocationAnalysis("fcc").compute(relaxed)
len(tetrahedron.lines), len(tetrahedron.junctions)  # 12 条线，6 个结点
tetrahedron.lengths()  # Å，{"1/6<112>": 68.8, "1/6<110>": 56.7, ...}
tetrahedron.lines[0].junctions  # 它的首末两点处的结点
```

下面用[渲染器](visualization/rendering.md)画出不全位错和它们之间的层错，以及这个四面体。位错线按各自的族着色，图例说明画出的原子和线分别是什么：

```python
from mdapy.visualization import render, write_png

kinds = {"1/2<110>": "perfect", "1/6<112>": "Shockley", "1/6<110>": "stair-rod",
         "1/3<100>": "Hirth", "1/3<111>": "Frank"}  # fmt: skip


def legend(found, shown):
    """The structures of the atoms shown and the families of the lines."""
    names = {found.names[k]: found.colors[k] for k in np.unique(found.structure[shown])}
    palette = DislocationAnalysis.FAMILY_COLORS[found.crystal]
    for family in sorted({line.family for line in found.lines}):
        names[f"{kinds.get(family, 'other')} {family}"] = palette[family]
    return names


hcp = result.structure == result.names.index("hcp")
not_fcc = tetrahedron.structure != tetrahedron.names.index("fcc")
pictures = [
    render(
        system,
        atoms=hcp,
        color=result,
        legend=legend(result, hcp),
        radius=0.8,
        dislocations=result,
        burgers_vectors=True,
        burgers_scale=5,
        width=640,
        height=500,
    ),
    render(
        relaxed,
        atoms=not_fcc,
        color=tetrahedron,
        legend=legend(tetrahedron, not_fcc),
        radius=0.6,
        dislocations=tetrahedron,
        width=640,
        height=500,
    ),
]
write_png("images/dislocations.png", np.hstack(pictures))
```

![不全位错和层错四面体](images/dislocations.png)

*左：四条 Shockley 不全位错（琥珀色）和它们的 Burgers 矢量（灰色箭头）。每对不全位错之间是层错，即两层 hcp 原子（红色）。其中一处层错跨过周期边界。右：Frank 环弛豫后形成的层错四面体。Shockley 不全位错（琥珀色）和压杆位错（品红色）沿着它的棱。hcp 原子是它各个面上的原子，白色原子是棱和角上的原子。*

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `crystal` | str | | | 晶体：`fcc`、`hcp`、`bcc`、`cubic_diamond` 或 `hexagonal_diamond` |
| `circuit_length` | int32 | 14 | | 用来寻找位错线的 Burgers 回路最长有多少条棱；至少为 3 |
| `stretch` | int32 | 9 | | 回路沿位错线移动时，最多可以再增加多少条棱 |
| `perfect_only` | bool | `False` | | 只找全位错：层错中的原子算作 `other`，两个不全位错合成一条线 |
| `point_separation` | float64 | 2.5 | | 线上的点有多稀疏：每个点是找到的若干个点的平均，线越宽，参与平均的点越多；0 表示保留所有的点 |
| `smoothing` | int32 | 1 | | 对位错线平滑多少步 |
| `mesh_smoothing` | int32 | 8 | | 对缺陷网格平滑多少步 |
| `interface_mesh` | bool | `False` | | 同时给出界面网格，回路就在它上面移动 |
| `low_ca_ratio` | bool | `False` | | 用于 c/a 较低的 `hcp`，见[下文](#hcp-crystals-with-a-low-ca) |
| `core_atoms` | bool | `False` | | 同时给出每条线的位错芯中的原子，见[下文](#core-atoms) |

`compute(system, *, progress=None, cancel=None)` 的 `progress` 和 `cancel` 与[所有分析](index.md#parameters)的相同，但它不接受近邻列表。两个原子不能在同一位置，分析不会检查这一点。

**结构。** 与 OVITO 一样，分析寻找与所选晶体有关的结构：

- `fcc` 和 `hcp`：两种都找，因为其中一种正是另一种的层错。
- `bcc`：只找 bcc。
- 两种金刚石：寻找立方金刚石和六方金刚石。

**更长的回路。** `circuit_length` 越大，就越能找到位错芯较宽的位错，但耗时也越长。

### c/a 较低的 hcp 晶体 { #hcp-crystals-with-a-low-ca }

hcp 晶体的 c/a 较低时，原子的 12 个最近邻不再是 hcp 的那些近邻，原子就被算作 `other`。在我们的测试中，完美晶体在 c/a 低于约 1.1 时出现这种情况；原子有振动时，在低于约 1.15 到 1.2 时就会出现。

这时可以用 `low_ca_ratio=True`。没有识别出来的原子会再判断一次：先由它的 6 个最近邻构成的两个三角形求出它的 c 轴，再把它的 14 个最近邻沿这个轴拉伸到理想的 c/a。OVITO 有同样的选项。这个选项对其他晶体不起作用。

使用这个选项时，近乎完美的晶体直到 c/a 约 0.75 都能识别出来。原子振动得越厉害，失效得就越早：在 a = 3 Å 的晶体中，原子沿每个轴的随机位移为 0.06 Å 时，c/a 为 0.85 时有 99 % 的原子是 hcp，为 0.75 时有 57 %。

```python
from mdapy.build import build_crystal

hcp = build_crystal("hcp", 3.0, c=3.0, elements="Mg", repeat=(8, 5, 5))
DislocationAnalysis("hcp").compute(hcp).counts()["hcp"]  # 0
DislocationAnalysis("hcp", low_ca_ratio=True).compute(hcp).counts()["hcp"]  # 400，全部
```

## 结果 { #results }

`compute` 返回 `DislocationResult`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `crystal` | str | 所分析的晶体 |
| `lines` | `DislocationLine` 元组 | 各条位错线 |
| `junctions` | (J, 3) float64 | 三条或更多条线相交的点（Å），位于盒子内 |
| `structure` | (N,) int8 | 每个原子的结构，是 `names` 中的索引；它的列是 `dxa_structure` |
| `names` | str 元组 | `other`、`fcc`、`hcp`、`bcc`、`cubic_diamond`、`hexagonal_diamond` |
| `colors` | (3,) float64 元组 | 每种结构的默认颜色 |
| `crystal_cluster` | (N,) int64 | 每个原子所属的晶体团簇，不属于任何团簇时为 −1；它的列是 `dxa_crystal_cluster` |
| `clusters` | `CrystalClusters` | 各个晶体团簇 |
| `defect_mesh` | `TriangleMesh` | 包围非位错缺陷的表面，在位错线的自由端处封闭，法向指向晶体内部 |
| `defect_atoms` | (V,) int64 | 缺陷网格每个顶点处的原子，位错线的末端处为 −1 |
| `interface_mesh` | `TriangleMesh` 或 `None` | 好晶体与其余部分之间的网格，使用 `interface_mesh=True` 时才有 |
| `interface_atoms` | (V,) int64 或 `None` | 界面网格每个顶点处的原子 |
| `core_atoms` | (N,) int64 或 `None` | 每个原子在哪条线的位错芯中，是 `lines` 中的索引，不在任何位错芯中的原子为 −1；使用 `core_atoms=True` 时才有；它的列是 `dxa_core_atoms` |
| `lengths()` | dict，从 str 到 float64 | 这种晶体的每一族位错线的总长度（Å），`other` 在最后 |
| `total_length` | float64 | 所有位错线的总长度（Å） |
| `densities()` | dict，从 str 到 float64 | 每一族位错线的长度除以盒子的体积（Å⁻²），`other` 在最后；乘以 10<sup>20</sup> 就是以 m⁻² 为单位的值 |
| `density` | float64 | 所有位错线的总长度除以盒子的体积（Å⁻²） |
| `counts()` | dict，从 str 到 int64 | 每种结构的原子数，按名称给出 |
| `write(path)` | | 把位错线、晶体团簇和缺陷网格写成 CA 文件，见下文 |

`DislocationLine` 有下面的属性：

| 属性 | 类型 | 含义 |
|---|---|---|
| `points` | (P, 3) float64 | 线上的各点（Å），已经展开：跨过周期边界时，相邻的点也彼此靠近 |
| `burgers` | (3,) float64 | Burgers 矢量，在所属晶体团簇的晶格坐标系中，以晶格常数为单位 |
| `spatial_burgers` | (3,) float64 | 沿盒子各轴的 Burgers 矢量（Å）。它由 `burgers` 以及晶体团簇的取向和拉伸得到。如果线周围 7 Å 以内的晶格相对团簇转动了 3° 以上，例如团簇中有两个晶粒，就改用这部分晶格的取向 |
| `cluster` | int32 | 晶格坐标系所属的晶体团簇 |
| `family` | str | Burgers 矢量的族，或 `other` |
| `length` | float64 | 长度（Å） |
| `loop` | bool | 线是否自身闭合：可以是位错环，也可以是穿过周期边界的线 |
| `infinite` | bool | 是否穿过周期边界而闭合 |
| `junctions` | (int32, int32) | 首末两点处的结点，自由端和闭合线的两端为 −1 |
| `character()` | (P,) float64 | 每个点处位错线与 `spatial_burgers` 的夹角（度）：螺位错为 0，刃位错为 90 |

各种晶体的 Burgers 矢量有下面这些族：

| 晶体 | 族 |
|---|---|
| `fcc` | `1/2<110>` 全位错，`1/6<112>` Shockley，`1/6<110>` 是 Lomer–Cottrell 锁的压杆位错，`1/3<100>` Hirth，`1/3<111>` Frank，`1/6<310>` 和 `1/3<110>` 是两个 {111} 面上的 Shockley 不全位错以其他方式相交时形成的压杆位错 |
| `bcc` | `1/2<111>`、`<100>`、`<110>` |
| `cubic_diamond` | `1/2<110>`、`1/6<112>`、`1/6<110>`、`1/3<111>` |
| `hcp` | `1/3<11-20>`、`<0001>`、`<1-100>`、`1/3<1-100>`、`1/3<11-23>` |
| `hexagonal_diamond` | `1/3<11-20>`、`<0001>`、`<1-100>`、`1/3<1-100>` |

`CrystalClusters` 描述各个晶体团簇，也就是晶体中共用一个晶格坐标系的区域：

| 属性 | 类型 | 含义 |
|---|---|---|
| `structure` | (C,) int8 | 每个团簇的结构，是 `names` 中的索引 |
| `sizes` | (C,) int64 | 每个团簇的原子数 |
| `orientation` | (C, 3, 3) float64 | 一个矩阵，把晶格坐标系中以晶格常数为单位的矢量，变成沿盒子各轴的矢量（Å） |

**晶格坐标系。** 立方晶体的晶格坐标系就是它的立方晶胞的坐标系。对于 hcp 和六方金刚石，c 沿 z，a<sub>1</sub> 沿 x。它们的长度单位，是最近邻距离相同的立方晶体的晶格常数，对 hcp 就是 √2 a。

由于晶格的对称性，可以有几个这样的坐标系。MDAPY 选取最接近盒子各轴的那一个。因此，如果晶体的各轴沿着盒子，Burgers 矢量就是通常的写法。

**画图。** `render(system, dislocations=result)` 把位错线画成管，并在周期边界处切断。下面的选项可以改变图的样子：

- `dislocation_color` 让所有的线使用同一种颜色，或者按[螺型或刃型的程度](#screw-and-edge)着色。默认情况下，每条线的颜色是 `DislocationAnalysis.FAMILY_COLORS[crystal]` 中它那一族的颜色。
- `burgers_vectors=True` 从每条线的中间画一个箭头，表示空间中的 Burgers 矢量，箭头的长度是矢量的 `burgers_scale` 倍。
- `mesh=result.defect_mesh` 画出缺陷网格。

### 螺型与刃型 { #screw-and-edge }

`line.character()` 给出每个点处位错线与它的 Burgers 矢量的夹角。在螺位错处是 0°，在刃位错处是 90°。线在一个点处的方向，由它前后的两个点得到；对闭合的线，跨过两端时也是如此。

在 fcc 中，刃位错的 Shockley 不全位错是 60° 不全位错，第一个例子就是这样。螺位错的则是 30° 不全位错：

```python
angles = result.lines[0].character()  # 度，每个点约为 60
weights = np.linalg.norm(np.gradient(result.lines[0].points, axis=0), axis=1)
np.average(angles, weights=weights)  # 60，沿线的平均值
```

沿着位错环，这个角度是变化的。线与 Burgers 矢量平行的地方是螺型，垂直的地方是刃型。

`render(..., dislocation_color="character")` 按这个角度给线的每一段着色，使用色图 coolwarm，从蓝色（螺型）到红色（刃型）。下图比较刃位错的 60° 不全位错和螺位错的 30° 不全位错：

```python
from mdapy.visualization import colormap

screws = dislocation_quadrupole(
    "fcc screw", 3.615, (168.4, 121.4, 75.4), (6, 8, 10), elements="Cu", dissociation=10
)
split = DislocationAnalysis("fcc").compute(screws)
shades = colormap(np.array([0.0, 30.0, 60.0, 90.0]), "coolwarm", value_range=(0, 90))
angles = dict(zip(("0°, screw", "30°", "60°", "90°, edge"), shades))
pictures = [
    render(
        crystal,
        atoms=found.structure == found.names.index("hcp"),
        color=(0.75, 0.75, 0.75),  # 灰色，与线的颜色区分
        radius=0.6,
        dislocations=found,
        dislocation_color="character",
        legend=angles,
        width=640,
        height=500,
    )
    for crystal, found in ((system, result), (screws, split))
]
write_png("images/dislocation-character.png", np.hstack(pictures))
```

![按与 Burgers 矢量的夹角着色的不全位错](images/dislocation-character.png)

*刃位错的 Shockley 不全位错（左）与 Burgers 矢量成 60°，螺位错的（右）成 30°。线的颜色从蓝色（螺型）变到红色（刃型）。灰色原子是每对不全位错之间的层错中的 hcp 原子。*

### 位错芯中的原子 { #core-atoms }

使用 `core_atoms=True` 时，结果会指出每条线的位错芯由哪些原子构成。`core_atoms` 为每个原子给出它在 `lines` 中的索引，不在任何位错芯中的原子为 −1。一条线的位错芯，是它的 Burgers 回路所包围的坏晶体，[定义](#definition)中有说明。这与原子的结构无关，所以坏晶体边缘的 fcc 原子也属于位错芯：

```python
cores = DislocationAnalysis("fcc", core_atoms=True).compute(system)
core = cores.core_atoms  # 每个原子所属的线，没有则为 -1
np.bincount(core[core >= 0])  # 原子数，各个不全位错的位错芯中为 [42, 42, 42, 42]
np.bincount(cores.structure[core >= 0])  # [120, 23, 25]：other、fcc 和 hcp
system.with_columns(cores)  # 同时带 dxa_core_atoms 列

shown = core >= 0
picture = render(
    system,
    atoms=shown,
    color=cores,
    legend=legend(cores, shown),
    radius=0.8,
    dislocations=cores,
    width=640,
    height=500,
)
write_png("images/dislocation_cores.png", picture)
```

![四条不全位错的位错芯中的原子](images/dislocation_cores.png)

*第一个例子中四条 Shockley 不全位错的位错芯中的原子，按结构着色，位于位错线（琥珀色）周围。*

有些线需要另外规定：

- **线终止于自由表面。** 它的位错芯包含直到表面为止的坏晶体，但不包含回路在表面上铺展时经过的那些表面原子。
- **线终止于其他坏晶体**，例如晶界。有些原子离这条线的最后几个回路较近，离晶界的其余部分较远，它们属于这条线的位错芯。
- **一个原子同时在两条线的位错芯中**，例如在结点处。它属于 `lines` 中排在前面的那条线。

### 只分析部分原子 { #some-atoms-only }

如果只想分析一部分原子，例如化合物的一个亚晶格，就分析只包含这些原子的体系。其他原子这时不起任何作用。例如，砷化镓是闪锌矿晶体，由两个 fcc 晶格构成，所以单看其中的镓原子就是 fcc：

```python
from mdapy.build import dislocation_quadrupole

gaas = dislocation_quadrupole(
    "diamond screw", 5.65, (119.0, 53.8, 59.5), (6, 10, 3), elements=("Ga", "As")
)
gallium = gaas["element"] == "Ga"
found = DislocationAnalysis("fcc").compute(gaas.filter(gallium))
[line.family for line in found.lines]  # ["1/2<110>", "1/2<110>"]
structure = np.zeros(len(gaas), dtype=np.int8)  # 所有原子的，As 为 other
structure[gallium] = found.structure
```

每个原子的结果只包括所分析的那些原子，并按它们的顺序排列。

### CA 文件 { #ca-files }

`result.write("dislocations.ca")` 把结果写成 OVITO 的晶体分析文件（版本 6）。OVITO 打开它，就像打开自己的位错分析写出的文件一样。`read_dislocations` 可以读回这样的文件，也可以读取 OVITO 写出的文件：

```python
from mdapy.analysis import read_dislocations

result.write("dislocations.ca")
again = read_dislocations("dislocations.ca")
again.lengths()  # Å，同 result.lengths()
```

**文件中有什么。** 文件包含

- 盒子；
- 各种结构和它们的 Burgers 矢量族，颜色取自 `FAMILY_COLORS`；
- 每个晶体团簇的结构、取向和大小；
- 每条线的各点、在晶格坐标系中的 Burgers 矢量和所属的团簇；
- 各个结点；
- 缺陷网格，其中三角形的绕行方向相反，因为 OVITO 就是这样保存的。

文件中没有原子。因此，读回的结果中 `structure` 和 `crystal_cluster` 是空的，`defect_atoms` 在每个顶点处都是 −1。

**读回之后有什么不同。** `spatial_burgers` 由每个团簇的取向得到，即使线周围的晶格相对团簇有转动也是如此。`crystal` 是文件中写明的晶体。OVITO 的文件没有写明，这时取其团簇包含原子最多的那种结构。

**在 OVITO 中。** OVITO 用 float32 保存团簇的取向，所以它给出的空间中的 Burgers 矢量与 `spatial_burgers` 相差约 $10^{-6}$ Å。在它的统计中，每一族用其中一个矢量命名，例如 `1/2<011>`。

**可以读取哪些文件。** `read_dislocations` 读取版本 5 到 7；如果文件中有多帧，只读第一帧。文件不符合格式时，它抛出 `FileFormatError`。`mdapy.io.read` 和 `read_trajectory` 读取的是由原子构成的体系，所以不读取这种文件。对于 `.ca` 文件，它们的错误信息会提示使用 `read_dislocations`。

**压缩。** 后缀为 `.gz`、`.bz2`、`.xz` 或 `.zst` 时，文件会被压缩。OVITO 能读取 `.gz`。

## 错误 { #errors }

遇到下面的情况，构造函数会抛出 `InvalidParameter`：

- `crystal` 未知；
- `circuit_length` 不是大于或等于 3 的整数；
- `stretch`、`smoothing` 或 `mesh_smoothing` 不是大于或等于 0 的整数；
- `point_separation` 为负，或者不是有限的数。

如果盒子沿某个周期方向太短，以致原子遇到自己的周期镜像，或者网格的一条棱跨过半个盒子，`compute` 会抛出 `InvalidParameter`。请先[复制](../structures/build/transform.md)体系。

## 局限 { #limits }

- **晶界。** 对小角度晶界和孪晶界中的位错，分析的效果很好。在一般的晶界中，它只能找到一部分位错，而且找到的线有什么意义也不清楚。线的数量和长度，取决于晶界上的原子归给哪个晶粒。不要由这类晶界中找到的线得出结论。OVITO 对自己的分析也是这样说的。
- **小位错环**的长度比 2πR 短，因为位错线经过平滑。对铜和铁中用来测试的位错环，半径 10 Å 时长度偏短 4 到 9 %，18 Å 时偏短 1 到 3 %。
- **在很长一段上相遇的线。** 如果几条线终止于同一个细长的缺陷，它们会被延伸到这个缺陷的中心，得到的长度就偏大。铁中两个半径 17 Å 的交叉位错环得到 298 Å（OVITO 得到 287 Å），而两个环单独存在时，长度之和约为 210 Å。
- **宽的不全位错。** 使用 `perfect_only` 时，相距很远的两个不全位错不会合成一条全位错线，而是被略去。在我们对铜中直位错的测试中，相距不超过 14 Å 的可以合成。取 `circuit_length` 为 20、`stretch` 为 12 时，不超过 20 Å 的都可以合成。
- **无序。** 原子沿每个轴的随机位移为 0.15 Å 时，分析仍然有效。到 0.2 Å 时，位错线断成几段，可能缺少一半甚至更多的长度。到 0.25 Å 时，一条线也找不到。作为比较，室温下铜原子的振动幅度约为 0.08 Å。
- **单位。** 位置必须以 Å 为单位，因为结果与单位有关。与 OVITO 一样，分析把一个长度与另一个长度的平方相比较，以此判断原子之间是不是真空。长度以 pm 为单位时，它什么也找不到。以 nm 为单位时，它仍能找到位错线，但空洞周围的表面不同。
- **原子的顺序。** 如果回路在某处有两条路可走，就由原子的顺序决定走哪条。在我们的测试中，换一种顺序时，上面的直的不全位错的总长度改变约 0.1 %，四面体的最多改变 3 %。顺序相同时，每次运行的结果都相同，与线程数无关。
- **转动的晶格。** 一个团簇中可能有两个晶粒，或者有弯曲得很厉害的晶体。如果线周围的晶格相对团簇的平均取向转动了 3° 以上，空间中的 Burgers 矢量就按线周围的晶格给出。这时，如果相交于一个结点的几条线所在的晶格转动不同，它们在空间中的矢量之和不一定为零。同一个团簇的晶格矢量 `burgers` 之和则总是零。

## 结果与 OVITO 的差异 { #where-the-results-differ-from-ovito }

在多数情况下，两个程序找到的线相同：直的、分解的和弯曲的位错，位错环，位错锁，层错四面体，孪晶，小角度晶界，以及有限温度下的晶体。线的族和 Burgers 矢量相同，长度相差在约 0.5 % 以内。下面这些情况的结果有差异：

- **结点。** 在几条线相交处，一个程序可能给出两个结点和它们之间的一条短线，另一个只给出一个结点；一条线也可能被分成两条。Burgers 矢量之和相同。对 bcc 中两个交叉的位错环，MDAPY 给出一个连接八条线的结点，OVITO 给出两个结点，中间由一条很短的 ⟨100⟩ 线相连。MDAPY 的总长度大 4 %。
- **晶体薄片。** 有些线是在少于 100 个原子的团簇中找到的，例如位错锁旁边、外禀层错内部的那层晶体。MDAPY 把这样的线放在与它有联系的最大晶体团簇中给出。OVITO 则保留小团簇的坐标系，而小团簇的取向定得不准。它在那里给出的 Burgers 矢量偏差可达 0.5 Å，也不一定是晶格矢量。
- **晶界。** 对晶体之外的原子，MDAPY 看它周围的晶体原子大多属于哪个团簇，就把它归给哪个团簇。OVITO 则取它的剖分列出的第一个这样的原子所属的团簇。因此，MDAPY 的界面网格落在晶界的原子上，OVITO 的则要靠外一层。在一般的晶界中，MDAPY 找到的位错线，总长度比 OVITO 的多 6 到 11 %。OVITO 自己给出的长度，也随原子的顺序变化约 4 %。
- **转动的晶格。** 如上所述，MDAPY 按线周围的晶格给出空间中的 Burgers 矢量，OVITO 则按团簇的平均取向给出。
- **族。** OVITO 把 fcc 的压杆位错 `1/6<310>` 和 `1/3<110>` 归入“Other”。
- **剖分不唯一的地方。** 在完美晶格中，如果四个原子在一个圆上，沿哪条对角线分成三角形都可以，所以剖分不唯一。MDAPY 把原子移动不超过 $10^{-4}$ Å，从而确定一种分法，OVITO 有自己的规则。因此两者的网格在这些地方的三角形可能不同，但面积相同。
- **晶格坐标系。** 两个程序都给团簇选取最接近盒子各轴的晶格坐标系。如果有两个同样接近，它们可能选得不同。这时晶格中的 Burgers 矢量相差一个晶格的旋转，空间中的 Burgers 矢量则相同。
- **位错芯中的原子。** `core_atoms=True` 相当于 OVITO 中标记位错芯原子的选项，它的粒子属性是 `Dislocation`。线的编号可能不同。在下面这些情况下，两个程序标记的原子相同，只在剖分不同的地方（见上面的“剖分不唯一的地方”）最多相差三个：
    - 位错环，以及带有结点的交叉位错环；
    - 穿过半径 7 Å 的坏晶体区域的位错环，或者从半径 4.5 Å 的空洞旁经过的位错环；
    - 穿过周期性盒子的直线，盒子沿线的方向长 7 到 11 Å。

    以上指 macOS 上的 OVITO。在 Linux 上，OVITO 会在某些位错环旁边多标记最多 11 个好晶体的原子。MDAPY 在两种系统上给出的原子相同。

    在下面这些情况下，位错芯中的原子不同：

    - **更长的周期性盒子。** 沿线方向的长度，在铜中从约 9 Å 起、在铁中从约 12 Å 起，OVITO 3.18.0 会在位错芯旁边的某一处标记 3 到 15 个好晶体的原子。它们既不在它的界面网格上，也不在网格内部。盒子长度为 25 Å 或更长时，OVITO 还可能让线的一部分没有位错芯原子，例如在 53 Å 的盒子中，一条不全位错有 37 Å 是这样。MDAPY 在这种线的每个周期中标记的原子都相同。
    - **自由表面。** 线终止于自由表面时，两个程序给出的端点相距几 Å，所以端点旁边的位错芯原子不同。对穿过 13 Å 厚的板的两条不全位错，44 个原子中有 3 个不同。
    - **大的坏晶体区域。** 如果线终止于坏晶体，而它的回路又绕不过去，两个程序对原子的划分就不同，线也不同。对一个把位错环截断的、半径 9 Å 的坏晶体区域，MDAPY 标记 146 个原子中的 103 个，OVITO 标记 80 个，其中 67 个相同。
    - **大的空洞。** 位错环上有一个半径 6 Å 的空洞时，MDAPY 在它周围多标记 4 个原子，总数为 169 个。那里的四面体，大小接近算作真空的界限。

OVITO 还有一个选项，只分析选中的原子。在 MDAPY 中，请分析只包含[这些原子](#some-atoms-only)的体系。

## 定义 { #definition }

**晶体团簇。** 分析先用自适应截断的共近邻分析找出晶体中的原子，规则与 OVITO 的位错分析相同。然后按晶格中理想近邻的顺序，排列每个这样的原子的近邻。如果两个相邻原子的结构相同，而且它们的近邻可以通过晶格的一个旋转互相对应，它们就属于同一个晶体团簇，共用一个晶格坐标系。两个互相接触的团簇，或者都与第三个团簇接触的两个团簇，由它们坐标系之间的旋转联系起来。

**理想矢量。** Delaunay 剖分把空间分成以原子为顶点的四面体。每条棱都有一个理想矢量，即它两端的原子在完美晶体中的矢量。求法是从一个晶体原子走到它的近邻，这样逐个走过去，最多走四步。不属于任何团簇的原子，看它旁边的晶体原子大多属于哪个团簇，就归给哪个团簇。

**界面网格。** 如果一个四面体六条棱的理想矢量都已知，沿它的每个面相加都为零，而且坐标系之间的旋转也一致，它就是好的。在这样的四面体中，原子可以没有矛盾地对应到完美晶体上。界面网格由好四面体与其余部分之间的面组成。

**Burgers 回路。** Burgers 回路是这个网格上由 $n$ 条棱组成的闭合路径。它的 Burgers 矢量是各条棱的理想矢量 $\mathbf v_k$ 之和，每个矢量都先用 $\mathsf R_k$ 转到第一条棱的坐标系中：

$$
\mathbf b = \sum_{k=1}^{n} \mathsf R_k \, \mathbf v_k
$$

$\mathbf b \neq 0$ 的回路包围着位错。MDAPY 从最短的回路开始寻找，直到 `circuit_length` 条棱。然后让每个回路沿它的位错线，在网格的三角形上向两个方向移动。它经过的三角形属于这条线，途中回路的各个中心就是线上的点。

**结点。** 如果几条线的回路相遇，它们就在一个结点处相连；只有两条时，则连成一条线。各回路之间如果还留有孔洞，就用围绕孔洞的回路继续寻找，从而找到那里还缺少的线。

**缺陷网格。** 网格中没有任何回路经过的三角形构成缺陷网格。它在位错线的自由端处封闭。

**最终的线。** 每个 Burgers 矢量都在晶体某个团簇的坐标系中给出。每条线的方向，取它最接近的那个坐标轴的正方向。最后减少线上的点，并对线做平滑。

**位错芯中的原子。** 一条线的位错芯由坏四面体组成，即既不是好四面体、也不属于真空的四面体。它包括这条线的回路所经过的三角形背后的坏四面体，以及通过其他坏四面体与它们相连的坏四面体。有些坏四面体从几条线的三角形都能到达，或者从缺陷网格的三角形也能到达。这样的四面体归给离它步数最少的那条线或缺陷网格，从一个四面体走到相邻的四面体算一步。如果步数相同，线优先于缺陷网格，排在前面的线优先于其他线。一条线的位错芯原子，就是它的这些四面体顶点上的原子。

**Burgers 矢量的正负号。** 线的方向和 Burgers 矢量的正负号与 OVITO 一致。[`insert_dislocation`](../structures/build/dislocations.md) 和构建结构时使用的位错模型也采用这个约定，所以位错线方向取 +z 时，分析找到的就是放入的那个 Burgers 矢量。按 Hirth 和 Lothe 的约定（FS/RH），正负号相反。

!!! quote "请引用"
    [Stukowski and Albe (2010)](../reference/references.md#stukowski2010) 和 [Stukowski, Bulatov and Arsenlis (2012)](../reference/references.md#stukowski2012dxa)。

## 另见 { #see-also }

- OVITO 的 [Dislocation analysis (DXA)](https://docs.ovito.org/reference/pipelines/modifiers/dislocation_analysis.html) 是同样的方法，也是本页的参考。
- [位错](../structures/build/dislocations.md)说明怎样构建位错。
- [共近邻分析](cna.md)和[面缺陷](planar-faults.md)识别缺陷中的原子。
- [表面网格](surface-mesh.md)找出自由表面和空洞。

<!-- translated from a2b36b5e9c90 -->
