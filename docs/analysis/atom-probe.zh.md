# 原子探针层析

原子探针把针尖形状的样品逐个原子地拆开。给针尖加上高电压，尖端的电场就强到能让单个原子以离子形式离开表面。探测器记录每个离子落在哪里，再由重构把这些击中点还原成原子的位置。这样能得到数百万个原子的体积内的元素分布，但图像有畸变：离子并不沿直线飞行，大约一半离子会丢失，而且蒸发场不同的相会互相放大或缩小。

`mdapy.analysis.atom_probe` 对一个已知的结构（例如用[空位的动力学蒙特卡洛](../simulation/vacancy-monte-carlo.md)得到的析出相）走完这一整套流程。`cut_tip` 从晶体或合金中切出针尖，`evaporate` 让原子一个接一个离开，并计算它们落在探测器的什么位置，`reconstruct` 再把体积重构出来。这样就能看出重构结果与真实结构差多少。`reconstruct` 也接受实测的击中点，MDAPY 还能读取[原子探针的文件](#measured-files)。如果只关心离子丢失和有限的分辨率，可以用 `degrade` 把这两种影响直接加到结构上。`evaporate` 可以在 CPU 上运行，也可以在 [NVIDIA 和 AMD 的 GPU](../simulation/gpu.md) 上运行，其余的计算都在 CPU 上运行。

第一个例子从沿 [012] 方向的铝针尖上蒸发 12,000 个原子：

```python
import numpy as np
from mdapy.analysis import atom_probe
from mdapy.build import build_crystal
from mdapy.visualization import plot, render

aluminum = build_crystal("fcc", 4.05, elements="Al")
tip = atom_probe.cut_tip(aluminum, (0, 1, 2), radius=60, length=100, shank_angle=1.5)
hits = atom_probe.evaporate(tip, {"Al": 1.9}, 12000)  # 1.9 V/Å = 19 V/nm
hits  # DetectorHits(12000 ions, 9649 detected: Al 9649)

render(
    hits.remaining,
    "images/atom-probe-tip.png",
    color="surface_field",
    colormap="plasma",
    view=[0.6, -0.4, -1],
    box=False,
    width=560,
    height=560,
    legend="field (V/Å)",
)


def pole(hkl, compression=1.2):
    """Where a pole of the crystal lies on the detector: x and y in mm."""
    x, y, z = np.array([[1, 0, 0], [0, 2, -1], [0, 1, 2]]) @ hkl / [1, 5**0.5, 5**0.5]
    return 100 * np.array([x, y]) / (z + (compression - 1) * np.linalg.norm(hkl))


late = hits[2000:]  # 针尖形状稳定之后
with plot.style():
    fig, ax = plot.figure("single", 80)
    ax.plot(late.x[late.detected], late.y[late.detected], ".", ms=1.5, mew=0)
    for hkl in ((0, 0, 1), (0, 1, 1), (1, 1, 1), (-1, 1, 1)):
        name = "".join(str(i) if i >= 0 else rf"$\bar{{{-i}}}$" for i in hkl)
        ax.text(*pole(hkl), name, ha="center", va="center", color="C1")
    ax.set(xlabel="x (mm)", ylabel="y (mm)", aspect="equal")
    plot.save(fig, "images/atom-probe-map", formats=("png",))
```

![按电场着色的铝针尖](images/atom-probe-tip.png){ width="44%" }
![铝针尖的离子在探测器上的击中点](images/atom-probe-map.png){ width="50%" }

*左：蒸发 12,000 个离子后的针尖，从上方看，按电场着色。台阶平台边缘的电场最强，原子就从那里离开。右：100 mm 外的探测器上的击中点。001 和 111 这些大平台的极点附近几乎没有离子到达，极点之间有成对的空白线。标注的位置就是晶体中这些极点应在的位置。*

## 模型能预测什么 { #what-the-model-predicts }

模型把针尖当作导体，每个表面原子带一个电荷。电场与蒸发场之比最大的原子先离开，其余原子的电荷随之调整，离子在这些电荷的电场中飞行。仅凭这几条，就能得到图上的极点和空白线、两相蒸发的先后次序，以及两者在重构中造成的畸变。

仪器中发生的事情，模型并不都包括：

- **蒸发场是你给每种元素指定的一个数。** 实际上它还与原子的近邻有关（[Yao 等 (2015)](../reference/references.md#yao2015)）。因此，短程有序对蒸发的影响不会出现在结果中。
- **电压和图像压缩因子不是预测值。** 它们取决于整根针和针前方的电极，而模型中没有这些。对上面的针尖，电压除以半径和蒸发场，不带针身时为 0.7，用默认针身时为 1.2，针身长 400 倍半径时为 1.5。实验得到的这个场因子为 2 到 8（[Gault 等 (2008)](../reference/references.md#gault2008)）。电压只能在形状相同的针尖之间比较，压缩因子要从图上的极点求出。
- **原子在离开之前位置不变。** 它们不扩散，也不弛豫。分子离子、多个离子同时离开、激光脉冲和氧化物都不包括。
- **模拟的针尖很小。** 真实针尖的半径为 30 到 100 nm。针尖越小，平台上的原子越少，所以图上的空白区更宽。

## 两相样品 { #two-phases }

下一个例子在针尖中放入一个直径 24 Å 的球形析出相，蒸发两次，析出相的蒸发场一次低于铝，一次高于铝，然后分别重构：

```python
alloy = build_crystal("fcc", 4.05, elements="Al", repeat=(24, 24, 48))
middle = alloy.box.matrix.sum(axis=0) / 2
near = np.linalg.norm(alloy["positions"] - middle, axis=1) < 12
alloy = alloy.with_columns(element=np.where(near, "Sc", "Al"))
# 析出相在半球中心上方 15 Å
tip = atom_probe.cut_tip(
    alloy, (0, 0, 1), 40, 110, shank_angle=1.5, center=middle - [0, 0, 15]
)
samples = {"tip": tip}
for field in (1.6, 2.4):
    hits = atom_probe.evaporate(tip, {"Al": 1.9, "Sc": field}, 14000)
    samples[f"{field} V/Å"] = atom_probe.reconstruct(
        hits, atomic_volume=16.6, compression=1.2, radius=42, shank_angle=1.5
    )

with plot.style():
    fig, axes = plot.figure("double", 62, ncols=3)
    for ax, (name, sample) in zip(axes, samples.items()):
        x, y, z = sample["positions"].T
        for element in ("Al", "Sc"):
            slab = (abs(y) < 4) & (sample["element"] == element)
            ax.plot(x[slab], z[slab], ".", ms=2, mew=0)
        ax.set(
            aspect="equal", title=name, xlabel="x (Å)", xlim=(-40, 40), ylim=(-60, 2)
        )
    axes[0].set_ylabel("z (Å)")
    plot.save(fig, "images/atom-probe-precipitate", formats=("png",))
```

![针尖中的析出相和两次重构的结果](images/atom-probe-precipitate.png)

*穿过中间的 8 Å 厚切片：原来的针尖，以及析出相蒸发场为 1.6 和 2.4 V/Å 时的重构结果，铝的蒸发场为 1.9 V/Å。蒸发场较低的析出相会形成凹坑，使离子会聚，所以它的原子过密，并与铝混在一起。蒸发场较高时，析出相凸出表面，看上去宽了 1.5 倍。*

两次重构用的参数相同。对同样形状的纯铝针尖，用这组参数得到的原子位置，垂直于轴的平均误差为 1.5 Å，深度方向为 0.8 Å。

## 针尖要多大 { #how-large-a-tip }

针尖必须比蒸发掉的部分长。半球随着蒸发向下移动，所以要蒸发到深度 $h$，`length` 大约需要 `radius` + $h$ + 20 Å。如果针尖太短，`evaporate` 会警告针尖已经用完。半径 60 Å 的 fcc 铝针尖，每蒸发 1 Å 深度约失去 700 个原子。

原子以下，针尖由一段没有原子的圆锥延续，这就是针身，它同样带电荷。针身的长度 `shank` 以半径为单位。

带电荷的原子越多，也就是针尖的表面积越大，每个离子的计算时间就越长。第一个例子中约有 5,000 个原子带电荷，在 Apple M5 的四个核上，每个离子需要 0.8 ms。

`device="cuda"` 让 `evaporate` 在 GPU 上运行。在 Tesla V100 上，每个离子需要 0.5 到 1 ms，几乎与针尖的大小无关：

| 半径 | 电荷数 | Tesla V100 | 4 核 | 38 核 |
|---|---|---|---|---|
| 30 Å | 2,800 | 0.5 ms | 1.9 ms | 1.0 ms |
| 60 Å | 7,200 | 0.5 ms | 4.7 ms | 1.7 ms |
| 150 Å | 31,000 | 0.7 ms | 21 ms | 4.4 ms |
| 300 Å | 107,000 | 1.0 ms | 77 ms | 13 ms |

*铝针尖上每个离子的计算时间，针尖比半径长 60 Å。CPU 属于同一个节点，是两颗 Intel Xeon E5-2698 v4，共 40 核。*

电荷少于大约 4,000 个时，Apple M5 的四个核比这块 GPU 更快。GPU 用双精度计算，而消费级 GPU 的双精度很慢，所以加速较小。得到的离子和次序都与 CPU 相同，直到舍入误差在晶体的两个等价位置之间作出选择为止。

## 压缩因子和半径 { #compression-and-radius }

`reconstruct` 需要图像压缩因子 $\xi$ 和针尖的半径。对实测的击中点，按下面的顺序求出它们：

1. **由两个极点求压缩因子。** 在图上找出晶体的极点。设某个极点与针尖轴的夹角为 $\theta$，在探测器上看到的角度为 $\theta'$，则

    $$
    \xi = 1 - \cos\theta + \frac{\sin\theta}{\tan\theta'} .
    $$

2. **由晶面间距求半径。** 先猜一个半径做重构。在极点附近，原子面的间距必须等于晶体的面间距。深度与 $1/(\eta R^2)$ 成正比，$\eta$ 是探测器的效率。

半径有三种给法：测量较短时用一个数；针尖随深度变钝时，用 `radius` 加 `shank_angle`；要让半径跟随电压变化时，用 `field_factor` 加 `evaporation_field`。模拟中的电压在离子之间会跳动，所以模拟结果要用前两种。

实验测得的击中点按记录的顺序放进 `DetectorHits`。如何从文件读取，见[实测文件](#measured-files)：

```python
rng = np.random.default_rng(0)
x, y = rng.normal(0, 12, (2, 1000))  # mm，这里只作示例
measured = atom_probe.DetectorHits(
    x, y, flight_length=90, element=["Al"] * 1000, voltage=np.linspace(4.0, 4.2, 1000)
)
sample = atom_probe.reconstruct(
    measured,
    atomic_volume={"Al": 16.6},
    compression=1.65,
    field_factor=3.3,
    evaporation_field=1.9,
    efficiency=0.57,
)
sample  # System: 1000 atoms (Al1000)
```

## 实测文件 { #measured-files }

原子探针的数据以 [POS 和 ePOS 文件](../reference/formats/pos.md)的形式给出，用 `mdapy.io.read` 读取。POS 文件包含每个离子重构后的位置和质荷比，但没有元素。元素要靠范围文件（range file）来确定，它说明质谱的哪一段属于哪种离子。`read_ranges` 读取 RRNG 和 RNG 两种格式的范围文件，`Ranges.atoms` 再为每个离子给出元素：

```python
from mdapy.elements import atomic_masses
from mdapy.io import read, write

# 与仪器写出的文件相同，这里由上面的重构结果生成
probe = samples["2.4 V/Å"]
charge = np.where(probe["element"] == "Sc", 2, 1)
late = rng.exponential(0.05, len(probe))  # 离开得晚的离子看上去更重
mass = atomic_masses(probe["element"]) / charge
write("alloy.pos", probe.with_columns(mass_to_charge=mass + late))
with open("alloy.rrng", "w") as f:
    f.write("""\
[Ions]
Number=2
Ion1=Al
Ion2=Sc
[Ranges]
Number=2
Range1=22.4 22.7 Vol:0.02500 Sc:1 Color:D32B48
Range2=26.9 27.2 Vol:0.01661 Al:1 Color:7BB4F5
""")

ions = read("alloy.pos")  # 位置和 mass_to_charge
ranges = atom_probe.read_ranges("alloy.rrng")
atoms = ranges.atoms(ions)  # 带有 element 和 ion 列

with plot.style():
    fig, ax = plot.figure("single", 55)
    ax.hist(ions["mass_to_charge"], bins=np.arange(22, 28, 0.02), color="0.3")
    for low, high, name, color in zip(
        ranges.low, ranges.high, ranges.name, ranges.color
    ):
        ax.axvspan(low, high, color=f"#{color}", alpha=0.4, lw=0, label=name)
    ax.set(xlabel="mass / charge (Da)", ylabel="ions", yscale="log")
    ax.legend()
    plot.save(fig, "images/atom-probe-spectrum", formats=("png",))
```

![质谱和其中的范围](images/atom-probe-spectrum.png)

*文件的质谱，有颜色的部分是两个范围。这里钪离子带两个电荷，所以出现在其质量一半的位置。两个峰尾部的离子落在范围之外，没有元素。*

`atoms` 只包含落在范围内的离子。AlO 这样的分子离子会变成同一位置上的一个铝原子和一个氧原子，所以成分是对的，但这两个原子之间的距离为零。`ion` 列说明哪些原子属于同一个离子。使用范围文件之前，请先看一看质谱，因为范围是手工选定的，不同的人选得不一样。

ePOS 文件还包含探测器上的击中点和电压，可以用自己的参数重新做一次重构：

<!-- skip-test -->
```python
atoms = ranges.atoms(read("measured.epos"))
measured = atom_probe.DetectorHits(
    atoms["detector_x"],
    atoms["detector_y"],
    flight_length=90,
    element=atoms["element"],
    voltage=atoms["voltage"] + atoms["pulse_voltage"],
)
```

使用电压脉冲时，离子在两个电压之和下离开。使用激光脉冲时，`pulse_voltage` 为零。文件中没有飞行距离，请查阅仪器的说明。

## 离子如何出发 { #the-start-of-an-ion }

默认情况下，离子从原子所在的位置由静止出发。这时它的路径只取决于针尖的形状，与电压、离子的电荷和质量都无关。这样得到的极点之间的空白线比实测图上的更清晰。[Shaikh 等 (2026)](../reference/references.md#shaikh2026) 描述了两种使它们变模糊的效应，两者都带有沿表面的随机能量：

- `Lateral(mean, spread)` 让离子沿表面的随机方向出发。对铝，他们得到的平均值为 0.3 eV，标准差为 0.095 eV。
- `RollUp(mean, spread)` 先把原子移到电荷最大的近邻上方，离子从那里出发，并继续沿同一方向运动。对镍，他们得到的两个数都是 0.155 eV。

这些能量对应 1 kV 的电压。偏转的角度取决于能量除以电荷和电压，所以要同时给出 `voltage=1.0`：

```python
blurred = atom_probe.evaporate(
    tip,
    {"Al": 1.9, "Sc": 1.9},
    500,
    emission=atom_probe.Lateral(0.3, 0.095),
    voltage=1.0,
)
```

`temperature` 大于 0 时，电场最大的原子不一定最先离开，原子按各自的速率以随机次序离开。

## 丢失和噪声 { #loss-and-noise }

探测器只记录大约一半的离子，位置也有误差。`degrade` 不需要针尖，直接把这两种影响加到结构上。想知道有序或团簇在测量中还能剩下多少，这样就够了。[He 等 (2024)](../reference/references.md#he2024) 用这个模型研究合金的短程有序，保留 57 % 的离子，垂直于轴的误差为 2.5 Å，深度误差为 1 Å：

```python
from mdapy.analysis import WarrenCowley

rng = np.random.default_rng(1)
alloy = build_crystal("l1_2", 3.6, elements=("Al", "Ni"), repeat=30)
element = np.array(alloy["element"])
some = rng.random(len(alloy)) < 0.6
element[some] = rng.permutation(element[some])  # 失去一部分有序
alloy = alloy.with_columns(element=element)
order = WarrenCowley(cutoff=3.05)
order.compute(alloy)["Al", "Ni"]  # -0.052
for lateral, depth in ((0, 0), (1.0, 0.5), (2.5, 1.0)):
    seen = atom_probe.degrade(alloy, efficiency=0.57, lateral=lateral, depth=depth)
    order.compute(seen)["Al", "Ni"]  # 依次为 -0.051、-0.013、-0.004
```

只要按距离统计近邻，单是丢失离子不会改变这个参数。如果改为统计固定个数的最近邻，缺少原子时就会有一部分来自第二近邻壳层，有序看上去就更弱。噪声会掩盖大部分有序。掩盖多少取决于有序本身，所以要用与样品有序情况相同的模型来校准。

## 参数 { #parameters }

`cut_tip(system, direction, radius, length, *, shank_angle=0.0, center=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | System | | | 原子。周期性体系会重复到足以容纳针尖 |
| `direction` | float64 元组 | | | 成为针尖轴的笛卡尔方向 |
| `radius` | float64 | | Å | 半球的半径 |
| `length` | float64 | | Å | 针尖的长度，包括半球 |
| `shank_angle` | float64 | 0.0 | ° | 轴与侧面的夹角，小于 45 |
| `center` | float64 元组 | None | Å | 体系中成为半球中心的点。None 为盒子的中心 |

`evaporate(tip, evaporation_fields, count, *, charge_states=1, emission=None, voltage=None, temperature=0.0, barrier=1.0, shank=60.0, shank_angle=None, half_angle=45.0, flight_length=100.0, fixed=None, cutoff=None, coordination=None, seed=0, device="cpu", progress=None, cancel=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `tip` | System | | | 原子，必须连成一块，轴沿 z，尖端朝上 |
| `evaporation_fields` | 字典或 (N,) float64 | | V/Å | 每种元素或每个原子的蒸发场。文献表格多用 V/nm：10 V/nm = 1 V/Å |
| `count` | int64 | | | 离子数。为 0 时只计算针尖的电场 |
| `charge_states` | float64、字典或 (N,) float64 | 1 | e | 离子的电荷，只在给出 `emission` 时有影响 |
| `emission` | Lateral 或 RollUp | None | eV | [离子如何出发](#the-start-of-an-ion)。None 为由静止出发 |
| `voltage` | float64 | None | kV | 与 `emission` 的能量相比较的电压。None 为每个离子离开时的电压 |
| `temperature` | float64 | 0.0 | K | 大于 0 时，原子按速率以随机次序离开 |
| `barrier` | float64 | 1.0 | eV | 没有电场时的势垒，用于计算速率 |
| `shank` | float64 | 60.0 | 半径 | 原子以下圆锥的长度。None 为没有圆锥，用于孤立的颗粒 |
| `shank_angle` | float64 | None | ° | 这段圆锥的角度。None 为传给 `cut_tip` 的角度 |
| `half_angle` | float64 | 45.0 | ° | 探测器的边缘。超出的离子也保留，其 `detected` 为 False |
| `flight_length` | float64 | 100.0 | mm | 到探测器的距离 |
| `fixed` | (N,) bool | None | | 永不离开的原子。None 为最下面的一层，厚 5.66 倍最近邻距离 |
| `cutoff` | float64 | None | Å | 小于这个距离的原子互为近邻。None 为最近邻距离的 1.3 倍 |
| `coordination` | int64 | None | | 内部原子的近邻数。None 为出现最多的数 |
| `seed` | int64 | 0 | | 随机数的种子 |
| `device` | str | `"cpu"` | | `"cuda"` 使用 NVIDIA 或 AMD 的 GPU |
| `progress`、`cancel` | callable、CancelToken | None | | [进度与取消](../structures/parallelism.md) |

`cutoff` 和 `coordination` 的默认值能找到 fcc、hcp、bcc 和金刚石结构的表面，也能找到 Cu-Zr 玻璃的表面。其他结构要把 `cutoff` 取在两个近邻壳层之间。

`reconstruct(hits, *, atomic_volume, compression, radius=None, shank_angle=None, field_factor=None, evaporation_field=None, efficiency=1.0, half_angle=None, form="wide")`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `hits` | DetectorHits | | | 离子，按离开的先后排列。只用探测到的离子 |
| `atomic_volume` | float64 或字典 | | Å³ | 一个原子的体积，所有元素共用一个值，或每种元素一个值 |
| `compression` | float64 | | | 图像压缩因子 $\xi$，从 1 到 2 |
| `radius` | float64 | None | Å | 针尖的半径；给出 `shank_angle` 时，为第一个离子离开时的半径 |
| `shank_angle` | float64 | None | ° | 半径随深度增大所对应的角度 |
| `field_factor`、`evaporation_field` | float64 | None | 无、V/Å | 半径跟随电压：$R = V/(k F)$ |
| `efficiency` | float64 | 1.0 | | 落在探测器边缘以内的离子中，被记录的比例 |
| `half_angle` | float64 | None | ° | 圆形探测器边缘处的角度。None 为最外面的离子的角度 |
| `form` | str | `"wide"` | | `"wide"` 对任何角度都准确，`"small-angle"` 是用于窄探测器的经典形式 |

`degrade(system, *, efficiency=1.0, lateral=0.0, depth=0.0, direction=(0, 0, 1), seed=0)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `efficiency` | float64 | 1.0 | | 原子被保留的概率 |
| `lateral` | float64 | 0.0 | Å | 在垂直于 `direction` 的每个轴上，位移的标准差 |
| `depth` | float64 | 0.0 | Å | 沿 `direction` 的位移的标准差 |
| `direction` | float64 元组 | (0, 0, 1) | | 针尖的轴在体系中的方向 |
| `seed` | int64 | 0 | | 随机数的种子 |

`read_ranges(path)` 和 `write_ranges(path, ranges)` 由扩展名 `.rrng` 或 `.rng` 确定格式。也可以自己构造范围：`Ranges(low, high, composition, name=None, volume=None, color=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `low`、`high` | (K,) float64 | | Da | 每个范围的上下限。包括 `low`，不包括 `high` |
| `composition` | K 个字典 | | | 离子中的原子，例如 `{"Al": 1, "O": 1}`。噪声为空字典 |
| `name` | K 个 str | None | | 名称。None 时用化学式 |
| `volume` | (K,) float64 | None | Å³ | 离子的体积，未知时为 0。None 时全部为 0 |
| `color` | K 个 str | None | | 六位十六进制数，或 None |

## 结果 { #results }

`evaporate` 返回 `DetectorHits`，每个离子一项，按离开的先后排列。`hits[mask]` 选出一部分离子。`hits.map(bins=200, width=None)` 统计每个方格内探测到的离子数，返回计数（第一维沿 x）和以 mm 为单位的方格边界。

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `x`、`y` | (M,) float64 | mm | 在探测器上的位置。离子不飞向探测器时为 NaN |
| `detected` | (M,) bool | | 离子是否在 `half_angle` 以内 |
| `element` | (M,) str | | 元素，针尖有这一列时才有 |
| `voltage` | (M,) float64 | kV | 离子离开时的电压 |
| `direction` | (M, 3) float64 | | 飞行结束时的方向 |
| `atom` | (M,) int64 | | 原子在针尖中的索引 |
| `site` | (M, 3) float64 | Å | 原子在针尖中的位置 |
| `flight_length` | float64 | mm | 到探测器的距离 |
| `remaining` | System | | 剩下的针尖，带有 `atom` 列（在原针尖中的索引）和 `surface_field` 列（V/Å）。内部原子的电场为 NaN |

`cut_tip`、`reconstruct` 和 `degrade` 返回 `System`。在针尖和重构结果中，尖端位于原点，样品在它下方。如果击中点带有 `element`、`voltage` 和 `atom`，重构结果也有这几列。最后一个函数的结果有 `atom` 列，即原体系中的索引。

`Ranges` 有 `low`、`high`、`composition`、`name`、`volume` 和 `color` 这几个属性。`ranges.atoms(ions)` 返回 `System`，带有离子原有的各列、`element` 列和 `ion` 列（离子的索引）。`ranges.find(mass_to_charge)` 返回每个数值所在范围的索引，不在任何范围内时为 -1。

## 错误 { #errors }

以下情况抛出 `InvalidParameter`：

- 针尖的盒子是周期性的，或针尖没有连成一块；
- 某种元素没有蒸发场。MDAPY 不带数据表，因为文献中的数值各不相同；
- 没有可以离开的原子，或没有近邻数少于 `coordination` 的原子；
- 针尖不是由 `cut_tip` 得到的，设了 `shank` 却没有给 `shank_angle`；
- `reconstruct` 没有得到半径，或得到不止一个；有离子在 `half_angle` 以外；或探测器的边缘超出了球冠的侧面；
- 范围为空或互相重叠，或组成中有不是元素的内容；
- 某个数超出允许的范围。

范围文件不符合格式时抛出 `FileFormatError`，并指出是哪一行；文件名既不以 `.rrng` 也不以 `.rng` 结尾时抛出 `UnsupportedFormat`。POS 和 ePOS 文件的错误见[它们的页面](../reference/formats/pos.md#errors)。

电荷不收敛时抛出 `CalculationFailed`，有原子几乎重合时会出现这种情况；GPU 的显存放不下这些电荷时抛出 `MemoryError`。针尖用完，或有离子落回针尖时，`evaporate` 发出警告。落回针尖的离子算作没有探测到。

## 定义 { #definition }

**电荷。** 表面原子和针身的各个面元带电荷 $q_i$，使它们都处于针尖的电压 $V$：

$$
\frac{1}{4\pi\varepsilon_0}\Bigl(\sum_{j\ne i}\frac{q_j}{r_{ij}} + \frac{3.921}{\sqrt{A_i}}\,q_i\Bigr) = V .
$$

第二项是电荷在自身位置产生的势。取这个值时，平面上的电荷点阵与光滑的带电平面等效。$A_i$ 是一个原子的面积，等于 $\sqrt3 d^2/2$，$d$ 是最近邻距离。[Rolland 等 (2015)](../reference/references.md#rolland2015)、[Klaes 等 (2021)](../reference/references.md#klaes2021) 和 [Shaikh 等 (2026)](../reference/references.md#shaikh2026) 的模型同样在每个表面原子上放一个电荷，由关于表面电场的 Robin 方程求电荷，而 MDAPY 要求各处的势相等。

**表面。** 开始时，如果一个原子的近邻比内部原子少，并且偏离周围原子的中心超过 $d$ 的四分之一，它就属于表面。之后，每个离开的原子的近邻都加入表面。法向 $\mathbf n_i$ 从 $2.55d$ 以内的原子的中心指向该原子。

**次序。** 原子上方的电场为 $F_i = 2\,\mathbf n_i\cdot\mathbf E_i$，$\mathbf E_i$ 是其他电荷在该原子处的电场。所有电场都与 $V$ 成正比。$f_i = F_i/F_{\mathrm e,i}$ 最大的原子离开，这时的电压使它的电场达到蒸发场 $F_{\mathrm e,i}$。温度为 $T$ 时，原子离开的概率为

$$
p_i \propto \exp\Bigl[-\frac{C}{k_{\mathrm B}T}\Bigl(1-\frac{f_i}{f_{\max}}\Bigr)\Bigr],
$$

$C$ 是 `barrier`。每个离子离开后，重新求解 $5.66d$ 以内的电荷。离开的原子每达到电荷数的四分之一，就把全部电荷一起重新求解。在两次全部求解之间，电场的误差为 0.1 到 0.3 %。

**飞行。** 用 Dormand 和 Prince 的自适应方法积分离子在电荷电场中的运动方程，直到距离达到针身长度的 30 倍。方向的误差约为 10⁻³ 度。

**重构。** 在角度 $\theta'$ 处看到的离子，来自半径为 $R$ 的球冠上角度为 $\theta = \theta' + \arcsin[(\xi-1)\sin\theta']$ 的位置（[Gault 等 (2011)](../reference/references.md#gault2011)）。每个离子使球冠下移

$$
\Delta h = \frac{\Omega/\eta + (S_{\mathrm{cap}}-S)\,\Delta R}{S},\qquad
S = \pi R^2\sin^2\theta_{\mathrm D},\quad S_{\mathrm{cap}} = 2\pi R^2(1-\cos\theta_{\mathrm D}),
$$

其中 $\Omega$ 是原子体积，$\eta$ 是效率，$\theta_{\mathrm D}$ 是探测器边缘对应的角度。$S$ 是球冠沿轴投影的面积，因为球冠下移前后所夹的体积等于这个面积乘以下移的距离。这样，理想投影能准确还原。原子放在 $z = -h - R(1-\cos\theta)$ 处。在 `"small-angle"` 形式中（[Gault 等 (2008)](../reference/references.md#gault2008)），到轴的距离为 $\xi R\tan\theta'$。

电荷与导体椭球的电场和 NumPy 的稠密求解做过对比，飞行与解析的 Coulomb 轨道做过对比，有限温度下的次序与上面的概率做过对比。

!!! quote "请引用"
    在表面原子上放置电荷的模拟请引用 [Rolland 等 (2015)](../reference/references.md#rolland2015)，`Lateral` 和 `RollUp` 请引用 [Shaikh 等 (2026)](../reference/references.md#shaikh2026)，重构请引用 [Gault 等 (2011)](../reference/references.md#gault2011)，`degrade` 请引用 [He 等 (2024)](../reference/references.md#he2024)。

## 另见 { #see-also }

- [POS 和 ePOS](../reference/formats/pos.md) 介绍原子探针的文件。
- [Warren–Cowley 参数](warren-cowley.md)衡量化学短程有序。
- [空间分箱](spatial-binning.md)计算成分分布。
- [扫描透射电子显微术](scanning-microscopy.md)显示同一结构中的原子列。

<!-- translated from 4d5dac2df6cf -->
