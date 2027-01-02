# 离子射程与沟道效应 { #ranges-of-ions-and-channeling }

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md)</p>

给半导体掺杂、在金刚石中制造色心、有意让金属产生辐照损伤，都要把快速离子射入晶体。想知道离子能走多深，用 `ion_ranges`。它把离子一个一个射入靶材，跟踪每个离子，直到它停下或者离开。结果包括每个离子的深度、它在不同深度把多少能量给了原子和电子，以及它撞到了哪些原子。

靶材是真实的原子结构，所以离子可以沿原子列之间的沟道（channel）前进。在沟道里，离子比在其他方向上走得深得多，你可以看出样品要倾斜多少才能避开沟道。每个离子受到周围所有原子的作用，但原子之间没有相互作用。因此计算一个离子大约只要一毫秒，而完整的模拟要几分钟。这种方法适用于大约 1 keV 以上的能量。

下面的例子把 4 keV 的氮离子射向 300 K 金刚石的 (001) 表面，样品分别不倾斜、倾斜 7° 和倾斜 20°：

```python
import numpy as np
import polars as pl

from mdapy.build import build_crystal
from mdapy.simulation.ion_ranges import Layer, debye_displacement, ion_ranges
from mdapy.visualization import plot

diamond = build_crystal("diamond", 3.567, elements="C")
options = {
    "stopping": "lindhard-scharff",
    "displacements": {"C": debye_displacement("C", 1880.0, 300.0)},  # 0.043 Å
}
runs = {
    tilt: ion_ranges(diamond, "N", 4000.0, 4000, direction=(tilt, 0.0), **options)
    for tilt in (0.0, 7.0, 20.0)
}
for tilt, run in runs.items():
    print(f"{tilt:2.0f}°: {run.mean_depth:.0f} ± {run.mean_depth_error:.0f} Å")
#  0°: 171 ± 1 Å,  7°: 81 ± 1 Å, 20°: 72 ± 1 Å

dose = 1e13  # 每 cm² 的离子数
edges = np.arange(0.0, 400.0, 3 * 3.567)  # 每个区间含同样多的原子面
with plot.style():
    fig, (a, b) = plot.figure("double", 65, ncols=2)
    for tilt, run in runs.items():
        profile = run.profile(edges).filter(pl.col("stopped") > 0)
        a.semilogy(
            profile["depth"], dose * 1e8 * profile["stopped"], label=f"{tilt:g}°"
        )
    a.set(xlim=(0, 400), ylim=(1e16, 3e19))
    a.set(xlabel="Depth (Å)", ylabel="Nitrogen (cm$^{-3}$)")
    a.legend(title="Tilt")
    for tilt, style in ((0.0, "--"), (7.0, "-")):
        profile = runs[tilt].profile(edges)
        b.plot(profile["depth"], profile["nuclear"], style, color="C0")
        b.plot(profile["depth"], profile["electronic"], style, color="C1")
    b.plot([], [], color="C0", label="To atoms")
    b.plot([], [], color="C1", label="To electrons")
    b.set(xlim=(0, 300), ylim=(0, None))
    b.set(xlabel="Depth (Å)", ylabel="Energy loss (eV/Å)")
    b.legend()
    plot.save(fig, "images/ion-ranges", formats=("png",))
```

![三种倾角下氮在金刚石中的深度分布，以及不同深度处损失给原子和电子的能量](images/ion-ranges.png)

*左：每 cm² 注入 10¹³ 个离子时氮的浓度。不倾斜时，许多离子沿 ⟨001⟩ 沟道前进，停得深得多。右：一个离子在不同深度给原子和电子的能量，实线为倾斜 7°，虚线为不倾斜。*

使用这样的数值之前，请先读下面两节。射程准不准，取决于你提供的电子阻止本领。

## 选择电子阻止本领 { #stopping }

离子以两种方式损失能量。一种是推开原子，计算会跟踪这个过程；另一种是受到电子的摩擦而减速。这种摩擦就是电子阻止本领，必须由你提供，有两种形式：

- **一张表**，即这种离子在你的靶材中的阻止本领 `{"B": (energies, values)}`，单位是 eV 和 eV/Å，与 [`ElectronicStopping`](electronic-stopping.md) 接受的形式相同。表可以从 SRIM 导出，可以用测量值，也可以用 [TDDFT](../dft/electronic-stopping.md) 计算。从 LAMMPS 文件读入的 `ElectronicStopping` 也能用。
- **`"lindhard-scharff"`**，即 [Lindhard 和 Scharff (1961)](../reference/references.md#lindhard1961) 的公式。它不需要数据，但对有些离子可能偏差很大。

硅中的硼就是这样的离子。下面让硼以 80 keV 射入硅，倾角 7°、转角 30°，与一次测量相同。第一次计算用公式，第二次用一张表，表中的数值是公式的 1.6 倍：

```python
from mdapy import units
from mdapy.elements import atomic_masses

silicon = build_crystal("diamond", 5.431, elements="Si")
shaking = {"Si": debye_displacement("Si", 519.0, 300.0)}  # 0.079 Å
beam = {"displacements": shaking, "direction": (7.0, 30.0)}

# 硼在硅中的公式，与速度成正比
bohr, e2, v0 = 0.529177, 14.399645, 21876.9  # Å, eV Å, Å/ps
density = 8 / 5.431**3  # 每 Å³ 的原子数
area = 8 * np.pi * e2 * bohr * 5 ** (7 / 6) * 14 / (5 ** (2 / 3) + 14 ** (2 / 3)) ** 1.5
energies = np.geomspace(100.0, 1e5, 200)
speeds = np.sqrt(2 * energies / (atomic_masses(["B"])[0] * units.AMU_A2_PER_PS2_TO_EV))
table = (energies, 1.6 * density * area * speeds / v0)

formula = ion_ranges(silicon, "B", 80e3, 600, stopping="lindhard-scharff", **beam)
stronger = ion_ranges(silicon, "B", 80e3, 600, stopping={"B": table}, **beam)
formula.mean_depth, stronger.mean_depth
# 3355 和 2517 Å，误差各约 1 %
```

测得的平均深度是 2579 Å（[Nordlund 等 2025](../reference/references.md#nordlund2025)）。用公式时，硼的深度偏大 30 %。所以只要有可能，就提供一张表。如果你有测得的深度分布，也可以找出能与它符合的系数。在这里，同一个系数 1.6 对另一个能量也适用：15 keV 的硼停在 632 Å，测得的深度是 638 Å。

能量低于表中第一个值时，阻止本领与离子的速度成正比。表的能量上限不能低于离子的能量。离子速度超过 Bohr 速度的 \(Z_1^{2/3}\) 倍时，公式不成立，MDAPY 会拒绝使用它。

## 沟道中的阻止本领 { #local }

阻止本领的表是对整个晶体的平均。沟道中央的电子较少，离子在那里损失的能量也较少。设置 `local` 后，摩擦随离子所在位置的电子密度变化。MDAPY 用自由原子计算这个密度，再调整阻止本领的大小，使它在晶体中的平均值仍等于你的表。因此，没有沟道的方向变化很小。

`local` 是一个数时，表示密度的幂次。50 keV 的钨离子沿钨的 ⟨001⟩ 沟道前进，可以看出这有多重要：

```python
tungsten = build_crystal("bcc", 3.165, elements="W")
channel = {
    "stopping": "lindhard-scharff",
    "displacements": {"W": debye_displacement("W", 310.0, 300.0)},
    "divergence": 0.06,  # 度
}
deepest = {}
for local in (None, 2 / 3):
    run = ion_ranges(tungsten, "W", 50e3, 3000, local=local, **channel)
    deepest[local] = np.quantile(run.ions["depth"], 0.999)
# 不用 local 时 1149 Å，幂次 2/3 时 3172 Å
```

测量中，每一千个离子有一个超过 3289 Å，误差为 3 %（Eriksson 等在 1967 年测得，引自 [Sand 等 2019](../reference/references.md#sand2019)）。幂次 2/3 对应慢离子在稀薄电子气中的情形。它只与这一次测量比较过，所以默认值是 `None`，即阻止本领处处相同。如果你关心沟道中的深度，请用 [TDDFT](../dft/electronic-stopping.md) 分别计算沿沟道和偏离沟道的阻止本领，再选择符合的幂次。也可以给出一张表 `(densities, factors)`，密度的单位是每 Å³ 的电子数。系数只有相对大小起作用，因为 MDAPY 会统一缩放。

## 寻找沟道 { #channeling-map }

想知道哪些方向是敞开的，可以计算许多倾角和转角下的平均深度。画这样一张图，每个方向一百个离子就够了：

```python
tilts, twists = np.arange(0.0, 31.0, 2.5), np.arange(0.0, 46.0, 7.5)
beams = np.stack(np.meshgrid(tilts, twists, indexing="ij"), axis=-1).reshape(-1, 2)
each = np.repeat(beams, 100, axis=0)  # the tilt and the twist of every ion
run = ion_ranges(diamond, "N", 4000.0, len(each), direction=each, **options)

stopped = run.ions["fate"].to_numpy() == "stopped"
depths = np.where(stopped, run.ions["depth"], np.nan)
depths = np.nanmean(depths.reshape(len(tilts), len(twists), 100), axis=2)
with plot.style():
    fig, ax = plot.figure("single", 62)
    image = ax.pcolormesh(tilts, twists, depths.T, shading="nearest")
    fig.colorbar(image, ax=ax, label="Mean depth (Å)")
    ax.set(xlabel="Tilt (°)", ylabel="Twist (°)")
    plot.save(fig, "images/ion-ranges-map", formats=("png",))
```

![氮在金刚石中的平均深度随束流倾角和转角的变化](images/ion-ranges-map.png)

*4 keV 氮在金刚石 (001) 中的平均深度。左边的亮条是 ⟨001⟩ 沟道。转角为 45° 时，束流始终位于 {110} 面内，在大多数倾角下离子都走得更深。*

转角让束流绕表面法线转动，从盒子的第一个矢量算起。在这样低的能量下，⟨001⟩ 沟道很宽。倾斜 7° 还没有完全离开它，倾角大于 10°、转角小于 30° 更好。`direction` 可以给每个离子一对角度，所以整张图只需调用一次。只要不改变 `seed`，每次调用使用同样的随机数。

## 描述靶材 { #target }

盒子的前两个矢量位于表面内，结构沿这两个方向必须是周期的。离子从第三个矢量的起点一侧射入。如果盒子沿第三个矢量也是周期的，晶体就没有尽头；否则它是一层薄膜，离子可以穿过。想用别的表面，可以设置 [`build_crystal`](../structures/build/crystals.md) 的 `orientation`。

多层靶材用 `Layer` 的列表表示，从表面向下排列。各层之间不需要匹配，因为每一层都按自己的周期重复。下面在金刚石上盖 20 Å 的无序碳。这个例子里的原子位置是随机的，实际计算请用[熔化再淬火](../examples/index.md)的模拟得到结构：

```python
import mdapy

rng = np.random.default_rng(1)
places = rng.random((1000, 3)) * 20.0
disordered = mdapy.System(places, np.eye(3) * 20.0, elements="C")
cover = Layer(disordered, thickness=20.0, shift_images=True)
covered = ion_ranges([cover, Layer(diamond)], "N", 4000.0, 4000, **options)
covered.mean_depth  # 97 Å，没有覆盖层时 171 Å
```

离子还没有到达晶体，就已经被覆盖层散射，能进入沟道的离子就少了。

每个非晶结构都要设置 `shift_images=True`。否则，小盒子的周期镜像一个接一个正好排齐，形成并不存在的沟道。设置之后，MDAPY 把每个镜像沿表面方向随机平移，对每个离子的平移都不同。

原子的振动有三种描述方式：

- `displacements={"Si": 0.079}` 给定沿一个坐标轴的均方根位移。`debye_displacement(element, debye_temperature, temperature)` 用德拜模型计算它。
- 如果原子在某个方向上振动更大，用单位为 Å² 的 (3, 3) 矩阵代替这个数。[`PhononBands.thermal_displacements`](../properties/phonons.md) 返回这样的矩阵。
- `displacements=None` 让原子留在原来的位置。它适合分子动力学轨迹中的帧：传入一组盒子相同的体系，每个离子随机遇到其中一个。

一个离子不会给下一个离子留下损伤，所以结果对应低剂量。

## 使用反冲原子 { #recoils }

`recoils` 列出得到至少 `recoil_threshold` 能量的原子，默认 10 eV。级联碰撞就从这些原子开始。想模拟其中一个级联，把它的能量和方向传给 [`set_pka`](running.md)：

```python
run = runs[7.0]
hard = run.recoils.sort("energy", descending=True)
hard.row(0, named=True)  # 得到能量最多的原子，以及它的能量和方向
len(run.recoils) / len(run.ions)  # 平均每个离子 25 个原子
run.ions.select("nuclear", "electronic").mean()  # 3263 eV 给原子，735 eV 给电子
```

MDAPY 不把反冲原子换算成离位原子数。请对 `energy` 列使用你信任的公式。

## 在 GPU 上计算大量离子 { #gpu }

稀少的事件需要很多离子，例如沿沟道走得最深的那几个。用 `device="cuda"` 可以让离子在 GPU 上飞行，NVIDIA 和 AMD 的都可以，需要先安装 [MDAPY 的 GPU 部分](../getting-started/installation.md#on-a-gpu)：

<!-- skip-test -->
```python
many = ion_ranges(diamond, "N", 4000.0, 1_000_000, device="cuda", **options)
```

下表是每秒能算多少个离子：

| 离子 | 32 个 CPU 核 | NVIDIA V100 | AMD MI250X 的一半 |
|---|---|---|---|
| 4 keV 的 N 射入金刚石，倾斜 7° | 18 300 | 58 700 | 41 700 |
| 10 keV 的 Si 射入硅，倾斜 20° | 17 500 | 41 900 | 31 300 |
| 15 keV 的 B 射入硅，倾斜 7° | 4 000 | 9 200 | 6 600 |
| 50 keV 的 W 射入钨，沿 ⟨001⟩ | 5 600 | 16 500 | 12 200 |

*GPU 上用 25 万到 200 万个离子测量，CPU 上用 20 万或 80 万个，CPU 是 AMD EPYC 7713。*

一次调用有几千个以上的离子，用 GPU 才划算。因此画沟道图时，应像上面那样把所有方向放进一次调用。在 V100 上，这张图一次调用需要 0.4 秒，分成 91 次调用需要 10 秒。

`seed` 相同时，每个离子在 CPU 和 GPU 上都从同一位置出发，遇到的原子位移也相同。两者都用双精度，但每次碰撞都会放大舍入误差。碰撞次数多了，离子就会走上不同的路径。4 keV 的氮离子射入金刚石，99.7% 停下的位置相差不到 0.001 Å；10 keV 的硅离子射入硅，这个比例是 38%；15 keV 的硼离子飞得更远，几乎没有一个停在同一位置。对大量离子取平均，两者在统计误差内一致。在同一设备上重复同样的调用，得到的离子完全相同。

## 参数 { #parameters }

`mdapy.simulation.ion_ranges.ion_ranges(target, ion, energy, count, *, stopping, displacements, direction=(0.0, 0.0), divergence=0.0, local=None, repulsion=None, mass=None, recoil_threshold=10.0, seed=0, device="cpu", log=None, progress=None, cancel=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `target` | `System`、`Layer` 或两者之一的序列 | | | 靶材的原子，要有 `element` 列。多个体系是同一层的多个帧，多个层组成多层靶材 |
| `ion` | str | | | 离子的元素 |
| `energy` | float64 或 (C,) float64 | | eV | 动能，所有离子相同，或每个离子一个值 |
| `count` | int64 | | | 离子数 |
| `stopping` | 字典、`ElectronicStopping` 或 `"lindhard-scharff"` | | eV、eV/Å | 电子阻止本领，见[上文](#stopping) |
| `displacements` | 字典或 `None` | | Å 或 Å² | 靶材中每种元素沿一个坐标轴的位移，或沿体系坐标轴的位移乘积平均值，(3, 3) float64 矩阵。`None` 表示没有位移 |
| `direction` | (float64, float64) 或 (C, 2) float64 | (0, 0) | ° | 束流偏离表面法线的倾角，以及绕法线的转角；也可以给每个离子各一对 |
| `divergence` | float64 | 0.0 | ° | 离子偏离束流的角度沿两个方向各自的标准差 |
| `local` | float64、两个数组或 `None` | `None` | 1/Å³ | 阻止本领怎样随电子密度变化，见[上文](#local) |
| `repulsion` | 字典或 `None` | `None` | eV、Å | 某些元素对的其他排斥势，见[下文](#repulsion) |
| `mass` | float64 或 `None` | `None` | amu | 离子的质量，用于同位素。`None` 表示该元素的质量 |
| `recoil_threshold` | float64 | 10.0 | eV | `recoils` 中原子的最小能量。离子多、能量高时把它调大，可以节省内存 |
| `seed` | int64 | 0 | | 随机数种子 |
| `device` | `"cpu"` 或 `"cuda"` | `"cpu"` | | 在 CPU 还是 [GPU](#gpu) 上计算 |
| `log` | str、路径、流或 `None` | `None` | | 每批离子写一行到这里，CPU 上每批至少 1000 个，GPU 上至少一百万个 |
| `progress` | 可调用对象或 `None` | `None` | | 以 `progress(done, total)` 的形式调用，参数是离子数 |
| `cancel` | `CancelToken` 或 `None` | `None` | | 取消计算，见[并行](../structures/parallelism.md) |

结果不随线程数变化。

`Layer(atoms, thickness=None, stopping=None, displacements=None, shift_images=False)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `atoms` | `System` 或它的序列 | | | 结构，或它的多个帧 |
| `thickness` | float64 或 `None` | `None` | Å | 结构重复排列，到这个厚度截断。只有最后一层可以是 `None`，此时它没有尽头，或者是只含一份结构的薄膜 |
| `stopping`、`displacements` | 同上 | `None` | | 这一层自己的值。`None` 表示使用调用时给出的值 |
| `shift_images` | bool | `False` | | 把深度方向上的各个镜像沿表面随机平移，用于非晶结构 |

### 排斥势 { #repulsion }

默认情况下，离子与原子按 Ziegler、Biersack 和 Littmark 的通用公式相互排斥。对某个元素对，可以用两种形式给出更好的排斥势：

- `{("B", "Si"): (a, b)}`，a 和 b 各三个数，表示 \(V(r) = \frac{Z_1 Z_2 e^2}{r} \sum_i a_i e^{-b_i r}\)，b 的单位是 1/Å。[Nordlund 等 (2025)](../reference/references.md#nordlund2025) 发表了直到铀的所有元素对的这些数值。他们与硅中 16 个测得的深度分布比较，通用公式平均偏深 3.8 %，各元素对自己的数值平均偏深 1.4 %。
- `{("B", "Si"): (distances, energies)}`，单位为 Å 和 eV 的表，至少四行。

排斥势在降到 0.3 eV 处截断，最远不超过 4 Å。

## 结果 { #results }

`ion_ranges` 返回 `IonRanges`。它的 x 轴是第一层盒子的第一个矢量，z 轴是深度。

| 名称 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `ions` | `polars.DataFrame` | Å、eV | 每个离子一行：`fate`（`"stopped"` 停下、`"reflected"` 反射或 `"transmitted"` 穿透），从射入点算起的 `x` 和 `y`，`depth`，结束时的 `energy` 和 `direction`，给电子和原子的能量 `electronic` 和 `nuclear`，以及路程 `path` |
| `recoils` | `polars.DataFrame` | Å、eV | 每个被撞到的原子一行：`ion`、`layer`、`atom`、`element`、`x`、`y`、`depth`、`energy` 和 `direction` |
| `mean_depth`、`mean_depth_error` | float64 | Å | 停下的离子的平均深度，以及它的标准误差 |
| `straggle`、`lateral_straggle` | float64 | Å | 深度的标准差，以及沿表面一个坐标轴的标准差 |
| `reflected`、`transmitted` | float64 | | 从正面和背面离开的离子所占的比例 |
| `profile(bins=100)` | `polars.DataFrame` | 1/Å、eV/Å | 每个深度区间一行：`depth`、`stopped`、`electronic`、`nuclear` 和它们的标准误差，都是对一个离子的平均。`bins` 是区间数，或以 Å 为单位的区间边界 |
| `energies` | (C,) float64 | eV | 起始能量 |
| `thickness` | float64 | Å | 靶材的厚度，晶体没有尽头时为无穷大 |
| `worst_violation`、`mean_violation` | float64 | | 离子能量收支的误差，相对于离子的能量 |
| `losses`、`loss_width` | (G, B, 2) float64、float64 | eV、Å | `profile` 计算能量损失所用的求和，离子分为 G 组，以及区间的宽度 |

`stopped` 乘以单位面积的离子数就是浓度。给原子的能量是原子刚被撞到之后的动能，没有减去它与近邻的结合能。

## 错误 { #errors }

下列情况会抛出 `InvalidParameter`：

- 靶材沿盒子的前两个矢量不是周期的，或者最后一层以上的某一层没有给厚度；
- `stopping` 中没有这种离子的表，表的能量上限低于离子的能量，或者离子太快，不能用 `"lindhard-scharff"`；
- `displacements` 缺少靶材中的某种元素；
- 薄膜只有一个原子面。此时厚度未知，请改用周期结构并给出厚度；
- `repulsion` 中有不会出现的元素对；
- `device` 是 `"cuda"`，但没有 GPU，或者没有安装 MDAPY 的 GPU 部分。

原子没有 `element` 列时，抛出 `MissingProperty`。能量低于 1000 eV 时会发出警告。

## 这种方法没有考虑的 { #what-the-method-leaves-out }

- **原子之间的结合。** 原子之间没有相互作用，慢离子因此走得太容易。我们用硅中的硅离子，与所有原子都运动的分子动力学做过比较。300 eV 时，在没有沟道的方向上，离子停下的位置深了 3 Å，平均深度是 13 Å，而不是 10 Å。沿 ⟨110⟩ 方向，100 eV 和 300 eV 时的深度都大约是应有值的三倍。能量高时，几个 Å 的差别无关紧要。低于 1 keV 时，请用[分子动力学](running.md)和 [`set_pka`](running.md)。
- **损伤。** 每个离子遇到的都是完好的靶材。剂量高时，损伤会堵住沟道，实际的分布会更浅。
- **电子能量损失的涨落。** 位置和能量相同的离子，损失的能量也相同。这对轻离子影响最大。
- **MeV 能量的背散射谱**。它需要在大量离子中出现一次的罕见碰撞。

## 方法 { #the-method }

离子在截断半径内所有原子的排斥力作用下，按牛顿方程运动。离子靠近时，原子开始运动，它只受离子的作用，离子离开后动能保持不变。这就是反冲相互作用近似（[Beardmore 和 Grønbech-Jensen 1999](../reference/references.md#beardmore1999)；[Nordlund 等 2016](../reference/references.md#nordlund2016)）。每一步的长度不超过离子与它正在接近的原子之间距离的十分之一，也不超过 0.2 Å。

计算不存储晶体。离子靠近一个原子时，才由随机数种子、离子和原子的位置算出这个原子的热位移。因此，无论盒子多小，离子都不会两次遇到同样的环境。

只有在靶材的第一个原子和最后一个原子之间，并且 4 Å 以内有原子时，离子才把能量损失给电子。所以穿过较宽的孔洞时，大部分路程不损失能量，但每侧孔壁外的 4 Å 仍算作固体。只有孔壁很薄（几十 Å）时，这才有影响。使用 `"lindhard-scharff"` 和 `local` 时，原子密度和阻止本领的平均值也只对结构的这一部分计算。

如果离子在 0.5 Å 的路程上动能始终低于 5 eV，就认为它停下了。

我们用三种方式检验了这个方法。一次碰撞中原子得到的能量，与严格的散射积分相差不到 0.45 %。让离子穿过硅薄膜，并在 LAMMPS 中只保留离子与原子之间的力，两者撞到的原子相同，给这些原子的能量相差不到 1.5 %。离子、原子和电子的能量之和等于起始能量：10 keV 的硅在硅中、50 keV 的钨在钨中，平均误差低于 0.01 %，最大误差低于 0.05 %。

<!-- translated from f51dfca611cd -->
