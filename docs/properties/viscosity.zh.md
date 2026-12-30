# 液体的粘度

<p class="runs-on" markdown>**运行环境** CPU · [GPU](../simulation/gpu.md)（势函数在 GPU 上时） · [LAMMPS](../simulation/in-lammps.md)</p>

即使没有外力推动，液体中的应力也在涨落。涨落衰减得越快，液体越容易流动。`viscosity` 做平衡态的[分子动力学](../simulation/running.md)，记录应力，再用 Green–Kubo 关系由应力的时间关联算出剪切粘度和体积粘度。凡是能计算维里的计算器都可以用。

下面以液态铜为例，使用 Zhou 等人的 [EAM](../simulation/potentials/eam.md) 势。先把晶体熔化，再在零压下降到 1600 K：

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.transport import viscosity
from mdapy.simulation import MolecularDynamics

potential = EAM.zhou(["Cu"], device="cuda")


def liquid_copper(temperature):
    # 该温度下的 4000 个原子，盒子取平均体积
    crystal = build_crystal("fcc", 3.75, elements="Cu", repeat=10)
    with MolecularDynamics(crystal, potential, timestep=0.001) as md:
        md.velocities(6000, seed=1)
        npt = {"ensemble": "npt", "pressure": 0.0}
        md.run(20000, temperature=3000, **npt)  # 熔化
        md.run(20000, temperature=(3000, temperature), **npt)  # 降温
        md.run(60000, temperature=temperature, thermo=20, **npt)
        volume = md.thermo["volume"][-1500:].mean()
        liquid = md.system
    scale = (volume / liquid.box.volume) ** (1 / 3)
    return liquid.with_box(liquid.box.matrix * scale, scale_positions=True)


result = viscosity(liquid_copper(1600), potential, 1600, production=250000, runs=4)
result  # Viscosity(shear 2.392 ± 0.055 mPa s, bulk 0.3206 ± 0.011 mPa s at 1602.38 K)
result.shear, result.shear_error  # mPa s
result.shear_time  # 0.49 ps，从这里读取积分
```

`production` 是每次模拟的步数，这里是 250 ps；`runs` 是独立模拟的次数。在一块 V100 上，四次模拟总共用了大约五分钟。

每次都要看一看积分随上限的变化。曲线变平的地方，积分值就是粘度：

<!-- skip-test -->
```python
from mdapy.visualization import plot

with plot.style():
    fig, axes = plot.figure("double", 70, ncols=2)
    for ax, name, label in zip(axes, ("shear", "bulk"), "ab"):
        running = getattr(result, f"{name}_running")
        error = getattr(result, f"{name}_running_error")
        time = getattr(result, f"{name}_time")
        ax.plot(result.times, running)
        ax.fill_between(result.times, running - error, running + error, alpha=0.3, lw=0)
        ax.axvspan(time, 2 * time, color="0.9", zorder=0)
        ax.set(
            xlim=(0, 6),
            ylim=(0, None),
            xlabel="Correlation time (ps)",
            ylabel=f"{name.capitalize()} viscosity (mPa s)",
        )
        plot.panel_label(ax, label)
    plot.save(fig, "images/viscosity-integral", formats=("png",))
```

![液态铜中剪切应力和压强的关联函数积分，先上升，然后保持平坦](images/viscosity-integral.png)

*1600 K 的液态铜。a：剪切应力关联函数的积分。b：压强关联函数的积分，由它得到体积粘度。彩色带是标准误差，随积分上限增大。灰色带是 MDAPY 读取粘度的区间。*

## 粘度与温度 { #viscosity-and-temperature }

对几个温度做循环，就能看出液体冷却时怎样变稠。图中还画出了铜的[实测粘度](../reference/references.md#assael2010)，$\log_{10}(\eta / \text{mPa s}) = -0.4220 + 1393.4\,\text{K}/T$：

<!-- skip-test -->
```python
import numpy as np

results = [
    viscosity(liquid_copper(t), potential, t, production=250000, runs=4)
    for t in (1400, 1500, 1600, 1700, 1800, 1900)
]
t = np.array([r.temperature for r in results])
shear = np.array([r.shear for r in results])
error = np.array([r.shear_error for r in results])
slope, offset = np.polyfit(1 / t, np.log(shear), 1, w=shear / error)
slope * 8.617e-5  # 激活能（eV），0.19

line = np.linspace(1356, 1950)
with plot.style():
    fig, ax = plot.figure("single")
    ax.errorbar(t, shear, error, fmt="o", label="MDAPY, EAM")
    ax.plot(line, np.exp(offset + slope / line), c="C0", lw=0.8)
    ax.plot(line, 10 ** (-0.4220 + 1393.4 / line), "k--", label="measured")
    ax.set(xlabel="Temperature (K)", ylabel="Shear viscosity (mPa s)", ylim=(0, None))
    ax.legend()
    plot.save(fig, "images/viscosity", formats=("png",))
```

![液态铜的剪切粘度随温度的变化，计算值与实测值](images/viscosity.png)

*零压下液态铜的剪切粘度。圆点：用 EAM 势算得，带标准误差。蓝线：用单一激活能拟合，0.19 eV。虚线：实测值，激活能为 0.28 eV。这个势给出的粘度在 1800 K 时偏小 7 %，在接近熔点的 1400 K 时偏小 25 %。*

## 参数 { #parameters }

`viscosity(system, potential, temperature, *, timestep=0.001, equilibration=10000, production=100000, every=5, runs=1, blocks=5, seed=1, progress=None, cancel=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 液体的原子，带有 `element` 列，盒子在各方向都是周期的。液体必须已经熔化。盒子保持不变，所以尺寸要与该温度对应 |
| `potential` | `Calculator` | | | 任何能计算维里的[计算器](../simulation/potentials/calculators.md) |
| `temperature` | float64 | | K | 温度 |
| `timestep` | float64 | 0.001 | ps | 时间步长 |
| `equilibration` | int32 | 10000 | | 每次模拟开始时恒温运行的步数 |
| `production` | int32 | 100000 | | 每次模拟在能量守恒下运行并记录应力的步数 |
| `every` | int32 | 5 | | 每隔多少步记录一次应力 |
| `runs` | int32 | 1 | | 独立模拟的次数。每次都从 `system` 开始，初始速度各不相同 |
| `blocks` | int32 | 5 | | 为估计误差，把每次模拟分成多少段。关联函数算到半段的长度 |
| `seed` | int32 | 1 | | 第一次模拟初始速度的随机数种子，后面各次依次加 1 |
| `progress`、`cancel` | | `None` | | [进度与取消](../structures/parallelism.md) |

应力在能量守恒的条件下记录，因为恒温器会改变涨落。平衡结束时，MDAPY 缩放速度，使能量等于该温度下的平均能量。这样，记录阶段的平均温度，也就是结果中的 `temperature`，就接近设定的温度。

**运行多久。** 剪切粘度的相对误差约为 $\sqrt{t / T_\text{tot}}$，其中 $t$ 是 `shear_time`，$T_\text{tot}$ 是所有模拟记录的总时间。要使误差为 5 %，总共要记录约 400 倍的 `shear_time`。误差与原子数无关。剪切粘度有五个分量，体积粘度只有一个，所以体积粘度的相对误差大约是两倍。

**多久记录一次。** 在上面的铜中，剪切应力的关联在 0.05 ps 内减半，压强的关联在 0.02 ps 内减半，因此每 5 fs 记录一次就够了。每次记录都要计算维里，最多相当于多做一步。在 V100 上每 5 步记录一次，4000 个原子的模拟时间增加 23 %，32 000 个原子增加 14 %。在 CPU 上增加 2 到 9 %。

**盒子取多大。** 剪切粘度与盒子大小关系不大。在三相点附近的 Lennard-Jones 液体中，用约化单位表示，108 个原子时为 3.13 ± 0.09，864 个原子时为 3.28 ± 0.02。

**混合物和分子**不需要别的设置，应力就是整个盒子的应力。

### 怎样读取积分 { #where-the-integral-is-read }

积分必须足够长，才能包含应力最慢的弛豫，但噪声也随积分上限增大。MDAPY 取满足下面两个条件的第一个时间 $t$：

- $t$ 不小于关联函数平均时间的六倍，平均时间为 $\int_0^t t' C(t')\,dt' / \int_0^t C(t')\,dt'$；
- 从 $t$ 到 $2t$，积分与起点处的值相差不超过约两个标准误差。

粘度取积分在 $t$ 到 $2t$ 之间的平均值。误差是这个平均值的标准误差，由各段得到，剪切粘度还用到应力的五个独立分量。如果按正态分布的涨落预计的误差更大，就取预计的误差。

想在别的时间读取，可以直接用那里的 `shear_running` 和 `shear_running_error`。

### 没有粘度的情况 { #glasses-and-crystals }

在玻璃或深度过冷的液体中，应力在模拟时间内不会弛豫。由这样的模拟算出的数，只取决于模拟的长度。这时 MDAPY 发出警告，粘度、误差和时间都返回 `nan`，关联函数和积分仍保留在结果中。下面几种情况都会这样：

- 积分在半段的长度内没有变平；
- 各段或各次模拟的平均应力相差太大，超出积分所允许的范围，说明有比半段更慢的弛豫；
- 原子移动的距离不到原子间距的一半，例如玻璃或晶体。

只要液体能够弛豫，延长模拟就有用。对液态 Cu₅₀Zr₅₀，两次 200 ps 的模拟在 2000 K 给出 4.7 ± 0.3 mPa s，在 1400 K 给出 15 ± 2 mPa s；在 1000 K，积分到 20 ps 时仍在上升，同样的模拟返回 `nan`。如果能量守恒阶段的温度偏离设定温度超过 5 %，MDAPY 也会发出警告。这说明液体当时没有达到平衡，或者结晶了。

!!! warning "慢弛豫可能藏在噪声里"

    如果模拟时间不到最慢弛豫时间的一百倍左右，慢弛豫的贡献可能比积分的噪声还小。这时得到的粘度偏小，而从这次模拟本身查不出来。对温度较低的液体，要和长几倍的模拟比较。

### 使用自己记录的应力 { #from-a-stress-of-your-own }

`viscosity_from_stress(stress, *, interval, volume, temperature, blocks=5, constant_energy=False)` 对任何恒定体积的分子动力学中记录的应力做同样的计算。下面的例子从液态氩的一次短模拟的[记录](../simulation/records.md)中取应力：

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import LennardJones
from mdapy.properties.transport import viscosity_from_stress
from mdapy.simulation import MolecularDynamics

argon = LennardJones({"Ar": (0.0104, 3.405)}, 8.5)  # ε（eV）、σ（Å）、截断半径
crystal = build_crystal("fcc", 5.8, elements="Ar", repeat=3)  # 108 个原子
with MolecularDynamics(crystal, argon, timestep=0.005) as md:
    md.velocities(1000, seed=1)
    md.run(2000, ensemble="nvt", temperature=500)  # 熔化
    md.run(2000, ensemble="nvt", temperature=240)
    start = md.step
    md.run(20000, ensemble="nve", thermo=4)
    rows = md.thermo.filter(md.thermo["step"] > start)

own = viscosity_from_stress(
    np.stack(rows["stress"]),
    interval=4 * 0.005,
    volume=crystal.box.volume,
    temperature=rows["temperature"].mean(),
    constant_energy=True,
)
own.shear, own.shear_error  # 约 0.16 和 0.01 mPa s
```

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `stress` | (S, 6) 或 (R, S, 6) float64 | | GPa | 整个盒子的应力或压强张量，等间隔记录，来自一次模拟，或 R 次同样长度的模拟。前三列是 xx、yy 和 zz。另外三列的顺序以及正负号都没有影响 |
| `interval` | float64 | | ps | 相邻两次记录的时间间隔 |
| `volume` | float64 | | Å³ | 体积 |
| `temperature` | float64 | | K | 温度 |
| `blocks` | int32 | 5 | | 同上 |
| `constant_energy` | bool | `False` | | 模拟是否能量守恒。只有这时结果中才有体积粘度 |

模拟也可以用 Nosé–Hoover 恒温器，但只能用来算剪切粘度。对 108 个原子的 Lennard-Jones 液体，有没有恒温器，剪切粘度都一样；体积粘度却偏大到五倍，因为这时压强还跟着能量的涨落变化。不要使用恒压模拟。LAMMPS 在 metal 单位制下输出的压强以 bar 为单位，需要乘以 10⁻⁴。

## 修正扩散系数 { #diffusion }

周期盒子会减慢扩散，这种影响只随盒子边长 $L$ 的倒数减小。对立方盒子，无限大液体的扩散系数为（[Yeh 和 Hummer (2004)](../reference/references.md#yeh2004)）

$$
D_\infty = D_L + \frac{2.837297\, k_B T}{6 \pi \eta L}.
$$

结果的 `diffusion_correction(length)` 返回第二项。在这个边长的盒子中，由[均方位移](../analysis/msd.md)或[速度自相关](../analysis/velocity-autocorrelation.md)算出扩散系数后，加上这一项：

```python
own.diffusion_correction(17.4)  # 约 0.18 Å²/ps，对应边长 17.4 Å 的盒子
```

## 结果 { #results }

`viscosity` 和 `viscosity_from_stress` 返回 `Viscosity`。所有数组都只读。

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `temperature` | float64 | K | 温度 |
| `volume` | float64 | Å³ | 体积 |
| `shear` | float64 | mPa s | 剪切粘度，没有收敛时为 `nan` |
| `shear_error` | float64 | mPa s | 剪切粘度的标准误差 |
| `shear_time` | float64 | ps | [读取积分](#where-the-integral-is-read)的起始时间 $t$ |
| `times` | (C,) float64 | ps | 关联函数的时间差，从 0 到半段的长度 |
| `shear_correlation` | (C,) float64 | GPa² | 剪切应力的关联函数，对五个独立分量取平均 |
| `shear_running` | (C,) float64 | mPa s | 以其中每个时间为积分上限时的剪切粘度 |
| `shear_running_error` | (C,) float64 | mPa s | 上一项的标准误差，由各段得到 |
| `bulk`、`bulk_error`、`bulk_time`、`bulk_correlation`、`bulk_running`、`bulk_running_error` | | | 体积粘度的相应各项，由压强减去每次模拟的平均值得到；模拟不是能量守恒时为 `None` |
| `stress` | (R, S, 6) float64 | GPa | 每次模拟记录的应力，顺序为 xx、yy、zz、yz、xz、xy，拉伸为正 |

## 错误 { #errors }

以下情况 `viscosity` 抛出 `InvalidParameter`：

- `potential` 不是计算器，或不能计算维里；
- 盒子不是各方向都周期；
- 温度不为正；
- `equilibration`、`production`、`every` 或 `runs` 不是不小于 1 的整数，或 `blocks` 不是不小于 2 的整数；
- 一段中的记录少于 10 个。

使用 `cancel` 取消时抛出 `Cancelled`。它还会抛出 [`MolecularDynamics`](../simulation/running.md) 的错误。

以下情况 `viscosity_from_stress` 抛出 `InvalidParameter`：

- `stress` 的形状不是 (S, 6) 或 (R, S, 6)，或含有非有限值；
- `interval`、`volume` 或 `temperature` 不为正；
- `blocks` 不是不小于 2 的整数，或一段中的记录少于 10 个。

`length` 不为正时，`diffusion_correction` 也抛出这个异常。

## 定义 { #definition }

温度为 $T$、盒子体积为 $V$ 时，剪切粘度为

$$
\eta = \frac{V}{10\, k_B T} \int_0^\infty \sum_{\alpha\beta}
\langle \sigma^{0}_{\alpha\beta}(0)\, \sigma^{0}_{\alpha\beta}(t) \rangle\, dt,
$$

其中 $\sigma^0$ 是应力张量的无迹部分，$\alpha$ 和 $\beta$ 取 x、y 和 z，$k_B$ 是 Boltzmann 常数。九个乘积之和等于五个独立分量之和的两倍，这五个分量是 $\sigma_{yz}$、$\sigma_{xz}$、$\sigma_{xy}$、$(\sigma_{xx} - \sigma_{yy})/2$ 和 $(2\sigma_{zz} - \sigma_{xx} - \sigma_{yy})/\sqrt{12}$。因此每个分量的权重都正确，结果也与坐标轴的选取无关（[Daivis 和 Evans (1994)](../reference/references.md#daivis1994)）。体积粘度为

$$
\zeta = \frac{V}{k_B T} \int_0^\infty \langle \delta P(0)\, \delta P(t) \rangle\, dt,
$$

其中 $\delta P$ 是压强减去它的平均值，条件是能量、体积和原子数都不变（[Zwanzig (1965)](../reference/references.md#zwanzig1965)）。每个时间差的关联函数对模拟中所有时间起点取平均，积分用梯形法则计算。

**怎样检验的。** 在三相点附近的 Lennard-Jones 液体中（约化单位下温度 0.722，密度 0.8442），864 个原子的 80 次模拟给出剪切粘度 3.28 ± 0.02。[Viscardy 等 (2007)](../reference/references.md#viscardy2007) 发表的相同原子数的结果是 3.25 ± 0.03，[Meier 等 (2004)](../reference/references.md#meier2004) 外推到无限大液体的结果是 3.26 ± 0.03。体积粘度为 1.16 ± 0.02，[Palla 等 (2008)](../reference/references.md#palla2008) 用略有不同的力截断得到 1.22 ± 0.03。80 次模拟的结果彼此相差的标准差为 0.18，MDAPY 给出的误差平均为 0.17。温度为 2、密度为 0.8 时，剪切粘度为 1.88 ± 0.02；用 LAMMPS 的 `fix nvt/sllod` 以 0.1 的速率剪切同一液体，得到的也是 1.88 ± 0.02。对同一组记录的应力，关联函数与 LAMMPS 的 `fix ave/correlate` 相差只有舍入误差。

!!! quote "请引用"

    [Daivis 和 Evans (1994)](../reference/references.md#daivis1994)；修正扩散系数另引 [Yeh 和 Hummer (2004)](../reference/references.md#yeh2004)。

<!-- translated from 5dd7108d89b5 -->
