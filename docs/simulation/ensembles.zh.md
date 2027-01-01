# 系综

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md) · [LAMMPS](in-lammps.md)，对应 `fix nve`、`nvt`、`npt`、`nph` 和 `langevin`</p>

系综决定模拟中什么保持不变：能量、温度、压强，或者模拟冲击时波阵面后面的状态。它由 [`run`](running.md#running) 的参数 `ensemble` 选定。恒温器控制温度，恒压器控制压强，两者的目标值都可以在模拟过程中变化。

下面的例子在零压下用 20 ps 把铜从 300 K 加热到 900 K。盒子沿每个轴的长度都可以变化，所以从晶格常数能看出热膨胀：

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))  # 864 个原子
copper = EAM.zhou(["Cu"])

with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(2500, ensemble="npt", temperature=300, pressure=0.0, barostat="aniso")
    start = len(md.thermo)
    md.run(
        10000,
        ensemble="npt",
        temperature=(300, 900),  # 开始时 300 K，结束时 900 K
        pressure=0.0,
        barostat="aniso",
        thermo=100,
    )
    heating = md.thermo[start:]
```

```python
from mdapy.visualization import plot

a = (heating["volume"] / 216) ** (1 / 3)  # 6 x 6 x 6 晶胞的晶格常数
with plot.style():
    fig, ax = plot.figure("single", 70)
    ax.plot(heating["temperature"], a, ".", markersize=3)
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("Lattice parameter (Å)")
    plot.save(fig, "images/ensembles", formats=("png",))
```

![零压下加热的铜的晶格常数](images/ensembles.png)

*零压下加热时，铜的晶格常数随温度的变化。每个点是模拟中的一条记录。目标温度从 300 K 升到 900 K，原子的温度在它附近涨落。*

| `ensemble` | 保持不变 | LAMMPS |
|---|---|---|
| `"nve"` | 能量 | `fix nve` |
| `"nvt"` | 温度，用恒温器控制 | `fix nvt`，或 `fix nve` 加 `fix langevin` |
| `"npt"` | 温度和压强，用恒温器和恒压器控制 | `fix npt`，或 `fix nph` 加 `fix langevin` |
| `"nph"` | 压强，用恒压器控制，没有恒温器 | `fix nph` |
| `"nphug"` | 压强，以及在某个参考态的 Hugoniot 曲线上与它对应的能量，见 [Hugoniostat](hugoniostat.md) | `fix nphug` |
| `"msst"` | 沿一个轴的应力，使它落在冲击的 Rayleigh 线上，见[多尺度冲击技术](msst.md) | `fix msst` |

## 恒温器 { #thermostats }

恒温器有两种：

- `thermostat="nose-hoover"` 是默认值，它是由三个 Nosé–Hoover 恒温器组成的链。这种方法是确定性的，从同样的状态开始，得到的模拟就相同。
- `thermostat="langevin"` 给每个原子加上摩擦力和随机力，相当于 LAMMPS 的 `fix langevin` 加 `fix nve` 或 `fix nph`。随机数由 `seed` 产生。

Nosé–Hoover 链只能缩放原子已有的速度。如果晶体开始时静止，原子又在平衡位置附近，那么不管目标温度是多少，温度都会在许多皮秒内停留在 0 K 附近。所以要先用 [`md.velocities`](running.md#parameters) 给原子设定速度。如果原子开始时静止，过了 `thermostat_damping` 的十倍时间还是很冷，`run` 会发出警告。Langevin 动力学自己就能加热静止的原子。

`thermostat_damping` 是恒温器把温度调到目标值的时间尺度，默认为 100 个时间步。如果只想加热或冷却一组原子，请用 [`Langevin` 控制项](controls.md)。

Langevin 动力学的随机力加起来不为零，会推着质心到处移动。设 `keep_momentum=True` 后，随机力之和为零，开始时没有总动量的体系（例如刚调用过 `velocities`）就一直没有总动量。这要求体系中没有被固定、也没有按给定速度移动的原子。具体做法是，MDAPY 算出噪声会让质心获得多大的速度，再从每个原子的速度中减去它。这样，不管各个原子的质量是多少，速度都服从零动量下的平衡分布。在 GPU 上用混合精度时，力是单精度的，舍入误差仍会让动量略有变化。

在 LAMMPS 中，这个参数对应 `fix langevin ... zero yes`，它把随机力的总和平均分摊，从每个原子上减去相同的一份。质量都相等时，结果是一样的；质量不等时，温度会偏高，偏高的部分与目标温度之比为

$$
\frac{\langle m \rangle \langle 1/m \rangle - 1}{N - 1}
$$

其中 $N$ 是原子数，两个平均分别是所有原子的质量 $m$ 的平均和质量倒数的平均。如果一半原子的质量是另一半的四倍，32 个原子时偏高 1.8 %，1000 个原子时偏高 0.06 %。

### 多段模拟中的种子 { #seeds-over-several-runs }

在 MDAPY 自带的分子动力学中，一个 `seed` 对应一个随机数序列，它贯穿同一个 `MolecularDynamics` 的所有模拟。用某个种子开始新的一段模拟时，会从上一段用这个种子的模拟停下的地方接着取随机数。所以用同一个种子先 `run(300)` 再 `run(700)`，与 `run(1000)` 相同；用循环做很多段短模拟，噪声也不会重复。在 LAMMPS 中，如果一个 fix 在脚本的几次 run 之间一直保留，它也是这样。

`run` 的 `seed` 以及控制项 `Langevin`、`TwoTemperature`、`SpinLangevin`、`SwapAtoms`、`ChangeElements`、`ExchangeAtoms`、`ForceBias` 和 `Deposit` 的种子都遵守这个规则。不论模拟在 CPU、GPU 还是[多个进程](processes.md)上进行，都是这样。[续算文件](restart.md)也会记下每个种子用到了哪里。具体来说：

- 每类噪声各自记录自己的种子，所以恒温器和 `SwapAtoms` 可以用同一个种子，而不会用到相同的随机数。
- 第一次用到的种子从它的序列开头取数。
- 同一段模拟中，两个种子相同的 `Langevin` 热浴会取序列中的同一段，各用于自己的原子。
- 不设种子时，每段模拟都随机取一个新种子。

在 LAMMPS 中，这个序列不会延续，因为 MDAPY 每段模拟都重新定义 fix。不过，后面的模拟也不会重复前面的随机数：第一段模拟把种子原样交给 LAMMPS，以后每段交给 LAMMPS 的是另一个种子，由原来的种子、噪声的种类和模拟的序号算出。所以，按同样的顺序做同样的模拟，得到的原子状态也相同，但先 `run(300)` 再 `run(700)` 与 `run(1000)` 不同。

## 恒压器 { #barostats }

`barostat_damping` 是恒压器把压强调到目标值的时间尺度，默认为 1000 个时间步。`barostat` 决定盒子可以怎样变化：

| `barostat` | 盒子 | LAMMPS |
|---|---|---|
| `"iso"` | 所有长度按同一比例变化 | `iso` |
| `"aniso"` | 沿每个轴的长度各自变化 | `aniso` |
| `"tri"` | 长度和角度都各自变化 | `tri` |
| `"xy"` | 前两个矢量按同一比例变化，第三个矢量不变 | `x`、`y`、`couple xy` |
| `"x"`、`"y"`、`"z"` | 只有沿这个轴的长度变化。盒子的第一个矢量必须沿 x，第二个必须在 xy 平面内 | `x`、`y` 或 `z` |

使用恒压器时，盒子要么在三个方向上都是周期的，要么是二维薄片，也就是只沿前两个矢量是周期的。不论选哪种恒压器，[薄片](../properties/sheets.md#molecular-dynamics)都只在自己的平面内变化，而且不能用 `"z"`。系综 `"nphug"` 和 `"msst"` 总是要求盒子在三个方向上都是周期的。

## MDAPY 怎样积分 { #how-mdapy-integrates }

下图按计算的先后画出一个时间步。[MSST](msst.md) 有自己的积分器。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
flowchart TB
    A["<b>步开始</b>：Deposit 移出一些原子并放入另一些，然后重算力 · Switch 的权重"] --> B
    B["<b>恒温器的前半步</b><br/>Langevin 和热浴：半步的摩擦和噪声<br/>TwoTemperature：原子与电子交换半步的热量<br/>恒压器与原子的 Nosé–Hoover 链；恒压器的速度"] --> C
    C["<b>半步踢动</b>：用力把速度更新半步"] --> D
    D["<b>漂移</b>：位置更新一整步；恒压器下盒子也更新<br/>磁矩在漂移之前、之中或之后转动，SpinLangevin 同时起作用"] --> E
    E["<b>壁面</b>把越过它的原子放回"] --> F
    F["<b>力</b>：计算器，使用带 1 Å skin 的近邻列表，原子移动过远时重建<br/>随后是 Switch 的混合 · Indenter · ElectronicStopping · AddForce<br/>最后 Hold 和 Move 去掉各自原子上的力"] --> G
    G["<b>半步踢动</b>"] --> H
    H["<b>恒温器的后半步</b>，顺序相反<br/>然后 TwoTemperature 的电子导热"] --> I
    I["<b>步结束</b>：SwapAtoms 交换原子，ChangeElements 改变元素，ExchangeAtoms 加入和移除原子，ForceBias 移动原子，然后重算力 · Deform 改变盒子 · AdaptiveTimestep 设定下一步的时间步长"] --> R{"该记录<br/>了吗？"}
    R -- "是" --> W["thermo · 帧 · log · restart"]
    R -- "否" --> N(["下一步，从头开始"])
    W --> N
```

在 [GPU](gpu.md) 上，这些计算全部在显卡上完成，每一步只把恒温器和恒压器需要的几个数传回来。做[路径积分](pimd.md)时，力要对每个珠子分别计算。各个[控制项](controls.md#how-they-act)在图中写有其名称的方框里起作用。

MDAPY 求解的运动方程与 LAMMPS 的 fix `nve`、`nvt`、`npt`、`nph`、`nphug` 和 `msst` 相同，步骤也相同。方法是 velocity Verlet，加上由三个 Nosé–Hoover 恒温器组成的链，以及 Martyna、Tobias 和 Klein 的恒压器，后者作用于盒子的长度和倾斜。Langevin 动力学在每步的开头和结尾各加半步的摩擦力和随机力。

与 LAMMPS 还有两处不同。第一，MDAPY 的物理常数取 CODATA 2018 的值，与 LAMMPS 的 metal 单位相差约百万分之一。第二，MDAPY 的原子质量取自 `mass` 列，没有这一列时按元素取值；LAMMPS 则使用各元素的质量，或者像 EAM 那样使用势函数文件中的质量。如果 `mass` 列与这些质量相差超过 0.5 %，使用 `LAMMPS` 计算器的 `MolecularDynamics` 会抛出 `InvalidParameter`。设 `engine="mdapy"` 时，由 MDAPY 移动原子，使用该列的质量。

MDAPY 在每段模拟开始时计算一次力，之后每步计算一次；如果控制项交换、加入或移除了原子，还要再算一次。如果所有[磁矩](spin-lattice.md#the-motion-and-the-time-step)一起转动，例如使用磁性 MIRAP 模型时，每步还要多调用几次势函数，来计算磁矩感受到的场。近邻列表在截断半径之外多留 1 Å 的 skin，所以一份列表能用很多步，恒压器或 `Deform` 改变盒子时也是如此。一旦原子的运动加上盒子的应变，有可能让列表里没有的原子对进入截断半径，MDAPY 就重建列表。

## 错误 { #errors }

系综、恒温器和恒压器设置有误时抛出的错误，都列在 [`run`](running.md#errors) 的页面上。

!!! quote "请引用"
    使用 MDAPY 自带的分子动力学时，恒温器和恒压器引用 [Martyna 等 (1994)](../reference/references.md#martyna1994)、[Shinoda 等 (2004)](../reference/references.md#shinoda2004) 和 [Tuckerman 等 (2006)](../reference/references.md#tuckerman2006)，Langevin 动力学引用 [Bussi 和 Parrinello (2007)](../reference/references.md#bussi2007)。

<!-- translated from 57c4b15ff21e -->
