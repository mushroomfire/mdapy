# 最小能量路径

<p class="runs-on" markdown>**运行环境** CPU，可以用[多个进程](#on-many-processes) · [GPU](gpu.md)（势函数在 GPU 上时） · 任意计算器，每个像点单独计算</p>

空位跳一次，或者一种晶体结构变成另一种，要越过多高的势垒？如果知道事件前后的两个状态，`neb` 就能找到它们之间的最小能量路径，从而得到势垒。如果只知道事件前的状态，请用[二聚体方法](dimer.md)。

这里用的是微动弹性带（NEB）方法（[Jónsson et al. (1998)](../reference/references.md#jonsson1998)）。它在两个状态之间放一串构型，称为*像点*，再让它们一起弛豫，直到都落在路径上。能量最高的像点会爬到鞍点（[Henkelman et al. (2000)](../reference/references.md#henkelman2000a)），它的能量减去初态的能量就是势垒。

下面的例子中，铜里的一个空位跳到相邻的位置：

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize, neb
from mdapy.visualization import plot

potential = EAM.zhou(["Cu"])
a = 3.615
crystal = build_crystal("fcc", a, elements="Cu", repeat=(4, 4, 4))
x = crystal["positions"]
neighbor = np.argmin(np.linalg.norm(x - [a / 2, a / 2, 0.0], axis=1))
hopped = x.copy()
hopped[neighbor] = x[0]  # 近邻原子放到原子 0 的位置
keep = np.arange(len(crystal)) > 0  # 原子 0 移走，留下空位

# 两个状态，各自弛豫：跳跃前后的空位
initial = minimize(crystal.filter(keep), potential, max_force=1e-4).system
final = crystal.with_columns(positions=hopped).filter(keep)
final = minimize(final, potential, max_force=1e-4).system

band = neb(initial, final, potential, images=5, max_force=1e-3)
print(f"{band.barrier:.3f} eV after {band.steps} steps")  # 0.551 eV，用了 82 步

distance, energy = band.profile()
with plot.style():
    fig, ax = plot.figure("single", 70)
    ax.plot(distance, energy - band.energies[0], color="0.5")
    ax.plot(band.distances, band.energies - band.energies[0], "o")
    ax.set_xlabel("Distance along the band (Å)")
    ax.set_ylabel("Energy (eV)")
    plot.save(fig, "images/neb", formats=("png",))
```

![铜中空位跳跃的弹性带](images/neb.png)

*沿路径的能量。圆点是两个状态和它们之间的五个像点，曲线是像点之间的能量。*

中间的像点爬到了鞍点。在那里，跳跃的原子正从四个原子之间挤过，这四个原子同时是它的旧位置和新位置的近邻。用 Zhou 的 EAM 得到的势垒是 0.551 eV。

## 开始之前 { #before-you-start }

- **先弛豫两个状态。** 用 [`minimize`](minimize.md) 和同一个计算器，两个状态都必须是能量的极小点。
- **原子的顺序要一致。** 两个状态中的原子要按相同的顺序排列。
- **从要找的路径附近出发。** 弹性带找到的，是离起始位置最近的路径。如果两个状态之间有两条路径，请把自己准备的起始像点传给 `images`。
- **有原子转动时用 `interpolation="idpp"`**，例如分子，或者表面上的基团。默认情况下，弹性带从两个状态之间的直线出发，这会使转动的原子靠得太近。使用 `"idpp"` 时，起始像点先在 [Smidstrup et al. (2014)](../reference/references.md#smidstrup2014) 的 image dependent pair potential（随像点变化的对势）上弛豫。对于 6 Å 以内的每一对原子，这个势使它们的距离接近两个状态之间的插值。

## 参数 { #parameters }

`mdapy.simulation.neb(initial, final, calculator, *, images=5, climb=True, spring=1.0, interpolation="linear", max_force=0.01, max_steps=1000, max_step=0.1, timestep=0.001, cell=None, pressure=0.0, max_stress=1e-2, callback=None, log=None, log_every=10, comm=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `initial`、`final` | `System` | | | 两个状态，都已弛豫，原子和原子的顺序相同，盒子相同，并且有 `mass` 或 `element` 列。要让原子在某些方向上不动，就在初态中加一个 `movable` 列，(N, 3) bool，在这些方向上设为 False。设了 `cell` 时，两个状态各有自己的盒子，见[变化的盒子](#changing-boxes) |
| `calculator` | `Calculator` 或 `Calculator` 序列 | | | 计算能量和力，设了 `cell` 时还要计算维里。每个像点各用一个计算器时，所有像点同时计算，见[计算器](#calculators) |
| `images` | int32 或 `System` 序列 | 5 | | 两个状态之间的像点数，或者起始像点，例如以前某条弹性带的像点 |
| `climb` | bool | True | | 能量最高的像点是否爬到鞍点 |
| `spring` | float64 | 1.0 | eV/Å² | 像点之间弹簧的弹性系数（LAMMPS 的 `fix neb` 中的 `Kspring`） |
| `interpolation` | str | `"linear"` | | 怎样生成起始像点：`"linear"` 或 `"idpp"`，见[上文](#before-you-start)。每个原子都按周期边界取最短的路线 |
| `max_force` | float64 | 0.01 | eV/Å | 弹性带作用在各像点每个原子上的力都小于它时，弹性带收敛 |
| `max_steps` | int32 | 1000 | | 最大步数 |
| `max_step` | float64 | 0.1 | Å | 一步中原子沿 x、y 或 z 方向移动的最大距离 |
| `timestep` | float64 | 0.001 | ps | FIRE 最初的时间步长 |
| `cell` | str | `None` | | 每个像点的盒子沿周期方向可以怎样变化，与 [`minimize`](minimize.md#relaxing-the-box) 相同：`None`（不变）、`"isotropic"`（所有方向按同一比例）、`"axes"`（沿每个笛卡尔轴各有一个比例）或 `"full"`（不含旋转的任意应变） |
| `pressure` | float64 | 0.0 | GPa | 设了 `cell` 时，作用在盒子上的压强。这时弹性带的能量是焓 |
| `max_stress` | float64 | 1e-2 | GPa | 设了 `cell` 时，弹性带作用在盒子上的应力，每个分量也都要小于它 |
| `callback` | callable | `None` | | 每一步之后调用的函数，调用方式是 `callback(step, images, energies, max_force)`，其中 `images` 是整条弹性带，即 `System` 的元组。它返回 True 时，弛豫停止 |
| `log` | str、路径或流 | `None` | | 日志写入的文件或流，已有的文件会被覆盖，格式与[分子动力学的日志](records.md#log)相同，见[日志](#the-log) |
| `log_every` | int32 | 10 | | 日志相邻两行之间的步数 |
| `comm` | mpi4py 通信器 | `None` | | 分担像点的进程，默认是 MPI 启动的所有进程。用 `MPI.COMM_SELF` 时，每个进程计算自己的一条弹性带。如果 LAMMPS 计算器在多个进程上运行，也需要设它。见[使用多个进程](processes.md#a-simulation-on-each-process) |

### 日志 { #the-log }

日志以表头开始，最后一行说明弹性带的弛豫是怎样结束的。中间每 `log_every` 步写一行，最后一步也写一行，内容是 `step`、`max_force`（eV/Å）、`barrier`（eV）、`highest`（能量最高的像点）、`max_stress`（GPa，设了 `cell` 时才有）和 `wall`（s）。

## 结果 { #results }

`neb` 返回一个 `NEBResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `images` | `System` 元组 | 整条弹性带，包括两端的两个状态。每个像点有计算器算出的 `forces` 列，`info` 中有它的 `energy`。设了 `cell` 时，每个像点有自己的盒子，`info` 中还有 `virial` |
| `energies` | (M,) float64 | 每个像点的能量，单位 eV；设了 `cell` 时是焓 |
| `distances` | (M,) float64 | 每个像点沿弹性带到第一个像点的距离，单位 Å，即相邻像点之间各段长度之和，每段长度由所有原子的位移一起计算。另见[像点的整体平移](#shifts-of-whole-images)和[变化的盒子](#changing-boxes) |
| `barrier` | float64 | 弹性带的最高能量减去初态的能量，单位 eV |
| `highest` | int32 | 能量最高的像点的索引；设了 `climb` 时，它位于鞍点 |
| `converged` | bool | 弹性带最大的力是否小于 `max_force`；设了 `cell` 时，最大的应力还要小于 `max_stress` |
| `steps` | int32 | 做了多少步 |
| `max_force` | float64 | 弹性带作用在像点原子上的最大的力，单位 eV/Å |
| `max_stress` | float64 或 None | 弹性带作用在像点盒子上的应力的最大分量，单位 GPa；没有设 `cell` 时为 `None` |

`profile(points=200)` 计算像点之间的能量，返回 `(distances, energies)`。相邻两个像点之间是一条三次曲线，它经过两个像点的能量，两端的斜率由沿弹性带方向的力得到。要得到反向事件的势垒，请用 `band.energies.max() - band.energies[-1]`。

## 弹性带 { #the-band }

**受力。** 每个像点只受到势函数在垂直于弹性带方向上的力，沿弹性带方向的分量会去掉。沿弹性带方向，像点受到连接两个相邻像点的弹簧的力，大小是弹性系数乘以它到后一个像点和到前一个像点的距离之差。这样，像点会滑到路径上，并沿路径保持等间距。

**弹性带的方向。** 像点处的切线指向能量较高的相邻像点（[Henkelman and Jónsson (2000)](../reference/references.md#henkelman2000b)）。在能量的极大值或极小值处，切线由两个方向按能量加权混合得到。这样弹性带就不会出现折角。

**爬坡像点。** 能量最高的像点不受弹簧的力，而沿弹性带方向的力反号后作用在它上面。所以它沿弹性带往上走，在垂直方向上往下走，直到抵达鞍点，那里所有的力都为零。设 `climb=False` 时，最高的像点停在鞍点以下一点的地方，这时用 `profile` 估计的势垒更准确。

**弛豫。** 所有像点作为一个整体一起移动，使用 [`minimize`](minimize.md) 的 FIRE 2.0 动力学和原子的质量。LAMMPS 用 `neb`、`fix neb` 和 `min_style fire` 弛豫弹性带时，做法也是这样。两者只有一点不同：LAMMPS 先弛豫没有爬坡像点的弹性带，再让当时最高的像点爬坡；MDAPY 与 ASE 一样，从一开始就让当前最高的像点爬坡。两者到达的鞍点相同。

### 像点的整体平移 { #shifts-of-whole-images }

一个像点中的所有原子一起移动时，它的能量和力都不变，但弹簧会把这种平移算作距离。如果末态整体平移过，它就会把弹性带拉离路径。力的总和中微小的舍入误差，也会使像点漂走。

所以 MDAPY 按照 [Melander et al. (2015)](../reference/references.md#melander2015) 的做法去掉这些平移：从像点之间的位移、切线和 `distances` 中减去原子的平均位移，从弹性带的力中减去平均力。

在下面两种情况下，原子所在的位置本身有意义，MDAPY 不会这样做：

- 有原子由 `movable` 列固定；
- 计算器是 `Springs`，无论单独使用还是在 `Overlay` 中，它都把原子系在固定的位置上。

如果有其他相互作用把原子束缚在固定的位置上，MDAPY 无法知道。例如 LAMMPS 计算器中用了 `fix spring/self`、壁面或电场，ASE 计算器带有外场，或者你自己写的计算器。这时请用 `movable` 固定一个原子，整体平移就会重新计入。

## 变化的盒子 { #changing-boxes }

相变时，盒子与原子一起变化。设了 `cell` 以后，`neb` 会用 [Sheppard et al. (2012)](../reference/references.md#sheppard2012) 的广义固态弹性带方法，寻找给定 `pressure` 下的这种路径。这时弹性带的能量是焓，即能量加上压强乘以体积。在鞍点处，原子不受力，盒子的应力与压强平衡。

下面以 Bain 路径为例，它把 bcc 变成 fcc：含两个原子的 bcc 立方晶胞沿一个轴拉伸，直到 c/a = √2。用这个势函数时，钨的这两种结构在 0 和 10 GPa 下都是极小点：

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize, neb
from mdapy.visualization import plot

potential = EAM.zhou(["W"])
bcc = build_crystal("bcc", 3.165, elements="W")  # 两个原子，c/a = 1
# 同样两个原子在 c/a = √2 处：fcc，其立方盒子绕 z 转 45°
fcc = bcc.with_box(
    bcc.box.matrix @ np.diag([0.89, 0.89, 0.89 * 2**0.5]), scale_positions=True
)

with plot.style():
    fig, ax = plot.figure("single", 70)
    for pressure in (0.0, 10.0):
        # 每个状态是焓的极小点，盒子沿各轴自由
        ends = [
            minimize(s, potential, cell="axes", pressure=pressure,
                     max_force=1e-6, max_stress=1e-5).system
            for s in (bcc, fcc)
        ]  # fmt: skip
        band = neb(
            *ends, potential, images=7, cell="axes", pressure=pressure,
            max_force=1e-4, max_stress=1e-4,
        )  # fmt: skip
        a, _, c = np.diag(band.images[band.highest].box.matrix)
        # 0.0 GPa：c/a 1.233 处 0.190 eV/原子；10.0 GPa：c/a 1.295 处 0.254 eV/原子
        print(f"{pressure} GPa: {band.barrier / 2:.3f} eV/atom at c/a {c / a:.3f}")
        distance, enthalpy = band.profile()
        (line,) = ax.plot(distance, (enthalpy - band.energies[0]) / 2,
                          label=f"{pressure:g} GPa")  # fmt: skip
        ax.plot(band.distances, (band.energies - band.energies[0]) / 2, "o",
                color=line.get_color())  # fmt: skip
    ax.set_xlabel("Distance along the band (Å)")
    ax.set_ylabel("Enthalpy (eV/atom)")
    ax.legend()
    plot.save(fig, "images/neb_bain", formats=("png",))
```

![钨在两种压强下的 Bain 路径](images/neb_bain.png)

*钨沿 Bain 路径从 bcc（左）到 fcc（右）的焓，使用 Zhou 的 EAM，压强为 0 和 10 GPa。*

压强使鞍点从每原子 0.190 eV 升高到 0.254 eV，并使它向 fcc 移动，从 c/a = 1.233 移到 1.295。为了检查这个结果，我们在每个固定的 c/a 下，让焓对盒子取极小值，得到焓随 c/a 变化的曲线。这条曲线的最大值与鞍点相差不到 1e-9 eV。

!!! warning "更大的盒子可能找到另一条路径"
    只有两个原子时，晶体在整条弹性带上都保持四方对称。盒子更大时，原子之间还可以相互错动。使用 Zhou 的 EAM 时，钨的四方晶体从 c/a 约为 1.2 开始，对这种错动是不稳定的。从四方路径出发的弹性带，只有在对称性没有受到任何破坏时才会留在这条路径上。GPU 上单精度的舍入误差就足以破坏对称性。于是弹性带会找到一条更低的路径，鞍点也更低。

**对两个状态的要求。** 每个状态都必须是焓的极小点，所以要用 `minimize` 弛豫，`cell` 和 `pressure` 与弹性带相同。末态的盒子，必须能由初态的盒子经过 `cell` 允许的应变得到，就像这里沿各轴的应变把 bcc 变成 fcc。末态的盒子也可以有旋转，MDAPY 会去掉这个旋转，所以结果中的最后一个像点与初态的取向相同。

**像点的变量**与设了 `cell` 的 `minimize` 相同：原子在初态盒子中的位置，以及从初态盒子到像点盒子的应变。应变相当于另外三个具有平均质量的原子。它经过缩放，使应变的一步与原子的一步差不多长（即 Sheppard 等人的“Jacobian”）。弹簧、切线、爬坡像点和 `distances` 对所有这些变量一视同仁。

## 计算器 { #calculators }

**所有像点共用一个计算器**，对 MDAPY 的势函数来说最快。像点一个接一个地计算，每个都使用全部线程，或者在 GPU 上计算。弹性带的一步，所用的时间约等于把每个像点各算一次。

**每个像点各用一个计算器**，适合 [VASP](potentials/vasp.md) 这样独立运行的程序。这时所有像点同时计算，每个在自己的线程中。每个计算器要有自己的目录，申请的处理器也要够所有计算器使用：

<!-- skip-test -->
```python
from mdapy.calculators import VASP

incar = {"ENCUT": 400, "EDIFF": 1e-6, "ISMEAR": 1, "SIGMA": 0.2}
command = "srun --exact -n 32 vasp_std"  # 每个像点 32 个进程
calculators = [
    VASP(incar, kpoints=(2, 2, 2), command=command, directory=f"neb/{k:02d}")
    for k in range(1, 6)
]
band = neb(initial, final, calculators, images=5, max_force=0.05)
```

用机器学习势得到的弹性带，是 DFT 弹性带很好的起点。把它的像点传给 `images=band.images[1:-1]`，VASP 的弹性带一开始就很接近最终的路径。

## 使用多个进程 { #on-many-processes }

像[分子动力学](processes.md)那样用 `mpirun` 或 `srun` 启动脚本时，各进程分担像点。像点 k 由第 k mod P 号进程计算（P 是进程数）。每一步，每个进程都有整条弹性带，最后也都返回完整的结果，与单进程的结果逐位相同。日志由主进程写。只要有一个进程的 `callback` 要求停止，所有进程都会停止。每个像点各用一个计算器时，每个进程使用自己那些像点的计算器：

<!-- skip-test -->
```bash
MDAPY_NUM_THREADS=1 mpirun -np 5 python band.py  # 每个进程一个像点
```

## 错误 { #errors }

`neb` 在下面几种情况会抛出 `InvalidParameter`：

- 两个状态的原子、元素或盒子不同。设了 `cell` 时，盒子可以不同，但周期方向必须相同，而且末态的盒子必须能由初态的盒子经过 `cell` 允许的应变得到；
- 起始像点与两个状态不符，或者像点数小于 1；
- `interpolation` 或 `cell` 的值不认识；
- `spring`、`max_force`、`max_step`、`timestep`、`log_every` 不为正，设了 `cell` 时 `max_stress` 不为正，或者 `max_steps` 为负；
- 计算器不能计算能量和力，设了 `cell` 时不能计算维里，或者计算器有多个，但不是每个像点恰好一个；
- 日志无法写入；
- 同一条弹性带的各进程中，状态或参数不同，或者各进程分担像点的同时，LAMMPS 计算器也在多个进程上运行。

两个状态既没有质量也没有元素时，它抛出 [`MissingProperty`](../reference/api/utilities.md#mdapy.errors.MissingProperty)；能量或力不是有限的数时，抛出 [`CalculationFailed`](../reference/api/utilities.md#mdapy.errors.CalculationFailed)。

!!! quote "请引用"
    [Henkelman et al. (2000)](../reference/references.md#henkelman2000a) 和 [Henkelman and Jónsson (2000)](../reference/references.md#henkelman2000b)；使用 `interpolation="idpp"` 时，还有 [Smidstrup et al. (2014)](../reference/references.md#smidstrup2014)；使用 `cell` 时，还有 [Sheppard et al. (2012)](../reference/references.md#sheppard2012)；像点的整体平移引用 [Melander et al. (2015)](../reference/references.md#melander2015)。

<!-- translated from 8eb151ffc7a9 -->
