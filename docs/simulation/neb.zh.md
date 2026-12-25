# 最小能量路径

<p class="runs-on" markdown>**运行环境** CPU，可以用[多个进程](#on-many-processes) · [GPU](gpu.md)（势函数在 GPU 上时） · 任意计算器，每个像点单独计算</p>

`mdapy.simulation.neb(initial, final, calculator, *, images=5, climb=True,
spring=1.0, interpolation="linear", max_force=0.01, max_steps=1000,
max_step=0.1, timestep=0.001, cell=None, pressure=0.0, max_stress=1e-2, callback=None,
log=None, log_every=10, comm=None)` 用微动弹性带（NEB）方法 ([Jónsson et al. (1998)](../reference/references.md#jonsson1998)) 寻找两个状态之间的最小能量路径：两者之间的一串像点，每个像点被势函数的力在垂直于路径方向上向下拉，并沿路径方向由弹簧保持间距，切线取自 [Henkelman and Jónsson (2000)](../reference/references.md#henkelman2000b)。能量最高的像点爬升到鞍点 ([Henkelman et al. (2000)](../reference/references.md#henkelman2000a))，势垒是它高出初态的能量。弹性带用 [FIRE 2.0](minimize.md)（LAMMPS 的最小化）弛豫，得到与 LAMMPS 中 `neb` 配合 `fix neb` 和 `min_style fire` 相同的弹性带。给 `cell` 时，每个像点的盒子也会改变，弹性带找到某压强下焓最小的路径，例如相变的路径：见[变化的盒子](#changing-boxes)。

铜中一个空位跳到近邻位点：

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
print(f"{band.barrier:.3f} eV after {band.steps} steps")  # 82 步后 0.551 eV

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

*两个状态之间的五个像点及其间的能量。中间像点爬到鞍点，跳跃原子在那里从同时与其旧位点和新位点相邻的四个原子之间挤过：用 Zhou 的 EAM 为 0.551 eV。*

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `initial`、`final` | `System` | | | 两个状态，各为能量极小点（用 [`minimize`](minimize.md) 弛豫），原子相同、顺序相同、盒子相同，须有 `mass` 或 `element` 列；初态的 `movable` 列（(N, 3) bool）为 False 处使该原子保持静止；给 `cell` 时为焓的极小点，各有自己的盒子，见[下文](#changing-boxes) |
| `calculator` | `Calculator` 或 `Calculator` 序列 | | | 计算能量和力，给 `cell` 时还计算维里；或每个像点一个，它们随后同时计算，见下文 |
| `images` | int32 或 `System` 序列 | 5 | | 两状态间的像点数，或起始像点，例如之前某条弹性带的像点 |
| `climb` | bool | True | | 能量最高的像点是否爬升到鞍点 |
| `spring` | float64 | 1.0 | eV/Å² | 像点间弹簧常数（LAMMPS `fix neb` 的 `Kspring`） |
| `interpolation` | str | `"linear"` | | 像点如何起始：`"linear"`，在两状态间的直线上，每个原子按最短周期位移；`"idpp"`，由此出发在像点依赖对势（image dependent pair potential）上弛豫 |
| `max_force` | float64 | 0.01 | eV/Å | 弹性带施加在各像点原子上的力都不超过它时收敛 |
| `max_steps` | int32 | 1000 | | 最大步数 |
| `max_step` | float64 | 0.1 | Å | 一步中原子沿 x、y 或 z 至多移动这么远 |
| `timestep` | float64 | 0.001 | ps | 弹性带的 FIRE 动力学的初始时间步长 |
| `cell` | str | `None` | | 每个像点的盒子沿其周期方向如何变化，同 [`minimize`](minimize.md)：`None`，不变；`"isotropic"`，一个缩放因子；`"axes"`，沿每个笛卡尔轴；`"full"`，任意不含旋转的应变 |
| `pressure` | float64 | 0.0 | GPa | 给 `cell` 时作用在盒子上的压强：弹性带的能量为焓 |
| `max_stress` | float64 | 1e-2 | GPa | 给 `cell` 时，弹性带在各像点盒子上的应力分量也都不超过它时收敛 |
| `callback` | callable | `None` | | 每步之后以 `callback(step, images, energies, max_force)` 调用，弹性带为 `System` 的 tuple；返回 True 则停止 |
| `log` | str、路径或流 | `None` | | 把弹性带的弛豫写入该文件（覆盖）或该流，同[分子动力学的日志](records.md#log)：先是表头，然后每 `log_every` 步和最后一步写 `step`、`max_force` (eV/Å)、`barrier` (eV)、`highest`（能量最高的像点）、`max_stress`（GPa，给 `cell` 时）和 `wall` (s)，最后说明如何结束 |
| `log_every` | int32 | 10 | | 每隔这么多步向日志写一行 |
| `comm` | mpi4py 通信器 | `None` | | 分担像点的进程；`MPI.COMM_SELF` 使每个进程有自己的弹性带，或配合分布在多个进程上的 LAMMPS 计算器；默认为 MPI 启动的所有进程：见[多进程](processes.md#a-simulation-on-each-process) |

它返回 `NEBResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `images` | `System` 的 tuple | 弹性带，首尾为两个状态，每个带 `forces` 列（计算器的力）和 `info` 中的 `energy`；给 `cell` 时每个在自己的盒子中，`info` 中带 `virial` |
| `energies` | (M,) float64 | 各像点能量（eV）；给 `cell` 时为焓 |
| `distances` | (M,) float64 | 各像点沿弹性带离第一个像点的距离（Å），即相邻像点间全部原子位移长度的累加；除非有原子被固定，否则要先减去每个像点中原子的平均位移（见[弹性带](#the-band)）；给 `cell` 时盒子应变按另外三个原子计 |
| `barrier` | float64 | 弹性带的最高能量减去初态能量（eV） |
| `highest` | int32 | 能量最高像点的索引；`climb` 时在鞍点上 |
| `converged` | bool | 是否弹性带的力都不超过 `max_force`，且给 `cell` 时应力不超过 `max_stress` |
| `steps` | int32 | 已走步数 |
| `max_force` | float64 | 弹性带施加在某像点原子上的最大力（eV/Å） |
| `max_stress` | float64 或 None | 弹性带施加在某像点盒子上的最大应力分量（GPa）；不给 `cell` 时为 `None` |

`profile(points=200)` 给出弹性带上像点之间的能量：每两个像点之间一条三次曲线，经过两者的能量，斜率取力给出的沿带值，返回 `(distances, energies)`。反向势垒为 `band.energies.max() - band.energies[-1]`。

## 弹性带 { #the-band }

两状态之间的每个像点受垂直于弹性带的势函数力（去掉其沿切线的部分），以及沿带方向的弹簧力，该力为常数乘以“到下一像点的位移减去来自上一像点的位移”：像点滑向路径并在其上保持间距。切线指向能量较高的近邻，在极大或极小处按两个近邻的能量混合两者，使弹性带既不打折也不聚堆。爬坡像点不受弹簧力，且沿带方向的势函数力反向：它沿带向上、垂直于带向下，到达鞍点，那里每个力都为零。不用 `climb` 时最高像点位于鞍点之下、像点之间，`profile` 更接近鞍点。

整个像点的全部原子一起平移，其能量和力都不变，但弹簧会把它算作一步：平移过的像点，或整体平移的末态，会把弹性带拉离路径；舍入留下的合力不为零也会把像点带走。除非有原子固定，弹性带在度量位移、切线和 `distances` 时减去每个像点中原子的平均位移，并从弹性带的力中去掉原子所受的平均力，即 [Melander et al. (2015)](../reference/references.md#melander2015) 去除平动的做法。把原子束缚在位置上的计算器，如 `Springs`（单独或在 `Overlay` 中），保留平移。其他计算器一律认为只取决于原子的相对位置：对于以其他方式把原子束缚在位置上的相互作用，如带 `fix spring/self`、壁面或电场的 LAMMPS 计算器、带外场的 ASE 计算器或自定义计算器，请固定一个原子（`movable`）以保留对平移的计数。

弹性带从两状态间的直线出发。当原子发生转动（如表面上的分子或基团）时，直线会让它们靠得太近；`interpolation="idpp"` 先在 [Smidstrup et al. (2014)](../reference/references.md#smidstrup2014) 的像点依赖对势上弛豫它，使 6 Å 内每对原子的距离接近两状态间插值的距离。弹性带找到离起点最近的路径：当有两条路径连接两状态时，从所求路径附近起始，或给出起始像点。

两状态必须是同一计算器的极小点：先用 [`minimize`](minimize.md) 弛豫。像点随后按 LAMMPS 的 FIRE 动力学运动，作为一个体系整体、带原子质量。LAMMPS 先不带爬坡像点运行弹性带，然后让当时最高的像点爬升；MDAPY 从一开始就让最高的像点爬升（同 ASE），到达同一鞍点。

## 变化的盒子 { #changing-boxes }

给 `cell` 时，每个像点的盒子与原子一起沿带变化：即在某 `pressure` 下相变的路径，使用 [Sheppard et al. (2012)](../reference/references.md#sheppard2012) 的广义固态弹性带。弹性带的能量为焓（能量加压强乘体积），焓最高的像点爬升到鞍点，那里原子不受力，盒子上的应力等于压强。Bain 路径把含两个原子的立方晶胞沿一个轴拉伸到 c/a = √2，从而把 bcc 变为 fcc；在钨中两者在 0 和 10 GPa 下都是极小点：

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

*用 Zhou 的 EAM，钨中沿 Bain 路径从 bcc（左）到 fcc（右）的焓。压强把鞍点从每原子 0.190 抬高到 0.254 eV，并把它移向 fcc，从 c/a = 1.233 到 1.295：即各 c/a 处对盒子取最小焓的最高值，精确到 1e-9 eV。*

两个原子使弹性带保持四方对称。在更大的盒子中，bcc 与 fcc 之间的四方晶体可能对原子挪移（shuffle）不稳定；用 Zhou 的 EAM 的钨从约 c/a = 1.2 起就是如此。在这种盒子中沿四方路径起始的弹性带只在没有任何东西破坏其对称性时停留在该路径上。任何破缺，例如 GPU 上单精度的舍入，都会让原子发生挪移，弹性带找到经过更低鞍点的更低路径。

像点的变量是带 `cell` 的 [`minimize`](minimize.md) 的变量：原子在初态盒子中的位置，以及把该盒子变为自身盒子的应变；后者按三个平均质量原子计，并缩放使应变的一步约与原子的一步等长（Sheppard 等人的"Jacobian"）。弹簧、切线和爬坡像点对它们一视同仁。末态的盒子可相对初态盒子有旋转：旋转被去除，结果中末态像点取初态的取向。其盒子必须是该模式允许的应变从初始盒子能得到的，如这里沿各轴由 bcc 得到 fcc。不给 `cell` 时，弹性带就是固定盒子的弹性带，精确到最后一位。

## 计算器 { #calculators }

用一个计算器时像点依次计算，每个使用 MDAPY 势函数的全部线程或在 GPU 上计算：这是 MDAPY 自带势函数最快的方式，弹性带的一步成本约等于每个像点计算一次。每个像点一个计算器时，它们同时计算，各在自己的线程中：适用于各自独立运行的计算器，例如 [VASP](potentials/vasp.md)，各在自己的目录中，在拥有全部像点所需处理器的作业中：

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

机器学习势的弹性带是 DFT 弹性带的良好起点：给出其像点 `images=band.images[1:-1]`，使 VASP 的弹性带从接近终点处开始。

## 多进程 { #on-many-processes }

由 `mpirun` 或 `srun` 启动时（同[分子动力学](processes.md)），各进程分担像点：每个进程整个计算自己的像点，像点 k 在进程号为 k 对进程数取模的进程上，每个进程在每一步持有整条弹性带并得到完整结果。路径与单进程的路径一致到最后一位。主进程写日志；某个进程上要求停止的 `callback` 使全部进程停止。每个像点一个计算器时，每个进程用相应的计算器计算自己的像点。

<!-- skip-test -->
```bash
MDAPY_NUM_THREADS=1 mpirun -np 5 python band.py  # 每个进程一个像点
```

当两状态的原子、元素或盒子不同，或给 `cell` 时周期方向不同或盒子无法由该模式的应变从初始盒子得到，像点与状态不匹配，像点数小于 1，`interpolation` 或 `cell` 未知，`spring`、`max_force`、`max_step`、`timestep`、`log_every` 或给 `cell` 时的 `max_stress` 不为正，`max_steps` 为负，计算器不计算能量和力（给 `cell` 时还有维里）或数目不是每个像点一个，或 `log` 无法写入时，`neb` 抛出 `InvalidParameter`；状态既没有质量也没有元素时抛出 [`MissingProperty`](../reference/api/utilities.md#mdapy.errors.MissingProperty)；能量或力不是有限数时抛出 [`CalculationFailed`](../reference/api/utilities.md#mdapy.errors.CalculationFailed)。

!!! quote "请引用"
    [Henkelman et al. (2000)](../reference/references.md#henkelman2000a)、[Henkelman and Jónsson (2000)](../reference/references.md#henkelman2000b)；用 `interpolation="idpp"` 时引用 [Smidstrup et al. (2014)](../reference/references.md#smidstrup2014)，用 `cell` 时引用 [Sheppard et al. (2012)](../reference/references.md#sheppard2012)，整个像点的平移引用 [Melander et al. (2015)](../reference/references.md#melander2015)。

<!-- translated from 5059480888c2 -->
