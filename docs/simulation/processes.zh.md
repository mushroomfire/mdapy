# 在多个进程上

<p class="runs-on" markdown>**运行环境** CPU，用 MPI 在多个进程上运行 · 每个进程一块 [GPU](gpu.md) · [LAMMPS](in-lammps.md) 自己划分它的模拟，见[在多个进程上运行 LAMMPS](../examples/mpi.md)</p>

如果体系太大，或者一个进程太慢，可以让许多进程分担同一个模拟，这些进程可以在一台机器上，也可以在集群的几个节点上。脚本不用改，用 `mpirun` 启动即可。MDAPY 会把盒子切成若干区块，每个进程一个。每个进程移动自己区块里的原子，并保存附近原子的副本。结果与一个进程的相同，只差舍入误差，因为力的求和顺序不同。

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics

crystal = build_crystal(
    "fcc", 3.615, elements="Cu", repeat=(50, 50, 50)
)  # 500 000 个原子
potential = EAM.zhou(["Cu"])

with MolecularDynamics(crystal, potential, timestep=0.002, log="md.log") as md:
    md.velocities(600, seed=1)
    md.run(
        10_000,
        ensemble="npt",
        temperature=300,
        pressure=0.0,
        thermo=500,
        restart="md.restart",
        restart_every=5000,
    )
    thermo = md.thermo
```

把脚本保存为 `heat.py`，在 16 个进程上运行，每个进程一个线程：

```bash
MDAPY_NUM_THREADS=1 mpirun -np 16 python heat.py
```

在使用 Slurm 的集群上，进程由 `srun` 启动。这时要指定集群所用的 MPI 插件，常见的是 PMIx：

```bash
MDAPY_NUM_THREADS=1 srun -n 64 --mpi=pmix python heat.py
```

## 需要什么 { #what-it-needs }

用 `pip install mpi4py` 安装 [mpi4py](https://mpi4py.readthedocs.io)。编译它的 MPI 必须与启动进程的 MPI 是同一个。

只要 `mpirun` 或 `mpiexec` 启动了不止一个进程，MDAPY 就会自动分担模拟。用 `srun` 加 PMIx 或 PMI-2 插件（`--mpi=pmix`、`--mpi=pmi2`）启动时也是如此。使用其他启动程序时，请在脚本里创建 `MolecularDynamics` 之前写上 `from mpi4py import MPI`。

## 每个进程都运行整个脚本 { #every-process-runs-the-script }

每个进程都从头到尾运行整个脚本，所以所有进程都要以同样的顺序调用 `MolecularDynamics` 的方法。每个进程都能得到完整的结果：`system`、`thermo`，以及 `save_every` 和 `iterate` 的帧，在所有进程上都相同。

日志和续算文件由主进程（rank 0）写。如果脚本自己要写文件，也只让主进程写，但每个进程都要读取各帧：

<!-- skip-test -->
```python
import mdapy
from mpi4py import MPI

main = MPI.COMM_WORLD.rank == 0

with MolecularDynamics(crystal, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    for frame in md.iterate(10_000, save_every=1000, ensemble="nvt", temperature=900):
        if main:
            mdapy.io.write(f"frame.{frame.info['timestep']}.xyz", frame)
```

续算文件与进程数无关。在 16 个进程上中断的模拟，可以在 32 个进程上接着算，也可以在一个进程上接着算。

各个进程必须从同一个体系开始，并使用相同的设置。创建 `MolecularDynamics`、调用 `velocities` 和开始每段模拟时，MDAPY 都会检查这一点。只要有一个进程不同，所有进程都会抛出 `InvalidParameter`。这样可以发现一种常见的错误：如果每个进程各设一个温度，得到的就会是一个各部分温度不同的体系。想同时做几个不同的模拟，见[下文](#a-simulation-on-each-process)。

如果有一个进程在模拟中出错，所有进程都会结束：

- 其他进程也运行到这段模拟的终点或者也出了错时，出错的进程抛出各自的错误，其余进程抛出 `RuntimeError`。
- 其他进程在等待出错的进程时，出错的进程会在 30 s 后打印错误并终止整个作业。否则作业会一直等下去，直到被队列系统停掉。

`minimize`、`neb` 和[路径积分动力学](pimd.md)也是这样。但有一种情况不在此列：如果一个进程比其他进程更早停止读取 `iterate` 的帧，其他进程会一直等它。所以请让所有进程在同一帧停止。

## 每个进程一个模拟 { #a-simulation-on-each-process }

MPI 也可以用来同时做许多独立的模拟，例如每个进程用一个温度或一个种子。设 `comm=MPI.COMM_SELF`，每个进程就单独做自己的模拟：

<!-- skip-test -->
```python
from mpi4py import MPI

world = MPI.COMM_WORLD
temperature = 300 + 100 * world.rank

with MolecularDynamics(
    crystal, potential, timestep=0.002, log=f"md.{world.rank}.log", comm=MPI.COMM_SELF
) as md:
    md.velocities(temperature, seed=1)
    md.run(10_000, ensemble="nvt", temperature=temperature)
```

如果每个模拟要用几个进程，就传入一组进程的通信器。例如，`MPI.COMM_WORLD.Split(world.rank // 4)` 把每四个进程分成一组。

`minimize`、`neb` 和 [LAMMPS 计算器](potentials/lammps.md)也接受 `comm`。对 LAMMPS 计算器来说，它指定 LAMMPS 在哪些进程上计算，所以用 `MPI.COMM_SELF` 时，每个进程都有自己的 LAMMPS。`neb` 把像点分给各个进程，每个进程计算自己的像点，因此不接受在多个进程上运行的 LAMMPS 计算器。如果给 `neb` 本身设 `comm=MPI.COMM_SELF` 就可以，这时所有进程一起计算每个像点。

## 能运行什么 { #what-it-runs }

所有系综都可以在多个进程上运行。[控制项](controls.md)中只有 `SwapAtoms`、`ChangeElements`、`ExchangeAtoms` 和 `SpinLangevin` 不行，它们只能在一个进程上运行；凡是带[磁矩](spin-lattice.md)的模拟也是如此。

支持的势函数有：

- [EAM](potentials/eam.md)、[ADP](potentials/adp.md)、[MEAM](potentials/meam.md)、[Tersoff](potentials/tersoff.md)、[Stillinger–Weber](potentials/stillinger-weber.md) 和[对势](potentials/pair-potentials.md)；
- [MIRAP](potentials/mirap.md)、[NEP](potentials/nep.md) 和 [PyTorch 模型](potentials/torch.md)；
- 由上面这些组成的 [`Overlay`](potentials/overlay.md)。

其他计算器只能在一个进程上运行，例如 [DFT-D3](potentials/d3.md)、[VASP](potentials/vasp.md) 和 ASE 的计算器。使用 [LAMMPS](potentials/lammps.md) 势函数时，模拟在 LAMMPS 中进行，由 LAMMPS 自己划分。

还有三种方法用别的方式分担工作：

- [路径积分动力学](pimd.md#on-many-processes)分配的是珠子，不是原子。
- [`neb`](neb.md#on-many-processes) 分配像点，可以使用任何计算器。
- [能量最小化](minimize.md)时，每个进程都保存所有原子并走同样的步，只分担力的计算，各自计算自己区块里的原子。

## 盒子怎样划分 { #how-the-box-is-split }

如果想知道进程数受什么限制，或者模拟比预期慢，可以看这一节，否则可以跳过。

**区块。** 盒子切成网格状的区块，并让区块之间的界面总面积最小，与 LAMMPS 的 `processors * * *` 相同。例如，16 个进程把立方体盒子切成 2 × 2 × 4 个区块。

**幽灵原子。** 计算自己原子的力时，进程还需要区块周围的原子。它保存这些原子的副本，称为幽灵原子，范围是某个作用距离再加 1 Å 的 skin。在 CPU 上，大多数势函数的作用距离就是截断半径。盒子沿每个被切开的矢量，厚度都必须大于作用距离加 skin。区块本身可以更薄，因为幽灵原子会从一个区块传到下一个区块。沿没有切开的矢量，盒子仍是周期的，不需要幽灵原子。

使用多体势时，进程在每一步中不只交换位置。EAM 把每个原子的嵌入函数的斜率发给它的幽灵原子；Tersoff、MEAM 和 NEP 把幽灵原子上的力传回给原来的原子。

MIRAP 在 CPU 上把原子和幽灵原子一起计算，需要更大的作用距离：先把它的截断半径与各消息层的截断半径相加，再乘以 2。对 mirap 截断半径为 6 Å 的模型，没有消息层时是 12 Å，XL 模型是 24 Å。[在 GPU 上](#with-a-gpu-each)，MIRAP 只需要截断半径。如果模型有成分专家，专家按整个体系的成分合并，不是按每个区块的成分。[PyTorch 模型](potentials/torch.md)的计算方式与 CPU 上的 MIRAP 相同。

**原子的移动。** 在大多数步中，幽灵原子只跟着原来的原子移动。等到原子或盒子的变化大到可能漏掉某些原子对时，离开区块的原子转到新区块所属的进程，幽灵原子也重新确定。如果盒子不变，就是在有原子移动了半个 skin 的时候。

**负载均衡。** 原子可能集中在一部分区块里，例如上方有真空的薄膜、团簇，或者冲击波后面的晶体。这时 MDAPY 会移动区块的界面，让每个进程的原子数大致相同，做法与 LAMMPS 的 `balance` 的 `shift` 方式类似。在 LAMMPS 中需要用 `fix balance`，在 MDAPY 中则是自动的。移动发生在重建近邻列表时，条件是原子最多的进程超过平均原子数的 1.1 倍。任何区块都不会薄于均匀切分时的十分之一。

例如，一层 14 个晶面的铜膜放在高度为膜厚两倍的盒子里，沿法向切成 4 个区块。如果均匀切分，有两个进程一个原子也没有；移动界面之后，每个进程有 3 或 4 个晶面。

**生长中的薄膜。** 使用 [`Deposit`](deposition.md) 的模拟在开始时重新选择网格。计算时，盒子只算到原子当时达到的高度，不包括上方的真空。所以薄膜较薄时只在面内切分，每个区块从盒子底部一直到顶部，薄膜在每个进程上均匀地长厚。例如，宽 100 Å、厚 20 Å 的薄膜用 16 个进程时，负担最重的进程有 2000 个原子和幽灵原子；如果按 130 Å 高的盒子选网格，会有 4500 个。薄膜较厚时，沿高度方向也会切分，区块的界面随生长移动。这个网格在后面的模拟中保持不变，直到又一段模拟使用 `Deposit`。

**线程。** 请让每个进程只用一个线程，进程数等于核数，也就是设 `MDAPY_NUM_THREADS=1`。使用一个线程时，对于 EAM、ADP 和对势，每对原子在所有进程中只计算一次，与 LAMMPS 的 `newton on` 相同，幽灵原子上的力再传回给原来的原子。使用多个线程时，为了避免两个线程写同一个原子，每个原子都自己计算它的所有原子对，这样更慢。与 LAMMPS 的用时比较见[性能](../performance/mpi.md)。

力的求和顺序取决于进程数和线程数，所以最后几位数字会有差别。

## 每个进程一块 GPU { #with-a-gpu-each }

势函数设了 `device="cuda"` 时，每个进程把自己的原子和幽灵原子放在一块 GPU 上，并在那里推进每一步，与[单块 GPU](gpu.md) 相同。如果只有一块 GPU，就不需要这样做：用一个进程，把整个模拟放在这块 GPU 上最快。

在大多数步中，GPU 之间只交换幽灵原子的位置、势函数需要的幽灵原子的数据，以及恒温器和恒压器用到的几个总和。与在 CPU 上一样，当原子的运动和盒子的变化大到可能漏掉某一对原子时，才重建近邻列表。重建时，原子转到新区块所属的进程，区块的界面像在 CPU 上那样移动，幽灵原子也重新确定。

除了 skin，幽灵原子要取多远、要交换哪些数据，取决于势函数：

| 势函数 | 幽灵原子的范围 | 除位置外还交换什么 |
|---|---|---|
| 对势 | 截断半径 | 无 |
| EAM | 截断半径 | 嵌入函数的斜率，从原子发给它的幽灵原子 |
| Stillinger–Weber、Tersoff | 截断半径 | 幽灵原子上的力，传回给原来的原子；有热场时（计算热导率）还有它们的维里 |
| NEP、MIRAP | 截断半径 | 幽灵原子上的力，传回给原来的原子；计算维里时还有它们的维里。如果 MIRAP 有消息层，例如 XL 模型中的那一层，还要把原子的特征发给幽灵原子，返回时传回能量对幽灵原子特征的导数；有热场时，每个特征还多传三个数，用于计算原子的维里 |
| [MIRAP-X](potentials/mirap.md#mirap-x) | 截断半径 | 与 MIRAP 相同。在每一层之前，幽灵原子收到这一层要读取的归一化特征；返回时，原来的原子收到能量对这些特征的导数 |
| ADP、MEAM | 截断半径的两倍 | 无 |

多个进程各用一块 GPU 时，不能使用 [`Deposit`](deposition.md)。请改用一块 GPU，或者在 CPU 上用多个进程。

### GPU 之间直接传输数据 { #sending-from-gpu-to-gpu }

如果 MPI 能直接发送 GPU 显存里的数据，数据就经 NVLink 或 PCIe 从一块 GPU 传到另一块。这样的 MPI 常称为 GPU-aware 或 CUDA-aware。否则，数据要经过主机内存中转，用时更长。

只有用 CUDA 编译的 Open MPI，MDAPY 才能自动识别，方法是调用 `MPIX_Query_cuda_support`。使用其他 MPI（包括为 AMD GPU 编译的 MPI），或者想自己决定时，请在每个进程上把 `MDAPY_GPU_AWARE_MPI` 设为 `1` 或 `0`：

```bash
MDAPY_GPU_AWARE_MPI=1 srun --ntasks-per-node=4 --gpus-per-node=4 --mpi=pmix python heat.py
```

只有确定 MPI 支持这项功能时才设为 `1`，否则进程会崩溃。

### 每个进程用哪块 GPU { #a-gpu-for-each-process }

同一台机器上的进程依次使用各块 GPU：第一个进程用第一块，第二个进程用第二块，依此类推。进程比 GPU 多时，再从第一块开始轮流。每个进程在本机上的编号由启动程序提供，即 Open MPI 的 `OMPI_COMM_WORLD_LOCAL_RANK`、MPICH 的 `MPI_LOCALRANKID` 或 Slurm 的 `SLURM_LOCALID`。如果集群的每个节点有 4 块 GPU，就这样启动：

```bash
srun -N 2 --ntasks-per-node=4 --gpus-per-node=4 --mpi=pmix python heat.py
```

不要加 `--gpu-bind=none`。如果作业分到的 GPU 在节点的各个 CPU 之间分布不均，加了这个选项，Slurm 26.05 给进程的 `CUDA_VISIBLE_DEVICES` 就可能缺少一部分 GPU。结果是几个进程挤在一块 GPU 上，另一块却空闲。模拟或最小化开始时，MDAPY 会比较各个进程所用的 GPU，发现这种情况就由第一个进程发出 `UserWarning`。如果进程本来就比 GPU 多，而且每块 GPU 都有进程使用，就不会警告。

## 错误 { #errors }

`MolecularDynamics`、`minimize` 和 `neb` 在下面几种情况会抛出 `InvalidParameter`：

- `comm` 不是 mpi4py 的通信器，或者没有安装 mpi4py；
- 同一个模拟的各个进程，体系或参数不同，这时每个进程都会抛出。

在多个进程上使用 `MolecularDynamics` 时，下面几种情况也会抛出该异常：

- 计算器不能分给多个进程，或者体系带有磁矩；
- 盒子沿某个被切开的矢量太薄，不大于幽灵原子的作用距离加 skin。盒子这样薄时 `minimize` 也会抛出该异常。请减少进程数。

模拟过程中，下面几种情况会抛出该异常：

- 盒子收缩到了这样薄；
- `Switch` 换成的势函数作用距离太长，盒子容纳不下；
- 用了 `SwapAtoms`、`ChangeElements` 或 `ExchangeAtoms`，或者在每个进程各用一块 GPU 时用了 `Deposit`；
- 某个原子在两次重建近邻列表之间移动超过一个区块。这说明时间步长太大了。

<!-- translated from 02d9fb2e2376 -->
