# 在多个进程上

<p class="runs-on" markdown>**运行位置** CPU、用 MPI 的多个进程 · 每个进程一块 [GPU](gpu.md) · [LAMMPS](in-lammps.md) 自行划分其运行：见[在多个进程上运行 LAMMPS](../examples/mpi.md)</p>

用 `mpirun` 启动的分子动力学脚本在其全部进程上共同运行：每个进程拥有盒子中一个区块内的原子，并保存附近原子的副本，因此对一个进程来说太大或太慢的体系可由多个进程分担，在一台或多台机器上。脚本保持原样，运行结果也一样：与单进程运行一致到力的舍入误差（求和顺序不同）。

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

保存为 `heat.py` 后，在 16 个进程（每个一个线程）上运行：

```bash
MDAPY_NUM_THREADS=1 mpirun -np 16 python heat.py
```

在使用 Slurm 的集群上，由 `srun` 启动进程，并使用集群指定的 MPI 插件，常见为 PMIx：

```bash
MDAPY_NUM_THREADS=1 srun -n 64 --mpi=pmix python heat.py
```

## 需要什么 { #what-it-needs }

[mpi4py](https://mpi4py.readthedocs.io)，需与启动进程的 MPI 一起构建：`pip install mpi4py`。当 `mpirun` 或 `mpiexec` 启动了多于一个进程，或 `srun` 使用 PMIx 或 PMI-2 插件（`--mpi=pmix`、`--mpi=pmi2`）时，MDAPY 会划分其动力学；使用其他启动器时，脚本应在创建 `MolecularDynamics` 之前导入 `mpi4py`。

## 每个进程都运行脚本 { #every-process-runs-the-script }

每个进程运行整个脚本：脚本构建的内容每个进程都构建，每个进程按相同顺序做 `MolecularDynamics` 的每一次调用，相当于所有进程的一次调用。每个进程都得到完整结果：`system`、`thermo` 以及 `save_every` 和 `iterate` 的帧在每个进程上相同。主进程（rank 0）写日志和续算文件。脚本自己写的文件由主进程单独写，但每个进程都要遍历各帧：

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

续算文件按原子自身的顺序保存原子，与进程数无关：在 16 个进程上中断的运行可在 32 个或 1 个进程上从其文件继续。

同一动力学的各进程必须持有相同的体系并执行相同的运行。每个进程在 `MolecularDynamics`、`velocities` 和每次运行时检查这一点，若有进程不同，每个进程都抛出 `InvalidParameter`。没有这一检查，每个进程各自的温度会给出由各进程原子拼成的一个体系，各部分处于各自的温度。

运行中某个进程失败时，每个进程都会结束：当所有进程都到达终点或也失败时，各自抛出自己的错误，没有错误的进程抛出 `RuntimeError`；当其他进程在等待失败的进程时，它在 30 s 后打印其错误并终止作业，否则作业会一直等到被队列停止。`minimize`、`neb` 和[路径积分动力学](pimd.md)也是如此。`iterate` 的帧由所有进程读到同一个位置：单独停止读取的进程会让其他进程一直等待。

## 每个进程一个模拟 { #a-simulation-on-each-process }

对于许多独立的模拟（例如每个进程一个温度或种子），`comm=MPI.COMM_SELF` 给每个进程自己的模拟，如同它单独运行：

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

一组进程的通信器可把模拟在该组内划分：`MPI.COMM_WORLD.Split(world.rank // 4)` 让每四个进程运行一个自己的模拟。`minimize` 和 `neb` 也接受 `comm`，[LAMMPS 计算器](potentials/lammps.md)也接受，其 LAMMPS 在给定进程上计算：`MPI.COMM_SELF` 表示每个进程有自己的 LAMMPS。`neb` 在其进程间分配像点，每个进程计算自己的像点，因此它拒绝在多个进程上的 LAMMPS 计算器，除非 `neb` 以 `comm=MPI.COMM_SELF` 运行，此时各进程一起计算每个像点。

## 盒子如何划分 { #how-the-box-is-split }

盒子被切成区块网格，每个进程一个，区块间的表面积最小，同 LAMMPS 的 `processors * * *`：16 个进程把立方盒子切成 2 × 2 × 4。每个进程只计算自己区块中的原子，依据这些原子和幽灵原子——即区块周围势函数截断半径加 1 Å skin 以内的原子副本，来自周围进程，包括周期镜像；沿只有一个区块的盒子矢量，盒子保持周期，没有幽灵原子。多体势中原子从近邻得到的量在每一步内传给它的幽灵原子（例如 EAM 嵌入函数的斜率），或者进程中原子对幽灵原子的力传回对应原子（Tersoff、MEAM 和 NEP）。MIRAP 在 CPU 上整体计算进程的原子和幽灵原子，幽灵原子取到“截断半径与各消息层截断半径之和”的两倍以内（mirap 无消息层的 6 Å 模型为 12 Å，XL 模型为 24 Å）；[在 GPU 上](#with-a-gpu-each)除 MIRAP-X 外只需一个截断半径以内的幽灵原子。其专家按全部原子的成分合并，与区块中有什么无关。[PyTorch 模型](potentials/torch.md)按 CPU 上 MIRAP 的方式计算，幽灵原子取到两倍 reach 以内。比截断半径薄的区块把幽灵原子逐区块传递，因此盒子可切成它容得下的任意多区块，只要沿每个被切分的矢量它厚于截断半径加 skin。当原子和盒子移动到可能漏掉某对原子时（盒子不变时某原子移动半个 skin），原子转到其区块所在进程，幽灵原子重新查找；其间幽灵原子随其原子和盒子移动。

当原子聚集在某些区块中时（例如带真空盒子中的薄膜、团簇或冲击波后的晶体），区块面移动以分担原子，同 LAMMPS `balance` 的 `shift` 方式，只是它自动进行，而 LAMMPS 需要 `fix balance`。在构建近邻列表时，如果原子最多的进程的原子数超过平均值的 1.1 倍，沿每个被切分盒子矢量的区块面会移动，使它们之间的各层含同样多的原子，任何层不薄于均匀层的十分之一，原子转到新区块对应的进程。例如铜薄膜位于两倍其厚度的盒子中，沿其法向切成 4 个区块，在区块面移动前有两个进程什么都没有；移动后各进程持有其 14 个晶面中的 3 或 4 个。原子仍然分配均衡时区块面保持原位，盒子变化时随盒子移动。

由 [`Deposit`](deposition.md) 生长薄膜的运行在开始时重新选择网格：在只到原子当前最高处、不含上方真空的盒子中取表面最小的区块。于是较薄的膜只沿其平面切分，每个区块从盒子底部贯穿到顶部，在各进程上均匀生长；对宽 100 Å、厚 20 Å 的薄膜在 16 个进程上，原子和幽灵原子最多的进程有 2000 个，而按高 130 Å 盒子的网格则有 4500 个。较厚的薄膜也沿高度切分，区块面随生长移动。该网格沿用于之后的运行，直到另一个带 `Deposit` 的运行。

单线程的进程对 EAM、ADP 和对势，每对原子在全部进程中只计算一次，同 LAMMPS 的 `newton on`：两个原子都属于它的原子对算一次，它的原子与幽灵原子构成的原子对由两个进程之一计算，跨区块每个面的原子对两侧各算一半，幽灵原子上的力传回对应原子。由 `MDAPY_NUM_THREADS` 设为多线程的进程则让每个原子收集自己的原子对，使各线程只写自己的原子。每个进程一个线程更快：进程数与核数相同，并设 `MDAPY_NUM_THREADS=1`；[性能](../performance/mpi.md)将其耗时与 LAMMPS 比较。多进程运行中力的求和顺序与单进程不同，因此最后几位数字随进程数和线程数而不同。

## 它能运行什么 { #what-it-runs }

在 CPU 上运行的每种系综和每个控制项（见[各功能在哪里运行](index.md#what-it-can-do)），`SwapAtoms` 除外，配合 MDAPY 自己的势函数：[EAM](potentials/eam.md)、[ADP](potentials/adp.md)、[MEAM](potentials/meam.md)、[MIRAP](potentials/mirap.md)、[NEP](potentials/nep.md)、[Tersoff](potentials/tersoff.md)、[Stillinger–Weber](potentials/stillinger-weber.md) 和[对势](potentials/pair-potentials.md)，以及 [PyTorch 模型](potentials/torch.md)。其他计算器（例如 ASE 或 [VASP](potentials/vasp.md) 的）在单个进程上运行；[LAMMPS](potentials/lammps.md) 势函数在 LAMMPS 中运行动力学，由 LAMMPS 自行划分。[`neb`](neb.md#on-many-processes) 在进程间分配像点，可用任何计算器。

[能量最小化](minimize.md)以同样方式分担力的计算：每个进程保存全部原子、执行同样的步骤，计算自己区块中原子的力，幽灵原子从全部原子中找出，区块面像动力学中那样移动以分担原子。

## 每个进程一块 GPU { #with-a-gpu-each }

对 `device="cuda"` 的势函数，每个进程把其原子和幽灵原子保存在一块 GPU 上，动力学的时间步在那里推进，同[单块 GPU](gpu.md)。每一步只发出其他进程作为幽灵原子保存的那些原子的位置，以及恒温器和恒压器所需的几个总和。在两次构建近邻列表之间，没有别的数据离开 GPU。当任一进程的某原子移动了半个 skin 或盒子改变时构建（因此使用恒压器时每一步都构建），构建时原子转到其区块对应的进程（区块面像 CPU 上那样移动），并重新查找幽灵原子。

对势、EAM、Stillinger-Weber、Tersoff、NEP 和 MIRAP 像 KOKKOS 一样取截断半径加 skin 以内的幽灵原子。EAM 在每一步的密度与力之间把原子嵌入函数的斜率发送给它们的幽灵原子。MIRAP 的消息层（mirap 的 XL 大小中有一层）把原子的特征发送给幽灵原子，返回时把能量对幽灵原子特征的导数传回对应原子；施加热场时，为了各原子的维里，每个特征还多传三个数。Stillinger-Weber 和 Tersoff 的各项以及 NEP 和 MIRAP 的能量是进程自身原子的，它们留在幽灵原子上的力传回对应原子，施加热场时还连同它们的维里传回，NEP 和 MIRAP 在计算维里时总是如此。ADP 和 MEAM 取两倍截断半径加 skin 以内的幽灵原子，使每块 GPU 能从全部近邻计算其进程的原子；[MIRAP-X](potentials/mirap.md#mirap-x) 取“截断半径与其各层截断半径之和”的两倍、再加 skin 以内的幽灵原子。[`Deposit`](deposition.md) 在单块 GPU 上或 CPU 上多个进程运行，不支持多个进程各用一块 GPU。

进程间发送的数据，当 MPI 能传输 GPU 显存时（用 CUDA 构建的 MPI，常称 GPU-aware 或 CUDA-aware），直接在 GPU 显存中交给 MPI，经一台机器内 GPU 间的 NVLink 或 PCIe；否则经主机内存，耗时更长。MDAPY 向 Open MPI 查询它是否传输 GPU 显存（`MPIX_Query_cuda_support`）。对其他 MPI，或要自行决定时，在每个进程上把 `MDAPY_GPU_AWARE_MPI` 设为 `1` 或 `0`：

```bash
MDAPY_GPU_AWARE_MPI=1 srun --ntasks-per-node=4 --gpus-per-node=4 --mpi=pmix python heat.py
```

在设为 `1` 而 MPI 不传输 GPU 显存时，进程会崩溃。

### 每个进程对应一块 GPU { #a-gpu-for-each-process }

一台机器上的进程轮流分享其 GPU：机器上第一个进程取第一块 GPU，第二个取第二块，依此类推，进程多于 GPU 时从第一块重新开始。启动器给进程编号（Open MPI 的 `OMPI_COMM_WORLD_LOCAL_RANK`、MPICH 的 `MPI_LOCALRANKID`、Slurm 的 `SLURM_LOCALID`）。在每节点 4 块 GPU 的集群上：

```bash
srun -N 2 --ntasks-per-node=4 --gpus-per-node=4 --mpi=pmix python heat.py
```

不要使用 `--gpu-bind=none`。使用它时，当作业的 GPU 在节点各处理器间分布不均，Slurm 26.05 可能给进程一个缺少部分作业 GPU 的 `CUDA_VISIBLE_DEVICES`：于是进程共享一块 GPU 而另一块闲置。动力学或最小化开始时，MDAPY 比较各进程的 GPU，并对此发出警告，即第一个进程的 `UserWarning`。当进程多于 GPU 且每块 GPU 都有进程时不警告。

在单机单 GPU 上，一个进程在其 GPU 上运行整个动力学更快：见[在 GPU 上](gpu.md)。

## 错误 { #errors }

当 `comm` 不是 mpi4py 的通信器时，`MolecularDynamics`、`minimize` 和 `neb` 抛出 `InvalidParameter`；当同一模拟的各进程持有不同体系或选项时，每个进程都抛出该异常。MPI 下，当计算器不是 MDAPY 自己的势函数、盒子沿某个被切分矢量薄于幽灵原子的范围，以及未安装 mpi4py 时，`MolecularDynamics` 抛出 `InvalidParameter`。当盒子收缩到那样薄、`Switch` 切换到作用范围超过盒子所能容纳的势函数，或某原子在两次构建近邻列表之间移动超过一个区块（时间步长远远过大的迹象）时，运行抛出该异常。

<!-- translated from 611034d1fad2 -->
