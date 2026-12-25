# GPU、内存与精度 { #gpus-memory-and-precision }

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

本页说明多块 GPU 如何分担一个或多个构型，以及一个晶胞占用多少 GPU 显存；[DFT](dft.md) 的参数 `precision` 和 `kernels` 选择运算精度和使用哪一套计算核。

## 多 GPU { #many-gpus }

GPU 以两种方式为 DFT 服务。多个构型（如训练集的标注）并行运行，每个构型用一块 GPU，或几个构型共用一块。一个对单块 GPU 太大或太慢的构型，通过 `comm` 在多块 GPU 上运行：[一个构型跑在多块 GPU 上](#one-configuration-on-several-gpus)。

### 多个构型 { #many-configurations }

多个构型以各自独立进程的方式分享一台机器上的 GPU，每进程一块，由 `mpirun` 启动：

<!-- skip-test -->
```python
from mpi4py import MPI

from mdapy.calculators import DFT
from mdapy.io import read, write

rank, size = MPI.COMM_WORLD.Get_rank(), MPI.COMM_WORLD.Get_size()
dft = DFT(600.0, kspacing=0.2, gpu=rank % 4)  # 每台机器 4 块 GPU
mine = [read(f"structures/{i}.xyz") for i in range(rank, 1000, size)]
labelled = [dft.compute(s, ("energy", "forces", "virial")).attach(s) for s in mine]
write(f"train-{rank}.xyz", labelled)
```

小晶胞会让 GPU 大部分空闲。它的 k 点会自行在 CPU 线程上并行求解，多个构型则可由一个进程的多个线程共享一块 GPU，每个线程各有自己的计算器：

<!-- skip-test -->
```python
from concurrent.futures import ThreadPoolExecutor

from mdapy.calculators import DFT
from mdapy.io import read_trajectory, write

structures = list(read_trajectory("structures.xyz"))


def label(part):
    dft = DFT(600.0, kspacing=0.2)
    return [dft.compute(s, ("energy", "forces", "virial")).attach(s) for s in part]


with ThreadPoolExecutor(4) as pool:
    parts = list(pool.map(label, [structures[i::4] for i in range(4)]))
write("train.xyz", [s for part in parts for s in part])
```

对磁性晶胞，请给计算器 [`rescue=True`](scf.md#rescuing-a-field)，使不收敛的自洽场在报错前换用其他设置再试。

对几十个原子的晶胞，四到八个线程即可占满一块 GPU；几百个原子的晶胞单独就能占满。并行运行的构型占用它们各自[显存](#memory-of-the-gpu)之和。

### 一个构型跑在多块 GPU 上 { #one-configuration-on-several-gpus }

k 点很多或带两个自旋的一个构型可以跑在多块 GPU 上：给了 `comm` 后，各进程分担自旋与 k 点的组合对，每块 GPU 保存自己那些组合的能带，每个进程都得到完整结果。当构型的这类组合对数至少与 GPU 数相同时才划算。

<!-- skip-test -->
```python
from mpi4py import MPI

from mdapy.calculators import DFT
from mdapy.io import read

dft = DFT(600.0, kpoints=(4, 4, 4), magmoms={"Fe": 2.5}, comm=MPI.COMM_WORLD)
result = dft.compute(read("fe54.xyz"), ("energy", "forces", "virial"))
if MPI.COMM_WORLD.Get_rank() == 0:
    print(result.energy)
```

当进程数多于组合对数时（如只取 Γ 点的大晶胞），每个池中的进程组成一个能带组：它们分担能带的平面波，各自持有每条能带和原子投影子的一部分，逐步协同求解。能带组把晶胞的显存分散到各 GPU 上，使单块 GPU 放不下的晶胞可以跑在多块上，对几百个原子的晶胞是划算的；几十个原子的晶胞在多块 GPU 上比在一块上慢。同一台机器上一个组的 GPU 直接互传数据；跨机器的组经由 CPU 传输，收益很小。池优先：8 个进程、2 个组合对时，是 2 个池、每池 4 个进程。非共线自旋和自旋轨道耦合的能带（旋量）同样组成能带组，各进程持有两个分量的自己那部分行。带 `comm` 的 `DFT` 的[电子结构](electronic-structure.md#results)也在进程间分担波矢：能带结构、态密度和介电响应。

当某个进程失败而其他进程在等它时（如某进程的 GPU 剩余显存太少），它在 30 s 后打印错误并终止整个作业。

<!-- skip-test -->
```python
# mpirun -np 2 python silicon.py，在装有两块 GPU 的机器上
from mpi4py import MPI

from mdapy.build import build_crystal
from mdapy.calculators import DFT

si = build_crystal("diamond", 5.431, elements="Si", repeat=(5, 5, 5))  # 1000 个原子
dft = DFT(300.0, kpoints=(1, 1, 1), comm=MPI.COMM_WORLD)
result = dft.compute(si, ("energy", "forces"))
```

安装 NVIDIA 的集合通信库 NCCL（与 mpi4py 一样是独立的包）后，

```bash
pip install nvidia-nccl-cu12
```

能带组的 GPU 通过它传输数据，能带傅里叶变换前后的转置与变换重叠进行。组建立时会查找它；没有它，或组内进程共用一块 GPU 时，MDAPY 自己传输数据，结果相同。Γ 点 512 个硅原子，四块经 CPU 相连的 V100：单 GPU 109.6 s，四块无 NCCL 43.8 s，有 NCCL 38.2 s（为单 GPU 的 2.9 倍速）。

## 精度与计算核 { #precision-and-kernels }

`precision` 选择自洽场的运算精度：

| `precision` | 运行内容 |
|---|---|
| `"double"`（默认） | 每一步都用双精度 |
| `"mixed"` | 前几步用单精度，最后用双精度，适合双精度能力弱的 GPU（多数游戏和工作站显卡）；标注即双精度结果，`last["single_steps"]` 统计单精度步数 |
| `"auto"` | 双精度能力弱的 GPU 用混合精度，V100、A100、H100 和 GH200 用双精度 |

混合精度在峰值时多占 5 到 10 % 的 GPU 显存：刚好只能以双精度放下的晶胞请用 `"double"`。

`kernels` 选择在 GPU 上运行谁的计算核：

| `kernels` | 运行内容 |
|---|---|
| `"mdapy"`（默认） | MDAPY 自己的：快速傅里叶变换、稠密线性代数（矩阵乘积和三角求解）、Hermitian 本征求解器和 Cholesky 分解，DFT 原本要从厂商库取用的只有这些，因此它不加载厂商库。只有给定网格的尺寸不是 2、3、5、7 之积时，才交给厂商的 FFT。同一 GPU 上的同一计算每次运行给出逐位相同的数值 |
| `"vendor"` | 全部用厂商的 GPU 库：NVIDIA GPU 上为 cuFFT、cuBLAS 和 cuSOLVER，属于额外依赖 `cuda12-vendor`；AMD GPU 上为 hipFFT、hipBLAS 和 hipSOLVER。当 k 点并行求解时，它们不保证每次运行逐位相同 |

两者结果在舍入范围内一致，`last["provenance"]` 记录用的是哪一个。它们的速度见[性能](../performance/dft.md)。

## GPU 显存 { #memory-of-the-gpu }

一个构型在 GPU 上保存每个 k 点和自旋的能带：n 个平面波乘以能带数个复数，每个 16 字节，对体积 Ω bohr³、`encut` 为 E hartree 的晶胞，n 约为 $\Omega\,(2E)^{3/2}/6\pi^2$（只取 Γ 点时为其一半，因为能带是实的）；k 点很多时它们占了大部分显存。此外还有原子的投影子、本征求解器的基（两倍能带数）、傅里叶变换的工作盒子（最多 256 MiB）以及网格上的密度和势。CUDA 上下文再占 0.3 到 0.6 GiB，厂商库（`kernels="vendor"`）在 H100 或 GH200 上每个求解 k 点的主机线程约占 0.4 GiB（V100 上 0.05 GiB）：k 点很多的小晶胞跑八个线程。以下在 GH200 上用厂商库、双精度实测，晶胞按训练集那样做了扰动，因此只有时间反演能约化 k 点：

| 晶胞 | 截断能、kspacing | k 点 × 自旋 | 能带数 | 使用中 (GiB) | GPU 上 (GiB) |
|---|---|---|---:|---:|---:|
| Al4，fcc | 600 eV，0.15 1/Å | 666 × 1 | 10 | 0.4 | 4.4 |
| Al32 | 600 eV，0.15 1/Å | 112 × 1 | 58 | 2.4 | 3.5 |
| Al108 | 600 eV，Γ | 1 × 1 | 195 | 2.6 | 3.6 |
| Al108 | 600 eV，0.15 1/Å | 36 × 1 | 195 | 10.3 | 11.4 |
| Fe16，bcc，3 μB | 900 eV，0.2 1/Å | 112 × 2 | 154 | 6.4 | 7.8 |
| Fe54，bcc，3 μB | 900 eV，0.2 1/Å | 36 × 2 | 519 | 25.0 | 26.8 |

“使用中”是 DFT 数组的峰值，“GPU 上”是设备上的峰值，含上下文和库。混合精度多占 5 到 10 %。并行运行的构型占用各自之和：八个 Al32 同时运行占 19.2 GiB，可放入 32 GB 的 V100，十六个则放不下。一次运行把用到的内存保存在内存池中，结束时把超出其各步用量的部分归还给设备：进程持有的是最近几次运行的内存，而不是它曾经用过的最大值。HIP 的内存池归还释放内存更早，只要它持有的空闲多于使用中的部分。`last["gpu_memory"]` 给出各步结束时的最大值，单位 MiB：DFT 数组的 `in_use` 和其内存池的 `reserved`（整个进程，含各线程的构型），以及 `device`，即 GPU 上使用中的量，也含 CUDA 上下文、库和其他进程。见[实测数据](../performance/dft.md#memory)。

### 能带放在主机上 { #bands-on-the-host }

k 点很多的小晶胞，显存大部分被能带占用，旋量尤甚：其能带长一倍、数目多一倍。给 `bands_on_host=True` 时，每个 k 点和自旋的能带保存在主机内存中（为传输锁页），在求解、累加密度或计算力和应力时复制到 GPU，算完再传回：GPU 一次只保存一个 k 点的能带（每个求解 k 点的主机线程各一个），主机保存全部。

<!-- skip-test -->
```python
from mdapy.calculators import DFT

dft = DFT(816, kpoints=(10, 10, 10), magmoms=[[0.0, 0.0, 2.5]], spin_orbit=True,
          symmetry=False, functional="lda_pw", pseudopotentials="pd-fr", bands_on_host=True)  # fmt: skip
```

结果与能带放在 GPU 上逐位相同。带自旋轨道耦合的铁，30 Ha、10 x 10 x 10 的 k 点网格且无对称性，能带占 459 MiB：在以 PCIe 3 与主机相连的 V100 上，能带在 GPU 上时 GPU 最多占 490 MiB，能带在主机上时为 32 MiB，各步耗时多 2 %（6 x 6 x 6 个 k 点时多 1 %）。一次运行留在主机上的能带供下一次从它们起步的运行使用（`restart`）。杂化泛函（`"hse"`）和能带组（进程多于 k 点与自旋的组合）需要每条能带都在 GPU 上，不接受该选项；响应计算（`dielectric`、微扰理论声子）求解自身的自洽场时，能带放在 GPU 上。

## 多 GPU 上的电子结构 { #the-electronic-structure-on-several-gpus }

对由 `mpirun` 启动的多进程通信器上的 `DFT`，自洽场像 [DFT](#many-gpus) 那样在所有进程上运行，其后的计算也一样：其他波矢上的能带（`energies`、`band_structure`、`dos`、`projected_dos`、`populations`、`unfold`、`thermal`）在进程间分担，每进程一块 GPU、各解一组波矢；`dielectric` 像自洽场的池那样分担其网格的波矢（和自旋）；`phonons` 和 `electron_phonon` 分担对称性无法相互联系的声子波矢，每个进程在其 GPU 上求出轮到自己的动力学矩阵，因此进程多于这些波矢时没有收益；每个进程都得到完整结果。密度的各种场（`density`、`magnetization`、`kinetic_energy_density`、`elf`、`electrostatic_potential`、`bader`、`work_function`）在每个进程上都计算。

<!-- skip-test -->
```python
# mpirun -np 4 python sic.py，在装有四块 GPU 的机器上
from mpi4py import MPI

from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell

silicon_carbide = primitive_cell(
    build_crystal("zincblende", 4.36, elements=["Si", "C"])
)
dft = DFT(800.0, kspacing=0.2, smearing="fixed", comm=MPI.COMM_WORLD)
structure = electronic_structure(silicon_carbide, dft)
response = structure.dielectric(10)
bands = structure.band_structure("auto")  # 每个进程上都相同
```

<!-- translated from 20a9e7041191 -->
