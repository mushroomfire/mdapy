# GPU、显存与精度

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

大多数计算用一块 GPU 就够了。本页说明怎样使用多块 GPU、一个晶胞需要多少显存，以及显存不够时怎么办。本页还介绍 [DFT 计算器](dft.md)的两个参数：`precision` 选择计算精度，`kernels` 选择在 GPU 上使用谁的代码。

## 使用多块 GPU { #many-gpus }

使用多块 GPU 有两种方式。如果有许多构型，例如训练集的标签，就让它们同时计算，每块 GPU 算一个或几个。如果只有一个构型，但一块 GPU 装不下或算得太慢，就用 `comm` 让几块 GPU 共同计算它，见[用多块 GPU 计算一个构型](#one-configuration-on-several-gpus)。

### 许多构型 { #many-configurations }

用 `mpirun` 为每块 GPU 启动一个进程，每个进程计算自己分到的构型：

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

小晶胞只用到 GPU 能力的一小部分。MDAPY 已经用 CPU 的多个线程同时求解它的各个 k 点。要进一步用满 GPU，可以在一个进程中用几个线程同时计算几个构型。每个线程需要自己的计算器：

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

计算磁性晶胞时，请在计算器中设置 [`rescue=True`](scf.md#rescuing-a-field)。这样，晶胞不收敛时会先换其他设置再试，都不行才抛出错误。

晶胞有几十个原子时，四到八个线程就能用满一块 GPU。几百个原子的晶胞单独就能用满。同时计算的构型所需的[显存](#memory-of-the-gpu)要相加。

### 用多块 GPU 计算一个构型 { #one-configuration-on-several-gpus }

设置 `comm` 后，几个进程共同计算一个构型。它们分担各个 k 点，有自旋时还分担两种自旋：每块 GPU 求解分给自己的那些自旋与 k 点组合的能带，每个进程都得到完整的结果。如果这样的组合数不少于 GPU 数，这种方式就很划算。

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

**进程数多于组合数时。** 只用 Γ 点的大晶胞只有一个组合，有自旋时有两个。这时，处理同一个组合的进程组成一个能带组，分担各条能带的平面波：每个进程存储每条能带和投影子的一部分，各进程一步一步地共同求解能带。这样，晶胞所需的显存就分散到组内的各块 GPU 上，一块 GPU 装不下的晶胞也能用几块 GPU 计算。对几百个原子的晶胞，这样做能节省时间；对几十个原子的晶胞，用几块 GPU 反而比用一块慢。

- MDAPY 先把进程分给各个组合，再组成能带组。例如 8 个进程、2 个组合时，分成 2 组，每组 4 个进程。
- 同一台机器上，组内的 GPU 直接互传数据。跨机器的能带组只有使用 NCCL（见下文）才有加速。不用 NCCL 时，数据要经过 CPU 传输，计算可能比只用一块 GPU 还慢。
- 非共线自旋和自旋轨道耦合的能带也以同样的方式组成能带组。
- 如果 `DFT` 设置了 `comm`，由它得到的[电子结构](electronic-structure.md#results)也会让各进程分担波矢，见[下文](#the-electronic-structure-on-several-gpus)。

如果一个进程出错而其他进程还在等它，例如它的 GPU 显存不够，它会在 30 s 后打印错误并结束整个作业。

下面的例子用两块 GPU 计算一个大晶胞：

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

在 NVIDIA GPU 上，能带组可以通过 NCCL 交换数据，这是 NVIDIA 专门用于 GPU 间通信的库。它与 mpi4py 一样，是需要另外安装的包：

```bash
pip install nvidia-nccl-cu12
```

MDAPY 在组成能带组时会自动查找 NCCL。使用 NCCL 时，能带在傅里叶变换前后的转置可以与变换同时进行，从而节省时间。如果没有安装 NCCL，或者组内有进程共用一块 GPU，MDAPY 就自己交换数据，结果相同。以只用 Γ 点的 512 个硅原子为例，在通过 CPU 相连的 V100 GPU 上，一块 GPU 用时 109.6 s；四块 GPU 不用 NCCL 时为 43.8 s，使用 NCCL 时为 38.2 s，速度是一块 GPU 的 2.9 倍。

## 精度与计算内核 { #precision-and-kernels }

`precision` 选择自洽计算的精度：

| `precision` | 怎样计算 |
|---|---|
| `"double"`（默认） | 每一步都用双精度 |
| `"mixed"` | 前面的步用单精度，最后的步用双精度。适合双精度性能较弱的 GPU，大多数游戏卡和工作站显卡都是如此。结果具有双精度的准确度，`last["single_steps"]` 是单精度的步数 |
| `"auto"` | 在双精度性能较弱的 GPU 上相当于 `"mixed"`，在 V100、A100、H100 和 GH200 上相当于 `"double"` |

混合精度的显存峰值要高 5% 到 10%。如果晶胞用双精度刚刚装得下，就保持 `"double"`。

`kernels` 选择由谁的代码在 GPU 上做数值计算：

| `kernels` | 怎样计算 |
|---|---|
| `"mdapy"`（默认） | DFT 程序通常调用厂商库来做的计算，全部由 MDAPY 自己的代码完成：快速傅里叶变换、矩阵乘法和三角方程求解、厄米本征求解和 Cholesky 分解。厂商的库根本不会加载，除非网格的某个尺寸不是 2、3、5、7 的乘积，这时改用厂商的 FFT。在同一块 GPU 上重复同一个计算，每次结果都逐位相同 |
| `"vendor"` | 使用厂商的库：NVIDIA GPU 上是 cuFFT、cuBLAS 和 cuSOLVER，由附加依赖 `cuda12-vendor` 安装；AMD GPU 上是 hipFFT、hipBLAS 和 hipSOLVER。同时求解几个 k 点时，这些库不保证每次运行的结果逐位相同 |

两者的结果在舍入误差内一致，`last["provenance"]` 记录实际用了哪一种。速度比较见[性能](../performance/dft.md)。

## GPU 的显存 { #memory-of-the-gpu }

k 点很多时，大部分显存用来存放能带。对每个 k 点和自旋，MDAPY 存储的复数个数等于平面波数 n 乘以能带数，每个复数占 16 字节。体积为 Ω bohr³、截断能 `encut` 为 E hartree 的晶胞约有 $\Omega\,(2E)^{3/2}/6\pi^2$ 个平面波；如果 Γ 是唯一的 k 点，能带是实数，平面波数减半。其他需要显存的还有：

- 原子的投影子、本征求解器的基（是正在求解的能带的两倍大）、傅里叶变换的网格（最多 256 MiB），以及网格上的密度和势；
- CUDA 上下文，0.3 到 0.6 GiB；
- 设置 `kernels="vendor"` 时，厂商的库。求解 k 点的每个 CPU 线程，在 H100 或 GH200 上约需 0.4 GiB，在 V100 上约需 0.05 GiB。k 点很多的小晶胞使用八个这样的线程。

下表是在 GH200 上的实测值，使用厂商的库和双精度。原子像训练集中那样偏离了平衡位置，所以只有时间反演能减少 k 点：

| 晶胞 | 截断能、kspacing | k 点 × 自旋 | 能带数 | 使用中 (GiB) | GPU 总占用 (GiB) |
|---|---|---|---:|---:|---:|
| Al4，fcc | 600 eV，0.15 1/Å | 666 × 1 | 10 | 0.4 | 4.4 |
| Al32 | 600 eV，0.15 1/Å | 112 × 1 | 58 | 2.4 | 3.5 |
| Al108 | 600 eV，Γ | 1 × 1 | 195 | 2.6 | 3.6 |
| Al108 | 600 eV，0.15 1/Å | 36 × 1 | 195 | 10.3 | 11.4 |
| Fe16，bcc，3 μB | 900 eV，0.2 1/Å | 112 × 2 | 154 | 6.4 | 7.8 |
| Fe54，bcc，3 μB | 900 eV，0.2 1/Å | 36 × 2 | 519 | 25.0 | 26.8 |

“使用中”是 DFT 的数组所占显存的峰值，“GPU 总占用”是整块 GPU 的峰值，包括上下文和库。混合精度还要多 5% 到 10%。同时计算几个构型时，所需显存要相加：同时计算八个 Al32 晶胞需要 19.2 GiB，32 GB 的 V100 装得下，十六个就装不下了。

计算所用的显存由一个显存池管理。计算结束时，池中超出各步所需的部分会还给 GPU，所以进程占用的是最近几次计算所需的显存，而不是历史上的最大值。在 AMD GPU 上归还得更早：只要空闲的显存多于正在使用的，就会归还。

`last["gpu_memory"]` 是各步结束时测得的最大值，单位 MiB。`in_use` 是 DFT 的数组所占的显存，`reserved` 是显存池的大小，两者都针对整个进程，包括所有线程正在计算的构型。`device` 是 GPU 上占用的全部显存，包括上下文、库和其他进程。更多数据见[实测结果](../performance/dft.md#memory)。

### 把能带放在主机内存中 { #bands-on-the-host }

k 点很多的小晶胞，几乎全部显存都用来存放能带。能带是旋量时更是如此，因为长度和数量都加倍。如果显存放不下，就设置 `bands_on_host=True`。这时所有 k 点和自旋的能带都放在主机内存中，使用可以快速复制的锁页内存。求解某个 k 点，或者用它计算密度、力和应力时，MDAPY 才把这个 k 点的能带复制到 GPU，求解之后再复制回来。这样，每个求解 k 点的 CPU 线程在 GPU 上只存放一个 k 点的能带。

<!-- skip-test -->
```python
from mdapy.calculators import DFT

dft = DFT(816, kpoints=(10, 10, 10), magmoms=[[0.0, 0.0, 2.5]], spin_orbit=True,
          symmetry=False, functional="lda_pw", pseudopotentials="pd-fr", bands_on_host=True)  # fmt: skip
```

结果逐位相同。我们用考虑自旋轨道耦合的铁测试了额外的开销：截断能 30 Ha，10 x 10 x 10 的 k 点网格，不用对称性，能带占 459 MiB。使用中的显存从 490 MiB 降到 32 MiB。在用 PCIe 3 与主机相连的 V100 上，每步耗时增加 2%；6 x 6 x 6 的 k 点网格增加 1%。

设置 `restart` 时，能带留在主机内存中，供下一次计算使用。杂化泛函（`"hse"`）和能带组（进程数多于自旋与 k 点的组合数）要求所有能带都在 GPU 上，所以不能与 `bands_on_host` 同时使用。响应计算（`dielectric` 和微扰理论的声子）会自己做一次自洽计算，并把这次的能带留在 GPU 上。

## 用多块 GPU 计算电子结构 { #the-electronic-structure-on-several-gpus }

如果 `DFT` 带有多个进程的通信器（用 `mpirun` 启动），[电子结构](electronic-structure.md)计算也会用到所有进程。自洽计算的分工见[使用多块 GPU](#many-gpus)。各个方法的分工如下，每个进程都得到完整的结果：

| 方法 | 各进程分担什么 |
|---|---|
| `energies`、`band_structure`、`dos`、`projected_dos`、`populations`、`cohp`、`unfold`、`thermal`、`mesh_error` | 波矢：每个进程在自己的 GPU 上求解一部分 |
| `dielectric` | 网格的波矢和自旋，与自洽计算相同 |
| `phonons`、`electron_phonon` | 对称性约化后剩下的声子波矢：每个进程计算自己那部分的动力学矩阵。进程数超过这些波矢数时，不会更快 |
| `density`、`magnetization`、`kinetic_energy_density`、`elf`、`electrostatic_potential`、`bader`、`work_function` | 不分担：每个进程都完整计算 |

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

<!-- translated from a7e940b004df -->
