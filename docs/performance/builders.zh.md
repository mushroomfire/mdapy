# 构建结构

本页把 MDAPY 与 [Atomsk](https://atomsk.univ-lille.fr) 比较。两个程序都构建 fcc 铜的单晶和有 20 个晶粒的多晶，并写成 LAMMPS data 文件。结构有 4 000 到近 1000 万个原子。计时之前先做检查，确认两个程序构建的是同样的结构。

## 结果 { #results }

两个程序在 Aalto 大学 Triton 集群的一个节点上运行，节点上没有其他作业：两颗 Intel Xeon Gold 6148（40 核，两个 NUMA 节点），191 GB 内存，Linux。软件版本是 Python 3.13、用 GCC 12.3 构建的 MDAPY 2.0.0，以及 Atomsk Beta 0.13.1，后者用的是发布版中静态链接的程序。[分析](comparison.md)一页用的是另一种节点（Intel Xeon Gold 6248），所以不要把那里的时间与这里的比较。

![各个案例和规模下 Atomsk 的时间与 MDAPY 的时间之比](images/builders.png)

*MDAPY 的速度是 Atomsk 的多少倍。每一行是一个案例，倍数最大的在最上面。每个点是一种规模，原子越多，点越大、颜色越深。右边的数字是最大规模下的倍数。*

### 结果说明 { #what-they-show }

- **单晶**：MDAPY 的速度是 Atomsk 的 30 到 75 倍。对于近 1000 万个原子，MDAPY 用 0.34 s，Atomsk 用 25.5 s。构建单晶只需要重复晶胞，所以 MDAPY 的大部分时间花在写文件上。
- **多晶**：MDAPY 的速度是 Atomsk 的 44 到 101 倍。对于近 1000 万个原子，MDAPY 用 0.48 s，Atomsk 用 48.3 s。这里 MDAPY 的大部分时间也花在写文件上。

### 时间和内存 { #times-and-memory }

每个时间都是三次中最短的。内存是进程的峰值常驻内存减去计时开始前的峰值。Atomsk 是单独的进程，没有测量它的内存，所以它的那一列是 0。

#### Atomsk { #atomsk }

| 案例 | 原子数 | MDAPY 2.0.0 (s) | Atomsk Beta 0.13.1 (s) | Atomsk / MDAPY | MDAPY (MB) | Atomsk (MB) |
|---|---:|---:|---:|---:|---:|---:|
| fcc 单晶，写为 LAMMPS data 文件 | 4,000 | 0.0014 | 0.044 | 30.3 | 0 | 0 |
| fcc 单晶，写为 LAMMPS data 文件 | 32,000 | 0.0031 | 0.151 | 48.4 | 3 | 0 |
| fcc 单晶，写为 LAMMPS data 文件 | 256,000 | 0.010 | 0.710 | 68.0 | 40 | 0 |
| fcc 单晶，写为 LAMMPS data 文件 | 2,048,000 | 0.077 | 5.317 | 68.9 | 143 | 0 |
| fcc 单晶，写为 LAMMPS data 文件 | 9,841,500 | 0.343 | 25.539 | 74.5 | 413 | 0 |
| 20 个晶粒的多晶，写为 LAMMPS data 文件 | 3,981 | 0.0059 | 0.585 | 100.0 | 0 | 0 |
| 20 个晶粒的多晶，写为 LAMMPS data 文件 | 31,995 | 0.010 | 0.450 | 44.3 | 2 | 0 |
| 20 个晶粒的多晶，写为 LAMMPS data 文件 | 255,941 | 0.017 | 1.540 | 88.8 | 39 | 0 |
| 20 个晶粒的多晶，写为 LAMMPS data 文件 | 2,047,788 | 0.109 | 10.208 | 93.5 | 64 | 0 |
| 20 个晶粒的多晶，写为 LAMMPS data 文件 | 9,841,309 | 0.478 | 48.292 | 100.9 | 311 | 0 |

## 案例 { #cases }

| 案例 | MDAPY | Atomsk |
|---|---|---|
| 单晶 | `mdapy.io.write(path, build_crystal("fcc", 3.615, elements="Cu", repeat=(n, n, n)))` | `atomsk --create fcc 3.615 Cu -duplicate n n n path.lmp` |
| 多晶 | `mdapy.io.write(path, build_polycrystal(unit, box, seeds, orientations=rotations, min_distance=0.01))` | `atomsk --polycrystal unit.xsf parameters.txt path.lmp` |

Atomsk 总是把构建的结构写入文件。因此，两个程序的时间都包括构建结构和写出 LAMMPS data 文件。

多晶用 20 个晶粒填满一个立方的周期盒子。这些晶粒是 20 个随机放置的种子点的 Voronoi 单元，每个晶粒里是取向随机的 fcc 铜。两个程序使用相同的种子点和取向：对每个种子点，Atomsk 读取三个旋转角，依次绕 x、y 和 z 轴；MDAPY 使用由这些角得到的旋转矩阵。

Atomsk 不删除晶粒相接处的原子。MDAPY 默认会删除间距小于最近邻距离 0.7 倍的原子。这次比较把 `min_distance` 设为 0.01 Å，这样 MDAPY 只删除位置重合的原子。

## 测量方法 { #how-it-is-measured }

- MDAPY 在单独的进程中用 40 个线程运行。这个进程用命令启动 Atomsk，并把 `OMP_NUM_THREADS` 设为 40，所以 Atomsk 的时间包括启动程序的时间。
- 计时之前，由另一个进程用两个程序各构建一次结构，再用 MDAPY 读取两个文件并加以比较：
    - 单晶的盒子必须相同，原子也必须相同，误差在 1e-9 Å 以内，顺序不限（Atomsk 写 12 位小数）。
    - 多晶的盒子必须相同，原子数相差在 0.5 % 以内，每个晶粒的点阵相同。原子本身的位置不同，因为两个程序在晶粒中放置点阵的规则不同：MDAPY 把一个格点放在种子点上，Atomsk 把一块点阵的中心放在晶胞的一个中心上。因此，在一个晶粒中，把 MDAPY 的原子平移一个矢量，就得到 Atomsk 的原子，每个晶粒的矢量不同。检查确认，对于一个晶粒中远离晶粒表面的所有原子，这个矢量都相同，误差在 1e-6 Å 以内。
- MDAPY 的时间是在 Atomsk 之后测量的，用的是另一个同类节点。
- 每个进程先构建一个 500 个原子的结构来预热，然后构建目标结构三次，取最短的时间。

## 运行 { #running-it }

脚本是源码仓库中的 `benchmarks/comparison.py`，本页的比较是其中的 `builders` 组。它运行命令 `atomsk`，或者环境变量 `ATOMSK` 指定的程序。

```bash
ATOMSK=/path/to/atomsk python benchmarks/comparison.py run --group builders \
    --sizes 4000 32000 256000 2048000 9841500 --threads 40 --memory 170 --timeout 1800 \
    --output builders.json   # as above
python benchmarks/comparison.py table builders.json
python benchmarks/comparison.py plot builders.json builders.png
```

<!-- translated from e703758c34a5 -->
