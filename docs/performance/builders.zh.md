# 构建结构

MDAPY 与 [Atomsk](https://atomsk.univ-lille.fr) 构建 fcc 铜的单晶和含 20 个晶粒的多晶，并写为 LAMMPS data 文件，从 4 000 到近 1000 万个原子。只有当某个程序构建出与 MDAPY 相同的结构时才对它计时。

## 结果 { #results }

Aalto 大学 Triton 集群的一个节点，运行时独占：两颗 Intel Xeon Gold 6148（40 核，两个 NUMA 节点），191 GB，Linux。Python 3.13，用 GCC 12.3 构建的 MDAPY 2.0.0，以及 Atomsk Beta 0.13.1（其发布版的静态链接构建）。[分析](comparison.md)在另一个节点上运行，该节点为 Intel Xeon Gold 6248，因此它们的时间不能与本页比较。

![各案例和规模下 Atomsk 的时间与 MDAPY 时间之比](images/builders.png)

*MDAPY 快多少倍：每个案例一行，增益最大的在上方；每个规模一个点，原子数越多点越大、颜色越深；右侧数字是最大规模下的加速比。*

### 结果说明 { #what-they-show }

- **单晶**：MDAPY 构建并写出比 Atomsk 快 30 到 75 倍，近 1000 万个原子时为 0.34 s 对 25.5 s；构建只是晶胞的重复，大部分时间用于写文件。
- **多晶**：MDAPY 快 44 到 101 倍，近 1000 万个原子时为 0.48 s 对 48.3 s；这里大部分时间同样用于写文件。

### 时间和内存 { #times-and-memory }

每个规模下的每个案例：三次中最短的时间，以及每次构建占用的内存，即进程的峰值常驻内存减去计时之前的峰值；Atomsk 作为独立进程的内存不计入。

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

Atomsk 把它构建的每个结构都写入文件，因此两个程序都计时构建结构并写为 LAMMPS data 文件的整个过程。

多晶用 20 个晶粒填充一个立方周期盒子，晶粒为随机位置的 20 个种子点的 Voronoi 胞，各为随机取向的 fcc 铜。两个程序使用相同的种子点和取向：Atomsk 为带三个旋转角（依次绕 x、y、z）的 node 行，MDAPY 为这些角对应的旋转矩阵。Atomsk 在晶粒相接处不删除原子，因此让 MDAPY 只删除处于同一位置的原子（`min_distance` 0.01 Å），而不是像默认那样删除比 0.7 倍最近邻距离更近的原子。

## 测量方法 { #how-it-is-measured }

- MDAPY 在自己的进程中以 40 个线程运行。Atomsk 作为命令从该进程调用，`OMP_NUM_THREADS` 为 40；Atomsk 的构建时间包含程序启动。
- 计时之前，由一个单独的进程用两个程序构建结构，并用 MDAPY 读取两个文件。单晶：盒子相同、原子相同（顺序任意），误差在 1e-9 Å 内（Atomsk 写 12 位小数）。多晶：盒子相同，原子数相差在 0.5 % 内，且每个晶粒中点阵相同。原子本身有差别：两个程序以各自的方式放置晶粒的点阵，MDAPY 把一个格点放在种子点上，Atomsk 则把一块点阵的中心放在胞的一个中心上，因此在一个晶粒内 Atomsk 的原子是 MDAPY 的原子平移一个矢量，每个晶粒的矢量不同。检查程序发现，对晶粒中远离其胞各个界面的每个原子，该矢量都相同（1e-6 Å 内）。
- MDAPY 的时间在 Atomsk 之后、在另一个同类节点上测得。
- 每个进程先构建一个 500 原子的结构，然后构建目标结构三次，取最短时间。

## 运行 { #running-it }

本比较即源码仓库中的 `benchmarks/comparison.py`，对应其案例中的 `builders` 组。它运行命令 `atomsk`，或环境变量 `ATOMSK` 指定的程序。

```bash
ATOMSK=/path/to/atomsk python benchmarks/comparison.py run --group builders \
    --sizes 4000 32000 256000 2048000 9841500 --threads 40 --memory 170 --timeout 1800 \
    --output builders.json   # as above
python benchmarks/comparison.py table builders.json
python benchmarks/comparison.py plot builders.json builders.png
```

<!-- translated from 6ce86621171d -->
