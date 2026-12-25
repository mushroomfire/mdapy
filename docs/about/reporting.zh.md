# 报告问题

问题和疑问请发到 [issue 跟踪器](https://github.com/mushroomfire/mdapy/issues)。`show_versions` 打印报告中需要说明的安装和机器信息：把它的输出粘贴到 issue 中。

```python
import mdapy as mp

mp.show_versions()
```

```text
MDAPY                2.0.0
Atom indices         32 bits
Python               3.13.16 | packaged by Anaconda, Inc. | (main, Oct  1 2026, 20:19:24) [Clang 20.1.8 ]
Platform             macOS-27.0.1-arm64-arm-64bit-Mach-O

CPU                  Apple M5
Logical CPUs         10, 10 usable
MDAPY threads        10
Memory               24.0 GB
GPU                  Apple M5 (Metal, ray tracing)
GPU part             none
FFmpeg               not found

numpy                2.5.4 (accelerate)
polars               2.0.0
matplotlib           3.11.2
spglib               2.8.0
seekpath             2.2.2

ase                  3.29.0
freud-analysis       3.6.1
lammps               2026.9.30
mdapy-cuda12         not installed
mdapy-rocm6          not installed
nvidia-cublas-cu12   not installed
nvidia-cufft-cu12    not installed
nvidia-cusolver-cu12 not installed
ovito                3.18.0
pymatgen-core        2026.10.16
torch                2.11.0
```

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `file` | text stream | 标准输出 | 报告打印到哪里。 |

```python
import mdapy as mp

with open("report.txt", "w") as report:
    mp.show_versions(file=report)
```

## 它给出什么 { #what-it-tells }

| 行 | 含义 |
|---|---|
| Atom indices | 32 位，或为更多原子构建时的 64 位（[64 位原子索引](../getting-started/installation.md#64-bit-atom-indices)）。 |
| glibc | 所用的 C 库，仅 Linux（[旧版 Linux](../getting-started/installation.md#an-old-linux)）。 |
| Logical CPUs | 机器的逻辑 CPU 数，以及本进程可用的数目：在集群作业中或 `taskset` 下更少。 |
| MDAPY threads | MDAPY 当前使用的线程数（[并行](../structures/parallelism.md)）。 |
| GPU | 追踪图片的 GPU 及方式，或 `none found`（[GPU 上的图片](../getting-started/installation.md#pictures-on-the-gpu)）。 |
| FFmpeg | 是否可以写出[影片](../analysis/visualization/movies.md)。 |
| numpy | 版本号，括号中是 numpy 所称的线性代数库。在 conda-forge 上它只显示 `blas`，无论 conda 安装的是哪个库。 |
| numpy 至 seekpath | MDAPY 依赖的包。 |
| 其下的包 | 安装时 MDAPY 代码会用到的包，各用于一项功能。 |

这些包的版本从其已安装文件中读取，因此不导入任何东西，报告耗时不到一秒。

## 选哪种表单 { #which-form }

[新建 issue](https://github.com/mushroomfire/mdapy/issues/new/choose) 从五种表单之一开始；每种表单给 issue 打上自己的标签。按你的情况选择：

| 表单 | 标签 | 何时 | 例如 |
|---|---|---|---|
| Bug report | `bug` | MDAPY 给出错误结果、引发不应有的错误，或崩溃 | 某结构类型与 OVITO 的不同；一个其他程序能读而 `mdapy.io.read` 读不了的文件；段错误 |
| Feature request | `feature request` | MDAPY 尚不能做的事，或它已能做的事的某个选项 | OVITO 有而 MDAPY 缺的分析；一种文件格式；结果中多一列 |
| Performance | `performance` | 能用，但耗时太长或内存太多 | 百万原子需数分钟的分析；内存耗尽的运行 |
| Documentation | `documentation` | 页面有错、缺失或不清楚，或示例不能运行 | 一个没有解释的参数；页面上没有其生成代码的图片 |
| Question | `question` | 如何做某事，或任何不确定归到哪里的问题 | 如何按晶粒计算某性质；哪种分析适合液体 |

拿不准是 bug 还是提问时，就提问：后来证明是 bug 的提问会打上 bug 标签。先搜索 [issues](https://github.com/mushroomfire/mdapy/issues?q=is%3Aissue)，包括已关闭的：答案可能已经在那里。一个 issue 只写一个问题。

## 写什么 { #what-to-write }

bug 表单要求提供可复现问题的信息：

- 发生了什么，你期望什么；
- 能展示问题、照原样即可运行的最短脚本，若问题允许，用 [`build_crystal`](../reference/api/build.md#mdapy.build.build_crystal) 生成结构，否则附能展示问题的最小文件；
- 完整的错误信息，即全部 traceback；
- `show_versions` 的输出。

功能请求要说明它用来做什么、你会如何调用它、其结果如何检验：当解析结果、成熟软件或定义该方法的论文能够证实时，MDAPY 才接受该功能。性能报告要给出测得的时间或内存、原子数和线程数，以及测量它的脚本。

<!-- translated from a0187a861032 -->
