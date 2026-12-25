# 报告问题

遇到问题或有疑问时，请发到 [issue 跟踪器](https://github.com/mushroomfire/mdapy/issues)。报告问题时，请把 `show_versions` 的输出粘贴到 issue 中。它说明安装情况和所用的计算机：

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

## 各行的含义 { #what-it-tells }

| 行 | 含义 |
|---|---|
| Atom indices | 32 位；为更多原子构建的版本是 64 位（[64 位原子索引](../getting-started/installation.md#64-bit-atom-indices)）。 |
| glibc | 所用 C 库的版本，只在 Linux 上显示（[旧版 Linux](../getting-started/installation.md#an-old-linux)）。 |
| Logical CPUs | 计算机的逻辑 CPU 数，以及这个进程可以使用多少个。在集群的作业中或用 `taskset` 时，可用的可能更少。 |
| MDAPY threads | MDAPY 现在使用的线程数（[并行](../structures/parallelism.md)）。 |
| GPU | 绘制图片的 GPU 和绘制方式，没有时为 `none found`（[在 GPU 上绘制图片](../getting-started/installation.md#pictures-on-the-gpu)）。 |
| GPU part | 包含 MDAPY 的 GPU 部分的包，以及它使用的 GPU；没有安装时为 `none`（[在 GPU 上](../getting-started/installation.md#on-a-gpu)）。 |
| FFmpeg | MDAPY 能否写出[动画](../analysis/visualization/movies.md)。 |
| numpy | 版本号，括号中是 numpy 对所用线性代数库的称呼。在 conda-forge 上，无论 conda 安装了哪个库，这里总是 `blas`。 |
| numpy 到 seekpath | MDAPY 必需的包。 |
| 再往下的包 | 可选的包，安装以后各用于一项功能。 |

`show_versions` 从已安装的文件中读取各个包的版本，不导入它们，所以不到一秒就能完成。

## 选哪种表单 { #which-form }

[新建 issue](https://github.com/mushroomfire/mdapy/issues/new/choose) 时，有五种表单可选，每种表单会给 issue 加上对应的标签。请选择合适的一种：

| 表单 | 标签 | 什么时候用 | 例如 |
|---|---|---|---|
| Bug report | `bug` | MDAPY 的结果错误、不该报错时报错，或者崩溃 | 某个结构类型与 OVITO 不同；其他程序能读的文件，`mdapy.io.read` 读不了；段错误 |
| Feature request | `feature request` | MDAPY 还不能做的事，或者已有功能缺少的选项 | OVITO 有而 MDAPY 没有的分析；一种文件格式；结果中多加一列 |
| Performance | `performance` | 能用，但时间太长或占用内存太多 | 对一百万个原子需要几分钟的分析；内存不足的模拟 |
| Documentation | `documentation` | 某一页有错误、缺失或不清楚，或者示例不能运行 | 没有解释的参数；页面上找不到代码的图片 |
| Question | `question` | 怎样做某件事，或者任何不确定该放在哪里的问题 | 怎样计算每个晶粒的某个性质；哪种分析适合液体 |

如果不确定是不是错误，就用提问的表单。以后发现确实是错误时，issue 会加上相应的标签。请先搜索已有的 [issue](https://github.com/mushroomfire/mdapy/issues?q=is%3Aissue)，包括已经关闭的，因为那里可能已经有答案。每个问题写一个 issue。

## 写什么 { #what-to-write }

错误报告的表单会询问重现问题所需的全部信息：

- 发生了什么，你原本期望什么；
- 能显示问题、可以直接运行的最短脚本。如果可以，请用 [`build_crystal`](../reference/api/build.md#mdapy.build.build_crystal) 生成的结构，否则附上能显示问题的最小文件；
- 完整的错误信息，包括整个 traceback；
- `show_versions` 的输出。

功能请求的表单会询问这个功能用来做什么，你希望怎样调用它，以及怎样检验它的结果。如果解析结果、成熟的软件或定义该方法的论文能够验证一个功能，MDAPY 就接受它。

性能问题的表单会询问你测得的时间或内存、原子数和线程数，以及用来测量的脚本。

<!-- translated from 629bd449f6bb -->
