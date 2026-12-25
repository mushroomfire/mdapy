# 并行

MDAPY 在它自己的线程池上运行其编译核心。本页说明如何选择线程数、如何跟踪和中止长时间计算，以及 MDAPY 与 PyTorch、LAMMPS 共处时的表现。

```python
import mdapy as mp

mp.get_num_threads()  # 默认值：本进程可用的逻辑 CPU 数
mp.set_num_threads(8)  # 对本进程此后一直有效

with mp.num_threads(2):  # 只在此代码块内
    ...
```

## 选择线程数 { #choosing-the-number-of-threads }

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `set_num_threads(n)` | function | | 从现在起使用 `n` 个线程。 |
| `num_threads(n)` | context manager | | 在 `with` 代码块内使用 `n` 个线程，然后恢复原值。 |
| `get_num_threads()` | function | | 当前线程数。 |
| `MDAPY_NUM_THREADS` | environment variable | 本进程可用的逻辑 CPU 数 | 初始线程数，在导入 MDAPY 时读取一次。 |

`n` 必须是正整数；其他值抛出 [`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter)。无效的 `MDAPY_NUM_THREADS` 会使 `import mdapy` 以同样的错误失败，而不是悄悄退回默认值。

该设置对整个进程有效，而不只对调用它的 Python 线程有效。

## 进度和中止 { #progress-and-cancellation }

可能耗时很长的计算（例如 [`NeighborList.build`](neighbor.md)）接受两个仅限关键字的参数。

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `progress` | callable 或 `None` | `None` | 以 `progress(done, total)` 调用，传入已完成和全部的工作项数。 |
| `cancel` | [`CancelToken`](../reference/api/utilities.md#mdapy.CancelToken) 或 `None` | `None` | 一旦调用 `token.cancel()` 就中止计算。 |

`progress` 在发起计算的线程上调用（该线程也分担一部分工作），在它的各段工作之间调用，至多每 50 ms 一次，计算结束时再以 `done == total` 调用一次。`done` 从不减小。如果 `progress` 抛出异常，计算停止，该异常传给调用者。

被中止的计算抛出 [`Cancelled`](../reference/api/utilities.md#mdapy.errors.Cancelled)。任何线程都可以取消该令牌，包括在 `progress` 内部，并可在 `token.reset()` 之后重复使用。

<!-- skip-test -->
```python
# some_analysis：任意分析；report：函数 report(done, total)
token = mp.CancelToken()
# 在图形界面中：把“停止”按钮连接到 token.cancel
try:
    result = some_analysis.compute(system, progress=report, cancel=token)
except mp.errors.Cancelled:
    ...
```

按 Ctrl-C 会照常停止正在运行的核心程序并抛出 `KeyboardInterrupt`。

## 可复现的结果 { #reproducible-results }

结果与线程数无关：用 1 个或 64 个线程做同一计算，得到逐位相同的数值。

## 与 PyTorch 和 LAMMPS 共用 { #working-with-pytorch-and-lammps }

MDAPY 不使用 OpenMP，也不加载任何 OpenMP 运行时。一个进程中出现两份 OpenMP 运行时（例如 MDAPY 的和 PyTorch 的）是 macOS 上 `OMP: Error #15` 这类崩溃的常见原因；MDAPY 不会引起这种情况，因此不需要 `KMP_DUPLICATE_LIB_OK` 之类的变通办法。

其他库保留各自的线程设置：

- PyTorch：`torch.set_num_threads`，CPU 上的 [`Torch`](../simulation/potentials/torch.md) 计算器会把它设为 MDAPY 的线程数。
- NumPy (BLAS)：环境变量 `OMP_NUM_THREADS` 或 `OPENBLAS_NUM_THREADS`。
- polars：环境变量 `POLARS_MAX_THREADS`，必须在首次导入 polars 之前设置。

当几个库同时计算时，应使总线程数接近 CPU 核数。每段并行工作之后，MDAPY 的空闲线程会继续查看有无新任务 0.2 ms 再休眠，使同一计算的各步可以紧接着进行而无需唤醒它们。

## 从多个线程调用 MDAPY { #calling-mdapy-from-several-threads }

编译核心会释放 Python 全局解释器锁（GIL），因此 MDAPY 计算时，其他 Python 线程（例如图形界面的事件循环）仍继续运行。

线程池一次服务一个计算。如果第二个 Python 线程在线程池忙时发起计算，该计算在它自己的线程上运行，而不是等待。结果相同，只是没有并行加速。

## 多个进程 { #many-processes }

每个进程都会启动与 CPU 数一样多的线程，因此当多个进程同时计算时，应给每个进程一个线程：十个不设限的进程比十个各用一个线程的进程慢六到七倍。见[多进程筛选合金](../examples/high-throughput.md)。

用 `spawn` 启动进程（如 `multiprocessing.get_context("spawn")` 所给），绝不要用 `fork`。MDAPY 自己的线程池可以与 `fork` 一起工作，被 fork 出的子进程在首次使用时创建自己的线程池，但 polars 有一个限制：一旦父进程用过它的线程（MDAPY 的函数就会用到），需要这些线程的 fork 子进程就会挂起而没有任何提示。Python 3.14 之前 Linux 默认使用 `fork`，因此在那里要显式要求 `spawn`。MDAPY 在每个由 fork 产生的进程中给出 `RuntimeWarning`。

<!-- translated from c12b608a0b0b -->
