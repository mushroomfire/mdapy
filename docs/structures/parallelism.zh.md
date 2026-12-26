# 并行

MDAPY 的编译代码用多个线程运行，默认的线程数就是本进程可以使用的逻辑 CPU 数。本页介绍怎样选择线程数，怎样查看长时间计算的进度、怎样取消它，以及同时运行 PyTorch、LAMMPS 或许多进程时要注意什么。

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
| `set_num_threads(n)` | 函数 | | 从现在起使用 `n` 个线程。 |
| `num_threads(n)` | 上下文管理器 | | 在 `with` 代码块内使用 `n` 个线程，之后恢复原来的线程数。 |
| `get_num_threads()` | 函数 | | 当前的线程数。 |
| `MDAPY_NUM_THREADS` | 环境变量 | 本进程可用的逻辑 CPU 数 | 开始时的线程数，只在导入 MDAPY 时读取一次。 |

`n` 必须是正整数，否则 MDAPY 会抛出 [`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter)。如果 `MDAPY_NUM_THREADS` 的值无效，`import mdapy` 会以同样的错误失败，而不会悄悄改用默认值。

这个设置对整个进程有效，不只是对调用函数的那个 Python 线程。

## 进度和取消 { #progress-and-cancellation }

有些计算可能要花很长时间，例如 [`NeighborList.build`](neighbor.md)。它们接受两个只能用关键字传入的参数：

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `progress` | callable 或 `None` | `None` | 以 `progress(done, total)` 的形式调用，两个参数是已完成的工作项数和总项数。 |
| `cancel` | [`CancelToken`](../reference/api/utilities.md#mdapy.CancelToken) 或 `None` | `None` | 调用 `token.cancel()` 之后，计算就会取消。 |

MDAPY 最多每 50 ms 调用一次 `progress`，结束时再以 `done == total` 调用一次。`done` 不会变小。调用来自发起计算的那个线程，它自己也承担一部分工作，中间抽空调用 `progress`。如果 `progress` 抛出异常，计算就会停止，并把这个异常传出来。

计算被取消时，会抛出 [`Cancelled`](../reference/api/utilities.md#mdapy.errors.Cancelled)。可以在任何线程里取消，在 `progress` 里也可以。调用 `token.reset()` 之后可以再次使用。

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

按 Ctrl-C 也会取消正在运行的计算，并照常抛出 `KeyboardInterrupt`。

## 可复现的结果 { #reproducible-results }

结果和线程数无关。同一个计算，无论用 1 个还是 64 个线程，得到的数值每一位都相同。

## 与 PyTorch 和 LAMMPS 共用 { #working-with-pytorch-and-lammps }

MDAPY 不使用 OpenMP，也不加载 OpenMP 运行时。一个进程里有两份 OpenMP 运行时，是程序崩溃的常见原因，例如 macOS 上的 `OMP: Error #15`。MDAPY 不会在 PyTorch 等库的运行时之外再加一份，所以不需要 `KMP_DUPLICATE_LIB_OK` 之类的变通办法。

其他库的线程数要分别设置：

- PyTorch 用 `torch.set_num_threads`。在 CPU 上运行的 [`Torch`](../simulation/potentials/torch.md) 计算器会把它设成 MDAPY 的线程数。
- NumPy (BLAS) 读取环境变量 `OMP_NUM_THREADS` 或 `OPENBLAS_NUM_THREADS`。
- polars 读取环境变量 `POLARS_MAX_THREADS`，要在第一次导入 polars 之前设好。

几个库同时计算时，线程总数应当接近 CPU 核数。MDAPY 的空闲线程也会短暂占用 CPU 核：每完成一段并行工作，它们会先花 0.2 ms 查看有没有新的工作，然后才休眠。这样，计算的下一步就不必重新唤醒它们。

## 从多个线程调用 MDAPY { #calling-mdapy-from-several-threads }

编译代码运行时会释放 Python 的全局解释器锁（GIL）。所以 MDAPY 计算时，其他 Python 线程可以继续运行，例如图形界面的事件循环。

MDAPY 的线程一次只处理一个计算。如果这时另一个 Python 线程也发起计算，它不会等待，而是只用这个 Python 线程自己来算。结果相同，只是没有并行加速。

## 多个进程 { #many-processes }

每个进程都会启动和 CPU 数一样多的线程。许多进程同时计算时，应当让每个进程只用一个线程。我们实测，十个不加限制的进程所用的时间，是十个各用一个线程的进程的 4.5 到 6 倍（见[多进程筛选合金](../examples/high-throughput.md#one-thread-in-each-process)）。

启动进程要用 `spawn`，例如 `multiprocessing.get_context("spawn")`，绝不要用 `fork`。原因在 polars：MDAPY 的函数会用到 polars 的线程，父进程一旦用过它们，之后 fork 出来的子进程只要需要这些线程，就会一直卡住，没有任何提示。MDAPY 自己的线程在 `fork` 之后可以正常工作。

在 Python 3.14 之前，Linux 默认使用 `fork`，所以要明确指定 `spawn`。在 fork 出来的进程里，MDAPY 会发出 `RuntimeWarning`。

<!-- translated from d90efbfdeafe -->
