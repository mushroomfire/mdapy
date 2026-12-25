# Parallelism

MDAPY runs its compiled code on several threads, by default on as many as there are
logical CPUs that the process may use. Here you find how to choose the number of threads,
how to follow a long computation and stop it, and what to watch for when PyTorch, LAMMPS
or many processes run at the same time.

```python
import mdapy as mp

mp.get_num_threads()  # default: the logical CPUs this process may use
mp.set_num_threads(8)  # for the rest of the process

with mp.num_threads(2):  # only inside this block
    ...
```

## Choosing the number of threads

| Name | Type | Default | Meaning |
|---|---|---|---|
| `set_num_threads(n)` | function | | Use `n` threads from now on. |
| `num_threads(n)` | context manager | | Use `n` threads inside a `with` block and restore the previous number afterwards. |
| `get_num_threads()` | function | | The current number of threads. |
| `MDAPY_NUM_THREADS` | environment variable | logical CPUs this process may use | The number of threads at the start, read once when MDAPY is imported. |

`n` must be a positive integer, otherwise MDAPY raises
[`InvalidParameter`](../reference/api/utilities.md#mdapy.errors.InvalidParameter). If
`MDAPY_NUM_THREADS` is invalid, `import mdapy` fails with the same error instead of
falling back to a default without a word.

The setting applies to the whole process, not only to the Python thread that calls the
function.

## Progress and cancellation

Computations that can take long, such as [`NeighborList.build`](neighbor.md), accept two
keyword-only arguments:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `progress` | callable or `None` | `None` | Called as `progress(done, total)` with the number of finished work items and their total number. |
| `cancel` | [`CancelToken`](../reference/api/utilities.md#mdapy.CancelToken) or `None` | `None` | Stops the computation after you call `token.cancel()`. |

MDAPY calls `progress` at most every 50 ms, and once more with `done == total` at the end.
`done` never decreases. The calls come from the thread that started the computation, which
does part of the work itself and calls `progress` in between. If `progress` raises an
exception, the computation stops and you get that exception.

A cancelled computation raises
[`Cancelled`](../reference/api/utilities.md#mdapy.errors.Cancelled). You can cancel the
token from any thread, also from inside `progress`. After `token.reset()` you can use it
again.

<!-- skip-test -->
```python
# some_analysis: any analysis; report: a function report(done, total)
token = mp.CancelToken()
# in a GUI: connect a "Stop" button to token.cancel
try:
    result = some_analysis.compute(system, progress=report, cancel=token)
except mp.errors.Cancelled:
    ...
```

Ctrl-C stops a running computation too and raises `KeyboardInterrupt` as usual.

## Reproducible results

Results do not depend on the number of threads. The same computation gives bit-for-bit
identical numbers with 1 or 64 threads.

## Working with PyTorch and LAMMPS

MDAPY does not use OpenMP and loads no OpenMP runtime. Two copies of an OpenMP runtime in
one process are a common cause of crashes, such as `OMP: Error #15` on macOS. MDAPY never
adds such a second copy, for example beside that of PyTorch, so it needs no workaround
such as `KMP_DUPLICATE_LIB_OK`.

Other libraries have their own thread settings:

- PyTorch uses `torch.set_num_threads`. A [`Torch`](../simulation/potentials/torch.md)
  calculator on the processor sets it to MDAPY's number of threads.
- NumPy (BLAS) reads the environment variable `OMP_NUM_THREADS` or `OPENBLAS_NUM_THREADS`.
- polars reads the environment variable `POLARS_MAX_THREADS`. Set it before polars is
  imported for the first time.

When several libraries compute at the same time, keep the total number of threads close to
the number of CPU cores. MDAPY's idle threads also need a core for a moment: after each
piece of parallel work they check for more during 0.2 ms before they sleep. This way the
next step of a computation does not have to wake them.

## Calling MDAPY from several threads

Compiled code releases the global interpreter lock (GIL) of Python. Other Python threads,
such as the event loop of a GUI, therefore keep running while MDAPY computes.

The threads of MDAPY work on one computation at a time. If a second Python thread starts a
computation meanwhile, it does not wait, but runs on that Python thread alone. The result
is the same, only without the parallel speed-up.

## Many processes

Every process starts as many threads as there are CPUs. When many processes compute at
once, give each of them one thread. In our measurement, ten processes without a limit were
four to six times slower than ten with one thread each ([Screening alloys in many
processes](../examples/high-throughput.md#one-thread-in-each-process)).

Start the processes with `spawn`, as in `multiprocessing.get_context("spawn")`, never with
`fork`. The reason is polars: once a parent process has used the threads of polars, as the
functions of MDAPY do, a forked child that needs them hangs without a message. MDAPY's own
threads do work after a `fork`.

Before Python 3.14, Linux uses `fork` by default, so you have to ask for `spawn` there. In
a forked process MDAPY shows a `RuntimeWarning`.
