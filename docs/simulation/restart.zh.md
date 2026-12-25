# 续算文件

<p class="runs-on" markdown>**运行位置** CPU · [GPU](gpu.md) · 不支持 [LAMMPS](in-lammps.md)，它用 `write_restart` 写自己的续算文件</p>

!!! tip "使用 LAMMPS 势函数时"
    LAMMPS 引擎用 `md.command("write_restart file")` 写 LAMMPS 自己的续算文件。MDAPY 动力学中的 LAMMPS 计算器，即 `MolecularDynamics(..., engine="mdapy")`，写本页的续算文件，并可用 `MolecularDynamics.load(path, LAMMPS(...))` 从中继续。见 [MDAPY 动力学中的 LAMMPS 势函数](in-lammps.md#a-lammps-potential-in-mdapys-dynamics)。

因崩溃、时间限制或断电而停止的长时间运行，可从最后一个续算文件继续：`run(..., restart="md.restart", restart_every=N)` 每 N 步以及在运行结束时写出动力学的全部状态，`MolecularDynamics.load` 读回它，势函数需重新给出。随后 `resume` 完成中断的那次运行，沿用其设置、控制项和渐变，脚本接着执行后面的内容。

<!-- skip-test -->
```python
from mdapy.simulation import MolecularDynamics

with MolecularDynamics(crystal, potential, timestep=0.002, log="md.log") as md:
    md.velocities(300, seed=1)
    md.run(
        500_000,
        ensemble="npt",
        temperature=(300, 1500),
        pressure=0.0,
        restart="md.restart",
        restart_every=10_000,
    )
```

崩溃之后：

<!-- skip-test -->
```python
md = MolecularDynamics.load("md.restart", potential, log="md.log")
md.step  # 文件写出时的步数
md.resume()  # 运行的剩余部分，如同从未中断
md.close()
```

从文件完成的运行与未中断的运行一致到力的舍入误差：其近邻列表会重新构建，求和顺序不同。在两次运行之间，`md.save("md.restart")` 写出状态；运行结束时它自己的文件也是这样的文件，脚本的下一次运行从它开始。

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `restart` | str 或路径 | `None` | `run` 和 `iterate` 的参数：续算文件，每次在新文件写完整后替换旧文件，因此写入时崩溃会留下上一个文件 |
| `restart_every` | int32 | 1000 | 与 `restart` 配合，两次写文件之间的步数 |

`MolecularDynamics.load(path, potential, *, others=(), log=None, comm=None)` 读取文件：`potential` 是该动力学的势函数，种类须相同；`others` 是其运行用到的其他势函数，即 [`Switch`](switching.md) 的势函数，按首次出现的顺序；`log` 是继续写入（追加）的日志；`comm` 是运行它的进程，同 [`MolecularDynamics`](running.md)。`resume(*, progress=None, cancel=None)` 完成文件中停下的那次运行。

## 文件包含什么 { #what-a-file-holds }

带全部列的原子、盒子、时间步长、步数和时间；迄今记录的热力学状态；恒温器和恒压器、[MSST](msst.md) 和 [Hugoniostat](hugoniostat.md) 的变量；每个[控制项](controls.md)、变形、壁面、压头、热浴和自适应时间步长的状态；中断时那次运行的设置及其已运行步数。Langevin 动力学的随机力照原样继续：每个原子的噪声由种子、其索引和已抽取次数决定，CPU 和 GPU 上相同，文件记录每个给过的种子用到了哪里，使之后用它的运行[沿其序列继续](ensembles.md#seeds-over-several-runs)。

它不包含势函数（调用 `load` 时要再次给出），也不包含帧：`save_every` 保存的帧留在内存中；[`iterate`](records.md#frames-in-files) 在运行时把帧写入文件，崩溃时写到哪里就留到哪里。和 LAMMPS 自己的文件一样，续算文件只能由写出它的 MDAPY 版本读取；`load` 只读取 MDAPY 对象、NumPy 数组和 polars 表，包含其他内容的文件会被拒绝。

## 错误 { #errors }

`restart_every` 没有配 `restart` 或不是正整数、`restart` 不是路径、文件无法写入，以及使用 LAMMPS 计算器时，`run` 和 `iterate` 抛出 `InvalidParameter`。当文件不是本版本 MDAPY 的续算文件、势函数种类与文件不同，或 `others` 太少时，`load` 抛出该异常；当文件中没有中断的运行时，`resume` 抛出该异常。

<!-- translated from 07d9a35adca8 -->
