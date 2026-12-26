# 续算文件

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md) · 不支持 [LAMMPS](in-lammps.md)，它用 `write_restart` 写自己的续算文件</p>

!!! tip "使用 LAMMPS 势函数时"
    由 LAMMPS 移动原子时，请用 `md.command("write_restart file")` 写 LAMMPS 自己的续算文件。由 MDAPY 移动原子时，也就是设了 `MolecularDynamics(..., engine="mdapy")`，LAMMPS 计算器也能使用本页的续算文件，用 `MolecularDynamics.load(path, LAMMPS(...))` 读取，见[在 MDAPY 自带的分子动力学中使用 LAMMPS 势函数](in-lammps.md#a-lammps-potential-in-mdapys-dynamics)。

程序崩溃、作业超时或断电都可能让长时间的模拟中断。有了续算文件，就能从最后保存的那一步接着算，不用从头开始。`run(..., restart="md.restart", restart_every=N)` 每 N 步保存一次模拟的全部状态，结束时再保存一次：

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

中断之后，用 `MolecularDynamics.load` 读取这个文件。文件里没有势函数，所以要重新传入。然后调用 `resume`，按原来的设置、控制项和升降温过程把中断的那段模拟做完，再接着执行脚本后面的部分：

<!-- skip-test -->
```python
md = MolecularDynamics.load("md.restart", potential, log="md.log")
md.step  # 文件写出时的步数
md.resume()  # 这段模拟的剩余部分，如同从未中断
md.close()
```

续算的结果与没有中断的模拟相同，只差舍入误差，因为 MDAPY 会重建近邻列表，力的求和顺序不一样。

也可以在两段模拟之间用 `md.save("md.restart")` 保存状态。一段模拟结束时写的文件也属于这一种。读取这样的文件后没有需要续完的模拟，直接开始脚本的下一段即可。

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `restart` | str 或路径 | `None` | `run` 和 `iterate` 的参数：续算文件。新文件写完整之后才会替换旧文件，所以即使写到一半程序崩溃，上一个文件仍然完好 |
| `restart_every` | int32 | 1000 | 设了 `restart` 时，每隔多少步写一次文件 |

`MolecularDynamics.load(path, potential, *, others=(), log=None, comm=None)` 读取文件：

- `potential` 是模拟所用的势函数。MDAPY 只检查种类是否相同，例如是不是 `EAM`，所以请自己确认用的是同一个模型。
- `others` 是模拟用到的其他势函数，例如 [`Switch`](switching.md) 的目标势函数，按第一次出现的先后排列。
- `log` 是要接着写的日志，新的内容加在文件末尾。
- `comm` 是运行模拟的进程，与 [`MolecularDynamics`](running.md) 的相同。进程数可以与之前不同。

`resume(*, progress=None, cancel=None)` 把写文件时正在进行的那段模拟做完。

## 文件里有什么 { #what-a-file-holds }

除了势函数，继续模拟需要的东西都在续算文件里：

- 原子和它们的所有列、盒子、时间步长，以及当前的步数和时间；
- `thermo` 到目前为止的所有行；
- 恒温器和恒压器、[MSST](msst.md) 和 [Hugoniostat](hugoniostat.md) 的变量；
- 每个[控制项](controls.md)的状态，例如变形、壁面、压头、热浴和自适应时间步长；
- 中断的那段模拟的设置，以及它已经走了多少步；
- 每个 `seed` 用到了哪里。

有了最后一项，Langevin 动力学的随机力就能接着原来的序列，好像模拟没有停过。每个原子的噪声由种子、原子的索引和已经取过多少次随机数算出，CPU 和 GPU 上都一样。以后用同一个种子的模拟也会[接着用它的序列](ensembles.md#seeds-over-several-runs)。

`save_every` 保存在内存里的帧不在文件里，程序崩溃时就会丢失。想保留它们，可以在模拟过程中用 [`iterate`](records.md#frames-in-files) 写入文件，这样崩溃之前写完的帧都还在。

续算文件只能用写它的那个版本的 MDAPY 读取。出于安全考虑，`load` 只接受 MDAPY 的对象、NumPy 数组和 polars 表，文件里有其他内容时会拒绝读取。

## 错误 { #errors }

| 由谁抛出 | 什么时候抛出 `InvalidParameter` |
|---|---|
| `run`、`iterate` | 设了 `restart_every` 却没有设 `restart`，或者它不是正整数；`restart` 不是路径；文件无法写入；由 LAMMPS 移动原子 |
| `save` | 文件无法写入；由 LAMMPS 移动原子；还在读取 `iterate` 的帧 |
| `load` | 文件无法读取，或者不是这个版本的 MDAPY 写的续算文件；势函数的种类与文件中的不同；`others` 中的势函数不够 |
| `resume` | 文件是在两段模拟之间写的，没有需要续完的模拟 |

<!-- translated from 049bbd97a1d6 -->
