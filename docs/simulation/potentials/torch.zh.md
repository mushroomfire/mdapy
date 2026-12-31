<!-- needs: torch -->
# PyTorch 模型

<p class="runs-on" markdown>**运行环境** CPU，也可以用多个进程；或者通过 PyTorch 使用 GPU，这时时间步仍在 CPU 上计算 · 在 LAMMPS 中，这类模型用 `pair_style mliap` 或各个模型自己的 pair style 运行</p>

如果机器学习势是用 PyTorch 编写的，可以用 `Torch(model)` 计算能量、力和维里，用法与其他计算器一样。模型可以是一个 `torch.nn.Module`，也可以是由它编译成的 `.pt2` 包，编译用的是 PyTorch 的编译器 AOTInductor。运行这样的包，不需要模型的 Python 代码。

需要先安装 PyTorch：用 `pip install mdapy[torch]`，或者从 [pytorch.org](https://pytorch.org) 安装适合你的 GPU 的版本。在 Linux 上，PyPI 的 PyTorch 是用 CUDA 13 构建的，已经不能在 V100 上运行。V100 需要用 CUDA 12.6 构建的版本，这种版本的 `torch.cuda.get_arch_list()` 中有 `sm_70`。

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import Torch
from mdapy.simulation import MolecularDynamics

potential = Torch("model.pt2")  # 元素和截断半径取自该包
iron = build_crystal("bcc", 2.83, elements="Fe", repeat=10)
result = potential.compute(iron, ("energy", "forces", "virial"))
with MolecularDynamics(iron, potential, timestep=0.001) as md:
    md.velocities(300, seed=1)
    md.run(1000, ensemble="nvt", temperature=300)
```

| 参数 | 类型 | 含义 |
|---|---|---|
| `model` | str、类路径对象或 `torch.nn.Module` | `.pt2` 包或模块 |
| `elements` | str 序列或 `None` | 模型的元素，顺序与模型给元素的编号一致 |
| `cutoff` | float64 或 `None` | 模型的截断半径（Å） |
| `reach` | float64 或 `None` | 多远以内的其他原子会影响一个原子的能量（Å），等于截断半径加上各个消息层的截断半径。默认为截断半径 |
| `dtype` | str 或 `None` | `"float32"` 或 `"float64"`（默认），模型接收的矢量和返回的结果用什么精度 |
| `magnetic` | bool 或 `None` | 模型是否需要原子的磁矩（见[磁性模型](#magnetic-models)） |
| `device` | str 或 `None` | 对于模块，是 `"cpu"`（默认）或 `"cuda"`。包总是在编译时指定的设备上计算 |

模型通常自己说明 `elements`、`cutoff`、`reach`、`dtype` 和 `magnetic`：模块用同名的属性，包用[元数据](#packages)。传给 `Torch` 的值会替换模型自己的值。

| 属性 | 类型 | 含义 |
|---|---|---|
| `path` | str 或 `None` | 包的路径，模块为 `None` |
| `elements` | str 元组 | 模型的元素 |
| `cutoff` | float64 | 截断半径（Å） |
| `reach` | float64 | 上面说的 reach（Å） |
| `dtype` | str | `"float32"` 或 `"float64"` |
| `magnetic` | bool | 模型是否需要原子的磁矩 |
| `device` | str | `"cpu"` 或 `"cuda"` |
| `precision` | str | float64 的模型为 `"double"`，float32 的模型为 `"mixed"` |

| 方法 | 返回值 |
|---|---|
| `compute(system, properties, *, neighbors=None)` | 与[其他计算器](calculators.md#results)相同的结果：能量、原子能量、力、维里和原子的维里，磁性模型还有 `mforces` |

## 模型 { #the-model }

MDAPY 找出截断半径以内的原子对，传给模型。模型返回每个原子的能量，以及总能量对每个原子对的矢量的导数：

```text
energies, gradient = model(rij, i, j, types)
```

| 参数 | 形状与数据类型 | 含义 |
|---|---|---|
| `rij` | (P, 3)，精度为模型的 dtype | 每个原子对中，从原子 `i` 指向原子 `j` 的镜像的矢量（Å） |
| `i`、`j` | (P,) int64 | 每个原子对的两个原子。每对出现两次，两个方向各一次 |
| `types` | (N,) int64 | 每个原子的元素在 `elements` 中的索引 |
| `energies` | (N,) | 每个原子的能量（eV） |
| `gradient` | (P, 3) | `energies` 之和对每个 `rij` 的导数（eV/Å） |

MDAPY 由 `gradient` 计算力和维里。原子 k 受的力，等于它作为 `i` 的那些原子对的 `gradient` 之和，减去它作为 `j` 的那些原子对的和。维里等于所有原子对的 −`rij` ⊗ `gradient` 之和，每个原子对的维里，两个原子各得一半。

这样得到的原子维里，加起来等于总维里，但对于多体模型，不能用来计算热流。所以 [Green–Kubo](../../properties/green-kubo.md) 和 [HNEMD](../../properties/hnemd.md) 会拒绝 `Torch` 计算器。

float32 的模型接收 float32 的 `rij`。MDAPY 自己保存位置、计算矢量和累加结果时，用的都是 float64。

模块的 `forward` 可以用 `torch.autograd.grad` 计算导数。只要它把张量建在 `rij` 所在的设备上，同一个模块在 CPU 和 GPU 上就都能运行：

```python
import torch
from mdapy.build import build_crystal
from mdapy.calculators import Torch


class Pairs(torch.nn.Module):
    elements = ("Cu",)
    cutoff = 5.0

    def forward(self, rij, i, j, types):
        rij = rij.detach().requires_grad_(True)
        r = torch.linalg.vector_norm(rij, dim=1)
        phi = 0.4 * (1 - r / self.cutoff) ** 3 * torch.exp(-r)
        energies = torch.zeros(len(types), dtype=rij.dtype, device=rij.device)
        energies = energies.index_add(0, i, phi / 2)
        (gradient,) = torch.autograd.grad(energies.sum(), [rij])
        return energies.detach(), gradient


potential = Torch(Pairs())
copper = build_crystal("fcc", 3.615, elements="Cu", repeat=3)
result = potential.compute(copper, ("energy", "forces"))
```

## 磁性模型 { #magnetic-models }

磁性模型还接收原子的磁矩，它们来自 `magmoms` 列，单位是 Bohr 磁子。模型还要返回能量对磁矩的导数：

```text
energies, gradient, dm = model(rij, i, j, types, magmoms)
```

| 参数 | 形状与数据类型 | 含义 |
|---|---|---|
| `magmoms` | (N, 3)，精度为模型的 dtype | 每个原子的磁矩（μ<sub>B</sub>） |
| `dm` | (N, 3) | `energies` 之和对每个磁矩的导数（eV/μ<sub>B</sub>） |

这时计算器还能计算 `mforces`，即磁矩受到的场，等于 −`dm`。[`SpinHamiltonian`](../spin-lattice.md) 用的是同样的定义，所以 [`Overlay`](overlay.md) 可以把两者的场加起来。模型把每个磁矩当作有方向和大小的矢量接收，大小可以变化。

要说明一个模型是磁性模型，可以在模块中设属性 `magnetic = True`，或者在包的元数据中把 `magnetic` 设为 `"1"`。`Torch(..., magnetic=True)` 对两者都有效：

```python
import numpy as np
import torch
from mdapy.build import build_crystal
from mdapy.calculators import Torch


class Exchange(torch.nn.Module):
    elements = ("Fe",)
    cutoff = 3.0
    magnetic = True

    def forward(self, rij, i, j, types, magmoms):
        rij = rij.detach().requires_grad_(True)
        magmoms = magmoms.detach().requires_grad_(True)
        r = torch.linalg.vector_norm(rij, dim=1)
        coupling = 0.01 * (1 - r / self.cutoff) ** 2
        pair = -coupling * (magmoms[i] * magmoms[j]).sum(1)
        energies = torch.zeros(len(types), dtype=rij.dtype, device=rij.device)
        energies = energies.index_add(0, i, pair / 2)
        gradient, dm = torch.autograd.grad(energies.sum(), [rij, magmoms])
        return energies.detach(), gradient, dm


iron = build_crystal("bcc", 2.87, elements="Fe", repeat=3)
up = np.tile([0.0, 0.0, 2.2], (len(iron), 1))
iron = iron.with_columns(magmoms=up)
result = Torch(Exchange()).compute(iron, ("energy", "forces", "mforces"))
```

磁性模型可以用于[自旋-晶格（spin-lattice）MD](../spin-lattice.md)，与其他有 `mforces` 的计算器一样。如果[磁矩的大小](../spin-lattice.md#moments-of-free-sizes)也要变化，请使用 `SpinLangevin(..., longitudinal=...)`。如果只想计算[某个温度下的平均值](../spin-lattice.md#averages-without-precession)，例如用来确定 Curie 温度的磁化强度，请用 `precession=False`。

## 包 { #packages }

许多训练模型的程序都能直接写出这种包。要自己制作，先用 `torch.export` 导出模型，让它适用于任意多个原子和原子对，再用 AOTInductor 为 CPU 或 GPU 编译。MDAPY 需要的信息写在包的元数据中，所有的值都是字符串：

- `elements`：元素符号，用空格分开；
- `cutoff`，单位是 Å；
- `reach`（单位是 Å）、`dtype` 和 `magnetic`，与默认值不同时才需要写。

导出磁性模型时，把 `magmoms` 作为第五个输入。

AOTInductor 不能对它编译的程序求导，所以导出的程序必须自己计算导数。可以把导数直接写出来，也可以在导出之前，用 `torch.fx.experimental.proxy_tensor.make_fx` 把模型连同 `torch.autograd.grad` 的求导过程一起追踪下来。下面的例子是一个对势，导数是直接写出来的：

<!-- skip-test -->
```python
import torch
from torch.export import Dim


class Pairs(torch.nn.Module):
    cutoff = 5.0

    def forward(self, rij, i, j, types):
        r = torch.linalg.vector_norm(rij, dim=1)
        s = 1 - r / self.cutoff  # 原子对都在截断半径内
        phi = 0.4 * s**3 * torch.exp(-r)
        dphi = -0.4 * s**2 * (3 / self.cutoff + s) * torch.exp(-r)
        energies = torch.zeros(types.shape[0], dtype=rij.dtype, device=rij.device)
        energies = energies.index_add(0, i, phi / 2)
        gradient = (dphi / (2 * r)).unsqueeze(1) * rij  # d(能量之和)/d(rij)
        return energies, gradient


# 任意大小的示例输入：2 个原子的 6 个原子对
args = (
    torch.rand(6, 3, dtype=torch.float64) + 1.0,
    torch.tensor([0, 0, 0, 1, 1, 1]),
    torch.tensor([1, 1, 1, 0, 0, 0]),
    torch.zeros(2, dtype=torch.int64),
)
pairs, atoms = Dim("pairs", min=0), Dim("atoms", min=1)
program = torch.export.export(
    Pairs(), args, dynamic_shapes=({0: pairs}, {0: pairs}, {0: pairs}, {0: atoms})
)
torch._inductor.aoti_compile_and_package(
    program,
    package_path="model.pt2",
    inductor_configs={
        "aot_inductor.metadata": {"elements": "Cu", "cutoff": "5.0"},
        "cpp.dynamic_threads": True,  # 使用运行时的线程数，而非编译时的
    },
)
```

**线程。** 在 CPU 上，PyTorch 使用 [MDAPY 的线程数](../../structures/parallelism.md#choosing-the-number-of-threads)，之后改了线程数也会跟着变。对于包，编译时必须像上面那样设 `"cpp.dynamic_threads": True`。否则 PyTorch 可能把线程数固定为编译这个包的那台机器的线程数。

**在 GPU 上。** 模型在 GPU 上只计算力，寻找近邻和移动原子仍由 CPU 完成。每一步，MDAPY 把位置传到 GPU，再取回力。只有重建近邻列表时才需要传原子对。这个列表在截断半径之外还包含一层 skin，所以每一步调用模型之前，MDAPY 会先选出截断半径以内的原子对。

## 在多个进程上 { #on-several-processes }

在[多个进程](../processes.md)上，每个进程计算自己那部分盒子中的原子，以及周围原子的副本，即幽灵原子，做法与 CPU 上的 [MIRAP](mirap.md) 相同。结果与一个进程的相同，只差力的舍入误差。每个进程需要两倍 `reach` 以内的幽灵原子。其中距离在两倍 `reach` 减去截断半径以内的那些，还需要它们的近邻。

带消息层的模型必须说明 `reach`。如果 MDAPY 只知道截断半径，每个进程那部分盒子边界附近的原子就会缺少近邻，它们受的力就是错的。

[磁性模型](#magnetic-models)只能在一个进程中运行。

## 错误 { #errors }

没有安装 PyTorch 时，`Torch` 抛出 `ImportError`；文件不存在时抛出 `FileNotFoundError`，这个异常同时也是 `InvalidParameter`；文件不是包时抛出 [`FileFormatError`](../../reference/api/utilities.md#mdapy.errors.FileFormatError)。下面几种情况抛出 `InvalidParameter`：

- 模型没有 `elements` 或 `cutoff`，你也没有传入；
- `device` 与编译包时指定的设备不同；
- 设了 `device="cuda"`，但 PyTorch 找不到 GPU。

体系没有 `element` 列，或者用磁性模型时没有 `magmoms` 列，`compute` 会抛出 `MissingProperty`。在下面几种情况会抛出 `InvalidParameter`：

- 体系中有模型不包含的元素；
- 磁矩不是有限值；
- 模型不是磁性模型，却要求计算 `mforces`；
- 模型返回的结果个数不对，或者形状不对。

<!-- translated from 932860cbe214 -->
