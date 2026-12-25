<!-- needs: torch -->
# PyTorch 模型

<p class="runs-on" markdown>**运行位置** CPU、多个进程 · PyTorch 的 GPU（动力学的时间步在 CPU 上推进） · 在 LAMMPS 中这类模型通过 `pair_style mliap` 和各模型自带的 pair style 使用</p>

`Torch(model)` 计算用 PyTorch 编写的机器学习势的能量、力和维里：可以是经 AOTInductor 预先编译成 `.pt2` 包的模型（运行时无需模型的 Python 代码），也可以是一个 `torch.nn.Module`。它需要 PyTorch，`pip install mdapy[torch]`，或从 [pytorch.org](https://pytorch.org) 安装适合你的 GPU 的版本。PyPI 上的 PyTorch 在 Linux 上用 CUDA 13 构建，已无法在 V100 上计算，V100 需要用 CUDA 12.6 构建的版本：`torch.cuda.get_arch_list()` 中必须有 `sm_70`。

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
| `elements` | str 序列或 `None` | 模型各类型对应的元素（按顺序），替换模型自带的设置 |
| `cutoff` | float64 或 `None` | 模型的截断半径，单位 Å，替换模型自带的值 |
| `reach` | float64 或 `None` | 一个原子的能量依赖其他原子的最远距离，单位 Å，不小于截断半径：即截断半径加各消息层的截断半径；默认取模型自带值，否则取截断半径 |
| `dtype` | str 或 `None` | `"float32"` 或 `"float64"`，模型接受的矢量及其结果的数据类型，替换模型自带设置 |
| `magnetic` | bool 或 `None` | 模型是否接受原子磁矩，替换模型自带设置；见[磁性模型](#magnetic-models) |
| `device` | str 或 `None` | 对模块为 `"cpu"`（默认）或 `"cuda"`；包在其编译时针对的设备上计算 |

| 属性 | 类型 | 含义 |
|---|---|---|
| `path` | str 或 `None` | 包的路径，模块为 `None` |
| `elements` | str 元组 | 模型的元素 |
| `cutoff` | float64 | 截断半径，单位 Å |
| `reach` | float64 | 原子能量的作用范围，单位 Å |
| `dtype` | str | `"float32"` 或 `"float64"` |
| `magnetic` | bool | 模型是否接受原子磁矩 |
| `device` | str | `"cpu"` 或 `"cuda"` |
| `precision` | str | float64 模型为 `"double"`，float32 模型为 `"mixed"` |

| 方法 | 返回值 |
|---|---|
| `compute(system, properties, *, neighbors=None)` | 同所有计算器：能量、原子能量、力、维里和原子维里；磁性模型还有 `mforces` |

## 模型 { #the-model }

模型接受截断半径内的原子对，给出每个原子的能量，以及这些能量之和对每对原子矢量的导数：

```text
energies, gradient = model(rij, i, j, types)
```

| 参数 | 形状与数据类型 | 含义 |
|---|---|---|
| `rij` | (P, 3)，模型的 dtype | 每对原子中从原子 `i` 到原子 `j` 的镜像的矢量，单位 Å |
| `i`、`j` | (P,) int64 | 每对中的原子；每对在两个方向上都出现 |
| `types` | (N,) int64 | 每个原子的元素在 `elements` 中的索引 |
| `energies` | (N,) | 每个原子的能量，单位 eV |
| `gradient` | (P, 3) | `energies` 之和对每个 `rij` 的导数，单位 eV/Å |

原子 k 受的力是它作为 `i` 的各对的 `gradient` 之和减去它作为 `j` 的各对的之和，维里是对所有原子对的 −`rij` ⊗ `gradient` 之和，每对的维里一半分给两个原子中的每一个。这样的原子维里之和等于总维里；它们不是多体模型热流所需的原子维里，[Green–Kubo](../../properties/green-kubo.md) 和 [HNEMD](../../properties/hnemd.md) 不接受该计算器。float32 模型接受 float32 的 `rij`；原子位置、输入模型之前的矢量以及之后的所有求和用 float64。

模块以同名属性给出其元素、截断半径、reach 和 dtype，否则由 `Torch` 给出。其 `forward` 可以用 `torch.autograd.grad` 计算梯度；当其张量位于 `rij` 所在设备上时，它在 CPU 和 GPU 上都能运行：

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

磁性模型还接受原子磁矩，即以 Bohr 磁子为单位的 `magmoms` 列，并给出能量对它们的导数：

```text
energies, gradient, dm = model(rij, i, j, types, magmoms)
```

| 参数 | 形状与数据类型 | 含义 |
|---|---|---|
| `magmoms` | (N, 3)，模型的 dtype | 每个原子的磁矩，单位 μ<sub>B</sub> |
| `dm` | (N, 3) | `energies` 之和对每个磁矩的导数，单位 eV/μ<sub>B</sub> |

磁矩上的场 `mforces` 为 −`dm`，与 [`SpinHamiltonian`](../spin-lattice.md) 的场是同一种场，它们的 `mforces` 在 `Overlay` 中相加。磁矩大小是自由的：模型看到每个完整的磁矩，包括方向和大小。模块用属性 `magnetic = True` 声明自己是磁性模型，包在元数据中用 `magnetic` `"1"` 声明，也可以用 `Torch(..., magnetic=True)` 为两者声明：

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

在[自旋-晶格（spin-lattice）MD](../spin-lattice.md)中，磁性模型的磁矩在其场中运动，与任何给出 `mforces` 的计算器的场中一样；`SpinLangevin(..., longitudinal=...)` 用于[大小自由的磁矩](../spin-lattice.md#moments-of-free-sizes)，`precession=False` 用于[某一温度下的平均值](../spin-lattice.md#averages-without-precession)，例如求 Curie 温度。

## 包 { #packages }

包是一个用 `torch.export` 按任意原子数和原子对数导出、并由 AOTInductor 为 CPU 或 GPU 编译的模型，元数据中带有元素和截断半径，全部为字符串：`elements` 是以空格分隔的元素符号；`cutoff` 单位 Å；若不是默认值，还有单位 Å 的 `reach`、`dtype` 和 `magnetic`。磁性模型的包导出时以 `magmoms` 作为原子的第五个输入。AOTInductor 不会对它编译的程序求导：导出的程序需自己给出梯度，可以显式写出，或在导出前用 `torch.fx.experimental.proxy_tensor.make_fx` 追踪 `torch.autograd.grad`。各模型的工具会生成自己的包；下面是手工为一个显式写出梯度的对势生成包：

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

在 CPU 上，PyTorch 在创建计算器时以及线程数改变后的每次计算时，采用 MDAPY 的[线程数](../../structures/parallelism.md#choosing-the-number-of-threads)。如果包是用 `"cpp.dynamic_threads": True` 编译的，包中的内核会跟随它；否则 PyTorch 可能把编译机器的线程数固定在包里。

为 `cuda` 编译的包在 PyTorch 的 GPU 上计算；近邻列表和动力学时间步仍在 CPU 上，每一步把位置发送到 GPU 并取回力。列表中的原子对在构建时传到 GPU，并一直保留到下次构建：动力学把带 skin 的列表交给计算器，计算器在每一步取其中截断半径内的原子对。

## 在多个进程上 { #on-several-processes }

在[多个进程](../processes.md)上，每个进程整体计算其区块中的原子和周围的幽灵原子，与 [MIRAP](mirap.md) 做法相同：幽灵原子取到两倍 `reach` 以内，其中位于“两倍 `reach` 减去截断半径”以内的，还要取它们的近邻。结果与单进程运行一致到力的舍入误差。带消息层的模型必须给出 `reach`：若只给截断半径，各进程会漏掉消息来源的原子。

## 错误 { #errors }

原子需要有 `element` 列。模型中没有的元素抛出 `InvalidParameter`；以下情况也抛出它：模型没有给出元素或截断半径，给包指定了与其编译设备不同的设备，PyTorch 找不到 GPU 时指定 `device="cuda"`，结果的形状或个数不对，以及磁矩非有限。磁性模型在原子没有 `magmoms` 列时抛出 `MissingProperty`；非磁性模型在要求 `mforces` 时也抛出该异常。不是包的文件抛出 [`FileFormatError`](../../reference/api/utilities.md#mdapy.errors.FileFormatError)；文件不存在抛出 `FileNotFoundError`；没有安装 PyTorch 时抛出 `ImportError`。

<!-- translated from df89f0752c7f -->
