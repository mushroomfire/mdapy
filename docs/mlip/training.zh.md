<!-- needs: gpu -->
# 训练模型

如果你已经有一批结构，并且知道它们的能量和力（通常来自 DFT），就可以用 `train_mirap` 训练出 [MIRAP](../simulation/potentials/mirap.md) 势函数。训练需要一块 NVIDIA 或 AMD 的 [GPU](../getting-started/installation.md#on-a-gpu)，不需要 PyTorch。在 NVIDIA GPU 上，请用 `pip install "mdapy[cuda12-vendor]"` 安装 MDAPY，因为训练要用到 [NVIDIA 的 cuBLAS](../getting-started/installation.md#nvidias-libraries-for-the-dft)。

不一定要从零开始：

- **现成的模型是不是够用？** [通用 MIRAP 模型](../simulation/potentials/mirap.md)覆盖 89 种元素，可以先在你的材料上试一试。
- **只有少量构型，或者已经有类似材料的模型？** 可以用自己的构型[接着训练那个模型](#starting-from-another-model)。
- **其他情况就从头训练**，像下面的例子那样。如果还不知道该计算哪些结构，可以让[主动学习](active-learning.md)替你挑选。

训练方案与 [mirap](https://github.com/mushroomfire/mirap) 相同，也能读取 mirap 的输入文件，不过 [mirap 的少数功能](#what-is-not-there-yet)这里还没有。两次大规模训练的耗时见[性能测试](../performance/mirap-training.md)。

下面的例子训练一个铝的小模型。能量、力和维里通常由 DFT 计算，这里为了节省时间，改用一个 EAM 势函数来计算：

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM, MIRAP
from mdapy.mlip import perturb, train_mirap
from mdapy.visualization import plot

teacher = EAM.zhou(["Al"])
frames = []
for k, a in enumerate(np.linspace(3.85, 4.25, 9)):
    crystal = build_crystal("fcc", a, elements="Al", repeat=2)  # 32 个原子
    for frame in perturb(crystal, 40, displacement=0.15, strain=0.03, seed=k):
        label = teacher.compute(frame, ("energy", "forces", "virial"))
        frames.append(
            frame.with_columns(forces=label.forces).with_info(
                energy=label.energy, virial=label.virial
            )
        )

training = train_mirap(
    "al",  # 保存训练结果的文件夹
    frames,
    valid=0.1,  # 留出十分之一作为验证集
    preset="S",
    epochs=40,
    settings={"model": {"mole_experts": False}},  # 单一元素不需要专家混合
)
print(training.errors["valid"])
potential = MIRAP(training.model, device="cuda")

with plot.style():
    fig, ax = plot.figure("single")
    for part in ("train", "valid"):
        ax.semilogy(
            training.table["epoch"], training.table[f"{part}_forces_mae"], label=part
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean absolute force error (eV/Å)")
    ax.legend()
    plot.save(fig, "images/training", formats=("png",))
```

![训练集和验证集的力误差随 epoch 的变化](images/training.png)

*每个 epoch 之后力的平均绝对误差，分别在训练集和验证集上计算。训练时不会用到验证集。*

## 准备构型 { #the-frames }

构型可以是 `System` 列表，也可以是扩展 XYZ 文件的路径。每个构型的标签包括：

- info 中的 `energy`，单位 eV；
- `forces` 列，(N, 3)，单位 eV/Å；
- info 中的 `virial`，(3, 3)，单位 eV；也可以改用 `stress`，(3, 3)，单位 GPa。扩展 XYZ 文件里的应力单位是 eV/Å³，MDAPY 会自动换算。

标签不必齐全，缺少的标签不计入损失函数。想让某个构型的影响更大或更小，可以设置 info 中的 `weight`，它必须大于 0，最大为 100，默认为 1。

DFT 程序给出的总能量可以直接使用，数值再大也没关系。MDAPY 会给每种元素拟合一个参考能量并减去它，每个 epoch 之后重新拟合一次，最后再用全部训练构型拟合一次。错误的标签危害更大，所以训练之前要先[检查构型](checks.md)。

如果 `valid` 是一个数，MDAPY 会从 `train` 中按这个比例留出一部分构型，用来计算误差。构型按元素组合和大小分组，大小分为不超过 4 个原子、5 到 15 个原子和更多原子三类，每组留出的比例相同；不超过 4 个原子的构型，以及不足 20 个构型的组，全部留在训练集里。如果这样留出的构型不到应有数量的一半，就改为从全部构型中随机抽取。

## 参数 { #parameters }

`train_mirap(folder, train, valid, *, ...)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `folder` | str 或路径 | | | 保存训练结果的文件夹，不存在时会自动创建 |
| `train` | `System` 列表或路径 | | | 训练用的构型 |
| `valid` | `System` 列表、路径或 float64 | 0.1 | | 验证集，每个 epoch 之后在上面计算误差；也可以是一个比例，表示从 `train` 中留出多少作为验证集 |
| `test` | `System` 列表或路径 | `None` | | 测试集，只用来检验最终的模型 |
| `preset` | str | `"M"` | | 模型的大小，从最快到最准依次为 `"S"`、`"M"`、`"L"`、`"XL"`（带一个消息层）和 `"X"`（即带等变消息层的 [MIRAP-X](../simulation/potentials/mirap.md#mirap-x)） |
| `elements` | str 序列 | `None` | | 模型包含的元素，默认是构型中出现的元素。给出 `start` 时，表示 `mirap.txt` 中保留哪些元素，见[下文](#starting-from-another-model) |
| `cutoff_radial` | float64 | 6 | Å | 距离项的截断半径 |
| `cutoff_angular` | float64 | 5 | Å | 角度项的截断半径 |
| `epochs` | int32 | 100 | | 每个构型使用多少次 |
| `batch_size` | int32 | 8 | | 每个训练步使用多少个构型 |
| `batch_atoms` | int32 | `None` | | 每个训练步大约包含多少个原子，用来代替 `batch_size` |
| `lr` | float64 | 4e-3，给出 `start` 时为 3e-4 | | 第一个 epoch 之后的学习率 |
| `lr_min` | float64 | 2e-6 | | 训练结束时的学习率 |
| `start` | 路径 | `None` | | 从一个训练好的模型[开始训练](#starting-from-another-model)，而不是从随机参数开始 |
| `max_hours` | float64 | `None` | h | 时间上限，从调用时算起。如果剩下的时间放不下下一个 epoch，训练就在它之前[停下](#going-on-after-a-stop) |
| `seed` | int32 | 0 | | 随机数种子，决定留出哪些构型、初始参数以及构型的使用顺序 |
| `settings` | 路径或 dict | `None` | | [`mirap train` 的输入文件](#an-input-file-of-mirap)，或者其中的表 |
| `log` | bool | `True` | | 是否打印日志，日志中每个 epoch 一行。无论是否打印，都会写 `train.log` |
| `progress` | callable | `None` | | 用来显示进度的函数，以 `progress(done, total)` 的形式调用，参数是训练步数 |
| `cancel` | `CancelToken` | `None` | | 用来中途停止训练；重复同样的调用，会从最后一个检查点继续 |

### 使用 mirap 的输入文件 { #an-input-file-of-mirap }

mirap 程序的设置比 `train_mirap` 的参数多。多出来的设置用 `settings` 传入，可以是 `mirap train` 的 TOML 文件，也可以是一个 dict，里面放 `"model"` 和 `"train"` 两张表。同一项设置只能写在一处，要么写在这里，要么作为参数给出：

<!-- skip-test -->
```python
train_mirap("run", settings="input.toml")  # 构型也在该文件中
train_mirap(
    "run-2",
    frames,
    preset="M",  # 有 "model" 表时必须给出
    settings={
        "model": {"mole_experts": False},
        "train": {"lambda_e": 20.0, "stage2_start": 0.67, "eval_every": 5},
    },
)
```

有些键只影响 mirap 怎样运行，例如 `compile` 和 `device`，MDAPY 会忽略它们。如果 MDAPY 不支持某个键的取值，就会报错，并指出是哪个键。所有键的解释见 [mirap 的文档](https://mushroomfire.github.io/mirap/)。

### 短距离 { #short-distances }

原子间距比训练构型里的还短时，网络只能外推，加上 ZBL 排斥势也不例外。如果模型在短距离处不准，首先应该加入含有这种距离的构型。数据没法再扩充时，可以让 ZBL 在短距离处接管：

<!-- skip-test -->
```python
train_mirap("run", frames, preset="M", settings={"model": {"zbl_takeover": "auto"}})
```

这样，每对元素都有一个距离窗口。距离小于窗口时，无论真实距离是多少，网络看到的都是同一个固定值，只有 ZBL 还随距离变化。这个选项默认关闭。

| `"model"` 的键 | 取值 |
|---|---|
| `zbl_takeover` | `"auto"`：从训练构型得到窗口。每个窗口的终点取在这样的位置：比它更近的该元素对不到 10 对，但不小于共价半径之和的 0.3 倍。`[x_in, x_out]`：所有元素共用一个窗口，以共价半径之和为单位。`False`：关闭。这个选项需要 `zbl`，所有预设档位都有 |
| `zbl_takeover_pairs` | 单独给某些元素对指定窗口，单位是 Å，例如 `{"H-O": [0.6, 0.7]}`，代替上面的窗口 |
| `zbl_takeover_cap` | 与 `"auto"` 一起使用：成键元素之间窗口终点的上限，以共价半径之和为单位。默认值在不超过 20 种元素时为 1.0，元素更多时为 0.6 |

窗口会写进日志和 `input.toml`，日志还会统计有多少训练原子对的距离小于窗口终点。对这些原子对，网络无法修正 ZBL，ZBL 与标签的差别就会干扰模型的其他部分。所以，如果你自己给出的窗口里有 10 对或更多原子对，日志会给出警告。这时请把窗口移到更短的距离，或者改用 `"auto"`。

MIRAP-X 还不支持接管，`zbl_takeover` 与 `preset="X"` 一起使用会报错。

## 结果 { #results }

`train_mirap` 返回一个 `MIRAPTraining`：

| 名称 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `model` | str | | 模型文件的路径，可以用于 [`MIRAP`](../simulation/potentials/mirap.md) 和 LAMMPS 的 `pair_style mirap/kk`（X 除外） |
| `finished` | bool | | 如果训练因为 `max_hours` 而停下，就是 `False`；重复同样的调用会继续训练 |
| `errors` | dict | 每原子 eV、eV/Å、GPa | 最终模型在 `"train"`、`"valid"` 和 `"test"` 上各自的误差：`energy_rmse`、`energy_mae`、`forces_rmse`、`forces_mae`、`stress_rmse`、`stress_mae`。训练构型超过 50 000 个时，`"train"` 的误差只用随机抽取的 50 000 个构型计算 |
| `table` | polars.DataFrame | 同 `errors` | 每个 epoch 一行；如果设置了 `eval_every`，就每隔这么多个 epoch 一行。包括 `epoch`、`lr`、`loss` 和各项误差，误差的列名形如 `train_energy_rmse`、`valid_forces_mae` |
| `elements` | str 元组 | | 模型包含的元素 |
| `frames` | dict | | 每个数据集有多少个构型 |

想看单个构型的误差，用 [`predict`](errors.md)。

### 文件夹里有什么 { #the-folder }

| 文件 | 内容 |
|---|---|
| `mirap.txt` | 最后一个检查点的模型，训练结束后是最终模型 |
| `training.npz` | 最后一个检查点，包含继续训练所需的一切，也可以作为另一次训练的起点 |
| `loss.out` | `table` 的各行，单位与 mirap 相同：每原子 meV、meV/Å、GPa |
| `train.log` | 日志，设了 `log=False` 时也会写 |
| `input.toml` | 全部设置，可以作为 `mirap train` 的输入文件 |
| `result.json` | 训练是怎样结束的，以及最终模型的误差 |

## 从已有模型开始 { #starting-from-another-model }

如果只有少量构型，或者已经有一个类似材料的模型，可以用自己的构型接着训练那个模型，这叫微调。把以前训练得到的 `training.npz` 传给 `start` 就行，也可以用 mirap 发布的模型，[MIRAP_models 1.1 版](https://github.com/mushroomfire/MIRAP_models/releases/tag/v1.1)提供了同样格式的文件：

<!-- skip-test -->
```python
# https://github.com/mushroomfire/MIRAP_models/releases/download/v1.1/mirap-m-omat.npz
train_mirap("cu-ni", "cu_ni.xyz", start="mirap-m-omat.npz", epochs=30)
train_mirap("cu-ni-2", "more.xyz", start="cu-ni/training.npz", epochs=30)
```

新模型的大小、截断半径和其他设置都与 `start` 相同，给出不同的值会报错。模型参数和特征的缩放也沿用 `start` 的。优化器和学习率则重新开始，如果没有给出 `lr`，学习率从 3e-4 开始。

不能从 `mirap.txt` 开始训练，因为它里面的表不包含模型参数。如果模型是用 mirap 训练的，要用 mirap 1.2.0 或更新的版本转换：

```bash
mirap export model.pt --training model.npz
```

带有 [ZBL 接管](#short-distances)的模型也可以作为起点，例如已发布的 MPtrj 和 SPICE 模型。转换这类模型需要比 1.2.0 更新的 mirap。模型会保留自己的窗口，这些窗口不能更改；原来没有窗口的模型，也不能在这里加上。

mirap 自己的 MIRAP-X 模型目前仍要用 mirap 微调。由 `train_mirap` 训练的 MIRAP-X 模型可以在这里微调，从它的 `training.npz` 开始。

微调能不能成功，关键在下面几点：

- **与从头训练比较。** 微调不一定更好。只有几百个构型时，力可能更准，能量却可能更差，所以要用两个模型都没见过的构型来比较它们。
- **留意过拟合。** 只有几百个构型时，要看日志里力的误差。如果 `valid` 的误差上升，而 `train` 的误差还在下降，就减小 `epochs` 重新训练。
- **想让模型保留原有的能力，就加入旧构型。** 只用新构型训练，模型在其他地方都会变差。把原来那类构型放进同一个列表，如果它们的 DFT 设置不同，就不要带 `energy`。这时 `valid` 要直接给出新构型，因为按比例从 `train` 中留出时，也会抽到旧构型。
- **检查参考能量。** DFT 设置不同时，标签的差别主要是每种元素相差一个常数能量，所以 MDAPY 会在第一步之前按你的构型拟合参考能量，并在日志里列出变化。如果某种元素只出现在不到 10 个构型里，日志会给出警告；如果这些构型无法把各元素的参考能量区分开，例如成分全都相同，日志也会说明。
- **保留合适的元素。** `mirap.txt` 只包含你的构型里有的元素，遇到其他元素，[`MIRAP`](../simulation/potentials/mirap.md) 会拒绝计算。这是为了避免出错，因为其他元素的能量仍然对应旧标签，而模型的其余部分已经变了。用 `elements` 可以多保留一些元素，这时会给出警告。`training.npz` 始终包含 `start` 的全部元素，供以后训练使用。

如果微调中途停了，重复同样的调用就能继续，包括 `start` 在内。想用别的构型接着训练得到的模型，请换一个文件夹，像上面的第二个调用那样。

## 停止后继续训练 { #going-on-after-a-stop }

训练中途停下，例如到了集群的时间限制，不必从头再来。重复同样的调用，或者重新提交同一个作业，就会从最后一个检查点继续，每个 epoch 结束时都会写一次检查点。如果训练已经完成，调用会立即返回结果。

在集群上最好设置 `max_hours`，让训练在放不下下一个 epoch 时自己停下。时间从调用时算起，包括读取构型的时间，而且至少会训练一个 epoch。最后一次拟合参考能量和计算最终误差是在这之后进行的，大约要花一个 epoch 的时间，所以 `max_hours` 至少要比作业的时间限制少两个 epoch 的时间。

一个文件夹只对应一次训练。如果换了构型、`start` 或任何设置，包括 epoch 数，调用就会报错，只有 `max_hours` 和 `log` 可以改。

中途停止不影响结果。对 S、M、L 和 XL 这几种大小的模型，只要 MDAPY 是同一次构建的，GPU 型号也相同，同样的输入就会得到逐位相同的模型。换了 GPU 型号，或者换了 MDAPY 或 CUDA 的版本，得到的模型会略有差别。大小为 X 时，两次相同的训练总会略有差别，因为 GPU 的各个线程往同一个和里累加时顺序不固定，而舍入与顺序有关。

## 内存和显存 { #memory }

显存用量取决于模型的大小、每个训练步的原子数和近邻数。以覆盖整个元素周期表的训练为例，每步 30 000 个原子，每个原子在 6 Å 内约有 50 个近邻，显存用量为：

| 模型大小 | 显存 |
|---|---:|
| S | 1.2 GiB |
| M | 2.1 GiB |
| L | 3 GiB |
| XL | 4 GiB |

如果显存放不下一个训练步，就减小 `batch_size` 或 `batch_atoms`。

X 需要的显存多得多。在金属上的一次训练，每步 32 个构型，平均 2000 个原子，用了 14 GiB。MDAPY 把中间结果尽量留在空闲显存里，放不下的部分重新计算，所以显存较小的 GPU 也能训练同样的模型，只是用时更长。如果其他程序共用这块 GPU，可以用环境变量 `MDAPY_MIRAP_KEEP`（0 到 1）降低保留的比例。

构型本身放在计算机的内存里，同时保存的还有每个原子到 `cutoff_radial` 内所有近邻的矢量。每个矢量占 16 字节，所以一百万个原子、每个原子 50 个近邻，大约需要 0.8 GB。

## 还不支持的功能 { #what-is-not-there-yet }

下面这些功能 [mirap](https://mushroomfire.github.io/mirap/) 都有，MDAPY 还没有：

- 用多块 GPU 训练；
- 训练其他模型，包括有多个消息层的 XL 模型，通道数、阶数或注意力头数不同的 X 模型，磁性模型、带电荷的模型，以及使用 `zbl_takeover` 的 X 模型。

## 错误 { #errors }

| 错误 | 什么情况下出现 |
|---|---|
| `RuntimeError` | 缺少 cuBLAS。用 `pip install "mdapy[cuda12-vendor]"` 安装 |
| `InvalidParameter` | 没有 GPU，或者 MDAPY 没有 [GPU 部分](../getting-started/installation.md#on-a-gpu) |
| | 某项设置无效，或者只有 mirap 支持 |
| | 所有构型都没有标签 |
| | 文件夹里已有一次训练，用的是别的构型或设置 |
| | `start` 不是可以作为起点的模型，或者它的设置与给出的不同，或者缺少构型中的某种元素 |
| `CalculationFailed` | 损失函数不再是有限值。请检查标签，或者减小 `lr` |
| `Cancelled` | 通过 `cancel` 停止了训练 |
| `MemoryError` | 显存放不下一个训练步，错误信息会写明申请了多少、还剩多少。请减小 `batch_size` 或 `batch_atoms` |

!!! quote "请引用"
    MIRAP：[Wu 等 (2026)](../reference/references.md#wu2026mirap)。

<!-- translated from 6f62ec515e3b -->
