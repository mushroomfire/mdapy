<!-- needs: gpu -->
# 训练模型

`train_mirap` 在一块 NVIDIA GPU 上、无需 PyTorch，用带能量、力和维里的构型训练 [MIRAP](../simulation/potentials/mirap.md) 势函数。它沿用 [mirap](https://github.com/mushroomfire/mirap) 的训练方案，并读取 mirap 的输入文件。[尚未支持](#what-is-not-there-yet)的功能请用 mirap 本身；要让一个循环来挑选构型，请看[主动学习](active-learning.md)。

下面是一个铝的小模型，用 EAM 势函数代替 DFT：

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
    "al",  # 训练的文件夹
    frames,
    valid=0.1,  # 留出十分之一用于计算误差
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

![训练构型与验证构型的力误差随 epoch 的变化](images/training.png)

*每个 epoch 之后，训练所用构型和留出构型的力的平均绝对误差。*

## 构型 { #the-frames }

`train`、`valid` 和 `test` 是 `System` 列表或扩展 XYZ 文件的路径。标签包括

- info 中的 `energy`，单位为 eV；
- `forces` 列，(N, 3)，单位为 eV/Å；
- info 中的 `virial`，(3, 3)，单位为 eV；否则为 `stress`，(3, 3)，单位为 GPa；在扩展 XYZ 文件中应力单位为 eV/Å³，会自动换算。

构型可以缺少其中任意一项，缺少的项就不计入损失函数的相应部分。info 中的 `weight`（最大 100）是该构型在损失函数中的权重。能量远离零点没有问题：每种元素的参考能量在第一步之前拟合一次，每个 epoch 之后再拟合一次，最后在训练的全部构型上拟合。[检查构型](checks.md)可以找出会损害模型的标签。

当 `valid` 是一个数时，从 `train` 中按该比例留出构型，在各元素组合和各种大小中均匀抽取。至多 4 个原子的构型，以及构型少于 20 个的类别，全部保留在训练中。

## 参数 { #parameters }

`train_mirap(folder, train, valid, *, ...)`：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `folder` | str 或路径 | | | 训练的文件夹，不存在时会创建 |
| `train` | `System` 列表或路径 | | | 用于训练的构型 |
| `valid` | `System` 列表、路径或 float64 | 0.1 | | 每个 epoch 之后用于计算误差的构型，或从 `train` 中为此留出的比例 |
| `test` | `System` 列表或路径 | `None` | | 用于计算最终模型误差的构型 |
| `preset` | str | `"M"` | | 模型的档位，`"S"`、`"M"`、`"L"`、`"XL"` 或 `"X"`：从最快到最准确；`"XL"` 带一个消息层，`"X"` 即 [MIRAP-X](../simulation/potentials/mirap.md#mirap-x)，带等变消息层 |
| `elements` | str 序列 | `None` | | 模型的元素；默认为构型中出现的元素。给出 `start` 时，为 `mirap.txt` 保留的元素，[见下文](#starting-from-another-model) |
| `cutoff_radial` | float64 | 6 | Å | 距离的截断半径 |
| `cutoff_angular` | float64 | 5 | Å | 角度的截断半径 |
| `epochs` | int32 | 100 | | 每个构型使用的次数 |
| `batch_size` | int32 | 8 | | 一步中的构型数 |
| `batch_atoms` | int32 | `None` | | 一步中大约包含的原子数，代替 `batch_size` |
| `lr` | float64 | 4e-3，给出 `start` 时为 3e-4 | | 第一个 epoch 之后的学习率 |
| `lr_min` | float64 | 2e-6 | | 结束时的学习率 |
| `start` | 路径 | `None` | | 作为起点的模型，[见下文](#starting-from-another-model)；默认从新的参数开始 |
| `max_hours` | float64 | `None` | h | 在从调用起算的这段时间内容纳不下下一个 epoch 时提前结束，[见下文](#going-on-after-a-stop) |
| `seed` | int32 | 0 | | 留出部分、初始参数和构型顺序的随机种子 |
| `settings` | 路径或 dict | `None` | | `mirap train` 的输入文件或其中的表，[见下文](#an-input-file-of-mirap) |
| `log` | bool | `True` | | 每个 epoch 打印一行 |
| `progress` | callable | `None` | | 按步数以 `progress(done, total)` 调用 |
| `cancel` | `CancelToken` | `None` | | 停止训练；同样的调用会从最后一个检查点继续 |

### mirap 的输入文件 { #an-input-file-of-mirap }

`settings` 接受 `mirap train` 的 TOML 文件，或由它的 `"model"` 和 `"train"` 两个表组成的 dict，用于上面没有对应参数的键。每个键只给一次，或在此处给出，或作为参数给出：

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

只说明 mirap 如何运行的键（例如 `compile` 或 `device`）会被忽略。MDAPY 无法照其值执行的键会报错，错误信息指出该键。各键的含义见 [mirap 的文档](https://mushroomfire.github.io/mirap/)。

### 短距离 { #short-distances }

在比训练构型更短的距离上，网络只能外推，即使加上了 ZBL 排斥势也是如此。设置 `zbl_takeover` 后，每对元素有一个距离窗口；在窗口以下，网络对所有原子对看到的都是同一个距离，因此只有 ZBL 随距离变化。默认关闭。如果模型在短距离处出错，请先加入含有这种距离的构型；接管用于无法扩充的数据。

<!-- skip-test -->
```python
train_mirap("run", frames, preset="M", settings={"model": {"zbl_takeover": "auto"}})
```

| `"model"` 的键 | 值 |
|---|---|
| `zbl_takeover` | `"auto"`：窗口由训练构型得出，每个窗口的终点取在比它更近的该元素对少于 10 对之处，或共价半径之和的 0.3 倍处。`[x_in, x_out]`：所有元素都用这个窗口，以共价半径之和为单位。`False`：不使用。它需要 `zbl`，各预设档位都已包含 |
| `zbl_takeover_pairs` | 为某些元素对另行指定的窗口，单位 Å，例如 `{"H-O": [0.6, 0.7]}` |
| `zbl_takeover_cap` | 用于 `"auto"`：成键元素之间窗口终点的上限，以共价半径之和为单位；默认在不超过 20 种元素时为 1.0，更多元素时为 0.6 |

日志和 `input.toml` 中有这些窗口，日志还给出比窗口终点更近的训练原子对的数目。对于你给出的窗口，当某对元素有 10 对或更多这样的原子对时，日志会给出警告。网络无法为这些原子对修正 ZBL，ZBL 与其标签之间的差异会干扰网络的其他项：这时请把窗口移到更短的距离，或使用 `"auto"`。

MIRAP-X 目前还不能使用接管进行训练：`preset="X"` 时设置 `zbl_takeover` 会报错。

## 结果 { #results }

`train_mirap` 返回一个 `MIRAPTraining`：

| 名称 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `model` | str | | 模型文件的路径，供 [`MIRAP`](../simulation/potentials/mirap.md) 使用，除 X 档外也供 LAMMPS 的 `pair_style mirap/kk` 使用 |
| `finished` | bool | | 因 `max_hours` 而结束时为 `False`：同样的调用会继续训练 |
| `errors` | dict | 每原子 eV、eV/Å、GPa | 最终模型在 `"train"`、`"valid"` 和 `"test"` 上的误差：`energy_rmse`、`energy_mae`、`forces_rmse`、`forces_mae`、`stress_rmse`、`stress_mae` |
| `table` | polars.DataFrame | 同 `errors` | 每个 epoch 一行：`epoch`、`lr`、`loss`，以及形如 `train_energy_rmse` 或 `valid_forces_mae` 的误差 |
| `elements` | str 元组 | | 模型的元素 |
| `frames` | dict | | 各数据集的构型数 |

[`predict`](errors.md) 给出逐构型的误差。

### 文件夹 { #the-folder }

| 文件 | 内容 |
|---|---|
| `mirap.txt` | 最后一个检查点的模型，结束时为最终模型 |
| `training.npz` | 最后一个检查点：参数以及继续训练所需的一切，也可作为另一次训练的起点 |
| `loss.out` | 每个 epoch 的误差，格式同 mirap 的输出：每原子 meV、meV/Å、GPa |
| `train.log` | 打印过的各行 |
| `input.toml` | 全部设置，可作为 `mirap train` 的输入 |
| `result.json` | 训练如何结束，以及最终模型的误差 |

## 从另一个模型开始 { #starting-from-another-model }

`start` 让一个模型在新的构型上继续训练，用于微调。它接受另一次训练的 `training.npz`，或 mirap 已发布的模型（转换成同一格式），可从 [MIRAP_models 的 1.1 版](https://github.com/mushroomfire/MIRAP_models/releases/tag/v1.1)下载：

<!-- skip-test -->
```python
# https://github.com/mushroomfire/MIRAP_models/releases/download/v1.1/mirap-m-omat.npz
train_mirap("cu-ni", "cu_ni.xyz", start="mirap-m-omat.npz", epochs=30)
train_mirap("cu-ni-2", "more.xyz", start="cu-ni/training.npz", epochs=30)
```

模型的档位、截断半径和其他设置都取自 `start`；给出与之不同的值会报错。参数和特征的缩放保持不变，优化器和学习率则重新开始；不给出 `lr` 时，学习率从 3e-4 开始。单凭 `mirap.txt` 不能开始训练：它的表中没有这些参数。

你自己用 mirap 训练的模型，用 mirap 1.2.0 或更新的版本转换：

```bash
mirap export model.pt --training model.npz
```

带有 [ZBL 接管](#short-distances)的模型（例如已发布的 MPtrj 和 SPICE 模型）需要比 1.2.0 更新的 mirap 来转换。它保留自己的窗口，这些窗口不能更改；没有窗口的模型也不能在这里加上。mirap 训练的 MIRAP-X 目前还不能作为起点：请用 mirap 继续训练它。由 `train_mirap` 训练的 MIRAP-X 可以作为起点，使用它的 `training.npz`。

- **能量。** 每种元素的参考能量在第一步之前先对构型拟合，因为不同 DFT 设置的标签主要相差每种元素的一个能量。日志列出这些变化，对出现在少于 10 个构型中的元素给出警告，并在构型无法区分各参考能量时（例如所有构型成分相同）加以说明。
- **元素。** `mirap.txt` 只包含训练构型中的元素，因此 [`MIRAP`](../simulation/potentials/mirap.md) 会拒绝其他元素：它们的能量仍是旧标签的能量，而模型的其余部分已经改变。`elements` 可以保留更多元素，并给出警告。`training.npz` 含有 `start` 的全部元素，供以后的训练使用。
- **旧构型。** 只用新构型训练，模型会忘记它在别处学到的内容。要保留这些内容，请把旧类型的构型放进同一个列表；其他 DFT 设置的构型不带 `energy` 放入。此时请把新构型作为 `valid` 给出：按比例留出时也会抽到旧构型。
- **构型很少时。** 只有几百个构型时，请留意日志中 `valid` 的力误差：如果它上升而 `train` 的力误差仍在下降，说明模型在死记这些构型。这时请用更小的 `epochs` 重新训练，减少步数。
- **是否值得？** 微调并不总是优于从头训练：只有几百个构型时，力可能更准，能量却可能更差。请在留出的构型上比较两者。

对同一文件夹的同样调用会自行继续：`start` 用于训练的开始，而不是续算。

## 停止后继续训练 { #going-on-after-a-stop }

同样的调用从最后一个检查点继续，检查点在每个 epoch 之后写出，继续训练时如同没有停止过一样：使用同一个 MDAPY 构建和同一型号的 GPU 时，用同样的输入训练两次 S、M、L 或 XL 档的模型，无论是否中途停止，得到的模型逐位相同。换用另一种 GPU，或换用另一个版本的 MDAPY 或 CUDA，得到的模型会略有差别。X 档的两次相同训练总会略有差别：GPU 的各线程以不固定的顺序累加到共享的和中，舍入误差随顺序而变。因此，达到时间限制的集群作业原样重新提交即可。设置 `max_hours` 后，训练会在容纳不下下一个 epoch 时自行结束，但一次调用中的第一个 epoch 除外。读取构型的时间计算在内；参考能量的最后一次拟合和最终误差的计算则在该时间之后进行，耗时约一个 epoch：请把 `max_hours` 设得比作业的时间限制少两个 epoch 或更多。训练已经结束时，调用会立即返回其结果。

一个文件夹只属于一次训练：换用其他构型或设置（epoch 数也在其中），或换用另一个 `start`，都会报错。`max_hours` 和 `log` 可以更改。

## 内存 { #memory }

GPU 显存占用随一步中的原子数、它们的近邻数和模型的档位增长。在覆盖整个元素周期表的数据上训练，一步包含 30 000 个原子、每个原子在 6 Å 内约有 50 个近邻时，S 档约需 1.2 GiB，M 档约 2.1 GiB，L 档约 3 GiB，XL 档约 4 GiB。如果一步放不下，请减小 `batch_size` 或 `batch_atoms`。

X 档需要的显存多得多：在金属数据上训练，每步 32 个构型、平均 2000 个原子时约需 14 GiB。它按空闲显存保留尽可能多的中间值，其余重新计算，因此较小的 GPU 用更长的时间训练出同样的模型。环境变量 `MDAPY_MIRAP_KEEP`（0 到 1）可降低保留的比例，用于与其他程序共享的 GPU。

构型保存在计算机内存中，连同其所有原子到 `cutoff_radial` 内各近邻的矢量：每个矢量 16 字节，因此一百万个原子、50 个近邻约需 0.8 GB。

## 尚未支持的功能 { #what-is-not-there-yet }

- **多块 GPU**：一次训练只在一块上运行。
- **AMD GPU**：训练尚未在其上测试过。
- **mirap 的其他模型**：XL 档的多个消息层，X 档的其他通道数、阶数或头数，磁性模型和带电荷的模型。
- **外推等级**：[主动学习](active-learning.md#training-with-mirap)可以用它来挑选构型。

[mirap](https://mushroomfire.github.io/mirap/) 支持以上全部功能。

## 错误 { #errors }

- `InvalidParameter`：没有 GPU，或没有 MDAPY 的 GPU 部分（`pip install "mdapy[cuda12]"`）；某项设置无效，或只有 mirap 支持；没有任何构型带标签；文件夹中保存的是其他构型或设置的训练；无法从 `start` 开始训练，或其模型的设置不同，或缺少构型中的某种元素。
- `CalculationFailed`：损失函数不再是有限值。请检查标签，或减小 `lr`。
- `Cancelled`：`cancel` 被置位。
- `MemoryError`：一步放不进 GPU 显存；错误信息给出申请了多少、还剩多少。请减小 `batch_size` 或 `batch_atoms`。

!!! quote "请引用"
    MIRAP：[Wu et al. (2026)](../reference/references.md#wu2026mirap)。

<!-- translated from 6f2e0d4722b7 -->
