# 模型误差

模型能多准确地再现它应该学会的能量和力？`predict` 对一组构型计算能量和力，并与标签（例如 DFT 的结果）比较。你会得到全部构型的均方根误差、列出每个构型误差的表，以及误差最大的构型。

模型可以是任何 MDAPY 计算器，例如 [MIRAP](../simulation/potentials/mirap.md) 或 [EAM](../simulation/potentials/eam.md)，也可以是通过 [`from_ase_calculator`](../simulation/potentials/ase-calculators.md) 接入的 ASE 计算器。为了让例子运行得快，这里用一个 EAM 势函数计算标签：

<!-- files: ../examples/crconi -->
```python
import numpy as np
from mdapy.calculators import EAM, MIRAP
from mdapy.io import read, write
from mdapy.mlip import predict
from mdapy.visualization import plot

# CrCoNi 合金的三十个构型，扰动逐渐增大，
# 像训练集由 DFT 标注那样，用 Zhou 的 EAM 标注
eam = EAM.zhou(["Cr", "Co", "Ni"])
sqs = read("SQS.xyz")  # 108 个原子
rng = np.random.default_rng(0)
shaking = np.linspace(0.02, 0.2, 30)
frames = []
for amplitude in shaking:
    shaken = sqs.with_columns(
        positions=sqs["positions"] + rng.normal(0, amplitude, (len(sqs), 3))
    )
    label = eam.compute(shaken, ("energy", "forces", "virial"))
    frames.append(
        shaken.with_columns(forces=label.forces).with_info(
            energy=label.energy, virial=label.virial
        )
    )

# 一个用 DFT 数据训练的 CrCoNi MIRAP 模型，与这些标签比较
result = predict(frames, MIRAP("mirap.txt.xz"))
result.rmse()  # {"energy": eV/atom, "forces": eV/Å, "virial": eV/atom}
table = result.table()  # 每个构型的误差
worst = result.worst(5)  # 力误差最大的五个构型
write("worst.xyz", [frames[k] for k in worst])

with plot.style():
    fig, (left, right) = plot.figure("double", ncols=2)
    plot.parity(
        result.forces[:, 0].ravel(),
        result.forces[:, 1].ravel(),
        ax=left,
        label="forces",
        unit="eV/Å",
    )
    right.plot(shaking, table["force_rmse"], "o")
    right.set_xlabel("shaking (Å)")
    right.set_ylabel("force error of the frame (eV/Å)")
    plot.save(fig, "images/errors", formats=("png",))
```

![MIRAP 模型的力与 EAM 标签的对比](images/errors.png)

*左：三十个构型中所有原子的每个力分量，MIRAP 的预测值与 EAM 给出的标签对比。右：每个构型的力均方根误差随位移大小的变化。误差很大，因为这个模型学的是 DFT 而不是 EAM。误差随位移增大，在两个原子靠得很近的地方尤其明显。`worst` 挑出误差最大的构型，这里大多在图的右端。*

请先看误差最大的构型。要么模型没有学过这样的结构，要么[标签有错](checks.md)。

使用 NEP 模型时，`predict` 同时处理多个构型，每个[线程](../structures/parallelism.md)一个。使用 GPU 上的 MIRAP 模型（`device="cuda"`）时，它在 GPU 上一次计算许多个构型，精度与计算器相同，结果与 `compute` 的相同，只差舍入误差。其他情况都逐个处理：其他模型、CPU 上的 MIRAP、磁性模型和 MIRAP-X，以及超过 512 个原子的构型。[模型委员会](uncertainty.md)也是这样计算的。

## GPUMD 和 torchnep 的输出文件 { #output-files-of-gpumd-and-torchnep }

GPUMD 在训练 NEP 模型时会把标签和预测值写入文件，torchnep 在训练或预测时也会这样做。`read_gpumd` 读取这些文件，自己不做任何计算：

<!-- skip-test -->
```python
from mdapy.mlip import read_gpumd

result = read_gpumd("nep_folder")  # energy_train.out、force_train.out 等
result.rmse()
test = read_gpumd("nep_folder", "test")  # 配合 test.xyz

# torchnep：predict_dataset("nep.txt", "data/all.xyz", "predicted")
other = read_gpumd("predicted", xyz="data/all.xyz")
```

## 参数 { #parameters }

| 函数 | 参数 |
|---|---|
| `predict(frames, calculator)` | `frames`：带标签的构型，标签是 info 中的 `energy` 和 `virial`（eV）以及 `forces` 列（eV/Å），与扩展 XYZ 训练集一样。`calculator`：模型 |
| `read_gpumd(directory, kind="train", *, xyz=None)` | `directory`：`energy_train.out`、`force_train.out` 和 `virial_train.out` 所在的文件夹。`kind`：设为 `"test"` 时改为读取测试集的文件。`xyz`：构型的扩展 XYZ 文件，MDAPY 从中读取各构型的原子数，默认为文件夹中的 `train.xyz`（或 `test.xyz`） |
| `Predictions.worst(count, *, by="force_rmse")` | `count`：取多少个构型。`by`：按 `table()` 的哪一列排序，可以是 `energy_error`（按绝对值）、`force_rmse`、`force_max_error` 或 `virial_rmse` |

## 结果 { #results }

`predict` 和 `read_gpumd` 返回一个 `Predictions`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `atoms` | (F,) int64 | | 每个构型的原子数 |
| `energy` | (F, 2) float64 | eV/atom | 每个构型的标签和预测值。构型没有标签时，标签为 NaN |
| `forces` | (A, 2, 3) float64 | eV/Å | 每个原子受力的标签和预测值，所有构型依次排列。构型没有标签时，标签为 NaN |
| `virial` | (F, 2, 3, 3) float64 | eV/atom | 每个构型维里的标签和预测值。缺少哪一个，哪一个就是 NaN，例如模型不计算维里时 |
| `frame_of_atom` | (A,) int64 | | `forces` 中每个原子所属构型的编号 |

它的方法汇总这些误差：

- `rmse()` 返回一个字典，给出所有带标签的构型的均方根误差：`energy` 的单位为 eV/atom；`forces` 对各力分量统计，单位为 eV/Å；`virial` 对六个独立分量统计，单位为 eV/atom，与 GPUMD 和 MIRAP 训练的算法一致。如果某个预测值不是有限的数，误差就是无穷大。
- `table()` 返回一个 [polars](https://pola.rs) DataFrame，每个构型一行，各列为 `frame`、`atoms`、`energy`（标签，按每个原子计）、`energy_error`、`force_rmse`、`force_max_error`（单个分量的最大误差）和 `virial_rmse`。
- `worst(count)` 返回误差最大的构型的编号，从大到小排列。预测值不是有限数的构型排在最前面。

**来源不同的能量。** 两个势函数的能量，或者参考能量不同的两个 DFT 程序的能量，主要相差一个常数，每种元素的每个原子各有一个。这时平均能量误差说明不了模型的好坏，`rmse()` 中的 `energy` 也一样，因为它包含了这个常数。应该比较力的误差，以及成分相同的构型之间能量误差的离散程度。

## 错误 { #errors }

- 没有构型时，`predict` 抛出 `InvalidParameter`。遇到模型无法计算的构型，模型抛出的异常会原样传出。
- `kind` 既不是 `"train"` 也不是 `"test"`、文件无法读取或列数不对，或者文件与 XYZ 文件的构型不对应时，`read_gpumd` 抛出 `InvalidParameter`。
- `by` 不是上面四列之一时，`worst` 抛出 `InvalidParameter`。

## 另见 { #see-also }

- [不确定度与新颖度](uncertainty.md)不需要标签，就能找出模型没有学过的构型。
- [验证](validation.md)检验模型给出的性质，而不只是能量和力。
- [挑选构型](selection.md)为训练集挑选新构型。

<!-- translated from ceb2983b829f -->
