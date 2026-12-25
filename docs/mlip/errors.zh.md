# 模型误差

`predict` 将模型预测的能量、力和维里与构型的标签（例如来自 DFT 的训练集标签）进行比较：给出均方根误差、逐构型的误差表，以及应首先查看的误差最大的构型。任何 MDAPY 计算器都可作为模型，例如 [MIRAP](../simulation/potentials/mirap.md) 或 [EAM](../simulation/potentials/eam.md)；任何 ASE 计算器经 [`from_ase_calculator`](../simulation/potentials/ase-calculators.md) 也可以。`read_gpumd` 从 GPUMD 训练 NEP 模型时、以及 torchnep 训练或预测时写出的文件中读取同样的结果，不做任何计算。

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

*左：MIRAP 模型的各个力分量与 EAM 标签的对比，包含三十个构型的全部原子。右：每个构型力的均方根误差随原子扰动幅度增大，因为离晶体越远，两个势函数相差越大；`worst` 挑出的是右端的构型。*

用 `train.xyz` 训练的 GPUMD NEP 模型在其运行文件夹中的文件，或 torchnep 预测的文件（其构型文件可以在别处）：

<!-- skip-test -->
```python
from mdapy.mlip import read_gpumd

result = read_gpumd("nep_folder")  # energy_train.out、force_train.out 等
result.rmse()
test = read_gpumd("nep_folder", "test")  # 配合 test.xyz

# torchnep：predict_dataset("nep.txt", "data/all.xyz", "predicted")
other = read_gpumd("predicted", xyz="data/all.xyz")
```

在 `predict` 和 `committee` 中，NEP 模型同时计算多个构型，[`set_num_threads`](../structures/parallelism.md) 的每个线程处理一个构型，每个构型的结果与单独计算时相同。使用 `device="cuda"` 的 MIRAP 模型在 GPU 上一次计算许多构型，精度与计算器相同，数值与 `compute` 的结果在舍入误差内一致。其他模型逐个构型计算；在 CPU 上的 MIRAP、磁性模型、MIRAP-X 以及超过 512 个原子的构型也是如此。

## 参数 { #parameters }

| 函数 | 参数 |
|---|---|
| `predict(frames, calculator)` | 构型，其标签为 info 中的 `energy` 和 `virial`（eV）以及 `forces` 列（eV/Å），与扩展 XYZ 训练集的存放方式相同；以及模型 |
| `read_gpumd(directory, kind="train", *, xyz=None)` | `energy_train.out`、`force_train.out` 和 `virial_train.out` 所在目录，这些文件由 GPUMD 在训练 NEP 模型时、torchnep 在训练或预测时写出；`kind="test"` 读取测试集的文件；以及构型的扩展 XYZ 文件（用于取得各构型的原子数），默认为该目录中的 `train.xyz`（或 `test.xyz`） |
| `Predictions.worst(count, *, by="force_rmse")` | 取多少个构型，以及按 `table()` 的哪一列排序：`energy_error`（按其大小）、`force_rmse`、`force_max_error` 或 `virial_rmse` |

## 结果 { #results }

一个 `Predictions`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `atoms` | (F,) int64 | | 每个构型的原子数 |
| `energy` | (F, 2) float64 | eV/atom | 每个构型的标签和预测值；无标签的构型为 NaN |
| `forces` | (A, 2, 3) float64 | eV/Å | 全部构型依次排列的每个原子上力的标签和预测值 |
| `virial` | (F, 2, 3, 3) float64 | eV/atom | 每个构型维里的标签和预测值，任一缺失时为 NaN，例如模型不计算维里时 |
| `frame_of_atom` | (A,) int64 | | `forces` 中每个原子所属的构型 |

`rmse()` 给出对有标签构型的均方根误差：`energy` 单位为 eV/atom，`forces` 对各力分量计算、单位为 eV/Å，`virial` 对其六个独立分量计算（与 MIRAP 的训练和 GPUMD 相同）、单位为 eV/atom。预测值不是有限数时误差为无穷大，`worst` 把相应的构型排在最前。`table()` 给出一个 [polars](https://pola.rs) DataFrame，每个构型一行：`frame`、`atoms`、`energy`（每原子的标签值）、`energy_error`、`force_rmse`、`force_max_error`（分量的最大误差）和 `virial_rmse`。两个势函数的能量，或参考能量不同的 DFT 程序的能量，对每种元素的每个原子相差一个常数；可用来比较它们的是力的误差和能量误差的离散程度。

## 错误 { #errors }

当没有构型时，`predict` 抛出 `InvalidParameter`（模型无法计算某些构型时，抛出的则是模型自身的异常）；`read_gpumd` 对无法读取的文件、列数不符的文件，以及内容与 XYZ 文件的构型不对应的文件，也抛出该异常；当指定了其他列名时，`worst` 抛出该异常。

## 另见 { #see-also }

- [不确定度与新颖度](uncertainty.md)：模型见得不够多的地方。
- [检查构型](checks.md)：训练前看起来有问题的构型。
- [挑选构型](selection.md)。

<!-- translated from 2479e40583da -->
