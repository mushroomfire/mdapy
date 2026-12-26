---
hide:
  - toc
---

# 机器学习势

机器学习原子间势（MLIP）从量子力学计算中学习能量和力。它比量子力学计算快得多，通常又比经典势函数更接近量子力学的结果。MDAPY 主要使用的机器学习势是 [MIRAP](../simulation/potentials/mirap.md)。这一部分介绍怎样得到模型，怎样准备供它学习的数据，以及怎样判断它有多可信。

**从这里开始：** 如果现成的模型已经包含你要的元素，就按 [MIRAP](../simulation/potentials/mirap.md) 一页的说明下载，在你的材料上试一试。想训练自己的模型，请看[从 DFT 得到势函数](../examples/dft-potential.md)，它以铝为例走完全部步骤。

<div class="grid cards overview" markdown>

-   [![训练集和验证集的力误差随 epoch 的变化](images/training.png)](#training-a-model)

    **[得到模型的三种途径](#training-a-model)**

    直接用现成的模型，在现成的模型上微调，或者从头训练。

-   [![三种方式扰动的结构中原子的位移](images/perturbation.png)](#making-structures)

    **[生成结构](#making-structures)**

    扰动晶体并施加应变，或者不用任何模型生成小晶胞。

-   [![一个数据集中每个构型的合力，其中一个构型远高于其他构型](images/checks.png)](#labelling-and-checking)

    **[标注与检查](#labelling-and-checking)**

    用 DFT 计算能量和力，找出会损害模型的构型。

-   [![描述符分布图上的候选构型，选中的构型远离训练集](images/selection.png)](#choosing-frames)

    **[挑选构型](#choosing-frames)**

    挑出对训练集补充最多的构型，或者让模型一轮一轮地自己找。

-   [![模型委员会的离散度随构型到训练集距离的变化](images/uncertainty.png)](#measuring-a-model)

    **[评估模型](#measuring-a-model)**

    计算模型的误差，找出它没有把握的地方，检验晶体的性质。

</div>

## 得到模型的三种途径 { #training-a-model }

<div class="features" markdown>

- **[使用现成的模型](../simulation/potentials/mirap.md)** 通用 MIRAP 模型覆盖 89 种元素，有五种大小，不需要数据，也不需要训练。`MIRAP`
- **[微调已有的模型](training.md#starting-from-another-model)** 用自己的构型接着训练一个模型。适合构型很少，或者通用模型对你的材料不够准确的情况。`train_mirap(..., start=...)`
- **[从头训练](training.md)** 只用自己的构型训练 MIRAP 模型，需要一块 NVIDIA 或 AMD 的 [GPU](../getting-started/installation.md#on-a-gpu)。`train_mirap`

</div>

## 训练集的循环 { #the-loop-of-a-training-set }

后两种途径都需要训练集，也就是一批结构和它们的能量、力。训练集通常在这样的循环中逐步扩大：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 220}}}%%
flowchart LR
    Make["<b>生成并检查</b><br/>perturb<br/>generate_structures<br/>check_frames"]
    Label["<b>标注</b><br/>DFT · VASP<br/>通用 MIRAP 模型"]
    Choose["<b>挑选</b><br/>SOAP · entropy<br/>farthest_point_sampling"]
    Train["<b>训练</b><br/>train_mirap<br/>mirap"]
    Measure["<b>评估并使用</b><br/>predict<br/>分子动力学"]
    Find["<b>找出它<br/>不了解的部分</b><br/>committee · novelty"]
    Make --> Label --> Choose --> Train --> Measure --> Find
    Find -- "新的待标注结构" --> Label
```

每一轮都加入上一个模型了解最少的构型。如果模型在新构型上的误差已经和训练集上的一样小，而且满足你的需要，就可以停止。下面三节介绍每一步用到的工具。[主动学习](active-learning.md)可以替你运行整个循环。

## 生成结构 { #making-structures }

<div class="features" markdown>

- **[扰动结构](perturbation.md)** 复制一个结构，给原子加上随机位移，给盒子加上随机应变。`perturb`
- **[生成的结构](generation.md)** 形状、大小和成分都随机的小晶胞，不需要模型。`generate_structures`
- **[运行分子动力学](../simulation/running.md)** 见模拟部分：不同温度下和载荷下的构型。`MolecularDynamics`

</div>

## 标注与检查 { #labelling-and-checking }

构型的能量、力和维里称为它的标签。

<div class="features" markdown>

- **[DFT 计算器](../dft/dft.md)** 见 DFT 部分：用 MDAPY 的平面波 DFT 计算标签。`DFT`
- **[VASP 计算器](../simulation/potentials/vasp.md)** 见模拟部分：从 MDAPY 运行 VASP，一次计算一个构型。`VASP`
- **[由 VASP 得到训练集](vasp.md)** 从已完成的 VASP 计算的 OUTCAR 文件中收集离子步。`read_trajectory`
- **[检查构型](checks.md)** 找出重叠的原子、合力不为零的构型和缺失的标签。`check_frames`

</div>

## 挑选构型 { #choosing-frames }

<div class="features" markdown>

- **[SOAP 描述符](soap.md)** 用一个向量描述每个原子周围的环境，适用于任何结构。`SOAP`
- **[描述符空间的覆盖度](coverage.md)** 衡量一个数据集覆盖了多少，新构型又补充了多少。`entropy`、`information_gain`、`QUESTS`
- **[最远点采样](selection.md)** 挑出与已有构型差别最大的构型，并画出全部构型的分布图。`farthest_point_sampling`、`principal_components`
- **[主动学习](active-learning.md)** 让模型运行分子动力学，标注其中的一些构型，再重新训练，可以在一台计算机上运行，也可以作为集群作业运行。`ActiveLearning`、`Slurm`

</div>

## 评估模型 { #measuring-a-model }

<div class="features" markdown>

- **[模型误差](errors.md)** 逐个构型比较模型与标签，也可以读取 GPUMD 的输出文件。`predict`、`read_gpumd`
- **[不确定度与新颖度](uncertainty.md)** 不需要标签，就能找出模型没有把握的构型。`committee`、`novelty`、`ActiveSet`
- **[验证](validation.md)** 把物相、弹性常数、缺陷和声子与参考值比较，每一项都有容差，也可以加入自己的检查项。`Validation`、`checks`

</div>

## 文件与其他程序 { #what-comes-out }

**训练集**是由 `System` 组成的列表，每个构型带有能量、力和维里，可以直接传给 `train_mirap`。写成扩展 XYZ 文件后，mirap、GPUMD 和大多数其他程序也能读取。[用生成结构构建铝的训练集](../examples/aluminium-training.md)比较了几种准备训练集的方法。

**MIRAP 模型**的用法与其他势函数相同，可以在 CPU 或 GPU 上做[模拟](../simulation/index.md)，也可以计算[性质](../properties/index.md)。手头没有 DFT 时，还可以用通用模型计算标签。

**其他程序**也能为 MDAPY 训练模型。[NEP 计算器](../simulation/potentials/nep.md)可以读取 [torchnep](https://github.com/mushroomfire/torchnep) 和 [GPUMD](https://gpumd.org) 的程序 `nep` 训练的模型。许多其他模型可以通过各自的 [ASE 计算器](../simulation/potentials/ase-calculators.md)使用。

<!-- translated from d72163ad6cac -->
