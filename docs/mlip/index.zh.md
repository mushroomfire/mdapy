---
hide:
  - toc
---

# 机器学习势

这一部分构建机器学习原子间势的训练集，并评估在其上训练的模型。MDAPY 生成结构，用它的 [DFT](../dft/index.md) 或 VASP 标注，挑选值得保留的结构，并将模型与标签对比。它还按照 [mirap](https://github.com/mushroomfire/mirap) 的训练方案在 NVIDIA GPU 上[训练](training.md)模型，模型由 [MIRAP](../simulation/potentials/mirap.md) 计算器（MDAPY 主要的机器学习势）读取。

**从这里开始：**[从 DFT 得到势函数](../examples/dft-potential.md)针对铝走完下面的整个循环，[主动学习](active-learning.md)则自动运行该循环，也可以在集群上运行。要使用现成的模型（例如 89 种元素的通用模型），请看 [MIRAP](../simulation/potentials/mirap.md)。

<div class="grid cards overview" markdown>

-   [![扰动结构中原子位移的三种方式](images/perturbation.png)](#making-structures)

    **[生成结构](#making-structures)**

    原子受扰动并施加应变的晶体，或无需模型生成的晶胞。

-   [![一个数据集中每个构型的合力，其中一个构型远高于其他构型](images/checks.png)](#labelling-and-checking)

    **[标注与检查](#labelling-and-checking)**

    来自 DFT 的能量和力，以及会损害模型的构型。

-   [![描述符分布图上的候选构型，被选中的构型远离训练集](images/selection.png)](#choosing-frames)

    **[挑选构型](#choosing-frames)**

    对训练集贡献最大的构型。

-   [![模型委员会的离散度随构型到训练集距离的变化](images/uncertainty.png)](#measuring-a-model)

    **[评估模型](#measuring-a-model)**

    相对标签的误差、无标签时的不确定度，以及晶体的性质。

</div>

## 训练集的循环 { #the-loop-of-a-training-set }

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

循环的每一轮加入上一个模型了解最少的构型，直到它在新构型上的误差和在训练集上的一样小。

<div class="features" markdown>

- **[主动学习](active-learning.md)** 自动运行这个循环以改进 MIRAP 势函数，在本机运行或作为集群作业。`ActiveLearning`、`Slurm`

</div>

## 生成结构 { #making-structures }

<div class="features" markdown>

- **[扰动结构](perturbation.md)** 结构的副本，原子位移和盒子应变是随机的。`perturb`
- **[生成的结构](generation.md)** 形状、大小和成分随机的小晶胞，无需模型。`generate_structures`
- **[运行分子动力学](../simulation/running.md)** 见模拟部分：在各种温度和载荷下的构型。`MolecularDynamics`

</div>

## 标注与检查 { #labelling-and-checking }

<div class="features" markdown>

- **[DFT 计算器](../dft/dft.md)** 见 DFT 部分：用平面波得到能量、力和维里。`DFT`
- **[VASP 计算器](../simulation/potentials/vasp.md)** 见模拟部分：从 MDAPY 运行 VASP，一次一个构型。`VASP`
- **[由 VASP 得到训练集](vasp.md)** 已完成计算的离子步，取自它们的 OUTCAR 文件。`read_trajectory`
- **[检查构型](checks.md)** 重叠的原子、合力不为零、缺失的标签。`check_frames`

</div>

## 挑选构型 { #choosing-frames }

<div class="features" markdown>

- **[SOAP 描述符](soap.md)** 用向量表示每个原子的周围环境，适用于任意结构；[MIRAP](../simulation/potentials/mirap.md) 模型也能给出描述符。`SOAP`
- **[描述符空间的覆盖度](coverage.md)** 一个数据集覆盖多少，新构型增加了什么。`entropy`、`information_gain`、`QUESTS`
- **[最远点采样](selection.md)** 与已选构型差别最大的帧，以及全部构型的分布图。`farthest_point_sampling`、`principal_components`

</div>

## 训练模型 { #training-a-model }

<div class="features" markdown>

- **[训练模型](training.md)** 在一块 NVIDIA GPU 上由带能量、力和维里的构型训练 MIRAP 势函数。`train_mirap`

</div>

## 评估模型 { #measuring-a-model }

<div class="features" markdown>

- **[模型误差](errors.md)** 逐个构型相对标签的误差；也支持 GPUMD 的输出。`predict`、`read_gpumd`
- **[不确定度与新颖度](uncertainty.md)** 无需标签即可找出模型没把握的构型。`committee`、`novelty`
- **[验证](validation.md)** 相对参考值检验物相、弹性常数、缺陷和声子，各有容差，也可加入自定义检查。`Validation`、`checks`

</div>

## 输出结果 { #what-comes-out }

训练集是带能量、力和维里的 `System` 构型列表，`train_mirap` 原样接收。写成扩展 XYZ 文件后，它就是 mirap、GPUMD 和大多数其他程序的格式。[用生成结构构建铝的训练集](../examples/aluminium-training.md)比较了几种生成方法。

训练好的 MIRAP 模型由 [MIRAP 计算器](../simulation/potentials/mirap.md)读取，像任何势函数一样在 CPU 或 GPU 上运行[分子动力学](../simulation/index.md)和计算[性质](../properties/index.md)。在没有 DFT 可用时，通用 MIRAP 模型也可以标注结构。其他程序也能训练模型，例如 [torchnep](https://github.com/mushroomfire/torchnep) 或 [GPUMD](https://gpumd.org) 的 `nep`，它们的模型由 [NEP 计算器](../simulation/potentials/nep.md)读取；另一些模型则通过它们的 [ASE 计算器](../simulation/potentials/ase-calculators.md)接入。

<!-- translated from 2c0e3d76b75b -->
