# 原子振动

固体中的原子在各自的平均位置附近振动，有的振动大，有的振动小。这个分析计算每个原子偏离自身平均位置的均方位移，所用的模拟中原子应停留在原处。在晶体中，由它得到 Debye–Waller 因子。在低温玻璃中，它显示哪些原子束缚得松，也就是玻璃受载时哪里可能最先重排。

在 MDAPY 中它是 `AtomicVibrations` 类。如果原子会扩散，请改用[均方位移](msd.md)。要得到振动的频谱，请使用[速度自相关](velocity-autocorrelation.md)。

下面的例子制备一小块玻璃，使它保持在 10 K，再测量振动。所用的势函数 [`EAM.zhou`](../simulation/potentials/eam.md#potentials-of-zhou-johnson-and-wadley) 不是针对这种合金拟合的，只用来演示这些函数的用法。

```python
import numpy as np
from mdapy.analysis import AtomicVibrations
from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics, minimize

# 一小块 Cu64Zr36 玻璃，在 12 ps 内从 2000 K 冷却到 300 K，再弛豫
potential = EAM.zhou(["Cu", "Zr"])
alloy = build_crystal("bcc", 3.2, repeat=(7, 7, 7))
alloy = random_alloy(alloy, {"Cu": 0.64, "Zr": 0.36}, seed=2)
with MolecularDynamics(alloy, potential, timestep=0.004) as md:
    md.velocities(2000, seed=1)
    md.run(1000, ensemble="npt", temperature=2000, pressure=0.0)
    md.run(3000, ensemble="npt", temperature=(2000, 300), pressure=0.0)
    glass = md.system
glass = minimize(glass, potential, cell="isotropic", max_force=1e-3, max_steps=10_000).system

# 在固定盒子中，先用 5 ps 在 10 K 稳定下来，再测量 20 ps
cold = dict(ensemble="nvt", temperature=10, seed=1)
cold.update(thermostat="langevin", thermostat_damping=1.0)
with MolecularDynamics(glass, potential, timestep=0.004) as md:
    md.velocities(20, seed=1)
    md.run(1250, **cold)
    frames = md.iterate(5000, save_every=10, **cold)
    result = AtomicVibrations().compute(frames)  # 帧一产生就读取

result.amplitude  # Å²，每个原子的值
result.tensor  # Å²，(N, 3, 3)，沿各轴的分量
glass = glass.with_columns(result)  # 列 'vibration'
```

## 与剪切下的首次重排比较 { #beside-the-first-rearrangement-under-shear }

束缚得松的原子是否标出了玻璃最先失稳的地方？为了回答这个问题，下面的例子以小步剪切玻璃，每一步之后都做能量最小化，直到有原子重排。这就是非热准静态剪切，相当于在 0 K 下非常缓慢地加载。[原子应变](atomic-strain.md)中的非仿射位移 $D^2_\text{min}$ 显示重排发生在哪里：

```python
from mdapy.analysis import AtomicStrain
from mdapy.transform import affine

step = np.eye(3)
step[0, 1] = -1e-3  # x 随 y 移动
sheared, strain = glass, 0.0
while strain < 0.1:
    after = minimize(affine(sheared, step), potential, max_force=1e-3, max_steps=10_000).system
    d2min = AtomicStrain(sheared, 4.0, d2min=True).compute(after).d2min
    sheared, strain = after, strain + 1e-3
    if d2min.max() > 0.5:  # Å²；没有重排的一步约为 0.01
        break

first = int(np.argmax(d2min))
strain  # 首次重排发生处的应变
# 振动幅度小于首个移动原子的原子所占比例
np.mean(result.amplitude < result.amplitude[first])
```

```python
from mdapy.visualization import render, write_png

# 移动盒子使重排处位于中央，并在该处剖开
middle = glass.box.matrix.sum(axis=0) / 2 + glass.box.origin
x = glass.box.wrap(glass["positions"] - glass["positions"][first] + middle)[0]
view = dict(atoms=x[:, 2] < middle[2] + 0.5, view=(0, 0, -1), box=False)
view.update(width=500, height=500, colormap="magma", radius=1.3)
write_png(
    "images/atomic-vibrations.png",
    np.hstack(
        [
            render(glass.with_columns(positions=x), color=np.log(value), **view)
            for value in (result.amplitude, d2min)
        ]
    ),
)
```

![玻璃的振动和它的首次重排](images/atomic-vibrations.png)

*在首次重排处切开的玻璃，沿 z 方向观察。左：加载之前 10 K 下的振动，从小（暗）到大（亮）。右：剪切下首次重排的 $D^2_\text{min}$。两图的颜色都使用对数标度。*

**效果如何。** 我们用另外 40 块 Cu<sub>64</sub>Zr<sub>36</sub> 玻璃检验了这种预测，每块 2000 个原子，势函数相同。每块玻璃沿六个方向剪切，步长为 0.0005。首次重排是指第一个有原子的 $D^2_\text{min}$ > 0.5 Å² 的步。对其中移动最大的原子，按每一个量求它在所有原子中的排名。表中的 C 是值比它小的原子所占的比例，减去值比它大的原子所占的比例。随机选择时 C 为 0，这个原子的值最大时 C 为 1。“位于前十分之一”是指这个原子有多少次属于值最大的那十分之一原子。每个数是同一冷却速率的 20 块玻璃的平均值，并附标准误差；每块玻璃的值先对各方向取平均：

| | C，以 500 K/ps 冷却 | C，以 20 K/ps 冷却 | 位于前十分之一，以 500 K/ps 冷却 | 位于前十分之一，以 20 K/ps 冷却 |
|---|---|---|---|---|
| 10 K 下的振动 | 0.85 ± 0.03 | 0.87 ± 0.02 | 76 ± 5 % | 80 ± 4 % |
| Voronoi 体积 | −0.28 ± 0.05 | −0.14 ± 0.05 | 3 ± 2 % | 2 ± 1 % |
| 体积减去同种元素的平均值 | 0.00 ± 0.05 | 0.10 ± 0.07 | 8 ± 4 % | 18 ± 5 % |
| 只看元素 | 0.28 ± 0.03 | 0.22 ± 0.04 | | |

可见，振动能预测很多体积和元素预测不了的情况。但它不能说明，在束缚得松的原子中哪一个最先移动，因为这还取决于加载的方向。这些数字只适用于这个模型中的首次重排，不适用于以后的重排。

有些非常稳定的玻璃只有用交换蒙特卡洛才能制备。在这些玻璃中，基于振动的指标效果较差，而残余塑性强度仍然有用。它是使一个原子周围的区域屈服还需要增加的应力（[Richard et al. (2020)](../reference/references.md#richard2020)，针对二维模型）。MDAPY 不计算它。

!!! warning "从稳定的极小值出发"
    快速冷却的玻璃只做一次能量最小化时，可能停在一个很浅的极小值，加上极小的载荷就会离开它。这样，应变的第一步只是完成弛豫。在以 500 K/ps 冷却的 20 块 2000 个原子的玻璃中，有 7 块出现这种情况，它们在六个方向上都在应变 0.0005 处就发生重排。为避免这种情况，请对 10 K 模拟的最后一帧也做能量最小化。如果有原子移到了别处，就从新的极小值继续，并重新测量它的振动。表中的玻璃最多需要 4 次这样的模拟。不这样做时，每种冷却速率另取的 20 块玻璃，C 在 500 K/ps 时为 0.67 ± 0.07，在 20 K/ps 时为 0.79 ± 0.05。

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `unwrap` | bool | `True` | | `True`：跨过周期边界跟踪原子；`False`：直接使用给出的位置，它们应当已经展开 |

`compute(frames)` 接受一次模拟的各帧：列表、[`Trajectory`](../structures/trajectory.md)，或正在进行的模拟的 [`iterate`](../simulation/records.md)。它把各帧读一遍，不在内存中保留。原子的对应和展开与[均方位移](msd.md#parameters)相同。

盒子不能变化，所以请使用 `nve` 或 `nvt` 系综，不要使用 `npt`。对于玻璃：

- **先做能量最小化**，再把温度保持在 1 到 10 K。如果模拟中有原子跳到别处，这次跳跃会算作振动，掩盖其他信息。在 50 K 下，表中以 500 K/ps 冷却的 20 块玻璃全都有原子跳跃，以 20 K/ps 冷却的 20 块中有 13 块。
- **使用 `langevin` 恒温器。** 温度这样低时，各个振动几乎不交换能量。这种恒温器的随机力使每个振动都达到设定的温度。
- **测量 20 ps 或更长时间。** 更短的模拟会漏掉慢的振动，而它们的振幅最大。
- **在相同的温度下比较玻璃**，势函数和模拟长度也要相同。在简谐极限下，均方位移与温度成正比。

## 结果 { #results }

`compute` 返回 `AtomicVibrationsResult`，原子按第一帧的顺序排列：

| 属性 | 类型 | 含义 |
|---|---|---|
| `amplitude` | (N,) float64 | 每个原子偏离其平均位置的均方位移（Å²），是三个轴之和；写入 `vibration` 列 |
| `tensor` | (N, 3, 3) float64 | 沿每两个轴的位移之积的平均值（Å²）；它的迹是 `amplitude` |
| `mean_positions` | (N, 3) float64 | 每个原子的平均位置（Å），可能在盒子外面 |
| `num_frames` | int32 | 帧数 |

晶体学中各向同性的 Debye–Waller 因子是 $B = 8 \pi^2 \langle u^2 \rangle / 3$，单位为 Å²，即 `8 * np.pi**2 / 3 * result.amplitude`。

## 错误 { #errors }

遇到下面的情况，`compute` 会抛出 `InvalidParameter`：

- 少于两帧；
- 某一帧没有原子；
- 某一帧的盒子与第一帧不同；
- 各帧的原子或它们的 id 不同。

## 定义 { #definition }

设 $\mathbf r_i(t)$ 是展开后的位置，$\mathbf c(t)$ 是质心自第一帧以来的位移。各原子的位移为 $\mathbf u_i(t) = \mathbf r_i(t) - \mathbf c(t) - \langle \mathbf r_i - \mathbf c \rangle$，并且

$$
U_i^{ab} = \langle u_i^a u_i^b \rangle , \qquad
\langle u_i^2 \rangle = U_i^{xx} + U_i^{yy} + U_i^{zz} ,
$$

其中 $\langle \cdot \rangle$ 是对各帧的平均。减去质心的运动，是因为它不是振动，[声子](../properties/phonons.md)也不包括它。质量取自 `mass` 列，没有这一列时由元素得到。如果两者都没有，所有质量相等。

在经典原子组成的简谐固体中，每个模式的能量都是 $k_B T$，因此

$$
\langle u_i^2 \rangle = \frac{k_B T}{m_i} \sum_k
\frac{\lvert \mathbf e_{k,i} \rvert^2}{\omega_k^2} ,
$$

其中求和遍及频率 $\omega_k > 0$ 的模式，$\mathbf e_k$ 是动力学矩阵的本征矢量。质量都相等时，这个求和就是 [Tong and Xu (2014)](../reference/references.md#tong2014) 的序参量，后来称为 vibrality。

对于小体系，[`Phonons.thermal_displacements`](../properties/phonons.md) 不需要模拟就能计算它，并且包括量子力学的零点运动，而经典原子的模拟中没有零点运动。温度远高于各频率对应的温度时，两者一致。

!!! quote "请引用"
    用振动衡量软的程度，引用 [Tong and Xu (2014)](../reference/references.md#tong2014)；各种指标的比较，引用 [Richard et al. (2020)](../reference/references.md#richard2020)。

## 另见 { #see-also }

- [原子应变](atomic-strain.md)计算每个原子的非仿射位移。
- [团簇连接](voronoi-connections.md)找出玻璃中的二十面体。

<!-- translated from 4fcf14c94ee7 -->
