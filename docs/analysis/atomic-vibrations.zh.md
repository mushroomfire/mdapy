# 原子振动

`AtomicVibrations` 给出每个原子在一段运行中偏离自身平均位置的均方位移，这段运行中原子应停留在原处。在晶体中它给出 Debye–Waller 因子；在低温玻璃中，它显示哪些原子束缚得松、哪些束缚得牢，也就是受载时重排最可能先从哪里开始。对于四处游走的原子，用[均方位移](msd.md)；要得到振动的频谱，用[速度自相关](velocity-autocorrelation.md)。

这里的势函数 [`EAM.zhou`](../simulation/potentials/eam.md#potentials-of-zhou-johnson-and-wadley) 并未针对这种合金拟合，只是用来演示这些函数的用法。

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

## 与剪切下的首次重排相对照 { #beside-the-first-rearrangement-under-shear }

为了把振动与玻璃失稳的位置相对照，对玻璃以小步剪切，每步之后都做能量最小化，如同在 0 K 下不慌不忙地进行（非热准静态剪切），直到原子发生重排。[原子应变](atomic-strain.md)中的非仿射位移 $D^2_\text{min}$ 显示重排发生在哪里：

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

![玻璃的振动及其首次重排](images/atomic-vibrations.png)

*在首次重排处剖开的玻璃，沿 z 方向观察。左：加载之前 10 K 下的振动，从暗（小）到亮（大）。右：剪切下首次重排的 $D^2_\text{min}$。两图均为对数标度。*

**效果如何。** 另取 40 个 2000 原子的 Cu<sub>64</sub>Zr<sub>36</sub> 玻璃，用同一势函数，每个沿六个方向以 0.0005 的步长剪切，把首次重排（首个有原子的 $D^2_\text{min}$ > 0.5 Å² 的步）中移动最大的原子在全部原子中排位：C 为指标值比它小的原子比例减去比它大的原子比例，随机时为 0，该原子指标最大时为 1。下表是每种冷却速率 20 个玻璃的平均值及标准误差，每个玻璃的值取其各方向的平均：

| | C，冷却速率 500 K/ps | C，20 K/ps | 位于前十分之一，500 K/ps | 20 K/ps |
|---|---|---|---|---|
| 10 K 下的振动 | 0.85 ± 0.03 | 0.87 ± 0.02 | 76 ± 5 % | 80 ± 4 % |
| Voronoi 体积 | −0.28 ± 0.05 | −0.14 ± 0.05 | 3 ± 2 % | 2 ± 1 % |
| 体积减去同元素的平均值 | 0.00 ± 0.05 | 0.10 ± 0.07 | 8 ± 4 % | 18 ± 5 % |
| 仅元素种类 | 0.28 ± 0.03 | 0.22 ± 0.04 | | |

可见，振动能给出很多体积和元素种类给不出的信息，但不能说明松散束缚的原子中哪一个最先移动：那还取决于加载方向。这些数字只适用于该模型中的首次重排，不适用于之后的重排。在只有原子交换蒙特卡洛才能制备出的极稳定玻璃中，基于振动的指标表现较差，而残余塑性强度，即要使某原子周围区域屈服还需施加的应力，仍然有效（[Richard et al. (2020)](../reference/references.md#richard2020)，针对二维模型）；MDAPY 不计算它。

!!! warning "从稳定的极小值出发"
    快速冷却的玻璃只做一次能量最小化，可能停在一个稍受推动就发生重排的位置。这样，应变的第一步只是完成弛豫：20 个以 500 K/ps 冷却的 2000 原子玻璃中，有 7 个在六个方向上都在应变 0.0005 处发生重排。对 10 K 运行的最后一帧也做最小化：如果有原子移到了别处，就从新的极小值继续，并重新测量其振动。表中的玻璃最多需要 4 次这样的运行。若不这样做，每种冷却速率另取 20 个玻璃，500 K/ps 时 C 为 0.67 ± 0.07，20 K/ps 时为 0.79 ± 0.05。

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `unwrap` | bool | `True` | | 跨越周期边界追踪原子；否则直接使用给定位置（已展开） |

`compute(frames)` 接收一段运行的各帧：列表、[`Trajectory`](../structures/trajectory.md)，或运行过程中由 [`iterate`](../simulation/records.md) 给出的帧。它们只读取一遍，一个也不保留。原子按 id 匹配，并像[均方位移](msd.md#parameters)中那样跨边界追踪。

**如何运行。** 盒子必须固定：用 `nve` 或 `nvt`，不用 `npt`。对于玻璃：

- **先做能量最小化**，然后保持 1 到 10 K 的温度。运行中原子若跳到别处，这一跳会被算作振动，掩盖其余信息。在 50 K 下，表中 500 K/ps 冷却的 20 个玻璃全部发生了原子跳跃，20 K/ps 冷却的 20 个中有 13 个发生了跳跃。
- **使用 `langevin` 恒温器。** 在这么低的温度下，各振动之间几乎不交换能量，而随机力使每个振动都分到应有的一份。
- **测量 20 ps 或更长。** 较短的运行会漏掉慢振动，而它们幅度最大。
- **在相同的温度下比较玻璃**，势函数和运行长度也要相同。在简谐极限下，振幅与温度成正比。

## 结果 { #results }

返回 `AtomicVibrationsResult`，原子按第一帧的顺序排列：

| 属性 | 类型 | 含义 |
|---|---|---|
| `amplitude` | (N,) float64 | 每个原子相对其平均位置的均方位移（Å²），三个轴合计；对应的列为 `vibration` |
| `tensor` | (N, 3, 3) float64 | 沿每对坐标轴的位移乘积平均值（Å²）；`amplitude` 是它的迹 |
| `mean_positions` | (N, 3) float64 | 每个原子的平均位置（Å）；可能位于盒子之外 |
| `num_frames` | int32 | 帧数 |

晶体学中的各向同性 Debye–Waller 因子为 $B = 8 \pi^2 \langle u^2 \rangle / 3$，即 `8 * np.pi**2 / 3 * result.amplitude`，单位 Å²。

## 错误 { #errors }

当帧数少于两帧、某帧的盒子与第一帧不同、某帧没有原子，或各帧的原子或 id 不一致时，`compute` 抛出 `InvalidParameter`。

## 定义 { #definition }

记 $\mathbf r_i(t)$ 为展开后的位置，$\mathbf c(t)$ 为质心自第一帧以来的位移，则位移为 $\mathbf u_i(t) = \mathbf r_i(t) - \mathbf c(t) - \langle \mathbf r_i - \mathbf c \rangle$，且

$$
U_i^{ab} = \langle u_i^a u_i^b \rangle , \qquad
\langle u_i^2 \rangle = U_i^{xx} + U_i^{yy} + U_i^{zz} ,
$$

$\langle \cdot \rangle$ 表示对各帧取平均。这里的中心是质心，质量取自 `mass` 列，否则取元素的质量，再否则取相等质量：动量相对质心守恒，声子也不包含它的运动。

在经典原子的简谐固体中，每个模式具有相同的能量 $k_B T$，因此

$$
\langle u_i^2 \rangle = \frac{k_B T}{m_i} \sum_k
\frac{\lvert \mathbf e_{k,i} \rvert^2}{\omega_k^2} ,
$$

求和遍及动力学矩阵中频率 $\omega_k > 0$、本征矢量为 $\mathbf e_k$ 的模式。质量相等时，这个求和就是 [Tong and Xu (2014)](../reference/references.md#tong2014) 的序参量，后来称为 vibrality。对于小体系，[`Phonons.thermal_displacements`](../properties/phonons.md) 不需运行即可给出它，且包含经典原子运行所没有的量子力学零点运动：在远高于各频率对应温度时，两者一致。

!!! quote "请引用"
    以振动度量软度请引用 [Tong and Xu (2014)](../reference/references.md#tong2014)；指标之间的比较请引用 [Richard et al. (2020)](../reference/references.md#richard2020)。

## 另见 { #see-also }

- [原子应变](atomic-strain.md)：每个原子的非仿射位移。
- [团簇连接](voronoi-connections.md)：玻璃中的二十面体。

<!-- translated from cf573a6d2bec -->
