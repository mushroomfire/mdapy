# 蒙特卡洛

蒙特卡洛（MC）方法不跟踪原子的运动，而是用随机的尝试步改变体系。有些变化在分子动力学（MD）里等不到，例如合金通过扩散达到有序，或者越过很高的势垒，这时就该用 MC。

| 问题 | 函数 | 页面 |
|---|---|---|
| 在某一温度下，合金中哪些元素彼此相邻？ | `swap_monte_carlo` | [蒙特卡洛交换原子](swap-monte-carlo.md) |
| 只有近邻可以互换位置时，层状结构怎样混合？ | `swap_monte_carlo`，加 `max_distance` | [只交换近邻](swap-monte-carlo.md#swaps-of-neighbors) |
| 原子运动的同时，元素怎样排布？ | `SwapAtoms` | [在分子动力学中交换](swap-monte-carlo.md#swaps-in-molecular-dynamics) |
| 在给定的化学势下，一种元素能溶解多少另一种元素？ | `semi_grand_monte_carlo`、`ChangeElements` | [蒙特卡洛改变元素](semi-grand-monte-carlo.md) |
| 在各个温度下，两相平衡时的成分是多少？ | `alloy_free_energy`、`follow_phase_boundary` | [合金的相界](../properties/alloy-phase-boundaries.md) |
| 在给定的气体压强下，金属能溶解多少原子，表面能吸附多少原子？ | `grand_canonical_monte_carlo`、`ExchangeAtoms` | [巨正则蒙特卡洛](grand-canonical-monte-carlo.md) |
| 混溶隙内的化学势是多少？ | 同上，加 `fractions` | [固定原子分数](semi-grand-monte-carlo.md#holding-the-fraction) |
| 磁体在什么温度下失去磁有序？ | `spin_monte_carlo` | [自旋蒙特卡洛](spin-monte-carlo.md) |
| 某一温度下磁体的各向异性有多大？ | 同上，加 `direction` | [某一温度下的各向异性](spin-monte-carlo.md#anisotropy-at-a-temperature) |
| 结构在某个温度下怎样弛豫和混合，不关心中间的过程？ | `force_bias_monte_carlo` | [力偏置蒙特卡洛](force-bias.md) |
| 薄膜在前后两个原子到达之间怎样弛豫？ | `ForceBias` | [在分子动力学的步与步之间](force-bias.md#between-the-steps-of-molecular-dynamics) |
| 会发生哪些很少见的跳跃，要过多久？ | `find_events`、`kinetic_monte_carlo` | [动力学蒙特卡洛](kinetic-monte-carlo.md) |
| 合金怎样随时间有序化，析出相怎样随时间长大？ | `fit_vacancy_jumps`、`vacancy_monte_carlo` | [空位的动力学蒙特卡洛](vacancy-monte-carlo.md) |
| 几秒到几小时之后，级联碰撞留下哪些缺陷，分别在哪里？ | `object_monte_carlo` | [对象动力学蒙特卡洛](object-monte-carlo.md) |
| 小体系的各个状态之间隔着势垒时，它的性质如何？ | `ParallelTempering`、`temperature_ladder` | [副本交换（并行回火）](parallel-tempering.md) |

`swap_monte_carlo`、`semi_grand_monte_carlo`、`grand_canonical_monte_carlo`、`spin_monte_carlo`、`force_bias_monte_carlo`、`find_events`、`kinetic_monte_carlo`、`fit_vacancy_jumps`、`vacancy_monte_carlo` 和 `object_monte_carlo` 位于 `mdapy.simulation.monte_carlo`。`SwapAtoms`、`ChangeElements`、`ExchangeAtoms` 和 `ForceBias` 是分子动力学的[控制项](controls.md)，位于 `mdapy.simulation.controls`，`ParallelTempering` 和 `temperature_ladder` 位于 `mdapy.simulation`。

这些方法中只有三种动力学蒙特卡洛能算出时间，因为它们按速率抽取每个事件。交换原子（包括只交换近邻）、改变元素、原子的出现和消失、转动磁矩，以及力偏置蒙特卡洛的移动都能达到平衡，但达到平衡的过程并不代表真实的时间演化。副本交换中各个副本的温度不断改变，所以它们的轨迹也不是体系在某一温度下的运动。

<!-- translated from facb53bb915c -->
