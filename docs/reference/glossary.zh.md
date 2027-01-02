# 术语表

这些是 MDAPY 使用的名称。每个模块都沿用它们，因此一个概念在各处只有一个名称。各节按本文档的各部分划分；页面顶部的搜索可以查到任何名称。

## 结构 { #structures }

| 名称 | 含义 |
|---|---|
| `System` | 一个原子构型：一个 `Box`、一张逐原子性质表和全局信息。不可变：各种操作返回新的 `System`。 |
| `Box` | 模拟盒子：三个晶格矢量、一个原点和周期性标志。 |
| `box.matrix` | (3, 3) 数组，各行是晶格矢量 **a**、**b**、**c**。 |
| `box.pbc` | (3,) bool 数组，盒子在某方向为周期时取 `True`。 |
| `Trajectory` | 一系列帧，惰性读取。 |
| 帧（frame） | `Trajectory` 中的一个 `System`。 |
| `table` | `System` 的逐原子表，一个每个原子一行的 polars DataFrame。 |
| `system["name"]` | 某一列、某一分量或基于各列的表达式的值，每个原子一个，为只读的 NumPy 数组。 |
| 条件（condition） | 基于体系各列的 Python 表达式，`System.filter` 按它保留原子，例如 `"positions.z > 10 and element == 'Cu'"`。见[选择与排序原子](../structures/selecting.md)。 |
| 分量（component） | 数组列中的一个值，写作 `column.component`：3 个值时为 `x`、`y`、`z`，4 个值时为 `x`、`y`、`z`、`w`，9 个值时按行为 `xx` … `zz`，任意个数时用从 0 开始的索引，例如 `positions.z` 或 `group.1`。 |
| `info` | `System` 的全局信息，例如 `energy` 或 `timestep`。 |
| `NeighborList` | 截断半径内的原子对、每个原子的最近邻，或共享一个 Voronoi 面的原子，包括周期镜像。 |
| 原子对（pair） | `NeighborList` 中的一项：原子 `i` 和 `j`，以及 `j` 的周期镜像 `shifts`。 |
| `shifts` | 原子对中第二个原子的周期镜像，(3,) int8：配对矢量为 `x[j] - x[i] + shifts @ box.matrix`。 |
| `index_dtype` | `NeighborList.j` 等结果中原子索引的整数类型：int32，在使用 64 位索引的构建中为 int64。 |
| `TriangleMesh` | 三角形网格，可以跨越盒子的周期边界：`vertices`、`faces`，以及每个顶角的周期镜像 `shifts`。 |
| `Topology` | 一个体系的键、键角、二面角和反常二面角；每一类是一张表，含 `atoms`（从 0 开始的行索引）、`type` 和可选的 `type_label`。 |
| 格式（format） | 文件格式的名称，通过 `format=` 传入，例如 `extxyz`。见[读写文件](../structures/io.md)。 |
| `interop` | 与其他软件包的对象相互转换的模块：`to_ase`、`from_ase`、`to_ase_calculator`、`from_ase_calculator`、`to_ovito`、`from_ovito`、`to_pymatgen`、`from_pymatgen`、`to_freud`、`from_freud`。 |
| 仿射变换（affine transformation） | 把位置 x 映射为 M x + t 的变换，M 为 (3, 3) 矩阵，t 为平移：旋转、剪切、缩放、平移或它们的组合；速度等矢量只受 M 作用。 |
| 手性指数（chiral indices） | 纳米管的两个整数 (n, m)：圆周矢量是平直单层晶格矢量的组合 n a1 + m a2；n = m 为扶手椅型，m = 0 为锯齿型。见 `build_nanotube`。 |
| 中性面（neutral plane） | 弯曲的薄片或平板中，沿弧方向的距离不变的面；`bend` 默认取厚度的正中间。 |
| 选区（selection） | 体系中的一部分原子，以每原子一个值的布尔掩码或原子索引给出。 |
| 掩码（mask） | (N,) bool，选区中的原子为 true；`System.where` 给出条件的掩码，分析接受它作为 `atoms`。 |
| 重叠原子（overlapping atoms） | 与另一原子的距离小于给定值的原子，例如原子的重复副本，或结构拼接处发生冲突的原子；`find_overlapping` 把它们选出来。 |
| 正交胞（orthogonal cell） | 同一晶体的一个盒子，其晶格矢量分别沿 x、y、z 方向：每个方向取沿该方向的、原盒子晶格矢量的最短组合；由 `orthogonal_cell` 生成。 |
| Wulff 形状（Wulff shape） | 体积一定时表面能最低的形状：每个面到中心的距离与它的表面能成正比；`WulffShape`。详见[纳米颗粒与纳米线](../structures/build/nanoparticles.md)。 |
| Mackay 二十面体（Mackay icosahedron） | 一个原子外面套上若干完整的二十面体壳层，原子数 13、55、147、…；`build_icosahedron`。 |
| 原胞（primitive cell） | 晶体最小的周期性晶胞，由 `primitive_cell` 得到 |
| 衍生结构（derivative structure） | 在母晶体超胞的格点上放置不同组元得到的晶体；`ordered_structures` 列出给定大小以内的全部结构，每个只列一次 |
| 简并度（degeneracy） | `ordered_structures` 生成的结构所代表的排列方式数，即由对称操作能变成它的排列有多少种，保存在 `info["degeneracy"]` |
| 副本（copy） | `replicate` 并排放置的体系之一；(n<sub>a</sub>, n<sub>b</sub>, n<sub>c</sub>) 中第 (i, j, l) 个副本的编号为 i + n<sub>a</sub>(j + n<sub>b</sub> l)。 |
| 合并体系（combined system） | 把两个体系的原子合在一个体系中，使用第一个体系的盒子，由 `combine` 生成；OVITO 称之为合并数据集。 |
| 文件模式（file pattern） | 带 `*` 的文件名，代表与之匹配的文件，按文件名中数字的顺序排列，例如 `dump.*.lammpstrj`。 |
| 轨迹的拓扑（topology of a trajectory） | 一个体系，通常从 LAMMPS data 文件读入，轨迹的帧从它取得化学键、电荷、分子和其他列，原子按 id 匹配。 |
| 帧所在文件（file of a frame） | `Trajectory.file_of(i)`，保存轨迹第 `i` 帧的文件路径，无需读取该帧。 |
| 分子多晶（molecular polycrystal） | 由带 `molecule` 列的结构单元构成、保持分子完整的多晶：`build_polycrystal`。 |
| 梯度多晶（gradient polycrystal） | 晶粒尺寸沿一个方向变化的多晶，由 `gradient_seeds` 的种子点生成。 |
| 分子填充（packing） | 分子放在随机位置、取随机取向，不同分子的任意两个原子之间的距离都不小于 `tolerance`：`pack_molecules`。见[填充分子](../structures/build/molecules.md)。 |
| 自由体积（free volume） | 区域中与已有的每个原子都相距至少 `tolerance` 的部分，`pack_molecules` 的 `density` 就是按它计算的。 |
| 纳米多孔结构（nanoporous structure） | 固体与孔隙都贯穿整个样品的结构（双连续），例如脱合金之后的金属：`build_porous`。 |
| 固体分数（solid fraction） | `build_porous` 保留的原子占原固体原子的比例。 |
| 双晶（bicrystal） | 周期盒子中同一晶体的两个晶粒，之间有两个相同的晶界：`build_bicrystal`。见[晶界](../structures/build/grain-boundaries.md)。 |
| 重合位置点阵（coincidence site lattice） | 两个晶粒共有的格点位置；每 sigma（Σ）个格点中有一个属于它，即 `GrainBoundary.sigma`。 |
| 倾转晶界与扭转晶界（tilt and twist boundary） | 旋转轴位于晶界面内或垂直于晶界面的晶界：`GrainBoundary.kind`；当晶界面在两个晶粒中属于同一 {hkl} 族时，倾转晶界是对称的。 |
| 晶格匹配（lattice match） | 两种晶体的表面都能放进去的公共晶胞，为此要让其中的薄膜稍有应变，并在衬底上转过一个角度：`LatticeMatch`，由 `match_lattices` 找出。见[界面与扭转层](../structures/build/matched-interfaces.md)。 |
| 公度扭转（commensurate twist） | 石墨烯等材料的两个相同的层相互转过某个角度后，没有应变也有公共晶胞，这样的角度由 `commensurate_twists` 列出。 |
| 终止面（termination） | 晶体在表面或界面处的最后一层原子面：`build_interface` 的 `terminations`。 |
| 孪晶界（twin boundary） | 在界面中互为镜像的两个晶粒之间的边界：六方晶体中为 `TwinBoundary`，fcc 中为 `twin_lamellae`。 |

## 势函数 { #potentials }

| 名称 | 含义 |
|---|---|
| `Calculator` | 为一个 `System` 计算能量、力和维里的接口。 |
| 平均原子（average atom） | 平均原子势中代表随机合金的单一元素种类；在势函数文件中为 `A`。 |
| `eam/alloy`、`eam/fs` | `EAM` 读取的嵌入原子势的 LAMMPS 样式和文件格式：在 `eam/alloy`（setfl）中，一种元素给所有元素提供相同的电子密度，在 `eam/fs`（Finnis–Sinclair）中一种元素给每种元素提供各自的电子密度。 |
| funcfl | LAMMPS `pair_style eam` 的文件格式（源自 DYNAMO）：一种元素及其嵌入能、有效电荷和电子密度；多个文件组成合金，元素对的相互作用由电荷得到。 |
| MEAM | 修正嵌入原子方法：嵌入能取决于由 0 至 3 阶部分密度（与近邻夹角有关）构成的密度，对相互作用受共同近邻屏蔽；`MEAM` 读取 LAMMPS `pair_style meam` 的库文件和参数文件。 |
| 屏蔽（screening） | MEAM 中的因子 S<sub>ij</sub>（0 到 1），原子对附近、位于 C 小于 C<sub>max</sub> 的椭圆内的原子以此削弱该对相互作用；C 低于 C<sub>min</sub> 时完全屏蔽。 |
| 参考结构（reference structure） | MEAM 中某元素或元素对的晶体（`lattce`：fcc、bcc、hcp、dia、dim、sc、b1、b2、l12），其能量随近邻距离的变化是 Rose 函数，由此确定对函数。 |
| ADP | 角度依赖势：带每个原子近邻的偶极和四极项的嵌入原子方法；`ADP` 读取 LAMMPS `pair_style adp` 的文件。 |
| 键序（bond order） | Tersoff 势中键吸引项的因子 b<sub>ij</sub>，随原子其他近邻的数目及其夹角而减小。 |
| `.tersoff`、`.sw` | LAMMPS `pair_style tersoff` 和 `sw` 的文件：每个元素三元组 i j k 一组数值，i–j 对的两体项在 i j j 条目中。 |
| 标签（势函数文件中的 label） | 势函数文件中不是元素名的名称，如 Tersoff 文件中的 `Si(D)` 或 MEAM 库中的 `AlS`；`elements={"Si": "Si(D)"}` 把原子的元素映射到它。 |
| 混合规则（mixing rule） | 两种元素对的参数如何由各元素的参数得到，例如 `LennardJones` 的几何平均或算术平均（LAMMPS 的 `pair_modify mix`）。 |
| 合力（net force） | 一个构型中所有原子所受力之和：对真空中的晶体或团簇为零。 |
| `energy` | 总能量（eV） |
| `atomic_energies` | 逐原子能量（eV） |
| `virial` | 总维里，(3, 3)（eV） |
| `atomic_virials` | 逐原子维里，(N, 3, 3)（eV） |
| `stress` | 应力，(3, 3)（GPa），拉伸为正：−`virial` / 体积 |
| ZBL | Ziegler、Biersack 和 Littmark 的两核普适屏蔽排斥势 Z_i Z_j e²/r φ(r/a)；`ZBL` 在 `inner` 与 `cutoff` 之间将其平滑关闭，与 LAMMPS 的 `pair_style zbl` 相同 |
| 叠加（overlay） | `Overlay` 的叠加：把多个计算器加在一起，能量、力和维里求和，与 LAMMPS 的 `pair_style hybrid/overlay` 相同 |
| DFT-D3、`D3` | Grimme 等人（2010）的色散修正：对相互作用 −s6 C6/r⁶ − s8 C8/r⁸，在短程被阻尼，C6 按每个原子的配位数从参考体系插值得到，可选 Axilrod、Teller 和 Muto 的三体项 |
| 阻尼（D3 的 damping） | D3 在短程削去对相互作用的方式：Becke–Johnson（`"bj"`，有理型）把 rⁿ 换成 rⁿ + R0ⁿ，使对相互作用趋于平稳；零阻尼（`"zero"`）把每一项乘以 1/(1 + 6 (r/s_r R0)^−α)，使其趋于零 |
| 配位数（D3 的 coordination number） | 对 `cn_cutoff` 内的原子以 1/(1 + e^(−16 ((R_cov,i + R_cov,j)/r − 1))) 计数得到的原子近邻数，用于选取参考体系的 C6 |

## 模拟 { #simulation }

| 名称 | 含义 |
|---|---|
| `thermo` | 分子动力学运行的热力学状态，一张包含 `step`、`time`、`temperature`、`potential_energy`、`kinetic_energy`、`total_energy`、`pressure`、`volume` 和 `stress` 的表，以及系综和控制项添加的列；见[记录与帧](../simulation/records.md) |
| 系综（ensemble） | 分子动力学运行保持不变的量：`"nve"`、`"nvt"`、`"npt"`、`"nph"`，冲击时为 `"nphug"` 或 `"msst"`；见[系综](../simulation/ensembles.md) |
| 恒温器（thermostat） | 分子动力学的恒温器：`"nose-hoover"`（三个 Nosé–Hoover 恒温器组成的链），或 `"langevin"`（每个原子上的摩擦力和随机力） |
| MDAPY 自带的动力学（MDAPY's own dynamics） | `MolecularDynamics` 在 MDAPY 中用除 LAMMPS 外的任意计算器（或给定 `engine="mdapy"` 的 LAMMPS 计算器）运行的分子动力学：与 LAMMPS 的 `nve`、`nvt`、`npt` 和 `nph` fix 相同的方程和步进，适用于小体系 |
| 设备（device） | 计算器的计算位置：`"cpu"`，或 GPU 上的 `"cuda"`：NVIDIA 的用 CUDA，AMD 的用 ROCm |
| GPU 部分（GPU part） | MDAPY 为 GPU 编译的代码，即 `mdapy-cuda12`（NVIDIA）或 `mdapy-rocm6`（AMD）包，或内置于 MDAPY：势函数和分子动力学的模块 `_cuda` 或 `_hip`，平面波 DFT 的 `_dft`；后者在 CUDA 且 `kernels="vendor"` 时加载 NVIDIA 的 cuBLAS、cuFFT 和 cuSOLVER（可选依赖 `cuda12-vendor`） |
| 混合精度（mixed precision） | 在 GPU 上，每对原子的距离和各项用单精度，位置、速度和求和用双精度 |
| `iterate` | `MolecularDynamics` 的一种运行方式：每到 `save_every` 步给出原子而不保存任何一份，在读取过程中继续运行 |
| 原子组（group） | 分子动力学中体系原子上的 (N,) bool 掩码，控制项作用于它 |
| 控制项（controls） | 分子动力学运行的控制项：`Hold`、`Move`、`AddForce` 和 `Langevin`（运行中对原子组的操作），`Deform`（对盒子的操作），`AdaptiveTimestep`（步长多长），`Switch`（把势函数过渡为另一个），`Wall`（反射原子的平面壁），`Indenter`（推动原子的压头），`ElectronicStopping`（电子对快原子的摩擦），`TwoTemperature`（双温模型的电子），`SpinLangevin`（磁矩的热浴），`SwapAtoms`（不同元素的原子交换位置），`ChangeElements`（原子变成另一种元素），`ExchangeAtoms`（一种元素的原子出现和消失），以及 `Deposit`（到达表面的原子），通过 `run` 或 `iterate` 的 `controls` 给出 |
| 壁面（wall） | `Wall` 的壁：垂直于某轴、反射穿过它的原子的平面，每个原子按穿过的距离放回，垂直于平面的速度变为 2u − v，u 为壁的速度；静止壁是动量镜，运动壁是活塞 |
| 活塞、动量镜（piston, momentum mirror） | 向晶体内运动、在其中驱动冲击波的壁，以及向它运动的晶体撞上的静止壁，二者是从活塞参考系看到的同一冲击 |
| 电子阻止（electronic stopping） | `ElectronicStopping` 的电子阻止：快原子穿过电子时损失给电子的能量，作为摩擦力 F = −S_e(E) v/|v| 作用于动能 E 超过阈值的原子，S_e 是阻止本领（eV/Å），取自每种元素的表，与 LAMMPS 的 `fix electron/stopping` 相同；`electronic_loss` 是电子拿走的能量 |
| 双温模型（two-temperature model） | `TwoTemperature` 的模型：金属中的电子拥有独立的温度，定义在覆盖盒子的网格单元上，在单元间导热，并通过各单元温度下的 Langevin 热浴以单位体积 G (T_e − T) 的速率与该单元的原子交换热量，与 LAMMPS 的 `fix ttm` 相同；只有含原子的单元才有电子（从材料单元原子数的十分之一起），单元获得或失去电子时电子能量守恒；`electron_temperature` 是它们的平均温度，`electron_energy` 是它们的能量，`md.electron_temperatures` 是网格，无电子的单元为 NaN |
| 自旋-晶格动力学（spin-lattice dynamics） | 原子磁矩（列 `magmoms`）绕势函数给出的场（`mforces`，如 `SpinHamiltonian`）进动、同时原子运动的分子动力学，原子对的交换随距离变化；除非热浴带 `longitudinal`，磁矩大小保持不变 |
| 交换（磁矩的 exchange） | 一对磁矩的 J，能量为 −Σ J e_i · e_j（对磁矩方向求和，每对计两次，磁矩大小并入 J）；正的 J 使两者平行 |
| 易轴（easy axis） | `anisotropy` 中：磁矩沿轴 n 的能量 −K (e · n)²，K 为正时沿该轴能量最低 |
| Gilbert 阻尼（Gilbert damping） | `SpinLangevin` 中的 α，无量纲数，使绕其场进动的磁矩转向该场 |
| `magnetization`、`mean_moment`、`magnetic_energy`、`spin_temperature` | 磁矩运动时 `thermo` 中的量：有磁矩原子的平均磁矩（μB）、这些磁矩的平均大小（μB）、`SpinHamiltonian` 磁矩的能量（eV），以及磁矩的温度（K）：对方向，取力矩均方除以能量平均曲率；大小可变时，取 m · ∂E/∂m 的平均除以 3 k<sub>B</sub> |
| Landau 能量（磁矩的 Landau energy） | `SpinHamiltonian(landau=...)`：每个原子磁矩大小 m 的能量 A m² + B m⁴ + C m⁶，A 为负时是以能量最低的大小为中心的势阱 |
| 纵向热浴（longitudinal bath） | `SpinLangevin(longitudinal=...)`：γ（μB²/(eV ps)），每个磁矩作为矢量沿其场 −∂E/∂m 运动并受温度的随机扰动，从而大小可变；垂直于磁矩的部分是 γ ħ / (g m) 的 Gilbert 阻尼 |
| 进动（磁矩的 precession） | 磁矩绕其场的转动，速率为 g / ħ 乘以场；`SpinLangevin(precession=False)` 不计进动，仅由热浴移动磁矩，这样每步只需计算一次势函数即可得到某温度下的平均值，但其时间没有意义 |
| 珠子、环状聚合物（beads, ring polymer） | 路径积分分子动力学中，每个原子是由 P 个珠子用频率 P k_B T/ħ 的弹簧连成的环，每个珠子受完整的势，当 P 增大时其平均值是量子原子核的平均值；`MolecularDynamics` 的 `beads` |
| 质心（centroid） | 一个原子各珠子的平均位置；`md.system` 给出质心 |
| BZP 恒压器（BZP barostat） | Bussi、Zykova-Timan 和 Parrinello 的 Langevin 恒压器：盒子的变化速率（质量由 `barostat_damping` 设定）受压强推动并带噪声阻尼；有珠子时按质心维里压强缩放质心和盒子，与带 `barostat BZP` 的 LAMMPS `fix pimd/langevin` 相同 |
| 质心维里估计量（centroid-virial estimator） | 由珠子上的力及其相对质心的距离得到的量子原子核动能 3Nk_BT/2 − Σ(q−q_c)·F/2P；路径积分的 `kinetic_energy` |
| 初级离位原子、PKA（primary knock-on atom） | 中子或离子首先撞击的原子，它引发晶体中的级联碰撞；`set_pka` 给一个原子赋予其能量 |
| 对象动力学蒙特卡洛（object kinetic Monte Carlo） | 不用原子，把空位、间隙原子和它们的团簇当作一个个有位置的对象。对象扩散、相遇、发射缺陷或被吸收，发生的时刻按速率随机抽取；`object_monte_carlo` |
| 首次通过方法（first-passage method） | 用于扩散的对象：它何时离开周围的空区域、从哪一点离开，按扩散方程的精确解抽取，所以一步就能穿过这片区域；`object_monte_carlo` |
| 团簇动力学、速率理论（cluster dynamics, rate theory） | `cluster_dynamics` 所用的方法：列出方程，计算晶体中含不同数目空位或间隙原子的团簇各有多少、怎样随时间变化，不考虑团簇的位置 |
| dpa（displacements per atom） | 辐照剂量：平均每个原子被撞离格点的次数；`Stage` 的 `dose_rate` 是每秒的 dpa |
| 肿胀（swelling） | `RateTheoryResult` 中空洞的体积与晶体体积之比 |
| （位错的）偏向（bias） | 位错吸收间隙原子比吸收空位略强，因此有空位剩下来形成空洞；即 `dislocation_efficiency` 两个数之比 |
| 阱强度（sink strength） | k²，单位 1/Å²：阱每秒吸收 D k² c 的缺陷，D 是缺陷的扩散系数，c 是平均浓度；位错的阱强度等于吸收效率乘以位错密度 |
| 压头（indenter） | `Indenter` 的压头：以力 K d²（d 为深入距离）把内部原子推出去的球、圆柱或平面以外的区域，与 LAMMPS 的 `fix indent` 相同；原子对它的力即压痕载荷 |
| Hugoniot 曲线 | 从能量 E₀、体积 V₀、压强 P₀ 的参考状态出发，定常冲击波后方可能达到的状态：满足 E − E₀ = ½(P + P₀)(V₀ − V) 的状态 |
| `shock_hugoniot` | 由已完成的定容定温运行得到的 Hugoniot 曲线：在每个体积下取运行之间使内能等于 Hugoniot 值的温度，返回 `ShockHugoniot`。见[冲击的 Hugoniot 曲线](../properties/shock-hugoniot.md) |
| Hugoniostat、`"nphug"` | 在某压强下（沿一个轴，或所有轴相同）的分子动力学，其恒温器把能量驱向 Hugoniot 值，与 LAMMPS 的 `fix nphug` 相同：无需冲击波即得 Hugoniot 曲线上的一点 |
| MSST、`"msst"` | 多尺度冲击技术：盒子沿一个轴按其长度的运动方程压缩，把应力驱向某冲击速度的 Rayleigh 线，与 LAMMPS 的 `fix msst` 相同；定常冲击波后方的物质，不含波阵面 |
| Rayleigh 线（Rayleigh line） | 速度为 U_s 的定常冲击从参考状态能达到的状态：P − P₀ = ρ₀U_s²(1 − V/V₀) |
| Lagrange 位置（Lagrangian position） | MSST 中：从冲击到达之处算起，盒子在静止物质中的位置 |
| 冲击速度、粒子速度（shock velocity, particle velocity） | 达到应变 ε = 1 − V/V₀ 状态的定常冲击：波阵面速度 √((P − P₀)/(ρ₀ε))，以及其后物质的速度，即前者乘以 ε |
| 应变速率（strain rate） | `Deform` 中：单位 1/ps，盒子某长度的增长快慢，每 ps 按起始长度的比例（`"engineering"`）或按当前长度的比例（`"true"`）；对倾斜因子，按其跨越长度的比例 |
| 续算文件（restart file） | 某一步时分子动力学的完整状态，崩溃后 `MolecularDynamics.load` 和 `resume` 从它继续；`restart`、`restart_every` |
| 区块、幽灵原子（brick, ghost） | 多进程分子动力学中：某进程拥有其中原子的盒子部分，以及该进程上区块作用范围内原子（其他进程的或周期镜像）的副本 |
| 通信器（communicator） | MPI 中协同工作的一组进程，如 mpi4py 的 `MPI.COMM_WORLD`（启动的全部进程）和 `MPI.COMM_SELF`（每个进程单独）；`comm` |
| GPU 感知 MPI（GPU-aware MPI） | 直接发送和接收 GPU 内存的 MPI，在一台机器的 GPU 之间经 NVLink 或 PCIe，无需经主机内存中转；也称 CUDA 感知；`MDAPY_GPU_AWARE_MPI` |
| NEB | 微动弹性带：两个状态之间的一串像点，被势函数的力沿垂直于带的方向下拉、被弹簧沿带方向保持间距，弛豫到最小能量路径；`neb` |
| 最小能量路径（minimum energy path） | 能量两个极小值之间的路径，沿途力没有垂直于路径的分量；其最高点是鞍点 |
| 鞍点（saddle point） | 能量的驻点，沿一个方向为极大值、沿其他方向为极小值；势垒是它相对初态的能量 |
| 副本交换（并行回火，parallel tempering） | 同一组原子同时处于多个温度，相邻温度之间按保持各自平衡的规则不时交换温度：高温时找到的状态传到低温；也称 replica exchange；`ParallelTempering` |
| 副本（replica，副本交换中） | 副本交换中原子的一个拷贝，温度改变时保留自己的原子；`replica` 按各自起始温度从 0 编号 |
| 往返（round trip） | 副本交换中一个副本从最低温度到最高温度再返回的过程；`round_trips` |
| 接受率（交换的 acceptance） | 副本交换中相邻温度交换尝试成功的比例；`exchanges` |
| 二聚体（dimer） | 体系的两个相距很近的像，仅凭一个状态和力，转向能量最低曲率方向并沿其爬升到鞍点；`dimer` |
| 动力学蒙特卡洛（kinetic Monte Carlo） | 从状态到状态的游走，每次一个热激活事件，按其速率的概率抽取，时间按在该状态的随机等待时间前进，平均值为 1 / Σ k；当每个状态的事件由搜索找到而非事先列出时称为自适应；`kinetic_monte_carlo` |
| 事件目录（event catalog） | `find_events` 找到的从某状态出发的事件：各自的势垒、逆势垒、速率和找到它的搜索次数，以及鞍点和产物；`EventCatalog` |
| 置信度（事件搜索的 confidence） | `find_events` 的置信度：按每个相关事件被搜索找到的频率加权后，相关事件被找到的期望比例，由找到的事件数和找到它们的搜索次数得到；并非全部找到的概率 |
| 窗口（事件的 window） | `find_events` 中：势垒在最低势垒的 `window` kT 以内的事件，即相关事件 |
| 重复使用的事件（events used again） | `kinetic_monte_carlo` 的行走中，早先某个状态的事件，如果搜索中心周围 `reuse_radius` 以内的所有原子排列与当时相同（转动或镜像之后相同也算），就在新状态中继续使用；`EventCatalog.reused` 是相应的搜索次数 |
| 盆地（动力学蒙特卡洛） | 一组状态，它们之间的势垒比通向外面的势垒低得多；设 `basins` 时，`kinetic_monte_carlo` 用一步离开整个盆地，离开的事件和经过的时间按精确的分布抽取。`vacancy_monte_carlo` 也有盆地：出路是精确的，时间的平均值是精确的 |
| 空位跳跃模型（vacancy jump model） | 晶格上原子跳进空位时每次跳跃的势垒，由原子对的能量、原子与空位之间的能量，以及正反两次跳跃相同的一部分算出：`VacancyJumpModel`，由 `fit_vacancy_jumps` 拟合，供 `vacancy_monte_carlo` 使用。见[空位的动力学蒙特卡洛](../simulation/vacancy-monte-carlo.md) |
| 空位浓度（vacancy concentration） | `vacancy_monte_carlo` 的时间所对应的每个格点的空位数，是纯 `matrix` 的或整个合金的；浓度加倍，一切过程所需的时间减半 |
| 原子交换蒙特卡洛（Monte Carlo of swaps） | 不同元素的原子交换位置，每次交换按 Metropolis 概率 min(1, exp(−ΔE / k<sub>B</sub>T)) 接受：恒定成分下合金的平衡原子排布；`swap_monte_carlo`，分子动力学过程中用 `SwapAtoms` |
| 半巨正则系综（semi-grand canonical ensemble） | 原子总数不变，给定各元素的化学势，原子可以改变元素，组分随之涨落；`semi_grand_monte_carlo`，分子动力学过程中用 `ChangeElements` |
| 方差约束系综（variance-constrained ensemble） | 在半巨正则系综中加上能量 N κ (x − x<sub>0</sub>)²，把一种元素的原子分数 x 固定在目标 x<sub>0</sub> 附近，在混溶隙内也行；`semi_grand_monte_carlo` 和 `ChangeElements` 的 `fractions` 与 `stiffness` |
| 自旋蒙特卡洛（Monte Carlo of magnetic moments） | 原子静止不动，磁矩的方向通过热浴法、过弛豫和 Metropolis 三种移动改变，达到某一温度下的平衡；`spin_monte_carlo` |
| 热浴法（heat bath，磁矩的移动） | 不管原来的方向如何，按磁矩在近邻场中的平衡分布直接抽取新方向；`spin_monte_carlo` |
| 过弛豫（over-relaxation） | 磁矩绕自己的场转半圈，交换能量不变；`spin_monte_carlo` 的 `over_relaxation` |
| 约束蒙特卡洛（constrained Monte Carlo） | 固定总磁矩的方向、每次同时移动两个磁矩的自旋蒙特卡洛；平均力矩等于自由能对角度的斜率取负；`spin_monte_carlo` 的 `direction` |
| 有效份额（effective share） | 带 `direction` 的 `spin_monte_carlo` 中：每个样本按总磁矩的平方加权，整次运行相当于多少个等权样本，再除以样本数 |
| 着色（color，自旋蒙特卡洛中） | 给每个磁矩一个编号，有键相连的两个磁矩编号不同；同一种颜色的磁矩同时移动 |
| 子晶格（sublattice） | 反铁磁体或亚铁磁体中磁矩方向相同的那些磁性原子；`spin_monte_carlo` 的 `sublattices` |
| Binder 累积量（Binder cumulant） | 平均磁矩 M 的 1 − ⟨M⁴⟩ / (3 ⟨M²⟩²)：完全有序时为 2/3，无序时约为 4/9；大小不同的两个盒子的曲线在居里温度附近相交；`binder_crossing` |
| 可改变的位置（place） | 改变元素时，`mask` 允许、且元素在 `chemical_potentials` 中的原子；原子分数按这些原子计算 |
| 力偏置蒙特卡洛（force-bias Monte Carlo） | 所有原子同时移动随机的距离，移动偏向受力的方向，全部接受：在某个温度下达到平衡，没有时间；移动距离越长，实际的温度越高；`force_bias_monte_carlo`，在分子动力学中是 `ForceBias` |
| 采样温度（sampled temperature） | 用于力偏置蒙特卡洛：在接近平衡的固体中，原子在这个温度下才会受到所算出的力；高出指定温度的部分是移动距离造成的误差；`sampled_temperature` |
| 巨正则系综（grand canonical ensemble） | 给定一种元素的化学势，它的原子数随之涨落：原子出现又消失，直到与原子库（例如一种气体）达到平衡；`grand_canonical_monte_carlo`，分子动力学过程中用 `ExchangeAtoms` |
| 尝试（trials，巨正则蒙特卡洛） | 一轮中尝试放入原子的随机位置，个数服从平均值为 `trials` 的 Poisson 分布 |
| 插入（insertion，Widom 方法） | 在一个构型的随机位置试着多放一个原子：只计算能量变化，不作任何改变，由它的平均得到化学势；`insertion_chemical_potential` |
| 虚拟换元（virtual change） | 在一个构型中把某元素的一个原子试作另一元素：只计算能量变化，不作任何改变；`chemical_potential_difference` |
| 合金的相界（phase boundary of an alloy） | 两相平衡时各自的原子分数随温度的变化：`AlloyPhaseBoundary`，由 `follow_phase_boundary` 得到。`PhaseBoundary` 是单一元素的相界，以压强和温度为坐标 |
| 异类原子占比（unlike） | `AlloyFreeEnergy` 的属性：在起点处，元素与完美晶体中不同的原子所占的比例，不超过 1 %，用来修正完美晶体的自由能 |
| 过剩化学势差（excess） | 一种元素的化学势减去另一种的，不含理想混合项 k<sub>B</sub>T ln(x / (1 − x))，在纯晶体中也有限：`ChemicalPotentialDifference.excess` |
| 沉积（deposition） | 分子动力学运行中到达表面的原子，以及被移除的离开表面的原子：从蒸气生长的薄膜、溅射、离子注入；`Deposit` |
| `departed` | `MolecularDynamics` 中：`Deposit` 控制项移除的原子，一张含 `id`、`element`、`step`、`positions` 和 `velocities` 的表；见[沉积](../simulation/deposition.md#results) |
| 溅射产额（sputter yield） | 每个入射原子使离开表面的原子数 |
| 抽取、尝试、接受（交换的 drawn, attempted, accepted） | 原子交换蒙特卡洛中：随机选出的；其中与同一批中先前的交换不重叠、因而计算了能量变化的；以及其中实际执行的 |
| 扫描（近邻交换的 sweep） | 带 `max_distance` 的原子交换蒙特卡洛：未被丢弃的抽取次数等于近邻对数时为一次扫描，其中没有可交换对象的也计入 |
| 爬坡像点（climbing image） | 带中能量最高的像点，它不受弹簧力且沿带方向的力反向，因而爬到鞍点；`climb` |
| 固态弹性带（solid-state band） | 像点的盒子和原子都改变的微动弹性带，每个盒子的应变与位置一起作为带的变量，在给定压强下：相变的最小焓路径；`neb` 的 `cell` |
| Bain 路径（path of Bain） | 沿一个轴拉伸含两个原子的立方体到 c/a = √2、另两个轴收缩，使 bcc 变为 fcc 的变换 |
| IDPP | Smidstrup 等人（2014）的图像相关对势：使每个像点中原子对的距离保持接近两个状态之间的插值距离，用于带的初始化；`interpolation="idpp"` |
| `keep_momentum` | Langevin 动力学中：随机力之和为零以保持总动量：每个原子按质量分担其总和（LAMMPS 的 `fix langevin ... zero yes` 中为均分） |
| 自适应时间步长（adaptive time step） | `AdaptiveTimestep` 的步长：使最快原子移动不超过 `max_distance` 的时间步长，限制在 `min_timestep` 和 `max_timestep` 之间，每 `every` 步设定一次 |
| 单轴应变、单轴应力（uniaxial strain, uniaxial stress） | 沿一个轴拉伸晶体，横向长度保持固定；或用恒压器使横向在零应力下自由 |

## DFT { #dft }

| 名称 | 含义 |
|---|---|
| 电子结构（electronic structure） | `DFT` 得到的晶体自洽场，保留下来使任意波矢处的电子能量可在其势场中求得：`ElectronicStructure`，来自 `electronic_structure` |
| 离子步（ionic step） | VASP 弛豫或分子动力学中的一个构型，带其能量、力和维里；OUTCAR 或 vasprun.xml 文件中的一帧。 |
| Pulay 应力（Pulay stress） | 固定截断能下平面波的量：不完备基组给固定截断能下能量对应变的导数所附加的应力（超出固定 Miller 指数时的部分），对角元为 (2/3V) ∂E/∂ln E_cut；`DFT(basis_correction=...)` |
| 计算参数（parameters of a computation） | 一次 DFT 计算所用的全部参数，默认值和 `"auto"` 已确定，并含其赝势的 SHA-256：`DFT.last["parameters"]`，随每个标签保存在 `info["dft"]` 中。 |
| 费米能级（Fermi level） | 自洽场电子的化学势（eV），其占据数填充到此；固定占据时为最高占据能级：`fermi` |
| 固定自旋磁矩、固定总磁矩（fixed spin moment, fixed total moment） | 把晶胞磁矩 M 固定的 DFT 计算，自旋向上和向下的电子各自填充能带到各自的费米能级：`DFT(total_magnetization=M)`，其 `last["fermi_levels"]` 是两个能级（eV）；自由能随磁矩的变化是二者之差的一半，dF/dM = (μ↑ − μ↓) / 2，`fermi` 是它们的平均。见[固定总磁矩](../dft/fixed-moment.md) |
| 电子能带结构（electronic band structure） | 布里渊区中一条路径上电子的能量（eV，相对费米能级），(S, P, B)，S 为自旋：`ElectronicBandStructure` |
| 反折叠能带结构（unfolded band structure） | 超胞（合金或含缺陷晶体）的能带映回原胞布里渊区路径，每个态在该处带有谱权重，即它在该波矢处具有原胞平移对称性的部分，取值 0 到 1：`UnfoldedBandStructure`，来自 `ElectronicStructure.unfold` |
| Bader 电荷（Bader charges） | 价电子密度按其梯度零通量面（每个极大值的吸引域）分配给各原子，在 DFT 网格上用 Yu 和 Trinkle 的权重方法计算：每个原子的电荷、体积，有自旋时还有磁矩（`BaderResult`，来自 `ElectronicStructure.bader` 和 `DFT(bader=True)`） |
| 投影态密度、Löwdin 布居（projected density of states, Löwdin populations） | 各态投影到经 Löwdin 方法正交归一化的原子赝轨道上：每个原子和赝轨道的态密度（`ProjectedDOS`），以及自洽场中各自的电子数和磁矩（`OrbitalPopulations`）；溢出量（spilling）是态中落在它们之外的部分 |
| COHP、COOP、ICOHP、ICOOP | 原子对的晶体轨道 Hamilton 布居和重叠布居：分配给该原子对的态的能量（eV 每 eV）和重叠（电子每 eV），在正交归一化的原子赝轨道上，态成键处 COHP 为负、COOP 为正；ICOHP 和 ICOOP 是它们积分到费米能级的值，单位 eV 和电子（`CrystalOrbitalPopulations`，来自 `ElectronicStructure.cohp`） |
| 能带完备度（completeness of the bands） | `ElectronicStructure.cohp` 中：在各波矢上，赝轨道的某个组合中被所取能带包含部分的最小值；能带足够时接近 1 |
| `VolumetricField` | 盒子上 DFT 网格上的场，即 `ElectronicStructure` 的电荷密度、磁化强度或静电势：位于点 origin + (i/n1) **a** + (j/n2) **b** + (k/n3) **c** 处的 `values`，带其 `integral`、`isosurface`、`planar_average`，以及任意点的 `at` |
| cube 文件（cube file） | Gaussian 的文本文件，许多程序都写它，含原子和网格上的场，单位 bohr；`read_volumetric`、`write_cube` |
| 面平均（planar average） | `VolumetricField` 中：在两个盒矢量张成的每个网格面上的平均值，沿第三个方向排列：平板上势或密度的剖面 |
| 偶极修正（dipole correction） | `DFT(dipole_correction=...)`，用于沿某晶胞矢量带真空层的平板或分子：沿该方向的锯齿形势抵消真空中周期镜像偶极的场，其跳变位于真空层中央，与 Quantum ESPRESSO 的 `dipfield` 相同；其能量、力和应力被计入，`last["dipole"]` 保存跨真空层的偶极矩 |
| 功函数（work function） | 表面的功函数，从费米能级到真空能级（电子在真空中的静电势能）的能量：`ElectronicStructure.work_function()`，对平板给出上下两个表面 |
| STM 图像（STM image） | 扫描隧道显微镜（STM）看到的表面，采用 Tersoff-Hamann 近似：从费米能级到样品偏压之间的态在针尖处的密度；恒高图像就是这个密度，恒流图像是密度取同一个值的高度。`ElectronicStructure.stm()` 返回 `TunnelingScan`，由它得到 `TunnelingImage`。见 [STM 图像](../dft/stm.md) |
| 样品偏压（bias） | STM 图像中样品的电压，单位 V：为正时显示空态，为负时显示占据态 |
| 局域态密度（local density of states） | 两个能量之间的态的密度，单位 e/Å³，积分等于这些态的数目：`ElectronicStructure.local_dos()` |
| 带电晶胞（charged cell） | `DFT(charge=q)`：周期晶胞中原子的价电子减去 q 个元电荷，用于处于某电荷态的缺陷或离子；其能量是离子、电子和补偿背景的能量，不做晶胞尺寸修正。见[带电晶胞](../dft/charged-cells.md) |
| delta-SCF、激发态（delta-SCF, excited state） | `DFT(excitation=...)`：把一个电子从一个轨道移到另一个轨道的自洽场，两轨道按自旋和在基态中的序号指定并用重叠追踪；相同原子位置下它与基态的能量差是垂直激发能，两个极小值之差是零声子线（不含零点能）。见[缺陷的激发态](../dft/excited-states.md) |
| 补偿背景（compensating background） | 与带电晶胞电荷相反的均匀电荷，充满晶胞使其电中性，没有它带净电荷的周期晶胞没有有限能量；它通过 Hartree 和 Ewald 能量中略去的 G = 0 项进入，其密度随晶胞应变的体积变化 |
| 超精细张量、A（hyperfine tensor, A） | 电子自旋与原子核自旋的耦合 S · A · I，单位 MHz：`ElectronicStructure.hyperfine()`，对每个原子给出。见[超精细张量](../dft/hyperfine.md) |
| Fermi 接触项（Fermi contact） | 超精细张量的各向同性部分，即其迹的三分之一，来自核处的自旋密度：`HyperfineTensors.isotropic`，其中芯部分为 `core`；其余为 `dipolar` |
| 电场梯度（electric field gradient） | 电子和其他原子核的静电势在一个原子核处的二阶导数，单位 V/Å²，是迹为零的对称张量，绝对值最大的主值记为 V<sub>zz</sub>：`ElectronicStructure.field_gradients()`，对每个原子给出。见[电场梯度](../dft/field-gradients.md) |
| 不对称参数、η（asymmetry parameter, η） | 电场梯度的 (V<sub>xx</sub> − V<sub>yy</sub>)/V<sub>zz</sub>，其中 \|V<sub>xx</sub>\| ≤ \|V<sub>yy</sub>\| ≤ \|V<sub>zz</sub>\|，取值在 0 和 1 之间；原子核位于三重或更高的对称轴上时为 0：`FieldGradients.asymmetry` |
| 四极耦合常数、C<sub>Q</sub>（quadrupole coupling constant, C<sub>Q</sub>） | eQV<sub>zz</sub>/h，单位 MHz，用于电四极矩为 Q、自旋不小于 1 的原子核，决定电场梯度使能级分裂多少：`FieldGradients.coupling` |
| 零场分裂、D、E（zero-field splitting, D, E） | 自旋 S ≥ 1 在无磁场时 2S + 1 个能级的分裂，自旋哈密顿量 S · D · S 中 D 是无迹张量：D 是其绝对值最大的主值（沿 z）的 3/2，E 是另两个主值之差的一半，有三重及以上对称轴时为零。`ElectronicStructure.zero_field_splitting()` 给出电子磁偶极相互作用部分，单位 MHz（1 cm⁻¹ 为 29 979 MHz）。见[零场分裂](../dft/zero-field-splitting.md) |
| 自旋污染（spin contamination） | 自旋向上和向下轨道不同的 Slater 行列式中更高自旋的成分：其 S² 大于 S (S + 1)，`ZeroFieldSplitting.spin_squared` |
| 未配对电子、自然轨道（unpaired electrons, natural orbitals） | `ZeroFieldSplitting.unpaired` 中：N↑ − N↓ 个自旋向上轨道，没有任何占据的自旋向下轨道组合与之重叠，即自旋密度矩阵本征值为 1 的那些 |
| 电子态密度（electronic density of states） | 晶胞在每个能量（相对费米能级）处的每 eV 态数，(S, F)，由网格上的能量用线性四面体方法或高斯展宽得到：`ElectronicDOS` |
| 电子热力学性质（electronic thermal properties） | 在某温度下被激发越过费米能级的电子的每原子自由能、能量、熵和热容，态密度固定，化学势保证电子数不变：`ElectronicThermalProperties`，来自 `ElectronicStructure.thermal`，`quasi_harmonic(electrons=True)` 中在每个体积处计算（`electronic_free_energies`） |
| 电子温度、热电子（electron temperature, hot electrons） | 具有独立温度、远高于原子温度的电子，如飞秒激光脉冲后：`DFT(electron_temperature=...)`，宽度为 k_B T 的 Fermi-Dirac 占据并取所需能带数，其能量是 Mermin 自由能 E − TS；`hot_electrons` 以 `HotElectrons` 给出它们的热容、压强和耦合。见[热电子](../dft/hot-electrons.md) |
| 能带之上的电子、`last["free_gas"]`（electrons above the bands） | 带 `electron_temperature` 的自洽场因不含最高能带以上的态而漏掉的电子：电子温度达到 3 eV 起，按自由电子气（扣除其最低的、与能带数相同的若干态）加到能量、熵和压强上。见[热电子](../dft/hot-electrons.md#electrons-above-the-bands) |
| `entropy_term`、`internal_energy` | 温度下电子的 −TS（eV），带 `electron_temperature` 的 `DFT` 的 `energy` 包含它（因为它是电子自由能）；内能是 `energy` 减去它，与原子动能一起在 `thermo` 中记为 `internal_energy`。其他计算器均为 None。见[冲击与温稠密物质](../dft/warm-dense-matter.md#free-energy-and-internal-energy) |
| 温稠密物质（warm dense matter） | 密度达到固体或更高、温度数千到数十万开尔文、电子与原子一同被激发的物质 |
| `core_overlap` | 两个赝势芯球重叠的深度：1 减去原子间距与投影函数截止半径之和的比值 |
| 电声耦合、`coupling_moment`（electron-phonon coupling） | G，热电子在两温度相差每开尔文时向原子传递的单位体积功率，W/(m³ K)：`HotElectrons.coupling`、`TwoTemperature(coupling=...)`；`hot_electrons` 由态密度和 λ⟨ω²⟩（电声谱函数的二阶矩，以 meV² 为单位的 `coupling_moment` 给出，或由 `ElectronicStructure.electron_phonon` 计算）得到，后者用各能量的矩阵元给出 G 即 `ElectronPhononCoupling.coupling`。见[热电子](../dft/hot-electrons.md#the-coupling)和[电声耦合](../dft/electron-phonon.md) |
| 耦合常数 λ、`mode_couplings`、`coupling_constant` | 金属电子与其某一声子的耦合常数：费米能级处态之间矩阵元平方的双重求和除以声子能量和态密度；`mode_couplings` 保存每个声子的值，`coupling_constant` 是它对各支求和并对波矢平均。见[电声耦合](../dft/electron-phonon.md#definition) |
| Eliashberg 谱函数、α²F、`spectral_function` | 每个频率声子的耦合 λ 乘以该频率的一半；其积分 2∫α²F/ω dω 即 λ：`ElectronPhononCoupling.spectral_function`。见[电声耦合](../dft/electron-phonon.md#definition) |
| 耦合强度、`strengths`（coupling strength） | `ElectronPhononCoupling` 中的 H，同一能量处态之间矩阵元的平方乘以 ħ²/(2M)，其对 −∂f/∂ε 的平均即耦合 G。见[电声耦合](../dft/electron-phonon.md#definition) |
| 电子阻止本领（electronic stopping power） | 运动原子每单位路径长度传给电子的能量，eV/Å：`StoppingPower.stopping`，由 `electronic_stopping` 用实时含时密度泛函理论得到。见[由 TDDFT 计算电子阻止](../dft/electronic-stopping.md) |
| 入射粒子（projectile） | `electronic_stopping` 让其以恒定速度穿过其他原子的那个原子 |
| 实时（real time，电子的） | 原子运动时或在电场中，从基态开始，能带按含时 Kohn-Sham 方程逐步演化 |
| 矢势、`LaserPulse`（vector potential） | 周期性晶胞中光的电场，写成均匀的 A(t)，E = −dA/dt，单位 V ps/Å；它平移每个电子的动量。电场是晶体内部的电场。见[由 TDDFT 计算激光脉冲](../dft/laser-pulses.md) |
| 激发电子（excited electrons） | `LaserExcitation` 中：离开初始能带的电子，即这些能带各自失去的电子数之和 |
| 瞬时脉冲（kick） | 不占时间、只留下一个恒定矢势的电场；此后的电流包含所有频率的介电函数，见 `kick_spectrum` |
| 一致性（consistency） | `HotElectrons` 中：由场的能量得到的热容与由熵得到的热容的相对差异，场收敛且能带足够时很小 |
| 线性四面体方法（linear tetrahedron method） | 对波矢网格求和，每个单元切成六个四面体，能量或频率在各四面体内线性 |
| 固定磁矩（held moments） | 带自旋的 DFT 中：从自由原子出发的计算的前几步把输入密度的磁化强度保持为 `magmoms` 的值，只混合总密度，直到总密度残差的 Hartree 能量低于每原子 0.27 eV，最多 12 步；`DFT.last["held_steps"]` 记录步数。见[初始磁矩与磁态](../dft/magnetism.md#the-first-moments-and-the-magnetic-state) |
| Hessian 标签（Hessian label） | 训练集中一个构型的能量对原子位置的二阶导数，9N² 个数（eV/Å²），不含所有原子整体平移的部分：`DFT(hessian=True)`。见[Hessian 标签](../dft/hessian-labels.md) |
| 微扰理论声子、DFPT（phonons by perturbation theory） | 由电子对各波矢原子位移的响应，用密度泛函微扰理论在晶胞本身中得到晶体的动力学矩阵：`ElectronicStructure.phonons(supercell)` 在超胞的波矢处求出它们，并给出其力常数对应的 `Phonons`。见[微扰理论计算声子](../dft/dfpt.md#definition) |
| ELF | Becke 和 Edgecombe 的电子局域化函数，由能带的动能密度得到，电子配对处接近 1，均匀电子气中为 ½：`ElectronicStructure.elf()`。见[网格上的密度与势](../dft/fields.md#definition) |
| 无轨道 DFT（orbital-free DFT） | 只以电子密度为变量的密度泛函理论，动能也是密度的泛函，不需要轨道：`OrbitalFreeDFT`。见[无轨道 DFT](../dft/orbital-free.md) |
| 参考密度（reference density） | Wang-Teter 动能泛函的参数 `OrbitalFreeDFT(reference_density=...)`：泛函的线性响应取自这个密度的均匀电子气，默认为晶胞的电子数除以体积。使用 `kinetic="ext-wt"` 时由电子密度自己决定 |
| 交换关联自由能（free energy of exchange and correlation） | 热电子的 `DFT(functional="kdt16", electron_temperature=...)`：每点取该处密度和电子温度下均匀电子气的值（`"lda_gdsmfb"`，Groth 等 2017），或同时含密度梯度（`"kdt16"`，Karasiev 等 2018），并带自身的熵 `last["xc_entropy"]`。见[热电子的自由能](../dft/functionals.md#free-energies-for-hot-electrons) |
| HSE06 | Heyd、Scuseria 和 Ernzerhof 的杂化泛函，`DFT(functional="hse")`：短程交换的四分之一取精确值，用 erfc(0.106 r)/r 屏蔽，其余为 PBE。见[HSE06 杂化泛函](../dft/functionals.md#the-hse06-hybrid) |
| r2SCAN | Furness 等人（2020）的 meta-GGA，`DFT(functional="r2scan")`：密度、其梯度及能带动能密度 τ = ½ Σ f \|∇ψ\|²（每个自旋）的交换和关联；配合模守恒赝势和 PAW 数据集。见[r2SCAN meta-GGA](../dft/functionals.md#the-r2scan-meta-gga) |
| 磁矩弛豫（relaxation of the moments） | 带自旋 DFT 的 `relax_moments`：近端步骤，用强度自适应的惩罚项将各磁矩保持在前一个场附近的场，直到能量对磁矩的负导数消失，用于在能量几乎相同的磁排布间游走的场。见[DFT](../dft/dft.md) |
| 补救（rescue） | DFT 的 `rescue=True`：未收敛的自洽场依次用更小的混合、另一种预条件子以及磁矩弛豫重新开始，直到某次收敛到同样的容差。见[补救自洽场](../dft/scf.md#rescuing-a-field) |
| 旋量（spinor） | 非共线自旋或自旋轨道耦合的能带，含自旋向上和向下分量，容纳一个电子；`ElectronicStructure.spinors`。见[电子结构](../dft/electronic-structure.md) |
| 磁群（magnetic group） | 带非共线自旋或自旋轨道耦合的 DFT 中：把每个原子的磁矩（轴矢量）变到其映射到的原子磁矩的晶体操作，以及结合时间反演使磁矩反向的操作；`DFT(symmetry=True)` 用它们约化 k 点，并把磁化强度按轴矢量对称化。见[非共线磁性](../dft/noncollinear.md#noncollinear-magnetism) |
| 磁各向异性、力定理（magnetic anisotropy, force theorem） | 磁体磁化沿一个方向与沿另一方向的能量差，来自自旋轨道耦合；按力定理（`ElectronicStructure.magnetic_anisotropy`），是带自旋轨道耦合的旋量在同一共线场势中、磁化转向各方向时能带自由能之差。见[磁各向异性](../dft/magnetic-anisotropy.md) |
| 标量相对论平均（scalar-relativistic average） | 全相对论赝势中每个 l 的 j = l + 1/2 和 l − 1/2 投影函数按权重 2j + 1 合并为一个，与 Quantum ESPRESSO 的 `average_pp` 相同：`DFT` 不带 `spin_orbit` 时对这类文件的处理 |
| 自旋螺旋、广义 Bloch 定理（spin spiral, generalized Bloch theorem） | 从原点晶胞到晶胞 **R** 处绕 z 转过 2π **q** · **R** 的磁矩，平面或锥形；不带自旋轨道耦合时，其旋量取自旋向上于平面波 **k** − **q**/2 + **G**、自旋向下于 **k** + **q**/2 + **G**，因此任意 **q** 的螺旋都可在其原子的晶胞中计算，密度和场取在随之旋转的坐标系中；`DFT(spin_spiral=q)`。`spiral_supercell` 构建含有整个波的磁矩的超胞。见[自旋螺旋](../dft/spin-spirals.md) |
| 交换相互作用、Heisenberg 模型（exchange interactions, Heisenberg model） | H = −Σ<sub>i≠j</sub> J<sub>ij</sub> **e**<sub>i</sub> · **e**<sub>j</sub> 中的 J（磁矩单位矢量上，每对计两次，J > 0 为铁磁）；铁磁体的 J 由网格上平面自旋螺旋的能量经傅里叶求和得到，并给出自旋波刚度以及平均场和无规相近似下的居里温度；`mdapy.properties.magnetism.exchange`。见[交换相互作用](../dft/exchange.md) |
| 星（star） | 晶体的对称操作相互变换的一组矢量。一个波矢星中的波矢（也可借助时间反演）能量和频率相同，因此每个星只计算一个；一个近邻星中的近邻距离相同、J 也相同，同一距离的近邻壳层可以含有几个星；[`exchange`](../dft/exchange.md) 的 `shells` |
| Dzyaloshinskii–Moriya 相互作用、螺旋化（Dzyaloshinskii–Moriya interaction, spiralization） | 无反演对称晶体中偏好磁矩某一旋转方向的自旋轨道耦合能量；对缓变磁矩，是小 **q** 平面螺旋（磁矩绕 **n** 转动）每晶胞能量 **n** · D **q** 的张量 D，单位 meV Å，或按体积用 mJ/m²；`mdapy.properties.magnetism.spiralization`。见[Dzyaloshinskii–Moriya 相互作用](../dft/dmi.md) |
| 自旋波刚度（spin-wave stiffness） | 小 **q** 自旋波能量 ħω = **q** · D **q** 中的 D，单位 meV Å²；`Exchange.stiffness`。见[交换相互作用](../dft/exchange.md) |
| 小分量（small components） | 全相对论 PAW 数据集全电子分波的小分量（`PP_AEWFC_REL`）：带 `spin_orbit` 时其密度加到单中心电荷上并转动其磁化强度，与 Quantum ESPRESSO 相同。见[非共线磁性](../dft/noncollinear.md#spin-orbit-coupling) |
| 多共线梯度修正（multi-collinear gradient correction） | 带非共线自旋的 DFT（PBE、PBEsol 和 HSE06）中：球面上每个方向 **e** 的交换梯度修正，取沿 **e** 的磁化强度对应的共线自旋 s = **m** · **e**，化为 x = 1 处的 d/dx [x E(x s)]（s 及其梯度一起缩放）并对方向平均；凡 **m** 共线处（任一符号）即为共线修正，在 **m** 消失和转向处光滑。MDAPY 在 |**m**| 低于密度的 0.3 倍时取它，在 0.5 倍以上时取沿 **m** 的共线修正，两者之间光滑加权：在那里平均收敛缓慢，而 |**m**| 没有尖点。见[非共线磁性](../dft/noncollinear.md#noncollinear-magnetism) |
| 光滑符号（smooth sign） | 带自旋轨道耦合、PBE 且初始磁矩平行的 DFT：梯度修正所取的沿其方向的磁化强度 \|**m**\| c (1 + s²/2 + 3s⁴/8 + 5s⁶/16)，c 和 s 是两者夹角的余弦和正弦，代替 Quantum ESPRESSO 沿该方向 **m** 的符号（`lsign`），后者在 **m** 穿过该方向时跳变。见[非共线磁性](../dft/noncollinear.md#spin-orbit-coupling) |
| 绝对磁化强度（absolute magnetization） | 带自旋的 DFT 中：晶胞内磁化密度绝对值的积分，单位为 Bohr 磁子，也计入在 `magnetization` 中相互抵消的磁矩；`DFT.last["absolute_magnetization"]`，日志的 `absolute` 列。以磁矩开始计算的原子每个低于 0.05 时磁矩丢失：`DFT.last["moments_lost"]` |
| 进程池与能带组（pools and band groups） | `DFT(comm=...)` 中：共同计算一个构型的进程（每个一块 GPU）；进程池分担自旋与 k 点的组合，池数是能整除进程数且不超过组合数的最大值，每个池中的进程（能带组）分担其能带的平面波：各持本征求解器基组的一部分，平面波上的乘积在组内求和 |
| NCCL | NVIDIA 的 GPU 间集合通信库（`pip install nvidia-nccl-cu12`），安装后在运行时加载：`DFT` 的能带组通过它传递求和、转置和共享块，每个进程用自己的 GPU；没有它时用 MDAPY 自己的传输 |
| 内存池（memory pool） | GPU 上的 DFT：CUDA 或 HIP 的流序分配器为运行中数组从设备预留并在数组间重复使用的内存；运行结束时把超出其各步用量的部分还给设备。`DFT.last["gpu_memory"]` 记录数组 `in_use`、池 `reserved` 和 `device` 上使用的量 |

## 性质 { #properties }

| 名称 | 含义 |
|---|---|
| 弹性常数（elastic constants） | (6, 6)（GPa），Voigt 顺序 xx、yy、zz、yz、xz、xy |
| 应力-应变系数（stress–strain coefficients） | 晶体在压强下的弹性常数，定义为微小应变引起的应力变化，也叫 Birch 系数；它们决定声速、模量和稳定性，MDAPY 的各个函数返回的都是它们。能量对 Lagrange 应变的二阶导数与它们相差压强项。见[压强下的弹性常数](../properties/elastic-pressure.md#which-constants-these-are) |
| 三阶弹性常数（elastic constants of third order） | (6, 6, 6)（GPa），单位体积能量对 Lagrange 应变的三阶导数：`ThirdOrderElasticResult.third`，来自 `third_order_elastic_constants` |
| 力学稳定性（mechanical stability） | 晶体的任何微小均匀应变都使焓升高：`ElasticResult.is_stable()`；随压强的变化见 `PressureElasticResult.stability`，即应力-应变系数的最小特征值（GPa），以及 `stability_limits()` |
| 尝试频率（attempt frequency） | 简谐过渡态理论中热激活事件的尝试频率，即初态频率之积除以鞍点稳定模式频率之积（THz）：`VineyardResult.prefactor`，来自 `vineyard_rate`，其 `rate(temperature)` 将它乘以 exp(−势垒 / k_B T)；也可由 `find_events` 和 `kinetic_monte_carlo` 的 `prefactor="vineyard"` 得到 |
| 弹性偶极子（elastic dipole） | 点缺陷的弹性偶极子，(3, 3)（eV）：负的体积乘以它在完美晶体盒子中留下的应力，推开晶体的缺陷为正：`ElasticDipoleResult.dipole`，来自 `elastic_dipole` |
| 晶界能（grain boundary energy） | 晶界给晶体增加的单位面积能量（J/m²），对晶粒平移和晶界处原子取最小：`GrainBoundaryResult.energy`，来自 `grain_boundary_energy`。见[晶界能](../properties/grain-boundary-energy.md) |
| 过剩体积（excess volume） | 晶界给晶体增加的单位面积体积（Å）：`GrainBoundaryResult.excess_volume` |
| 晶界处的原子数 [n] | 晶界处超出整数个点阵平面的原子，以一个平面原子数的分数表示，从 0 到 1：`GrainBoundaryStructure.excess_atoms`，来自 `grain_boundary_search`。见[晶界结构搜索](../properties/grain-boundary-search.md) |
| 退火（annealing） | 先在高温下做分子动力学，最后降温，让原子找到能量更低的结构，例如 `grain_boundary_search` |
| 有限尺寸修正（finite-size correction） | 带电缺陷的修正：加到其晶胞能量上以得到无限晶体中单个缺陷的能量，即点电荷与其镜像和背景在介质中的能量以及势的对齐：`FiniteSizeResult`，来自 `finite_size_correction`。见[带电缺陷](../properties/charged-defects.md) |
| 能带填充（band filling） | 带电缺陷中：晶胞中位于晶体导带底以上的电子和价带顶以下的空穴，它们不属于缺陷电荷；`band_filling` |
| 位点势（site potential） | 用窄高斯在原子周围平均的电子静电势能，`VolumetricField.at(positions)`（eV）；含缺陷晶胞与完美晶体之差显示缺陷的势 |
| 形成能（formation energy） | 某电荷态点缺陷的形成能：用储库中的原子和费米能级处的电子从完美晶体生成它所需的能量（eV）：`DefectFormationResult`，来自 `defect_formation_energy` |
| 电荷跃迁能级（charge transition level） | 缺陷两个电荷态形成能相等时的费米能级（价带顶以上的 eV）：`TransitionLevelsResult.level`，来自 `charge_transition_levels` |
| Huang–Rhys 因子（Huang–Rhys factor） | 缺陷光学跃迁在 0 K 产生的平均声子数，即各模式的 E q²/2ħ² 之和：`HuangRhysResult.total`，来自 `huang_rhys`，每个模式的为 `partial`。见[缺陷发光](../properties/luminescence.md) |
| Debye–Waller 因子（Debye–Waller factor） | 光学跃迁谱函数中零声子线所占的部分，0 K 时为 exp(−S)，S 为 Huang–Rhys 因子：`HuangRhysResult.debye_waller()`；在发光中每个光子按其能量的立方计权，所占部分更大，即 `LineshapeResult.zero_phonon_weight` |
| 零声子线（zero-phonon line） | 不产生声子的光学跃迁谱线（eV） |
| 正电子寿命（positron lifetime） | 固体中的正电子与电子湮没之前的平均时间（ps），在电子较少处（如空位）更长：`PositronLifetimeResult.lifetime`，来自 `positron_lifetime`。见[正电子寿命](../properties/positron-lifetimes.md) |
| 原子叠加（superposition of atoms） | 把固体的电子密度和势写成其各自由原子的密度和势之和；`positron_lifetime` 在其中求正电子的态 |
| 增强因子（enhancement factor） | 正电子处的电子密度与没有正电子时之比，正电子的吸引使它增大；它是密度及其梯度的函数，由 `positron_lifetime` 的 `functional` 给出 |
| 捕获速率（trapping rate） | 某一种陷阱捕获正电子的速率：陷阱浓度乘以比捕获率（1/ns）：`positron_trapping` 的 `rates` |
| ΔQ、ΔR | 两个电子态结构之间的差：位移平方和的平方根，带（amu<sup>1/2</sup> Å）或不带（Å）原子质量加权：`DisplacementResult.delta_q` 和 `delta_r`，来自 `configuration_displacement` |
| 位形坐标图（configuration coordinate diagram） | 两个电子态沿它们结构间直线路径的能量，对质量加权距离 Q（amu<sup>1/2</sup> Å）作图：`ConfigurationCoordinateResult`，来自 `configuration_coordinate` |
| 激活体积（activation volume） | 热激活事件（如空位跳跃）的激活体积：柔度与从初态到鞍点的弹性偶极子变化之积 S ΔP，(3, 3)（Å³），势垒按它与应力之积降低：`ActivationVolumeResult.volume`，来自 `activation_volume` |
| 弛豫体积（relaxation volume） | 点缺陷周围无应力晶体的体积变化；柔度与弹性偶极子之积 S P，(3, 3)（Å³）：`ElasticDipoleResult.relaxation_volume` |
| `force_constants` | 能量对两个原子位置的二阶导数，(n, nS, 3, 3)（eV/Å²），在晶胞原子与其超胞原子之间 |
| `ForceConstants` | 晶胞在超胞中的力常数：二阶 `second`，以及拟合得到的三阶 `third` 和四阶 `fourth`，来自力、数组或文件；`phonons()` 返回二阶力常数的 `Phonons` |
| `second` | `ForceConstants` 的二阶力常数，(n, nS, 3, 3)（eV/Å²），即 `Phonons` 的 `force_constants` |
| `third` | `ForceConstants` 的三阶力常数，(n, nS, nS, 3, 3, 3)（eV/Å³），能量对晶胞中一个原子和超胞中两个原子位置的三阶导数 |
| `cutoff_third` | `force_constants` 中：拟合三阶力常数时三个原子中任意两个之间的最大距离（Å） |
| `fourth` | `ForceConstants` 的四阶力常数，类型为 `FourthOrder`：对 Q 个四原子组，数组为 (Q, 3, 3, 3, 3)（eV/Å⁴），即能量对这四个原子位置的四阶导数 |
| `cutoff_fourth` | `force_constants` 中：拟合四阶力常数时四个原子中任意两个之间的最大距离（Å） |
| `supercell_second` | `ForceConstants` 中：二阶力常数与三阶的超胞不同时，二阶所用的超胞；见 `with_second` |
| 自由力常数（free force constants） | 力常数经晶体对称性、两原子交换和求和规则约束后剩下的独立分量；`force_constants` 拟合的 `parameters` |
| 位移超胞（displaced supercells） | 原子偏离格点的晶体超胞，其力给出力常数：沿一个轴移动一个原子（`"finite"`），或每个原子沿随机方向正负移动（`"random"`） |
| 键刚度（bond stiffness） | 沿（`longitudinal`）和垂直（`transverse`）于晶体化学键的弹簧，其刚度是键长的多项式，每对元素、每个近邻壳层各一，来自 `bond_stiffness`；其 `force_constants` 给出元素任意排布的声子 |
| 壳层（shell） | `bond_stiffness` 中：长度不超过其外半径且大于前一个半径的键，每一壳层有自己的弹簧 |
| `FORCE_CONSTANTS` | phonopy 的力常数文本文件（eV/Å²），紧凑格式（晶胞原子）或完整格式（超胞的每个原子）；`ForceConstants.write`、`read_force_constants` |
| `FORCE_CONSTANTS_3RD` | ShengBTE 的三阶力常数文本文件（eV/Å³）；`ForceConstants.write_third`、`read_third_order` |
| `FORCE_CONSTANTS_4TH` | FourPhonon 和 ShengBTE 的四阶力常数文本文件（eV/Å⁴）；`FourthOrder.write`、`read_fourth_order` |
| 频率（frequencies） | 振动频率，单位 THz；虚频用负数表示 |
| 波矢 `q`（wave vector） | 以晶胞倒格矢为单位：`(h, k, l)` 为 h **b**1 + k **b**2 + l **b**3，其中 **a**i · **b**j = 2π δij |
| `mesh` | 过 Γ 点网格沿每个倒格矢的波矢数 |
| `equivalent` | 每个原子对应的、按对称性与之等价的第一个原子 |
| `symmetry` | 声子和弹性常数是否使用 spglib 找到的晶体对称性：`True` 或 `False`；默认值 `None` 表示 `True` |
| `gibbs_energy` | 每原子 Gibbs 能（eV），含静态能量、振动自由能和压强乘体积 |
| `free_energy` | Helmholtz 自由能（eV）；`ThermalProperties` 中为振动的自由能，含零点能 |
| 模式 Grüneisen 参数（mode Grüneisen parameter） | 模式的 −(V/ω) dω/dV，来自 `Phonons.gruneisen` |
| 声子反折叠（unfolded phonons） | 把超胞（合金或含缺陷晶体）的模式放到小晶胞布里渊区中的路径上，每个模式在该处带有谱权重：`UnfoldedPhonons`，来自 `Phonons.unfold`。详见[声子反折叠](../properties/phonon-unfolding.md) |
| 纵向占比（longitudinal part） | 声子模式的动能中，沿波矢方向的运动所占的比例，纵波为 1，横波为 0：`ModeParts.longitudinal`，来自 `Phonons.mode_parts`。详见[声子](../properties/phonons.md#mode-parts) |
| 参与率（participation ratio） | 声子模式的 1/(n Σ P²)，其中 P 是 n 个原子各自在模式动能中的占比；所有原子的占比相同时为 1，只有一个原子运动时为 1/n，因此局域模的参与率很小：`ModeParts.participation_ratio`。详见[声子](../properties/phonons.md#mode-parts) |
| 不可约表示（irreducible representation） | 一个波矢处的模式：同一频率的模式在保持该波矢的晶体对称操作下怎样互相变换；在 Γ 处带有 Mulliken 标记，例如 T1u：`PhononIrreps`，来自 `Phonons.irreps`。详见[声子](../properties/phonons.md#irreducible-representations) |
| 自洽声子（self-consistent phonons） | 给定温度下，用某个简谐晶体的原子分布计算自由能，自由能最低的那个简谐晶体的声子，可用量子或经典统计：`SelfConsistentPhonons`，来自 `self_consistent_phonons`。详见[自洽声子](../properties/self-consistent-phonons.md) |
| 自由能曲率（free energy curvature） | 自洽声子的自由能对原子平均位置的二阶导数，对应晶体在该温度下的静态声子，晶体不稳定时出现虚频：`FreeEnergyCurvature`，来自 `SelfConsistentPhonons.curvature`。详见[自由能曲率](../properties/free-energy-curvature.md) |
| 气泡项（bubble） | 自由能曲率中只来自能量三阶导数的一项，会降低频率的平方：`FreeEnergyCurvature.bubble` |
| 热位移（thermal displacements） | 晶体每个原子由振动引起的 ⟨u<sub>α</sub>u<sub>β</sub>⟩（Å²），含零点运动，(T, n, 3, 3)，来自 `Phonons.thermal_displacements` |
| 热流（heat flux） | 原子在单位时间内通过单位面积携带的能量，(eV Å/ps) 乘体积，即 LAMMPS `compute heat/flux` 给出的量；Green–Kubo 热导率对其关联函数积分 |
| Green–Kubo 关系（Green–Kubo relation） | 把输运系数写成平衡态下某个关联函数对时间的积分：热导率用热流（`green_kubo`），粘度用应力（`viscosity`） |
| 剪切粘度（shear viscosity） | 流动液体中的剪切应力除以剪切速率（mPa s）：`viscosity` 返回的 `Viscosity.shear`。见[液体的粘度](../properties/viscosity.md) |
| 体积粘度（bulk viscosity） | 液体压强中与体积变化速率成正比的部分（mPa s）：`viscosity` 返回的 `Viscosity.bulk` |
| `kappa` | 声子在弛豫时间近似下或直接求解得到的热导率（W/(m K)），(T, 3, 3)，来自 `thermal_conductivity` |
| `thickness` | 二维薄片的厚度（Å），热导率按它计算，是 `thermal_conductivity` 的参数，例如石墨的层间距 3.35 Å。见[二维材料](../properties/sheets.md#thermal-conductivity) |
| `gamma` | `ThermalConductivity` 和 `PhononLineShapes` 中：三声子散射给出的每个模式自能虚部（THz），即其线宽的一半 |
| `gamma_four` | `ThermalConductivity` 中：与 `gamma` 相同的量，来自四声子散射（THz）。不使用 `four_phonons` 时为零 |
| 四声子散射、`four_phonons`（four-phonon scattering） | 一个声子分裂成三个、三个合并成一个，或两个变成另外两个的散射，由四阶力常数决定；`thermal_conductivity` 的参数。见[质量、边界与完整求解](../properties/heat-transport.md#four-phonons) |
| 自能、`self_energy`（self energy） | 声子的 Δ − iΓ（THz），是频率的函数：散射通过 Δ 使谱线移动，通过 Γ 使谱线展宽。`PhononLineShapes` 中是三阶力常数的气泡图，来自 `line_shapes`。见[声子的线形](../properties/phonon-line-shapes.md) |
| `shift_bubble` | `PhononLineShapes` 中：只由气泡图引起的声子频移，取在简谐频率处（THz），不含四阶力常数和热膨胀的贡献。见[声子的线形](../properties/phonon-line-shapes.md#what-the-shift-contains) |
| 声子的谱函数（spectral function of a phonon） | 一个模式的谱线形状，积分为 1：`PhononLineShapes.spectral`。见[声子的线形](../properties/phonon-line-shapes.md#definition) |
| `gamma_masses`、`gamma_boundary` | `ThermalConductivity` 中：与 `gamma` 相同的量，分别来自同一位点上原子质量的差别和样品的边界（THz） |
| `mass_variances`（质量方差） | 晶体某个位点上质量的方差除以平均质量的平方，来自同位素或合金；`thermal_conductivity` 的参数，也是 `mdapy.elements` 的函数 |
| `lifetimes` | 声子寿命（ps），1/(4π γ)，γ 是 `gamma`、`gamma_four`、`gamma_masses` 与 `gamma_boundary` 之和 |
| 直接求解（direct solution） | 用完整的碰撞矩阵求解声子的线性化 Boltzmann 方程，碰撞也能把热量传下去：`thermal_conductivity(method="direct")`。见[质量、边界与完整求解](../properties/heat-transport.md#direct-solution) |
| `mean_free_paths`（平均自由程） | 声子的群速度乘以寿命（Å），直接求解时是代替它的量，每个模式一个矢量 |
| 相干贡献、`kappa_coherences`（coherences） | Wigner 理论中，波在同一波矢的两个模式之间携带的热量（W/(m K)）。见[质量、边界与完整求解](../properties/heat-transport.md#coherences) |
| `sigma` | 高斯展宽的宽度，单位与被展宽的量相同，频率为 THz |
| `thermal_expansion` | 体积热膨胀系数（1/K） |
| `bulk_modulus` | 等温体模量（GPa） |
| `young_modulus` | 沿某方向拉伸且横向无应力时的应力与应变之比（GPa）；不给方向时为多晶的值 |
| `poisson_ratio` | 沿 `transverse` 方向的收缩与另一方向拉伸之比；不给方向时为多晶的值 |
| `linear_compressibility` | 单位静水压下沿某方向的相对缩短（1/GPa） |
| `universal_anisotropy` | 弹性常数的普适各向异性指数：各向同性晶体为零，否则为正 |
| 应力涨落法（stress fluctuations） | 由单次定容运行得到弹性常数：平均 Born 项，减去 V/kT 乘以维里应力的协方差，再加动能项；`md_elastic_constants(..., method="fluctuation")` |
| `direction`、`normal`、`transverse` | 弹性常数中：盒子坐标轴下任意长度的矢量 (3,) 或若干矢量 (N, 3)；拉伸或剪切方向、被剪切平面的法向、拉伸横向收缩的方向 |
| `extreme` | `"min"` 或 `"max"`：两个方向的量对第二个方向取最小或最大值 |
| 等温、绝热（isothermal, adiabatic） | 恒定温度下和恒定熵下（声波的）弹性常数 |
| `errors` | 分子动力学结果均值的标准误差，由块平均得到，单位同结果 |
| 相对质心（about the center of mass） | `SpatialBinning` 中与运动有关的归约：分箱内原子速度减去其质心速度，使分箱整体运动不计入热和应力 |
| 非解析修正、LO-TO 分裂（non-analytic correction, LO-TO splitting） | 由 Born 有效电荷和介电张量给极性晶体声子加上长程偶极-偶极力，使 Γ 点的纵向与横向光学模式分开（`Phonons.with_dielectric`）。见[声子](../properties/phonons.md#results) |
| 红外强度（infrared intensity） | Γ 点某模式的红外强度：晶胞偶极矩沿其简正坐标变化的平方，由 Born 有效电荷得到，e²/amu（`Phonons.infrared_intensities`）。见[声子](../properties/phonons.md#results) |
| 介电张量、Born 有效电荷（dielectric tensor, Born effective charges） | 用密度泛函微扰理论得到的绝缘体电子对均匀电场的响应：离子固定时的 ε∞，以及单位电场下每个原子所受的力（单位 e）（`DielectricResponse`，来自 `ElectronicStructure.dielectric`）。见[介电响应](../dft/dielectric.md#definition) |
| 介电函数（dielectric function） | 光频下的介电张量；虚部代表吸收，折射率、反射率和吸收系数由它得到（`DielectricFunction`，来自 `ElectronicStructure.dielectric_function`）。见[光学谱](../dft/dielectric-function.md) |
| 能量损失、等离激元（energy loss, plasmon） | 快电子或 X 射线光子在动量转移 **q** 处交给晶体价电子的能量：即损失函数 −Im 1/ε(**q**, E)，其中的尖峰是等离激元，即全部电子的集体振荡（`EnergyLoss`，来自 `ElectronicStructure.energy_loss`）。见[有限动量的能量损失](../dft/energy-loss.md) |
| 电子的动态结构因子（dynamic structure factor of the electrons） | S(**q**, E)，每个晶胞，单位 1/eV，表示晶胞中的电子吸收动量 **q** 和能量 E 的概率；可用 X 射线和快电子测量（`EnergyLoss.structure_factor`）。原子的动态结构因子是 `DynamicStructureFactor` |
| RPA 能量、精确交换（RPA energy, exact exchange） | 把泛函的交换和关联换成占据能带的精确交换和无规相近似（RPA）关联后的晶胞能量；RPA 关联由独立电子在虚频率下的响应得到，包含范德华吸引；使用 PBE 能带时记作 (EXX+RPA)@PBE（`RPAEnergy`，来自 `ElectronicStructure.rpa`）。见[精确交换与 RPA 能量](../dft/rpa.md) |
| 准粒子能量、GW（quasiparticle energy, GW） | 晶体从某条能带失去一个电子或得到一个电子的能量，也就是光电子能谱测量的量；两个带边的能量之差就是带隙。GW 近似从泛函的能带出发（G<sub>0</sub>W<sub>0</sub>@PBE），由精确交换和其他电子的屏蔽响应算出它（`QuasiparticleEnergies`，来自 `ElectronicStructure.gw`）。见[GW 准粒子能量](../dft/gw.md) |
| 重整化因子 Z（renormalization） | 加入或移走的电子留在准粒子中的份额，其余部分变成其他电子的激发（`QuasiparticleEnergies.renormalization`）。见[可疑的能量](../dft/gw.md#doubtful-energies) |
| 自由载流子、等离子体频率、阻尼（free carriers, plasma frequency, damping） | 金属费米面处的电子，受电场加速；ω<sub>p</sub>² 衡量它们的数量和轻重，阻尼 ħ/τ 衡量它们失去动量的快慢。见[光学谱](../dft/dielectric-function.md#the-damping-of-a-metal) |
| 动力学矩阵（dynamical matrix） | 晶胞能量对两个原子位移的二阶导数，位移随波矢 **q** 在晶胞间变化，即力常数的傅里叶和；除以质量后其本征值是 **q** 处声子频率的平方 |
| 波矢小群（small group of a wave vector） | 把波矢 **q** 变为其自身（相差一个倒格矢）的晶体操作；连同把它变为 −**q** 的操作（时间反演带回），它们把响应在 **q** 处的电子波矢和位移原子联系起来，使 `ElectronicStructure.phonons` 只需求解彼此不相关的部分。见[电子结构](../dft/electronic-structure.md#results)。 |
| NEMD | 非平衡分子动力学：冷热两个热浴驱动热流穿过晶体，热流除以两者间温度梯度即热导率，`nemd` |
| HNEMD | 均匀非平衡分子动力学：每个原子经其维里受一个小场推动，使热沿场流动；平均热流除以场即热导率，`hnemd` |
| 对流项（convective） | HNEMD 中：每个原子携带的能量 $\sum_i E_i \mathbf v_i$，场和热流的一部分，`hnemd(..., convective=True)` |
| 切换、λ（switching） | `Switch` 中：运行的势函数过渡为另一个，力为 (1 − λ) 倍前者加 λ 倍后者，λ 在运行中从 `start` 到 `stop`；二者能量差对 λ 的积分即自由能之差 |
| Einstein 晶体（Einstein crystal） | 每个原子用简谐弹簧 `Springs` 系在各自格点上，其自由能已知：固体自由能的参考体系 |
| Uhlenbeck–Ford 模型（Uhlenbeck–Ford model） | `UhlenbeckFord`，有限作用范围的软排斥 −ε ln(1 − exp(−r²/σ²))，其自由能已知：液体自由能的参考体系 |
| `heat_capacity` | 每原子热容（eV/K）：振动部分为定容，准谐近似中为定压 |
| 压强–温度相图（pressure-temperature diagram） | 由各相自由能得到的单元素在各压强和温度下的稳定相：`pressure_temperature_diagram`，其相界斜率用 Clausius-Clapeyron 关系给出。 |
| 下凸包，凸包上方能量 | 0 K 时各个成分上由若干相混合所能达到的最低形成能，以及某个相高出它多少（eV/atom）。位于凸包上的相是稳定相：`PhaseStability.above_hull`，由 `phase_stability` 得到。见[0 K 下的相稳定性](../properties/phase-stability.md) |
| 稳定区 | 某个相稳定时各元素化学势的取值范围，是一个多面体：`StabilityRegion`，由 `PhaseStability.stability_region` 得到 |

## 分析 { #analysis }

| 名称 | 含义 |
|---|---|
| `Result` | 分析返回对象的基类。 |
| 参考构型（reference） | 参考构型，例如原子应变分析中使用。 |
| 展开位置（unwrapped positions） | 按整数周期镜像移动过的位置，使团簇或分子不被周期边界切开，或沿轨迹使原子连续穿过边界；有 `image` 列时，为位置加上镜像标志乘以晶格矢量。 |
| 样条（spline） | 过数值点的曲线，相邻点之间为三次，一、二阶导数连续；直线上用 `Spline`，网格上用 `GridSpline`。 |
| 最小二乘（least squares） | 使残差（数值减曲线）平方和尽可能小的拟合，数值有标准差 σ 时各以 1/σ² 加权；`fit_polynomial`、`fit_surface`、`fit_curve`。 |
| 状态方程（equation of state） | 晶体能量作为体积的函数，含四个参数：极小处的能量和体积、该处的体模量及其对压强的导数；`fit_eos`。 |
| 时间间隔（lag） | 轨迹中两帧之间相隔的帧数。 |
| 时间平均（time average） | 某量在轨迹各帧上的平均；对原子列则逐原子平均。 |
| 时间序列（time series） | 轨迹每帧中的一个量，例如归约为一个数的某列。 |
| 归约（reduction） | 由原子某列的各值得到的一个数，如均值或总和；`reduce` 及其 `OPERATIONS`。 |
| 直方图（histogram） | 某列的值在等宽区间内的计数。 |
| 帧间差值（frame difference） | 原子某列相对参考帧的变化，原子按 id 匹配；列名为 `<name>_change`。 |
| 冻结值（frozen value） | 某列在参考帧中的值，由 `freeze` 赋给另一帧的原子；列名为 `<name>_frozen`。 |
| 平滑轨迹（smoothed trajectory） | 轨迹各帧的位置及其他实数在各帧周围的一个帧窗口上做平均。 |
| 轨迹线（trajectory line） | 原子在轨迹各帧中的路径，跨越周期边界时连续追踪。 |
| 漂移（drift） | 全部或部分原子质心在轨迹中的运动；`remove_drift` 平移各帧使质心保持在参考帧中的位置。 |
| 空间群（space group） | 把晶体映到自身的操作，来自 `SpaceGroup`：`number`（1 到 230）、`symbol`（Hermann–Mauguin 记号）、`rotations` 和 `translations`（笛卡尔坐标，Å） |
| 贯穿团簇（spanning cluster） | 经化学键与自身周期镜像相连、因而没有不被打断位置的团簇。 |
| 壳层、中心原子（shell, center） | Voronoi 分析中：中心原子是按 Voronoi 指数选出的原子（如二十面体中心），其壳层是胞中计数面对面的原子；`VoronoiConnections`。 |
| 相互穿插（interpenetrating） | 两个中心原子各位于对方的壳层中。不是近邻的中心原子按两个壳层共有的 1、2 或 3 个原子，分别为共顶点、共边或共面连接。 |
| 环（ring） | 经过互不相同原子的闭合成键路径；最短路径环中，没有任何两个原子经网络的距离比沿环更短。 |
| 共价键（covalent bond） | 距离小于两原子共价半径之和加 0.45 Å 的原子对，绘图时按此画键。 |
| 键长分布（bond length distribution） | 拓扑中各键长度（按最近周期镜像量取）的计数，总的和每对元素的。 |
| 磁结构因子（magnetic structure factor） | 每个原子按磁矩加权的结构因子 (1/N) \|Σ m_j exp(i q · r_j)\|²（μB²），在磁有序散射处出现峰：`StructureFactor(weight=...)` |
| 等值面（isosurface） | 盒子上的场（如原子某性质分箱后的值）等于某值处的曲面；它界定场高于该值的区域。 |
| 体素（voxel） | 沿盒矢量划分盒子的网格单元，带有场的值。 |
| 晶体团簇（crystal cluster） | 同一结构的相邻原子，其近邻可由晶格旋转相互映射：一个具有同一晶格坐标系的区域，即位错分析中连成的区域。 |
| 理想矢量（ideal vector） | 晶体团簇晶格坐标系中，完美无应变晶体里两个原子之间的矢量。 |
| 空间关联函数（spatial correlation function） | 某处原子某性质乘以距离 r 处另一性质的均值 ⟨P₁(0) P₂(r)⟩；两性质都等于 1 时即径向分布函数。 |
| 弹性应变（elastic strain） | 晶体原子周围晶格相对给定晶格常数理想晶体的应变，由把理想矢量映到其近邻的变形梯度得到；不含位错滑移。 |
| 好四面体（good tetrahedron） | Delaunay 剖分中六条边的理想矢量绕每个面之和为零的四面体：该处晶体映射到完美晶格。 |
| 界面网格（interface mesh） | 好四面体与其余部分之间的三角形，Burgers 回路在其上进行。 |
| Burgers 回路（Burgers circuit） | 沿界面网格边的闭合路径；各边理想矢量之和是它所围位错的 Burgers 矢量。 |
| 缺陷网格（defect mesh） | 围绕非位错缺陷的曲面：界面网格去掉位错线占用的三角形，并在其自由端封闭。 |
| 位错芯、芯原子（dislocation core, core atoms） | 位错线的 Burgers 回路所围的坏晶体：回路所占用的界面网格三角形后方、既非好四面体也非真空的四面体。其芯原子是这些四面体顶点上的原子（任意结构）。 |
| 微分位移（differential displacement） | 位错线方向上一列原子相对相邻一列移动了多少（相对完美晶体，扣除整数个 Burgers 矢量）；`DifferentialDisplacement`。其螺分量沿位错线，刃分量沿 Burgers 矢量的刃分量方向。 |
| Nye 张量（Nye tensor） | 原子处的位错密度（1/Å）：分量 [i, j] 是沿 j 的位错线单位面积的沿 i 的 Burgers 矢量；`NyeTensor`。 |
| 对应矩阵（correspondence） | 原子的矩阵，把到其近邻的矢量变为完美晶体中的矢量：弹性变形梯度的逆。 |
| 棱柱位错环、滑移位错环、层错环（prismatic、glide、faulted loop） | 棱柱位错环的 Burgers 矢量指向环面以外，环内多出或缺少一层原子，也就是间隙原子环或空位环；滑移位错环的 Burgers 矢量在环面内；层错环内有层错，例如 fcc 中的 Frank 环 1/3⟨111⟩。三种都可以用 `insert_dislocation_loop` 构建。 |
| 层错四面体（stacking-fault tetrahedron） | fcc 晶体中的一种空位团簇：四个面都是层错，六条棱上各有一条压杆位错；`insert_stacking_fault_tetrahedron`。 |
| 错排量（disregistry） | 位错滑移面上方原子面相对下方沿滑移面移动了多少：跨位错芯从 0 到 Burgers 矢量；`disregistry`。 |
| 广义层错能面、γ 面（gamma surface） | 晶体沿某平面按面内任意矢量滑移后单位面积的能量（原子沿法向弛豫）：以图呈现的广义层错能；`gamma_surface`。 |
| Peierls 应力（Peierls stress） | 0 K 下使直位错在晶体中运动所需的剪应力；Peierls 能量是无应力时移到下一排原子的势垒。`peierls_nabarro` 给出它们的数量级。 |
| 位错芯宽度（width of a dislocation core） | 错排量达到 Burgers 矢量四分之一和四分之三处之间的距离。 |
| 柔性边界（flexible boundary） | 含位错的胞中，外层原子不固定，而是像无限大简谐晶体中的原子那样跟随内层原子移动；`relax_dislocation`。 |
| 晶格 Green 函数（lattice Green function） | 简谐晶体中，某个原子受力时每个原子的位移，即力常数的逆。 |
| Burgers 矢量族（family of Burgers vectors） | 同一类 Burgers 矢量，分量顺序和符号任意，如 `1/2<110>` 或 `1/6<112>`。 |
| CA 文件（CA file） | OVITO 的晶体分析文件：盒子、结构及其 Burgers 矢量族、晶体团簇、带结点的位错线和缺陷网格，由 `DislocationResult.write` 写出、`read_dislocations` 读入。 |
| 形状因子（form factor） | 原子在某波数处散射 X 射线的强弱，q = 0 时约为电子数，随 q 减小；`xray_form_factors` |
| 速度自相关（velocity autocorrelation） | 对原子和时间原点平均的 **v**(t) · **v**(0)（Å²/ps²），其积分除以 3 是扩散系数；`VelocityAutocorrelation` |
| 振动态密度（vibrational density of states） | 由运动原子的速度得到的每 THz 每原子振动数，总数为 3，简谐晶体中即声子态密度；`VelocityAutocorrelationResult.dos` |
| 中间散射函数（intermediate scattering function） | F(**q**, t)，某波矢处密度的时间关联除以原子数；非相干（自）部分是每个原子与自身的关联；`DynamicStructureFactorResult.f`、`incoherent_f` |
| 动态结构因子（dynamic structure factor） | S(**q**, ν)（1/THz），F(**q**, t) 的频谱，由中子和 X 射线非弹性散射测量；`DynamicStructureFactor` |
| 自旋结构因子（spin structure factor） | 磁矩的 S(**q**, ν)（μ<sub>B</sub>²/THz），其垂直于磁矩轴分量的谱线即自旋波；`SpinStructureFactor` |
| 磁振子、自旋波（magnon, spin wave） | 绕轴依次转动的磁矩形成的波，能量 hν；线性理论中用 [`spin_waves`](../properties/spin-waves.md) 和 `Exchange.magnons`，由一段模拟得到时用 `SpinStructureFactor` |
| 线性自旋波理论（linear spin-wave theory） | 把磁结构的能量按磁矩的小转动展开到二阶，其量子是彼此没有相互作用的磁振子；对 0 K 下只有交换作用的铁磁体是精确的，对其他磁结构是 1/S 展开的领头阶；`mdapy.properties.magnetism.spin_waves`。见[自旋波](../properties/spin-waves.md) |
| 磁形状因子（magnetic form factor） | 磁性离子的磁化强度有一定的空间范围，它的中子散射因此随 **q** 的长度减弱，形状因子就是这个减弱因子；这里指自旋部分。见[形状因子](../properties/spin-waves.md#form-factors) |
| 原子跳跃（atomic jump） | 晶体中原子所在格点的改变，由 `AtomicJumps` 判定：原子进入另一个格点的芯区之前一直算在原格点上。见[原子跳跃](../analysis/jumps.md) |
| 芯区（core of a site） | 以格点为球心的球，默认半径是到最近邻格点距离的 0.4 倍，原子进入它才算换了格点 |
| 回穿、返回（recrossing, returns） | 最近格点的改变中不算跳跃的比例，以及被其格点上下一次跳跃撤销的跳跃比例；`AtomicJumpsResult` |
| 自 Van Hove 函数（self Van Hove function） | G<sub>s</sub>(r, t)，原子从起点经时间 t 后到达位置的密度，以距离分布 4πr² G<sub>s</sub>（1/Å）给出；`SelfVanHove` |
| 非高斯参数（non-Gaussian parameter） | 某时间内位移的 α₂ = 3⟨r⁴⟩ / (5⟨r²⟩²) − 1，高斯分布时为 0，原子运动越不均匀越大；`SelfVanHoveResult.non_gaussian` |
| 键取向关联（bond-orientational correlation） | G<sub>l</sub>(r)，距离 r 处两原子的键取向一致程度，由 Steinhardt 参数的球谐 q<sub>lm</sub> 得到：单晶中为 1，彼此毫不相关的环境间为 0；`BondOrientationalCorrelation`。 |
| 振动度（vibrality） | 固体各振动模式中某原子分量平方除以频率平方后求和：即低温下原子均方位移除以 k<sub>B</sub>T。玻璃软处大；`AtomicVibrations` 在运行中测量它。 |
| 非热准静态剪切（athermal quasistatic shear） | 小步剪切且每步后能量最小化：0 K 下的变形，慢于任何原子运动。 |
| 流（current） | Σ **v**<sub>j</sub> exp(−i**q** · **r**<sub>j</sub>)，沿 **q** 为纵向、垂直为横向，其频谱显示晶体的声子；`DynamicStructureFactor(currents=True)` |
| `WaveVectors` | 适合周期盒子的波矢，取在路径上、按长度分壳层或给定，分组后做平均 |
| `resolution` | 轨迹频谱的分辨率：展宽它的高斯半高全宽（THz），并决定最长时间间隔 1.5 / `resolution` |
| 散射长度（scattering length） | 原子核散射中子的强弱（fm），与 q 无关，不同同位素不同，部分为负（如 H 和 Ti）；`neutron_scattering_lengths` |
| 全散射（total scattering） | X 射线或中子测得的结构因子 S(q) 和对分布函数 G(r)，每对元素按形状因子或散射长度加权；`TotalScattering` |
| 漫散射（diffuse scattering） | 晶体在 Bragg 峰之间及周围散射的强度，来自化学短程有序、反相畴和原子位移，在倒易空间的立方体中；`DiffuseScattering` |
| 倒格子单位（reciprocal lattice units） | r.l.u.，晶格常数 a 的立方晶体中波矢 q = 2π (h/a, k/a, l/a) 的坐标 (h, k, l)；bcc 晶体的 Bragg 峰在 h + k + l 为偶数处，其 B2 超结构峰在 h + k + l 为奇数处，如 H = (1 0 0) |
| Laue 单位（Laue units） | 漫散射强度除以原子权重的方差，格点上原子种类随机时平均为 1 |
| 约化对分布函数（reduced pair distribution function） | G(r) = 4πρr[g(r) − 1]，即 q[S(q) − 1] 的傅里叶变换，全散射实验所报告的量 |
| 粉末衍射（powder diffraction） | 晶体粉末在每个角度 2θ（λ = 2d sin θ）处的散射强度，含 Lorentz 和偏振因子；`PowderDiffraction` |
| Lorentz 因子（Lorentz factor） | 1 / (sin²θ cos θ)，粉末把每个波矢的强度分散到其 2θ 锥面上；`lorentz` |
| 偏振因子（polarization factor） | 1 + cos² 2θ，非偏振 X 射线束在 2θ 处的散射；`polarization="unpolarized"`，偏振方向垂直于散射面的束流和中子则没有偏振因子 |
| 反常项（anomalous terms） | f′ 和 f″，元素在吸收边附近 X 射线形状因子的变化，某能量下 f(q) + f′ + i f″（电子单位），取自 Henke 等的表；`anomalous` |
| Friedel 对（Friedel pair） | 波矢 q 与其相反的 −q，实权重对它们散射相同；反常项使无对称中心的晶体对它们散射不同，即 Bijvoet 差 |
| 部分强度（partial intensity） | 元素 s 和 t 原子振幅的 Re(A<sub>s</sub> A<sub>t</sub>\*)；任意权重将它们相加即 q 和 −q 的强度；`DiffuseScatteringResult.partial` |
| 粉末剖面（powder profile） | 原点周围倒易空间立方体内的强度对方向平均：Bragg 峰之间的球壳上平均值，以及 h² + k² + l² 相同的每族 Bragg 峰之和；`PowderProfile`，来自 `DiffuseScatteringResult.powder` |
| 非均匀快速傅里叶变换、NUFFT（non-uniform fast Fourier transform） | 任意位置原子在盒子整数模式上的求和：用核函数把它们铺到细网格上再对网格做快速傅里叶变换，在给定容差内；`method="nufft"` |
| Laue 图像（Laue picture） | 单晶在宽能带 X 射线束中产生的斑点图，每个反射各自取用满足条件的能量；带 `spectrum` 的 `XrayBeam`。见[X 射线探测器图像](../analysis/xray-detector.md) |
| 扩展 X 射线吸收精细结构（EXAFS） | 吸收边以上吸收系数的振荡，来自近邻把电子波散射回吸收原子；`EXAFS`。见 [EXAFS](../analysis/exafs.md) |
| 多重散射（multiple scattering，EXAFS） | 电子先后经两个或更多原子散射再返回的路径；`EXAFS` 的 `multiple_scattering` |
| S0² | 其他电子对空穴的响应使 EXAFS 减弱的常数因子，通常为 0.7 到 1；`EXAFS` 的 `amplitude` |
| 渐变权重（taper） | 原子的平滑权重，在盒子的周期性端面上为零，用来去掉这些端面在图像中造成的条纹；`DetectorDiffraction` 的 `taper` |
| 电子衍射、SAED（electron diffraction, SAED） | 选区电子衍射：透射电子显微镜的电子在屏上形成的斑点或环，即 Ewald 球上的倒格矢；`ElectronDiffraction` |
| Ewald 球（Ewald sphere） | 过倒易空间原点、半径 1/λ、球心沿晶带轴在 1/λ 处的球面，位于其上的矢量散射波长为 λ 的束流 |
| 晶带轴（zone axis） | 电子束穿过晶体的方向，沿它的晶面产生图中的斑点；以晶胞的 [uvw] 表示 |
| 电子散射因子（scattering factor of electrons） | 原子在某波数处散射电子的强弱（Å），随 q 下降快于其 X 射线形状因子；`electron_form_factors` |
| 多片层法（multislice method） | 快电子穿过样品的算法：每个平面按投影势改变波的相位，平面之间自由传播；`TransmissionMicroscopy` |
| 键合势（bonding potential） | 化学键对晶体静电势的改变：DFT 的密度减去自由原子的密度，再分给各个原子；`BondingPotential` |
| 出射波（exit wave） | 电子离开样品表面处的波，还没有经过透镜；`ExitWave` |
| 高分辨透射电子显微术（HRTEM） | 出射波经物镜形成的干涉像，能看到原子柱；`ExitWave.image` |
| 会聚束衍射（convergent beam diffraction, CBED） | 电子束聚焦在样品一点上的衍射花样，每个斑点展开成一个圆盘；`ConvergentBeamDiffraction` |
| 离焦量（defocus） | 透镜焦点在样品出射面之前多远，欠焦为正；`Lens` |
| 球差（spherical aberration, C<sub>S</sub>） | 透镜对大角度射线偏折过强的系数，即波前的 C30；`Lens` |
| 衬度传递函数（contrast transfer function） | 样品在每个波矢处的弱相位在像中有多强、符号如何；`Lens.contrast_transfer` |
| 扫描透射电子显微术（STEM） | 会聚的探针在样品上逐点移动，后面的探测器记录电子数；`ScanningMicroscopy` |
| 高角环形暗场像、环形明场像（HAADF, ABF） | 前者来自大角度的环形探测器，重原子亮；后者来自探针圆盘以内的环形探测器，也能看到轻原子；`Scan.image` |
| 积分质心、积分差分相位衬度（iCOM, iDPC） | 样品的相位，由样品后面电子的质心积分得到，或由探测器各分区之差积分得到；`Scan.phase` |
| 4D-STEM | 扫描中每一点的衍射花样；`Scan.patterns` |
| 衍射衬度（diffraction contrast） | 只用晶体的一束电子成像时缺陷的衬度：缺陷附近弯曲的晶面衍射的电子更多或更少；`DiffractionContrast` |
| 双束条件（two-beam condition） | 只有透射束和一个反射较强的晶体倾角；`DiffractionContrast.reflections` |
| 偏离参量（excitation error） | 反射沿晶带轴方向到 Ewald 球的距离 s，单位 1/Å，在球内为正，满足 Bragg 条件时为 0；`excitation_error` |
| 消光距离（extinction distance） | 满足 Bragg 条件时，电子从透射束转到反射再回到透射束所经过的厚度；`DiffractionContrast.extinction_distance` |
| 原子探针层析（atom probe tomography，APT） | 在强电场下让针尖样品的原子逐个离开的分析方法：离子在探测器上的击中点给出元素，重构后得到原子的位置；`mdapy.analysis.atom_probe`。见[原子探针层析](../analysis/atom-probe.md) |
| 蒸发场（evaporation field） | 原子以离子形式离开表面时的电场（V/Å；1 V/Å = 10 V/nm）；`evaporate` 的 `evaporation_fields` |
| 针身（shank） | 针尖球冠以下的锥形部分；`cut_tip` 的 `shank_angle`，长度由 `evaporate` 的 `shank` 指定 |
| 图像压缩因子（image compression factor，ξ） | 探测器上的击中点相当于从一点投影而来，ξ 说明这一点在球冠中心后方多远：1 表示在中心，2 表示在球的另一侧；`reconstruct` 的 `compression` |
| 场因子（field factor） | 针尖的电压除以半径和电场；`reconstruct` 的 `field_factor` |
| 弱束法（weak-beam method） | 用偏离参量很大的反射成暗场像，只有位错附近弯曲很强的晶面是亮的 |
| 冻结声子（frozen phonons） | 对振动原子的多个构型平均强度，电子穿过时原子看作静止；`vibrations`，或模拟的各帧 |

## 图片 { #pictures }

| 名称 | 含义 |
|---|---|
| 配位多面体（coordination polyhedron） | 原子近邻的凸包，例如钙钛矿中钛周围的氧八面体。 |
| 矢量箭头（vector arrow） | 从原子沿其某矢量（如位移、速度或力）画出的箭头：箭杆和箭头，箭头宽度和长度分别为箭杆半径的 2.5 倍和 4.5 倍。 |
| 颜色列（color column） | 体系的 `color` 列，(N, 3) sRGB，取值 0 到 1，由 `color_coding`、`color_by_type` 和 `assign_color` 设置，`render` 默认按它绘制；`radius` 列同样设定半径。 |
| 色图（colormap） | 数值到颜色的映射，是 `COLORMAPS` 之一：按 OVITO 方式计算的 rainbow、viridis、magma、jet、hot、blue_white_red 和 gray，以及 plasma、coolwarm 和用于离散值的 `labels`。 |
| 标签颜色（label colors） | `LABEL_COLORS`，十二种区分明显的颜色，按顺序分给按类型着色或用离散色图 `labels` 着色的列值。 |
| 类型颜色（type colors） | `TYPE_COLORS`，按顺序分给没有元素名的原子类型的九种颜色，绘制时由 `atom_names` 命名为 `Type 1`、`Type 2` 等。 |
| 全局光照（global illumination） | 经其他表面反弹后到达某表面的光，图片的 shiny 样式对它进行追踪。 |
| 显示图片（showing a picture） | `show_image` 把 `render` 的图片或文件显示在 notebook 页面上。 |
| 图片样式（style of a picture） | 光照、阴影、环境光遮蔽和轮廓线的组合：fast（类似 OVITO 视口）、matte（类似其 Tachyon 渲染器）、shiny（仿其 OSPRay 渲染器）或 flat（带轮廓线，如 ASE 画原子）。 |
| 高光（highlight） | 灯光经表面反射到观察者的光：球面上的亮斑。 |
| 金属度（metalness） | 从 0 到 1，表面像金属的程度：漫反射更少，高光呈其自身颜色。 |
| 软阴影（soft shadow） | 有一定大小的光源投下的阴影：光源完全被遮处暗，部分被遮处渐淡。 |

## MLIP { #mlip }

| 名称 | 含义 |
|---|---|
| 训练集（training set） | 带参考能量、力和维里的构型（通常来自 DFT），扩展 XYZ 格式，用于拟合机器学习势。 |
| SOAP | 原子位置的光滑重叠：原子近邻高斯密度的功率谱，一种描述其局域环境的描述符，旋转、平移或重排原子时不变。 |
| MIRAP | mirap 的矩不变径向-角度势：由每个原子近邻按距离和方向的矩构成不变量，输入网络，可选传递近邻特征的消息层和按元素比例混合的成分专家；`MIRAP` 读取其模型文件 |
| 成分专家（composition experts） | MIRAP 网络某些层的多组权重，按小型门控网络由体系元素比例算出的权重混合为一组 |
| 消息层（message layer） | MIRAP 中：把截断半径内近邻的特征加到每个原子特征上的层，使能量作用距离超过截断半径 |
| 描述符（descriptors） | 机器学习势网络的逐原子输入，(N, dim)，如 `NEP.descriptors` 和 `MIRAP.descriptors` 的结果 |
| 结构描述符（structure descriptor） | 一个构型中原子描述符的平均值，每个构型一个点。 |
| 最远点采样（farthest point sampling） | 逐个选点，每次选离已选点最远的点。 |
| 主成分（principal components） | 一组点（如结构描述符）分布最分散的方向；`principal_components` 把点投影到上面。 |
| 标签（label，训练集的） | 一个构型的参考能量、力或维里，通常来自 DFT，模型训练以预测它。 |
| parity 图（parity plot） | 模型预测值对标签的散点图，每点一个；一致时落在对角线上。 |
| 模型委员会（committee） | 同一体系的多个模型，如用不同随机种子训练的模型；预测的离散度标示训练不足之处。 |
| 模型偏差（model deviation） | 一个构型各原子中委员会力离散度的最大值，DP-GEN 按它挑选构型。 |
| 新颖度（novelty） | 描述符空间中一个构型到训练集中最近构型的距离。 |
| 主动学习（active learning） | 多轮的标注、训练和用模型做分子动力学，再标注这些运行中的构型：`ActiveLearning`。 |
| 外推等级（extrapolation grade） | 某局域环境用张成最大体积（MaxVol）的训练环境为基展开时的最大系数：在其内不超过 1，在外大于 1。一个构型的外推等级是其最差原子的值。 |
| `max_grade` | 外推等级超过它时，主动学习的一次运行不再提供构型；None 表示不使用等级的循环，不使用 mirap 程序时默认为 None。 |
| `closest`、`hottest` | 主动学习中：运行得以继续的两原子间最小距离（以共价半径之和的倍数表示）和最高温度。 |
| `explore`、`starts` | 主动学习中：用模型运行分子动力学的函数，以及其起始结构。 |
| 验证（validation） | 势函数的验证：把它给出的性质与参考值比较，各有容差：`Validation`。 |
| 检查（check） | 验证中的一个函数，用计算器给出晶体的若干数值及其单位和容差：`Check`。 |
| 状态（state） | 验证中：温度、压强以及晶体或其液体，检查在此状态下运行分子动力学。 |
| 参考（reference） | 验证中与势函数比较的计算器或已知数值，通常是其标签所用的 DFT。 |
| QUESTS | 由原子到其最近邻及近邻之间距离构成、与元素无关的局域环境描述符，以及为之定义的描述符集度量：熵和信息增益。 |
| 数据集的熵（entropy of a set） | 一组点（如训练集原子的描述符）覆盖描述符空间的多少：全部相同时为零，任意两点都不接近时为点数的对数。 |
| 信息增益（information gain） | 一个点给描述符空间中一组参考点增加的信息，即 QUESTS 的微分熵：在参考点之中为负，远离它们为正，在那里用它们训练的模型是外推。 |
| 生成结构（generated structure） | 无需模型生成的训练集小周期晶胞，或真空中的平板或团簇：随机晶胞的原子、盒子和元素在提高数据集描述符熵的同时被移动。 |
| 生成集的熵（entropy of a generated set） | 其原子缩放描述符协方差行列式对数的一半，即它们高斯分布的熵（单位 nat），`generate_structures` 随每个保留结构提高它，并在 `GeneratedStructures.entropy` 中给出。 |

## 逐原子性质 { #per-atom-properties }

列名用小写 snake_case。矢量存为一列长度为 3 的定长数组，名称用复数。

| 列 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `positions` | (3,) float64 | Å | 位置 |
| `velocities` | (3,) float64 | Å/ps | 速度 |
| `forces` | (3,) float64 | eV/Å | 力 |
| `element` | element | | 化学符号 |
| `type` | int32 | | LAMMPS 原子类型，从 1 开始 |
| `id` | int64 | | 原子 ID，从 1 开始 |
| `molecule` | int64 | | 分子 ID（LAMMPS 的 molecule-ID）；来自 `ChemicalSpecies` 时按尺寸从大到小从 1 编号 |
| formula | str | | 分子的 Hill 顺序化学式，如 `H2O`、`CO2`、`H3N` |
| `type_label` | str | | 原子类型名称，例如力场类型 |
| `mass` | float64 | amu | 质量 |
| `charge` | float64 | e | 电荷 |
| `hirshfeld_charge`、`hirshfeld_moment` | float64, float64 | e, Bohr magneton | 原子的 Hirshfeld 电荷（价电子数减去其分得密度中的电子数），有自旋时还有其分得的磁化强度；每个点按自由原子密度的比例分配（`DFT(hirshfeld=True)`） |
| `bader_charge`、`bader_volume`、`bader_moment` | float64, float64, float64 | e, Å³, Bohr magneton | 原子的 Bader 电荷、体积和磁矩：取其周围密度吸引域（`DFT(bader=True)`、`ElectronicStructure.bader`） |
| `lowdin_electrons`、`lowdin_moment` | float64, float64 | 1, Bohr magneton | 按 Löwdin 方法计数的原子赝轨道中的电子数及其磁矩（`ElectronicStructure.populations`） |
| `born_charges` | (3, 3) float64 | e | Born 有效电荷，原子所受力对均匀电场的导数：行为电场方向，列为力方向 |
| `magmoms` | float64 或 (3,) float64 | Bohr magneton | 磁矩，沿 z 的数或矢量；带自旋 DFT 中为原子周围球内的磁矩（[磁矩标签](../dft/constraints.md#labels-of-the-moments)） |
| `mforces` | float64 或 (3,) float64 | eV/Bohr magneton | 磁矩上的力，即能量对磁矩的负导数 |
| `image` | (3,) int32 | | 周期镜像标志 |
| `atom_name` | str | | 原子在残基中的名称，如 PDB 文件中的 `CA` |
| `residue`、`residue_number` | str, int64 | | 原子所在残基的名称和编号，如 PDB 文件中 |
| `movable` | (3,) bool | | 原子能否沿 x、y、z 移动（VASP 的选择性动力学（selective dynamics）） |
| `cna_structure`、`ptm_structure`、`ackland_jones_structure`、`diamond_structure`、`chill_plus_structure` | int8 | | 识别方法给出的结构类型，以方法命名；类型名称由结果给出 |
| `grain` | int64 | | `GrainSegmentation` 给出的原子所在晶粒，按尺寸从大到小从 0 编号；-1 表示不属于任何晶粒 |
| `planar_fault` | int8 | | `PlanarFaults` 给出的 fcc 晶体面缺陷类型：非 hcp、其他 hcp、内禀层错、共格孪晶界、多层层错、外禀层错 |
| `csp` | float64 | Å² | 中心对称参数 |
| `cnp` | float64 | Å² | 共近邻参数 |
| `coordination` | int64 | | 近邻数；`coordination_<element>` 统计某一元素的近邻 |
| `q4`、`q6`、… | float64 | | Steinhardt 序参数，选项体现在名称中：`q4_average`、`q4_voronoi`、`q4_average_voronoi`、`q4_voronoi_weighted` |
| `solid`、`solid_bonds` | bool, int32 | | 原子是否为类固体，及其类固体键数（Steinhardt `solid=True`） |
| `cluster` | int64 | | 成键原子团簇（`ClusterAnalysis`）或相连中心原子网络，其他原子为 −1（`VoronoiConnections`），按尺寸从大到小编号 |
| `surface` | bool | | 原子是否位于固体表面（`SurfaceMesh`，`surface=True`） |
| `dxa_structure`、`dxa_crystal_cluster` | int8, int64 | | 位错分析（`DislocationAnalysis`）中原子的结构及其晶体团簇，无则为 −1 |
| `dxa_core_atoms` | int64 | | 位错芯包含该原子的位错线（线的索引），无则为 −1，需 `core_atoms=True`（`DislocationAnalysis`） |
| `voronoi_volume`、`voronoi_coordination`、`cavity_radius` | float64, int64, float64 | Å³, , Å | Voronoi 胞的体积和与原子共享面的数目，以及到其最远顶点的距离 |
| `entropy` | float64 | k<sub>B</sub> | 对熵指纹，选项体现在名称中：`entropy_average`、`entropy_local_density`、`entropy_average_local_density` |
| `temperature` | float64 | K | 原子及其近邻的温度 |
| `lindemann` | float64 | | 原子在轨迹上的 Lindemann 指数 |
| `vibration` | float64 | Å² | 运行中原子相对其平均位置的均方位移（`AtomicVibrations`） |
| `displacement`、`displacement_magnitude` | (3,) float64, float64 | Å, Å | 原子相对参考构型的位移及其长度（`AtomicDisplacement`） |
| `site`、`occupancy` | `index_dtype`, int64 | | 原子最近的参考格点，以及其上的原子数 |
| `ptm_rmsd`、`ptm_interatomic_distance` | float64 | , Å | 与多面体模板匹配最佳模板的偏差，及其晶格的最近邻距离 |
| `ptm_orientation` | 4 float64 | | 局域晶格相对其标准取向的旋转，四元数 (x, y, z, w) |
| `ptm_deformation_gradient` | 9 float64 | | 局域晶格的弹性变形梯度，按行排列 |
| `ptm_ordering` | int8 | | 多面体模板匹配给出的局域晶格化学有序 |
| `sublattice`、`sublattice_spin` | int8, int8 | | bcc 晶体原子的亚晶格（立方胞角点为 +1、体心为 −1），以及它乘以元素分组的 +1 或 −1，其他元素为 0（`SublatticeOrder`） |
| `sublattice_order`、`sublattice_domain` | float64, int8 | | 原子位点周围立方体内亚晶格自旋的平均值，及其反相畴：超过阈值为 +1 或 −1，之间为 0（带 `radius` 的 `SublatticeOrder`） |
| `shear_strain`、`volumetric_strain`、`d2min` | float64 | , , Å² | 相对参考构型的 von Mises 原子应变和体积原子应变，以及非仿射位移平方 |
| `elastic_strain`、`elastic_volumetric_strain` | float64, (3, 3) 和标量 | | 晶体原子相对理想晶体的弹性应变（空间坐标系中）及其迹的三分之一 |

## 参数 { #parameters }

| 概念 | 名称 | 不使用 |
|---|---|---|
| 截断半径（Å） | `cutoff` | `rc`, `r_cut` |
| 每对元素的截断半径 | `cutoffs`，(str, str) 到 float64 的 dict | `rc_dict` |
| DFT 平面波的动能截断能（eV），即 VASP 的 ENCUT | `encut` | `cutoff`, `ecutwfc` |
| k 点网格的最大间距（1/Å，含 2π），即 VASP 的 KSPACING | `kspacing` | `kpoint_density`, `kdens` |
| DFT 原子的初始磁矩（Bohr 磁子），共线自旋为数，非共线为 (N, 3) 矢量 | `magmoms` | `magmom`, `starting_magnetization`, `noncolin`, `angle1`, `angle2`, `LNONCOLLINEAR` |
| DFT 原子磁矩保持在 `magmoms`（非共线自旋的矢量）以及约束强度（eV 每 Bohr 磁子²） | `constrain_moments`, `constraint_strength` | `constrained_magnetization`, `lambda`, `I_CONSTRAINED_M` |
| DFT 晶胞总磁矩固定在某值（Bohr 磁子），每个自旋有自己的费米能级 | `total_magnetization` | `tot_magnetization`, `NUPDOWN`, `fixmagmom` |
| DFT 占据数的展宽及其宽度（eV） | `smearing`, `sigma` | `ismear`, `degauss` |
| DFT 的电子温度（K） | `electron_temperature` | `electronic_temperature`, `t_e`, `tel` |
| Dudarev 的 DFT+U：每种元素的赝轨道和 U（eV） | `hubbard`，str 到 (str, float64) 的 dict | `ldau`, `hubbard_u`, `U` |
| DFT 的自旋轨道耦合，用全相对论赝势的旋量 | `spin_orbit`, bool | `lspinorb`, `LSORBIT`, `soc` |
| DFT 自旋螺旋的波矢，倒格矢的分数 | `spin_spiral`, (3,) float64 | `LSPIRAL`, `QSPIRAL`, `qss` |
| DFT 密度混合的预条件子：Kerker 的，或费米能级处局域态密度的 | `preconditioner`, `"kerker"` 或 `"ldos"` | `mixing_mode`, `imix` |
| DFT 自洽场的运算精度：双精度、先单后双，或由 GPU 决定 | `precision`, `"double"`、`"mixed"` 或 `"auto"` | `fp32`, `single_precision` |
| DFT 在 GPU 上运行谁的内核：MDAPY 自己的，或全程用厂商的 GPU 库 | `kernels`, `"mdapy"` 或 `"vendor"` | `backend`, `fft`, `library`, `use_cufft` |
| 最近邻个数 | `num_neighbors` | `k`, `N`, `nnn` |
| 所构建盒子中的原子数 | `num_atoms` | `atoms`, `natoms` |
| 每个团簇、晶粒或环的原子数 | `sizes` | `size`, `cluster_size` |
| 参与平均的帧数 | `num_frames` | `frames`, `nframes` |
| 描述符的近邻作用范围，即其截断半径和高斯尾部（Å） | `reach` | `cutoff`, `r_cut` |
| 一起读取的文件所在文件夹 | `directory` | `folder` |
| 直方图区间数 | `bins` | `nbin`, `nbins` |
| 距离分布（Å）、波数分布（1/Å）的上限 | `cutoff`, `q_max` | `rc`, `r_max`, `k_max` |
| 计算某量的方法 | `method` | `mode` |
| 按原子序数排列的每对或每个三元组元素的结果 | `partial[a, b]` 与 `pair(a, b)`；`partial[a, b, c]`（顶点为 `a`）与 `triplet(a, b, c)` | `rdf_partial`, `adf` |
| 随机种子 | `seed`（int64 或 `numpy.random.Generator`） | `random_seed` |
| 元素列表 | `elements` | `element_list` |
| 元素比例 | `fractions` | `element_ratio` |
| 晶体结构 | `structure` | `lattice_type` |
| 晶格常数（Å） | `a`, `c` | `lattice_constant` |
| 盒矢量方向对应的晶向 | `orientation` | `miller1`, `miller2`, `miller3` |
| 沿盒矢量的周期数 | `repeat` | `nx`, `ny`, `nz` |
| 按索引或掩码选的原子，或随机选取的个数 | `atoms=`, `count` | `index`, `num` |
| 按条件保留原子、按索引取原子、排序原子 | `System.filter`, `System.gather`, `System.sort` | `take`, `slice` |
| 保留某些列、删除某些列、重命名 | `System.select`, `System.drop`, `System.rename` | `keep`, `remove` |
| 位错的 Burgers 矢量（Å）、位错线和切割面法向 | `burgers`, `line`, `normal` | `b`, `xi`, `n` |
| 立方晶体的弹性常数，(C11, C12, C44) 或 (6, 6) | `elastic` | `C11`, `C12`, `C44` |
| 位错的 Shockley 不全位错间距（Å） | `dissociation` | `partial_distance` |
| 位错圆柱固定外壳的厚度（Å） | `fixed` | `fix_width` |
| 晶格的近邻壳层 | `shells` | `nshell` |
| 按距离或个数划分的近邻壳层 | `cutoff=(r1, r2, …)`, `num_neighbors=(n1, n2, …)` | `rc_list`, `shell_number` |
| 晶粒的种子点或其数目 | `grains` | `seed_number`, `seed_position` |
| 预先构建的近邻列表 | `neighbors=`（仅关键字参数） | |
| 轨迹的各体系 | `frames` | `pos_list`, `traj` |
| 对所有时间原点平均 | `window`（bool） | `mode` |
| 最小 Voronoi 面（Å²）、占胞表面积比例、最短边（Å） | `face_threshold`, `relative_face_threshold`, `edge_threshold` | `area_threshold` |
| 共享 Voronoi 面的近邻 | `voronoi=True` | `use_voronoi` |
| 按其面的面积加权的近邻 | `weighted=True` | `use_weight` |
| Voronoi 胞的面 | `faces=True` | |
| Voronoi 胞的形状 | `polyhedra=True` | `cell_info` |
| 对分箱内原子的归约 | `reduction`（`mean`, `sum`, `density`, `min`, `max`） | `operation` |
| 保留另一侧原子、平面附近薄层（Å） | `invert`, `width` | `reverse`, `slab_width` |
| 用盒矢量中的 Miller 指数表示的平面，或经过某点的平面 | `miller=True`, `through` | `miller_indices`, `center` |
| 位移的最近周期镜像 | `minimum_image=True` | `minimum_image_convention` |
| 表面网格探针球半径（Å）、光滑步数 | `radius`, `smoothing` | `probe_radius`, `smoothing_level` |
| 固体和空区域（含孔洞） | `regions=True` | `identify_regions` |
| 表面上的原子 | `surface=True` | `select_surface_particles` |
| 位错分析的晶体、最长 Burgers 回路、跟踪线时额外的边数、仅全位错 | `crystal`, `circuit_length`, `stretch`, `perfect_only` | `input_crystal_structure`, `trial_circuit_length`, `circuit_stretchability`, `only_perfect_dislocations` |
| 位错线点的稀疏度、线和缺陷网格的光滑步数 | `point_separation`, `smoothing`, `mesh_smoothing` | `line_point_separation`, `line_smoothing_level`, `defect_mesh_smoothing_level` |
| 位错分析中低 c/a 的 hcp | `low_ca_ratio` | `low_ca_ratio` |
| 同时给出位错分析的界面网格 | `interface_mesh=True` | `output_interface_mesh` |
| 同时给出位错芯原子及各自所属的线 | `core_atoms=True`, `core_atoms` | `mark_dislocation_core_atoms`，粒子性质 `Dislocation` |
| 矢量箭头：矢量、缩放、箭杆半径、颜色、箭头指向原子 | `vectors`, `vector_scale`, `vector_radius`, `vector_color`, `vector_alignment` | `scaling`, `width`, `arrow_width`, `reverse` |
| 图片中的折线：点、半径、颜色、在周期面处切断 | `lines`, `line_radius`, `line_color`, `wrap_lines` | `width`, `wrapped_lines` |
| 穿过周期边界追踪原子 | `unwrap`（bool） | `wrapped`, `unwrapped` |
| 参考构型 | `reference=` | `ref` |
| 其原子被轨迹各帧移动的体系 | `topology=` | `topology_file`, `data` |
| 进度回调、取消 | `progress=`, `cancel=`（仅关键字参数） | |
| 保存帧的间隔 | `save_every` | `dump_freq`, `interval` |
| 运行、最小化或 DFT 自洽场的日志，及其行间隔 | `log`（路径或流）、`log_every`；分子动力学的行随 `thermo`，DFT 的行是其迭代步 | `logfile`, `log_file`, `verbose` |
| 能量最小化或弹性带的收敛判据 | `max_force`（eV/Å）、`max_stress`（GPa） | `fmax`, `ftol`, `etol` |
| 两状态之间弹性带的像点及其弹簧常数（eV/Å²） | `images`, `spring` | `nimages`, `n_images`, `k`, `kspring` |
| 盒子如何弛豫 | `cell`（`None`、`"isotropic"`、`"axes"`、`"full"`、`"c"`） | `relax_box`, `box_relax` |
| 外加静水压（GPa） | `pressure` | `press`, `p` |
| 施加应变的大小 | `strain` | `delta`, `eps` |
| 原子随机位移的大小（Å） | `displacement` | `atom_pert_distance`, `sigma` |
| 已挑选的构型 | `selected=` | `train_des`, `existing` |
| 主成分个数 | `count` | `n`, `n_components` |
| 要寻找的结构、超过即归为 other 的偏差 | `structures`, `rmsd_cutoff` | `check_fcc`, `rmsd_threshold` |
| 同时计算代价更高的结果：变形梯度、化学有序、按模板顺序的近邻、应变张量、$D^2_\text{min}$、团簇质心和回转半径 | `deformation_gradient`, `ordering`, `template_neighbors`, `strain_tensor`, `d2min`, `center_of_mass`, `gyration`（bool），以结果命名 | `output_*`, `compute_*` |
| 图片中原子和键的画法 | `representation`（`"spheres"`、`"ball_and_stick"`、`"space_filling"`、`"licorice"`） | `model`, `drawing_method` |
| 元素半径 | `kind="display"`、`"covalent"`、`"vdw"` | `radius`, `radii_type` |
| 图片中光的反弹次数 | `bounces`, `samples` | `depth`, `spp` |
| 高光方向、金属度、各处的基础光、按给定颜色打光 | `highlight`, `metalness`, `base_light`, `srgb` | `spec_dir`, `metallic`, `emission`, `gamma` |
| 图片光线在哪里追踪 | `device`（`"cpu"`、`"gpu"`、`"auto"`） | `backend`, `use_gpu` |
| 双晶每个晶粒的厚度（Å）、第二晶粒沿晶界的平移（Å）和该处移除的原子 | `thickness`, `translation`, `removed` | `size`, `shift`, `rbt`, `delete` |
| 界面处每种晶体的晶面层数、两种晶体之间的距离（Å）、真空厚度（Å）、薄膜承担的应变比例 | `layers`, `gap`, `vacuum`, `film_share` | `film_thickness`, `separation`, `distance`, `strain_ratio` |
| 位置是否弛豫 | `relax`（bool） | `relax_atoms`, `minimize` |
| INCAR 标签、k 点网格、POTCAR 文件夹和每种元素的 POTCAR | `incar`, `kpoints`, `potcars`, `setups` | `params`, `kpts`, `pp_path`, `potcar_map` |
| 运行程序的命令、运行所在文件夹 | `command`, `directory` | `exe`, `workdir`, `label` |
| 在调用之间保留波函数 | `restart`（bool） | `istart`, `keep_files` |
| 多晶平均 | `average`（`"voigt"`、`"reuss"`、`"hill"`） | `method` |

布尔选项用肯定式命名，例如 `include_self=True`。

## 函数和方法的命名 { #names-of-functions-and-methods }

- **分析**是以计算内容命名的类，如 `CommonNeighborAnalysis`。参数传给构造函数并在那里检查；`compute(system, ...)` 返回结果对象。
- **修改 `System`** 用它的方法，如 `with_columns`、`select`、`filter` 和 `sort`，返回新的 `System`。`replicate` 和 `wrap` 等几何变换是 `mdapy.transform` 中的函数。
- **构建结构**用 `build_*` 函数。
- **读写**用 `read`、`write` 和 `read_trajectory`。
- 与其他软件包的**转换**位于 `mdapy.interop`，是 `to_*` 和 `from_*` 函数。
- **运行模拟**位于 `mdapy.simulation`：`MolecularDynamics`、`minimize`、`neb`、`dimer`、`ParallelTempering`、`temperature_ladder`、`thermal_velocities`、`set_pka`，`mdapy.simulation.controls` 中一次运行的控制项，以及 `mdapy.simulation.monte_carlo` 中的蒙特卡洛：`swap_monte_carlo`、`semi_grand_monte_carlo`、`grand_canonical_monte_carlo`、`spin_monte_carlo`、`find_events`、`kinetic_monte_carlo`、`vacancy_monte_carlo`。辐照损伤的速率理论 `cluster_dynamics` 位于 `mdapy.simulation.rate_theory`。
- **材料性质**是 `mdapy.properties` 中的函数，按给出的结果分组，与方法无关：`defects`、`elastic`、`phonons`、`transport`、`thermodynamics`、`electronic` 和 `magnetism`，如 `mdapy.properties.elastic.elastic_constants`。
- `get_*` 只读取一个值；从不启动计算。

单位和符号约定见[单位与约定](units.md)。

<!-- translated from d79de99a2238 -->
