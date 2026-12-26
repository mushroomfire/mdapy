# 示例

每个示例都是一项完整的研究，从第一个结构到最后一张图，代码按原样即可运行。每个标题下方说明这个示例展示什么、需要什么。标有*笔记本电脑*的示例在笔记本电脑上需要一两分钟，文档的测试会运行它们。

## 构建结构 { #building-structures }

<div class="grid cards" markdown>

-   [![fcc 与 bcc 晶粒组成的多晶](images/composite.png){ loading=lazy }](two-phase-polycrystal.md)

    **[fcc 与 bcc 晶粒组成的多晶](two-phase-polycrystal.md)**

    从种子点相同的两个多晶中，分别取出两种相的晶粒。*笔记本电脑*

-   [![六边形排布的柱状晶粒](images/columns.png){ loading=lazy }](columnar-polycrystal.md)

    **[六边形排布的柱状晶粒](columnar-polycrystal.md)**

    每个晶粒都沿一个轴贯穿盒子，晶界是平面。*笔记本电脑*

-   [![梯度多晶](images/gradient-polycrystals.png){ loading=lazy }](gradient-polycrystals.md)

    **[梯度多晶](gradient-polycrystals.md)**

    晶粒尺寸沿一个方向变化。*笔记本电脑*

-   [![多晶石墨烯](images/graphene-polycrystal.png){ loading=lazy }](graphene-polycrystal.md)

    **[多晶石墨烯](graphene-polycrystal.md)**

    构建四个石墨烯晶粒，并用 NEP 弛豫晶界。*笔记本电脑*

-   [![分子多晶](images/molecular-polycrystal.png){ loading=lazy }](molecular-polycrystal.md)

    **[分子多晶](molecular-polycrystal.md)**

    构建冰的晶粒，不切断任何分子。*笔记本电脑*

</div>

## 分子动力学 { #molecular-dynamics }

<div class="grid cards" markdown>

-   [![铜团簇的熔化](images/cluster-melting.png){ loading=lazy }](cluster-melting.md)

    **[铜团簇的熔化](cluster-melting.md)**

    把纳米颗粒加热到熔点以上，运行时把各帧写入文件，并从能量中看出熔化热。*笔记本电脑*

-   [![钨与 MoNbTaVW 的辐照损伤](images/radiation-tde-metals.png){ loading=lazy }](radiation-cascade.md)

    **[钨与 MoNbTaVW 的辐照损伤](radiation-cascade.md)**

    计算阈值离位能，以及考虑电子阻止的级联碰撞。*GPU，约 290 GPU 小时*

-   [![氢化锂的同位素](images/lih-isotopes.png){ loading=lazy }](lih-isotopes.md)

    **[氢化锂的同位素](lih-isotopes.md)**

    用路径积分计算 LiH 五种同位素组成的零点膨胀。*GPU，数小时*

-   [![铜中的冲击与层裂](images/shock-spall-wave.png){ loading=lazy }](shock.md)

    **[铜中的冲击与层裂](shock.md)**

    活塞驱动冲击波穿过晶体，两道卸载波在相遇处把晶体拉开。*GPU，数分钟*

-   [![金属玻璃薄膜](images/glass-film.png){ loading=lazy }](glass-film.md)

    **[金属玻璃薄膜](glass-film.md)**

    把 Zr-Cu-Al 从蒸气沉积到铜上，并与淬火玻璃比较。*GPU，30 分钟*

-   [![藏在玻璃中的晶体](images/crystal-in-glass.png){ loading=lazy }](crystal-in-glass.md)

    **[藏在玻璃中的晶体](crystal-in-glass.md)**

    根据原子的局域环境，在 Cu-Zr 玻璃中找出 Laves 晶体。*笔记本电脑*

-   [![从 MDAPY 运行 LAMMPS](images/md-melting.png){ loading=lazy }](molecular-dynamics.md)

    **[从 MDAPY 运行 LAMMPS](molecular-dynamics.md)**

    用 LAMMPS 计算器调用 MDAPY 的函数，模拟就在 LAMMPS 中运行。*LAMMPS*

</div>

## 性质 { #properties }

<div class="grid cards" markdown>

-   [![铜的缺陷能量](images/gsfe.png){ loading=lazy }](defect-energies.md)

    **[铜的缺陷能量](defect-energies.md)**

    计算空位、表面和层错的能量，这是检验势函数的第一步。*笔记本电脑*

-   [![铜和钨的 γ 面](images/gamma-surface.png){ loading=lazy }](gamma-surface.md)

    **[铜和钨的 γ 面](gamma-surface.md)**

    绘制面内每个滑移矢量的能量。*笔记本电脑*

-   [![铁中螺位错的 Peierls 应力](images/peierls-stress.png){ loading=lazy }](peierls-stress.md)

    **[铁中螺位错的 Peierls 应力](peierls-stress.md)**

    剪切晶体，直到其中的位错芯移动。*笔记本电脑*

-   [![铜和钛的弹性各向异性](images/elastic-young-sections.png){ loading=lazy }](elastic-anisotropy.md)

    **[铜和钛的弹性各向异性](elastic-anisotropy.md)**

    由弹性常数计算沿每个方向的杨氏模量。*笔记本电脑*

-   [![固态氩的晶格动力学](images/argon-phonons.png){ loading=lazy }](argon.md)

    **[固态氩的晶格动力学](argon.md)**

    计算氩这种经典晶体的力常数、声子和热导率。*LAMMPS*

-   [![石墨烯的弹性常数](images/graphene-elastic.png){ loading=lazy }](graphene-elastic.md)

    **[石墨烯的弹性常数](graphene-elastic.md)**

    这种薄片在面内刚度大，垂直于薄片则很柔软。*长时间运行*

</div>

## 机器学习势与 DFT { #machine-learned-potentials-and-dft }

<div class="grid cards" markdown>

-   [![CrCoNi 的机器学习势](images/crconi-phonons.png){ loading=lazy }](crconi.md)

    **[CrCoNi 的机器学习势](crconi.md)**

    用 DFT 标签和实验测量值检验模型。*GPU，数小时*

-   [![用生成结构构建铝的训练集](images/aluminium-learning.png){ loading=lazy }](aluminium-training.md)

    **[用生成结构构建铝的训练集](aluminium-training.md)**

    用一个 MIRAP 教师模型及其学生模型，比较以生成结构和以扰动晶体作训练集的效果。*GPU、mirap，数小时*

-   [![用 MDAPY 的 DFT 得到势函数](images/dft-potential.png){ loading=lazy }](dft-potential.md)

    **[用 MDAPY 的 DFT 得到势函数](dft-potential.md)**

    生成结构，用 DFT 标注，训练 MIRAP 模型并计算它的性质。*多 GPU、mirap*

</div>

## 大批量计算 { #many-calculations }

<div class="grid cards" markdown>

-   [![多进程筛选合金](images/high_throughput.png){ loading=lazy }](high-throughput.md)

    **[多进程筛选合金](high-throughput.md)**

    用多个进程弛豫数百个小的合金体系。*笔记本电脑*

-   **[共享近邻列表](neighbor-lists.md)**

    一次近邻搜索供同一体系的几种分析使用。*笔记本电脑*

-   [![用 MPI 在多个进程上运行 LAMMPS](images/mpi.png){ loading=lazy }](mpi.md)

    **[用 MPI 在多个进程上运行 LAMMPS](mpi.md)**

    用一个脚本驱动 LAMMPS 在多个进程上运行。*MPI、LAMMPS*

</div>

## 图像与图表 { #pictures-and-figures }

<div class="grid cards" markdown>

-   [![穿越晶体的视频](images/movie_frames.png){ loading=lazy }](movie.md)

    **[穿越晶体的视频](movie.md)**

    让相机在图片之间移动。*FFmpeg*

-   [![用 MDAPY 绘制图表](images/plotting-first.png){ loading=lazy }](plotting.md)

    **[用 MDAPY 绘制图表](plotting.md)**

    选择样式和栏宽，并绘制常见的结果。*笔记本电脑*

</div>

<!-- translated from bbcc2db099b1 -->
