# 示例

从第一个结构到最后一张图的完整研究，每个是一页，按原样即可运行。每个标题下方说明它展示什么、运行需要什么；“笔记本电脑”表示在笔记本电脑上运行一两分钟，这些示例由文档测试运行。

## 构建结构 { #building-structures }

<div class="grid cards" markdown>

-   [![fcc 与 bcc 晶粒组成的多晶](images/composite.png){ loading=lazy }](two-phase-polycrystal.md)

    **[fcc 与 bcc 晶粒组成的多晶](two-phase-polycrystal.md)**

    用种子点相同的两个多晶组合出两相晶粒。*笔记本电脑*

-   [![六边形排布的柱状晶粒](images/columns.png){ loading=lazy }](columnar-polycrystal.md)

    **[六边形排布的柱状晶粒](columnar-polycrystal.md)**

    沿一个轴贯穿、晶界为平面的晶粒。*笔记本电脑*

-   [![梯度多晶](images/gradient-polycrystals.png){ loading=lazy }](gradient-polycrystals.md)

    **[梯度多晶](gradient-polycrystals.md)**

    晶粒尺寸沿一个方向变化。*笔记本电脑*

-   [![多晶石墨烯](images/graphene-polycrystal.png){ loading=lazy }](graphene-polycrystal.md)

    **[多晶石墨烯](graphene-polycrystal.md)**

    四个石墨烯晶粒，用 NEP 弛豫它们的晶界。*笔记本电脑*

-   [![分子多晶](images/molecular-polycrystal.png){ loading=lazy }](molecular-polycrystal.md)

    **[分子多晶](molecular-polycrystal.md)**

    分子晶体的晶粒，保持每个分子完整。*笔记本电脑*

</div>

## 分子动力学 { #molecular-dynamics }

<div class="grid cards" markdown>

-   [![铜团簇的熔化](images/cluster-melting.png){ loading=lazy }](cluster-melting.md)

    **[铜团簇的熔化](cluster-melting.md)**

    MDAPY 自带的动力学把纳米颗粒加热到熔点以上，运行时把帧写入文件，并求出熔化热。*笔记本电脑*

-   [![钨与 MoNbTaVW 的辐照损伤](images/radiation-tde-metals.png){ loading=lazy }](radiation-cascade.md)

    **[钨与 MoNbTaVW 的辐照损伤](radiation-cascade.md)**

    阈值离位能和带电子阻止的级联碰撞。*GPU，47 GPU 小时*

-   [![氢化锂的同位素](images/lih-isotopes.png){ loading=lazy }](lih-isotopes.md)

    **[氢化锂的同位素](lih-isotopes.md)**

    路径积分：LiH 五种同位素组成的零点膨胀。*GPU，数小时*

-   [![铜中的冲击与层裂](images/shock-spall-wave.png){ loading=lazy }](shock.md)

    **[铜中的冲击与层裂](shock.md)**

    活塞驱动冲击波；反射波使晶体层裂。*GPU，数分钟*

-   [![金属玻璃薄膜](images/glass-film.png){ loading=lazy }](glass-film.md)

    **[金属玻璃薄膜](glass-film.md)**

    从蒸气把 Zr-Cu-Al 沉积到铜上，并与淬火玻璃比较。*GPU，30 分钟*

-   [![藏在玻璃中的晶体](images/crystal-in-glass.png){ loading=lazy }](crystal-in-glass.md)

    **[藏在玻璃中的晶体](crystal-in-glass.md)**

    Cu-Zr 玻璃中的 Laves 晶体，通过局域环境找出。*笔记本电脑*

-   [![从 MDAPY 运行 LAMMPS](images/md-melting.png){ loading=lazy }](molecular-dynamics.md)

    **[从 MDAPY 运行 LAMMPS](molecular-dynamics.md)**

    同样的调用配合 LAMMPS 计算器在 LAMMPS 中运行。*LAMMPS*

</div>

## 性质 { #properties }

<div class="grid cards" markdown>

-   [![铜的缺陷能量](images/gsfe.png){ loading=lazy }](defect-energies.md)

    **[铜的缺陷能量](defect-energies.md)**

    空位、表面和层错：检验势函数的第一步。*笔记本电脑*

-   [![铜和钨的 γ 面](images/gamma-surface.png){ loading=lazy }](gamma-surface.md)

    **[铜和钨的 γ 面](gamma-surface.md)**

    面内所有滑移矢量的能量图。*笔记本电脑*

-   [![铁中螺位错的 Peierls 应力](images/peierls-stress.png){ loading=lazy }](peierls-stress.md)

    **[铁中螺位错的 Peierls 应力](peierls-stress.md)**

    对位错施加剪切直到位错芯离开原位置。*笔记本电脑*

-   [![铜和钛的弹性各向异性](images/elastic-young-sections.png){ loading=lazy }](elastic-anisotropy.md)

    **[铜和钛的弹性各向异性](elastic-anisotropy.md)**

    由弹性常数得到沿各方向的杨氏模量。*笔记本电脑*

-   [![固态氩的晶格动力学](images/argon-phonons.png){ loading=lazy }](argon.md)

    **[固态氩的晶格动力学](argon.md)**

    从力常数和声子到这种教科书晶体的热导率。*LAMMPS*

-   [![石墨烯的弹性常数](images/graphene-elastic.png){ loading=lazy }](graphene-elastic.md)

    **[石墨烯的弹性常数](graphene-elastic.md)**

    面内刚硬、面外柔软的薄片。*长时间运行*

</div>

## 机器学习势与 DFT { #machine-learned-potentials-and-dft }

<div class="grid cards" markdown>

-   [![CrCoNi 的机器学习势](images/crconi-phonons.png){ loading=lazy }](crconi.md)

    **[CrCoNi 的机器学习势](crconi.md)**

    对照其 DFT 标签和实验测量检验模型。*GPU，数小时*

-   [![用生成结构构建铝的训练集](images/aluminium-learning.png){ loading=lazy }](aluminium-training.md)

    **[用生成结构构建铝的训练集](aluminium-training.md)**

    生成结构与扰动晶体作为训练集的对比，一个 MIRAP 教师模型及其学生模型。*GPU、mirap，数小时*

-   [![用 MDAPY 的 DFT 得到势函数](images/dft-potential.png){ loading=lazy }](dft-potential.md)

    **[用 MDAPY 的 DFT 得到势函数](dft-potential.md)**

    结构、GPU 上的 DFT 标签、一个 MIRAP 模型及其性质。*多 GPU、mirap*

</div>

## 大批量计算 { #many-calculations }

<div class="grid cards" markdown>

-   [![多进程筛选合金](images/high_throughput.png){ loading=lazy }](high-throughput.md)

    **[多进程筛选合金](high-throughput.md)**

    数百个小合金，每个在自己的进程中弛豫。*笔记本电脑*

-   **[共享近邻列表](neighbor-lists.md)**

    一次近邻搜索供同一体系的多个分析使用。*笔记本电脑*

-   [![用 MPI 在多个进程上运行 LAMMPS](images/mpi.png){ loading=lazy }](mpi.md)

    **[用 MPI 在多个进程上运行 LAMMPS](mpi.md)**

    一个脚本在多个进程上驱动 LAMMPS 运行。*MPI、LAMMPS*

</div>

## 图像与图表 { #pictures-and-figures }

<div class="grid cards" markdown>

-   [![穿越晶体的视频](images/movie_frames.png){ loading=lazy }](movie.md)

    **[穿越晶体的视频](movie.md)**

    在一张张图片之间移动的相机。*FFmpeg*

-   [![用 MDAPY 绘制图表](images/plotting-first.png){ loading=lazy }](plotting.md)

    **[用 MDAPY 绘制图表](plotting.md)**

    样式、栏宽和常见结果的绘图。*笔记本电脑*

</div>

<!-- translated from 6a584d3c88d6 -->
