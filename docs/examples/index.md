# Examples

Whole studies from the first structure to the last figure, each a page that runs as shown.
Below each title: what it shows and what it needs to run, "laptop" for a minute or two on
a laptop, which the tests of the documentation run.

## Building structures

<div class="grid cards" markdown>

-   [![A polycrystal of fcc and bcc grains](images/composite.png){ loading=lazy }](two-phase-polycrystal.md)

    **[A polycrystal of fcc and bcc grains](two-phase-polycrystal.md)**

    Grains of two phases from two polycrystals with the same seeds. *laptop*

-   [![Columnar grains on a hexagonal pattern](images/columns.png){ loading=lazy }](columnar-polycrystal.md)

    **[Columnar grains on a hexagonal pattern](columnar-polycrystal.md)**

    Grains that span one axis, with planar boundaries. *laptop*

-   [![A gradient polycrystal](images/gradient-polycrystals.png){ loading=lazy }](gradient-polycrystals.md)

    **[A gradient polycrystal](gradient-polycrystals.md)**

    Grains whose size changes along one direction. *laptop*

-   [![A polycrystal of graphene](images/graphene-polycrystal.png){ loading=lazy }](graphene-polycrystal.md)

    **[A polycrystal of graphene](graphene-polycrystal.md)**

    Four grains of graphene, their boundaries relaxed with NEP. *laptop*

-   [![A molecular polycrystal](images/molecular-polycrystal.png){ loading=lazy }](molecular-polycrystal.md)

    **[A molecular polycrystal](molecular-polycrystal.md)**

    Grains of a molecular crystal that keep each molecule whole. *laptop*

</div>

## Molecular dynamics

<div class="grid cards" markdown>

-   [![A copper cluster melting](images/cluster-melting.png){ loading=lazy }](cluster-melting.md)

    **[A copper cluster melting](cluster-melting.md)**

    MDAPY's own dynamics heats a nanoparticle through its melting point, writes its
    frames to a file as it runs and finds the heat of melting. *laptop*

-   [![Radiation damage in tungsten and MoNbTaVW](images/radiation-tde-metals.png){ loading=lazy }](radiation-cascade.md)

    **[Radiation damage in tungsten and MoNbTaVW](radiation-cascade.md)**

    Threshold displacement energies and cascades with electronic stopping. *GPU, 47 GPU-hours*

-   [![Isotopes of lithium hydride](images/lih-isotopes.png){ loading=lazy }](lih-isotopes.md)

    **[Isotopes of lithium hydride](lih-isotopes.md)**

    Path integrals: the zero-point expansion of five isotopic compositions of LiH. *GPU, hours*

-   [![Shock and spall in copper](images/shock-spall-wave.png){ loading=lazy }](shock.md)

    **[Shock and spall in copper](shock.md)**

    A piston drives a shock; the reflected wave spalls the crystal. *GPU, minutes*

-   [![A metallic glass film](images/glass-film.png){ loading=lazy }](glass-film.md)

    **[A metallic glass film](glass-film.md)**

    Zr-Cu-Al deposited on copper from its vapour, and compared with the quenched glass.
    *GPU, 30 minutes*

-   [![A crystal hidden in a glass](images/crystal-in-glass.png){ loading=lazy }](crystal-in-glass.md)

    **[A crystal hidden in a glass](crystal-in-glass.md)**

    A Laves crystal in a Cu-Zr glass, found by its neighborhoods. *laptop*

-   [![Running LAMMPS from MDAPY](images/md-melting.png){ loading=lazy }](molecular-dynamics.md)

    **[Running LAMMPS from MDAPY](molecular-dynamics.md)**

    The same calls run in LAMMPS with a LAMMPS calculator. *LAMMPS*

</div>

## Properties

<div class="grid cards" markdown>

-   [![Defect energies of copper](images/gsfe.png){ loading=lazy }](defect-energies.md)

    **[Defect energies of copper](defect-energies.md)**

    Vacancies, surfaces and stacking faults: the first check of a potential. *laptop*

-   [![Gamma surfaces of copper and tungsten](images/gamma-surface.png){ loading=lazy }](gamma-surface.md)

    **[Gamma surfaces of copper and tungsten](gamma-surface.md)**

    The energy of every slip vector in a plane, as a map. *laptop*

-   [![Peierls stress of a screw dislocation in iron](images/peierls-stress.png){ loading=lazy }](peierls-stress.md)

    **[Peierls stress of a screw dislocation in iron](peierls-stress.md)**

    A dislocation sheared until its core leaves its place. *laptop*

-   [![Elastic anisotropy of copper and titanium](images/elastic-young-sections.png){ loading=lazy }](elastic-anisotropy.md)

    **[Elastic anisotropy of copper and titanium](elastic-anisotropy.md)**

    Elastic constants turned into Young's moduli along every direction. *laptop*

-   [![Lattice dynamics of solid argon](images/argon-phonons.png){ loading=lazy }](argon.md)

    **[Lattice dynamics of solid argon](argon.md)**

    From force constants and phonons to the thermal conductivity of the textbook crystal. *LAMMPS*

-   [![Elastic constants of graphene](images/graphene-elastic.png){ loading=lazy }](graphene-elastic.md)

    **[Elastic constants of graphene](graphene-elastic.md)**

    A sheet stiff in its plane and soft across it. *a long run*

</div>

## Machine-learned potentials and DFT

<div class="grid cards" markdown>

-   [![A machine-learned potential for CrCoNi](images/crconi-phonons.png){ loading=lazy }](crconi.md)

    **[A machine-learned potential for CrCoNi](crconi.md)**

    A model checked against its DFT labels and against measurements. *GPU, hours*

-   [![Generated training sets for aluminium](images/aluminium-learning.png){ loading=lazy }](aluminium-training.md)

    **[Generated training sets for aluminium](aluminium-training.md)**

    Generated structures against perturbed crystals as training sets, a MIRAP teacher and its students. *GPU, mirap, hours*

-   [![A potential from MDAPY's DFT](images/dft-potential.png){ loading=lazy }](dft-potential.md)

    **[A potential from MDAPY's DFT](dft-potential.md)**

    Structures, DFT labels on GPUs, a MIRAP model and its properties. *GPUs, mirap*

</div>

## Many calculations

<div class="grid cards" markdown>

-   [![Screening alloys in many processes](images/high_throughput.png){ loading=lazy }](high-throughput.md)

    **[Screening alloys in many processes](high-throughput.md)**

    Hundreds of small alloys, each relaxed in a process of its own. *laptop*

-   **[Sharing neighbor lists](neighbor-lists.md)**

    One neighbor search for several analyses of one system. *laptop*

-   [![LAMMPS on many processes with MPI](images/mpi.png){ loading=lazy }](mpi.md)

    **[LAMMPS on many processes with MPI](mpi.md)**

    A script that drives LAMMPS runs on many processes. *MPI, LAMMPS*

</div>

## Pictures and figures

<div class="grid cards" markdown>

-   [![A movie that flies through a crystal](images/movie_frames.png){ loading=lazy }](movie.md)

    **[A movie that flies through a crystal](movie.md)**

    A camera that moves from picture to picture. *FFmpeg*

-   [![Figures with MDAPY](images/plotting-first.png){ loading=lazy }](plotting.md)

    **[Figures with MDAPY](plotting.md)**

    Styles, column widths and plots of common results. *laptop*

</div>
