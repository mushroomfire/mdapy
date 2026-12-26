# Examples

Each example is a complete study, from the first structure to the last figure, and you can
run its code as shown. Below each title, you find what the example shows and what it needs.
Those marked *laptop* take a minute or two on a laptop, and the tests of the documentation
run them.

## Building structures

<div class="grid cards" markdown>

-   [![A polycrystal of fcc and bcc grains](images/composite.png){ loading=lazy }](two-phase-polycrystal.md)

    **[A polycrystal of fcc and bcc grains](two-phase-polycrystal.md)**

    Take the grains of two phases from two polycrystals with the same seeds. *laptop*

-   [![Columnar grains on a hexagonal pattern](images/columns.png){ loading=lazy }](columnar-polycrystal.md)

    **[Columnar grains on a hexagonal pattern](columnar-polycrystal.md)**

    Every grain spans one axis, and the boundaries are planes. *laptop*

-   [![A gradient polycrystal](images/gradient-polycrystals.png){ loading=lazy }](gradient-polycrystals.md)

    **[A gradient polycrystal](gradient-polycrystals.md)**

    The size of the grains changes along one direction. *laptop*

-   [![A polycrystal of graphene](images/graphene-polycrystal.png){ loading=lazy }](graphene-polycrystal.md)

    **[A polycrystal of graphene](graphene-polycrystal.md)**

    Build four grains of graphene and relax their boundaries with NEP. *laptop*

-   [![A molecular polycrystal](images/molecular-polycrystal.png){ loading=lazy }](molecular-polycrystal.md)

    **[A molecular polycrystal](molecular-polycrystal.md)**

    Build grains of ice without cutting a molecule. *laptop*

</div>

## Molecular dynamics

<div class="grid cards" markdown>

-   [![A copper cluster melting](images/cluster-melting.png){ loading=lazy }](cluster-melting.md)

    **[A copper cluster melting](cluster-melting.md)**

    Heat a nanoparticle through its melting point, write the frames to a file during the
    run, and see the heat of melting in the energy. *laptop*

-   [![Radiation damage in tungsten and MoNbTaVW](images/radiation-tde-metals.png){ loading=lazy }](radiation-cascade.md)

    **[Radiation damage in tungsten and MoNbTaVW](radiation-cascade.md)**

    Compute threshold displacement energies and cascades with electronic stopping. *GPU, about 290 GPU-hours*

-   [![Isotopes of lithium hydride](images/lih-isotopes.png){ loading=lazy }](lih-isotopes.md)

    **[Isotopes of lithium hydride](lih-isotopes.md)**

    Compute the zero-point expansion of five isotopic compositions of LiH with path
    integrals. *GPU, hours*

-   [![Shock and spall in copper](images/shock-spall-wave.png){ loading=lazy }](shock.md)

    **[Shock and spall in copper](shock.md)**

    A piston drives a shock through a crystal, and two release waves tear it apart where they meet. *GPU, minutes*

-   [![A metallic glass film](images/glass-film.png){ loading=lazy }](glass-film.md)

    **[A metallic glass film](glass-film.md)**

    Deposit Zr-Cu-Al on copper from its vapour and compare it with the quenched glass.
    *GPU, 30 minutes*

-   [![A crystal hidden in a glass](images/crystal-in-glass.png){ loading=lazy }](crystal-in-glass.md)

    **[A crystal hidden in a glass](crystal-in-glass.md)**

    Find a Laves crystal in a Cu-Zr glass by the neighborhoods of its atoms. *laptop*

-   [![Running LAMMPS from MDAPY](images/md-melting.png){ loading=lazy }](molecular-dynamics.md)

    **[Running LAMMPS from MDAPY](molecular-dynamics.md)**

    Use the calls of MDAPY with a LAMMPS calculator, and the simulation runs in LAMMPS. *LAMMPS*

</div>

## Properties

<div class="grid cards" markdown>

-   [![Defect energies of copper](images/gsfe.png){ loading=lazy }](defect-energies.md)

    **[Defect energies of copper](defect-energies.md)**

    Compute the energies of vacancies, surfaces and stacking faults, the first check of a
    potential. *laptop*

-   [![Gamma surfaces of copper and tungsten](images/gamma-surface.png){ loading=lazy }](gamma-surface.md)

    **[Gamma surfaces of copper and tungsten](gamma-surface.md)**

    Map the energy of every slip vector in a plane. *laptop*

-   [![Peierls stress of a screw dislocation in iron](images/peierls-stress.png){ loading=lazy }](peierls-stress.md)

    **[Peierls stress of a screw dislocation in iron](peierls-stress.md)**

    Shear a crystal until the core of its dislocation moves. *laptop*

-   [![Elastic anisotropy of copper and titanium](images/elastic-young-sections.png){ loading=lazy }](elastic-anisotropy.md)

    **[Elastic anisotropy of copper and titanium](elastic-anisotropy.md)**

    Compute Young's modulus along every direction from the elastic constants. *laptop*

-   [![Lattice dynamics of solid argon](images/argon-phonons.png){ loading=lazy }](argon.md)

    **[Lattice dynamics of solid argon](argon.md)**

    Compute force constants, phonons and the thermal conductivity of a textbook crystal.
    *LAMMPS*

-   [![Elastic constants of graphene](images/graphene-elastic.png){ loading=lazy }](graphene-elastic.md)

    **[Elastic constants of graphene](graphene-elastic.md)**

    The sheet is stiff in its plane and soft across it. *a long run*

</div>

## Machine-learned potentials and DFT

<div class="grid cards" markdown>

-   [![A machine-learned potential for CrCoNi](images/crconi-phonons.png){ loading=lazy }](crconi.md)

    **[A machine-learned potential for CrCoNi](crconi.md)**

    Check a model against its DFT labels and against measurements. *GPU, hours*

-   [![Generated training sets for aluminum](images/aluminium-learning.png){ loading=lazy }](aluminium-training.md)

    **[Generated training sets for aluminum](aluminium-training.md)**

    Compare generated structures with perturbed crystals as training sets, with a MIRAP
    teacher and its students. *GPU, mirap, hours*

-   [![A potential from MDAPY's DFT](images/dft-potential.png){ loading=lazy }](dft-potential.md)

    **[A potential from MDAPY's DFT](dft-potential.md)**

    Generate structures, label them with DFT, train a MIRAP model and compute its
    properties. *GPUs, mirap*

</div>

## Many calculations

<div class="grid cards" markdown>

-   [![Screening alloys in many processes](images/high_throughput.png){ loading=lazy }](high-throughput.md)

    **[Screening alloys in many processes](high-throughput.md)**

    Relax hundreds of small alloys in many processes. *laptop*

-   **[Sharing neighbor lists](neighbor-lists.md)**

    Use one neighbor search for several analyses of a system. *laptop*

-   [![LAMMPS on many processes with MPI](images/mpi.png){ loading=lazy }](mpi.md)

    **[LAMMPS on many processes with MPI](mpi.md)**

    Drive LAMMPS on many processes from one script. *MPI, LAMMPS*

</div>

## Pictures and figures

<div class="grid cards" markdown>

-   [![A movie that flies through a crystal](images/movie_frames.png){ loading=lazy }](movie.md)

    **[A movie that flies through a crystal](movie.md)**

    Move the camera from picture to picture. *FFmpeg*

-   [![Figures with MDAPY](images/plotting-first.png){ loading=lazy }](plotting.md)

    **[Figures with MDAPY](plotting.md)**

    Choose styles and column widths, and plot common results. *laptop*

</div>
