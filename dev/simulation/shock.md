# Shock compression: choosing a method

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](gpu.md) · [LAMMPS](in-lammps.md) as `fix wall/piston`, `nphug` and `msst`</p>

Behind a shock wave a material has a higher pressure, density and temperature than before
it. The change happens in a front only a few atomic planes thick. MDAPY simulates this in
three ways, and each answers a different question:

| | [Piston](walls.md) | [Hugoniostat](hugoniostat.md) | [Multiscale shock technique](msst.md) |
|---|---|---|---|
| How to call it | a moving [`Wall`](walls.md) | `ensemble="nphug"` | `ensemble="msst"` |
| What you learn | the shock wave itself: its front, its velocity, and the matter behind it as the wave passes | the state behind a shock of a given pressure, with its temperature and shock velocity | how the matter behind a shock of a given velocity changes in time, with its pressure |
| What you set | the velocity of the piston, which is the velocity of the matter behind the shock | the pressure | the shock velocity |
| System | a long crystal, open along the axis of the shock | a small periodic box, compressed homogeneously | a small periodic box, compressed along the axis |
| One run | one shock, with its front | one point of the Hugoniot | the path from the start to the shocked state |

- **Use a piston** to see what the wave does: how wide its front is, and which plasticity or
  phase change happens behind it. The crystal must be many times longer than the front, and
  the run must last until the wave has crossed it. [Shock and spall in
  copper](../examples/shock.md) drives a piston into 320000 atoms on a GPU, takes it away,
  and follows the release until the copper spalls.
- **Use the Hugoniostat** to map the shocked states in small boxes, with one run for each
  pressure. You obtain the Hugoniot, the temperature along it, and the pressure at which the
  crystal melts or changes phase.
- **Use MSST** to follow one shock in time in a small box, without its front. It shows how
  the matter behind a shock of a given velocity heats, yields or transforms.

With [DFT](../dft/warm-dense-matter.md), or when you need the equation of state together
with the Hugoniot, use [`shock_hugoniot`](../properties/shock-hugoniot.md) instead. It finds
the Hugoniot from runs at constant volume and temperature.

You can also let a crystal move against a [still wall](walls.md), which acts as a momentum
mirror. This gives the same shock as a piston with the velocity of the crystal.
