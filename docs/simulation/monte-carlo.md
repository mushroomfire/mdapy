# Monte Carlo

Monte Carlo methods change a system by random trial moves instead of following the motion of its
atoms. Use one when molecular dynamics cannot wait for the change that matters, such as the
ordering of an alloy by diffusion or a jump over a high barrier.

| Question | Function | Page |
|---|---|---|
| Which elements sit next to each other in an alloy at a temperature? | `swap_monte_carlo` | [Monte Carlo swaps of atoms](swap-monte-carlo.md) |
| How do layers mix when only neighbors trade places? | `swap_monte_carlo` with `max_distance` | [Swaps of neighbors](swap-monte-carlo.md#swaps-of-neighbors) |
| How do the elements arrange while the atoms move? | `SwapAtoms` | [Swaps in molecular dynamics](swap-monte-carlo.md#swaps-in-molecular-dynamics) |
| How much of one element does another dissolve at given chemical potentials? | `semi_grand_monte_carlo`, `ChangeElements` | [Monte Carlo changes of element](semi-grand-monte-carlo.md) |
| Which compositions of two phases are in equilibrium, at each temperature? | `alloy_free_energy`, `follow_phase_boundary` | [Phase boundaries of alloys](../properties/alloy-phase-boundaries.md) |
| How many atoms dissolve in a metal or stick to a surface at a given gas pressure? | `grand_canonical_monte_carlo`, `ExchangeAtoms` | [Grand canonical Monte Carlo](grand-canonical-monte-carlo.md) |
| What is the chemical potential inside a miscibility gap? | the same with `fractions` | [Holding the fraction](semi-grand-monte-carlo.md#holding-the-fraction) |
| At which temperature does a magnet lose its order? | `spin_monte_carlo` | [Monte Carlo of magnetic moments](spin-monte-carlo.md) |
| How large is the anisotropy of a magnet at a temperature? | the same with `direction` | [Anisotropy at a temperature](spin-monte-carlo.md#anisotropy-at-a-temperature) |
| How does a structure relax and mix at a temperature when the way there does not matter? | `force_bias_monte_carlo` | [Force-bias Monte Carlo](force-bias.md) |
| How does a film relax between the atoms that arrive? | `ForceBias` | [Between the steps of molecular dynamics](force-bias.md#between-the-steps-of-molecular-dynamics) |
| Which rare jumps happen, and after how long? | `find_events`, `kinetic_monte_carlo` | [Kinetic Monte Carlo](kinetic-monte-carlo.md) |
| How does an alloy order, or how do precipitates grow, with time? | `fit_vacancy_jumps`, `vacancy_monte_carlo` | [Kinetic Monte Carlo of a vacancy](vacancy-monte-carlo.md) |
| What does a small system do when barriers separate its states? | `ParallelTempering`, `temperature_ladder` | [Parallel tempering](parallel-tempering.md) |

`swap_monte_carlo`, `semi_grand_monte_carlo`, `grand_canonical_monte_carlo`, `spin_monte_carlo`,
`force_bias_monte_carlo`, `find_events`, `kinetic_monte_carlo`, `fit_vacancy_jumps` and
`vacancy_monte_carlo` are in `mdapy.simulation.monte_carlo`. `SwapAtoms`, `ChangeElements`, `ExchangeAtoms` and `ForceBias` are
[controls](controls.md) of molecular dynamics, in `mdapy.simulation.controls`, and
`ParallelTempering` and `temperature_ladder` are in `mdapy.simulation`.

Of these methods, only the two kinds of kinetic Monte Carlo give a time, because they draw each event
according to its rate. Swaps of atoms, also those of neighbors, changes of element, atoms that come and go,
moves of magnetic moments and the moves of force-bias Monte Carlo lead to equilibrium on a way that
is not a path in time. In parallel tempering the replicas change their temperatures, so their
trajectories are not the motion of the system at one temperature.

Reverse Monte Carlo fits a structure to measured scattering. MDAPY samples the same structures with
molecular dynamics, see [Structures from measured scattering](structure-refinement.md).
