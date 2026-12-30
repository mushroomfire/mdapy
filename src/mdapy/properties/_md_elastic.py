# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Elastic constants at finite temperature from molecular dynamics: from the
mean stresses under small strains, or from the fluctuations of the stress."""

import tempfile
from pathlib import Path

import numpy as np

from mdapy import units
from mdapy.calculators._base import Calculator, for_differences, for_small_strains
from mdapy.calculators._lammps import LAMMPS
from mdapy.core.box import Box
from mdapy.core.system import System
from mdapy.errors import InvalidParameter
from mdapy.properties._elastic import (
    _N_PER_M,
    _PAIRS,
    _SHEET_PAIRS,
    ElasticResult,
    SheetElasticResult,
    _strained,
)
from mdapy.properties._sheets import _is_sheet
from mdapy.simulation._dynamics import MolecularDynamics, _read_written


def _averaged(stresses: np.ndarray, blocks: int) -> tuple[np.ndarray, np.ndarray]:
    """The mean of a series of stresses and its standard error, from the
    means of blocks of it."""
    means = np.array([b.mean(axis=0) for b in np.array_split(stresses, blocks)])
    return stresses.mean(axis=0), means.std(axis=0, ddof=1) / np.sqrt(blocks)


# the 21 values of LAMMPS's compute born/matrix: their entries of the (6, 6)
# matrix in Voigt order
_BORN = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5),
         (0, 1), (0, 2), (0, 3), (0, 4), (0, 5),
         (1, 2), (1, 3), (1, 4), (1, 5),
         (2, 3), (2, 4), (2, 5),
         (3, 4), (3, 5),
         (4, 5)]  # fmt: skip
# the step of the strains of the numerical second derivatives of the Born term:
# right for the potentials tried, from EAM to NEP, which 1e-6 is not
_DELTA = 1e-5
# the Born term once in this many records of the stress
_BORN_EVERY = 10
# the boxes averaged into the mean box, evenly spread over the run
_BOXES = 50


def _tensor(voigt: np.ndarray) -> np.ndarray:
    """(..., 6, 6) constants in Voigt order as (..., 3, 3, 3, 3) tensors."""
    full = np.zeros(voigt.shape[:-2] + (3, 3, 3, 3))
    for a, (i, j) in enumerate(_PAIRS):
        for b, (k, m) in enumerate(_PAIRS):
            for p, q in {(i, j), (j, i)}:
                for r, t in {(k, m), (m, k)}:
                    full[..., p, q, r, t] = voigt[..., a, b]
    return full


def _voigt(tensor: np.ndarray) -> np.ndarray:
    return np.array([[tensor[i, j, k, m] for k, m in _PAIRS] for i, j in _PAIRS])


def _born(system: System, potential: Calculator) -> np.ndarray:
    """(21,) the Born term of the atoms of system in eV, in the axes of the
    system and the order of _BORN, as LAMMPS's compute born/matrix numdiff
    gives it: central differences of the virial under strains of +-_DELTA of
    the box and the atoms, then the terms of the virial itself (Zhen, Comput.
    Phys. Commun. 183, 261 (2012))."""
    potential = for_differences(potential, system)

    def virial(strained: System) -> np.ndarray:
        w = potential.compute(strained, ("virial",)).virial
        return np.array([w[a, b] for a, b in _PAIRS])

    # the derivative of each component of the virial (rows) under each strain
    slopes = np.zeros((6, 6))
    for k, (a, b) in enumerate(_PAIRS):
        tensor = np.zeros((3, 3))
        tensor[a, b] = tensor[b, a] = _DELTA if a == b else 0.5 * _DELTA
        plus = virial(_strained(system, tensor))
        minus = virial(_strained(system, -tensor))
        slopes[:, k] = -(plus - minus) / (2 * _DELTA)
    # of the pair (i, j), i <= j, the component i under the strain j, as
    # LAMMPS keeps the later of the two
    values = np.array([slopes[i, j] for i, j in _BORN])
    xx, yy, zz, yz, xz, xy = virial(system)
    values[:6] += [2 * xx, 2 * yy, 2 * zz, (yy + zz) / 2, (xx + zz) / 2, (xx + yy) / 2]
    values[[9, 10, 12, 14, 15, 16]] += [xz, xy, yz, xy, yz, xz]
    values[[18, 19, 20]] += [xy / 2, xz / 2, yz / 2]
    return values


def _sampled_in_lammps(
    reference: System,
    potential: LAMMPS,
    timestep: float,
    langevin: dict,
    *,
    equilibration: int,
    production: int,
    every: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, object]:
    """The virial stresses in GPa (n, 6), the values of the Born term in eV
    (m, 21) in the frame of LAMMPS, its rotation from the frame of the system,
    and the thermodynamic state of the production run, in LAMMPS."""
    rotation = reference.box.to_lammps().rotation  # into the frame of LAMMPS
    with tempfile.TemporaryDirectory() as folder:
        stress_file = Path(folder) / "stress.txt"
        born_file = Path(folder) / "born.txt"
        with MolecularDynamics(reference, potential, timestep=timestep) as md:
            md.run(equilibration, thermo=every, seed=seed, **langevin)
            start = md.step
            md.command("compute mdapy_virial all pressure NULL virial")
            md.command(
                f"fix mdapy_stress all ave/time {every} 1 {every} "
                + " ".join(f"c_mdapy_virial[{k}]" for k in range(1, 7))
                + f" file {stress_file}"
            )
            md.command(
                f"compute mdapy_born all born/matrix numdiff {_DELTA!r} mdapy_virial"
            )
            sparse = every * _BORN_EVERY
            md.command(
                f"fix mdapy_born all ave/time {sparse} 1 {sparse} c_mdapy_born[*] "
                f"file {born_file}"
            )
            md.run(production, thermo=every, seed=seed + 1, **langevin)
            md.command("unfix mdapy_stress")
            md.command("unfix mdapy_born")
            table = md.thermo.filter(md.thermo["step"] > start)
            # pxx pyy pzz pxy pxz pyz in bar, as stresses in GPa in the frame
            # of the system
            p = _read_written(md.lammps, stress_file)[:, 1:]
            values = _read_written(md.lammps, born_file)[:, 1:]
    tensors = np.zeros((len(p), 3, 3))
    for column, (a, b) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
        tensors[:, a, b] = tensors[:, b, a] = -p[:, column] * units.BAR_TO_GPA
    tensors = rotation @ tensors @ rotation.T
    virial = np.stack([tensors[:, a, b] for a, b in _PAIRS], axis=1)
    return virial, values, rotation, table


def _sampled_in_mdapy(
    reference: System,
    potential: Calculator,
    timestep: float,
    langevin: dict,
    *,
    equilibration: int,
    production: int,
    every: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, object]:
    """As _sampled_in_lammps, from MDAPY's own dynamics: the virial stress of
    each frame and the Born term of every _BORN_EVERY-th, in the axes of the
    system."""
    stresses, values = [], []
    with MolecularDynamics(reference, potential, timestep=timestep) as md:
        md.run(equilibration, thermo=every, seed=seed, **langevin)
        start = md.step
        frames = md.iterate(
            production, save_every=every, thermo=every, seed=seed + 1, **langevin
        )
        next(frames)  # the atoms at the start, where the equilibration ended
        for k, frame in enumerate(frames, start=1):
            stress = potential.compute(frame, ("virial",)).stress
            stresses.append([stress[a, b] for a, b in _PAIRS])
            if k % _BORN_EVERY == 0:
                values.append(_born(frame, potential))
        table = md.thermo.filter(md.thermo["step"] > start)
    return np.array(stresses), np.array(values), np.eye(3), table


def _fluctuations(
    reference: System,
    potential: Calculator,
    temperature: float,
    *,
    timestep: float,
    equilibration: int,
    production: int,
    every: int,
    blocks: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """The (6, 6) elastic constants of the reference box in GPa and their
    standard errors, from one run at constant volume: the Born term, the
    fluctuations of the virial stress and the kinetic term, as stress-strain
    coefficients under the mean stress."""
    langevin = {
        "ensemble": "nvt",
        "temperature": float(temperature),
        "thermostat": "langevin",
        "thermostat_damping": 100 * timestep,
    }
    sample = _sampled_in_lammps if isinstance(potential, LAMMPS) else _sampled_in_mdapy
    virial, values, rotation, table = sample(
        reference,
        potential,
        timestep,
        langevin,
        equilibration=equilibration,
        production=production,
        every=every,
        seed=seed,
    )
    volume = float(table["volume"].mean())
    born = np.zeros((len(values), 6, 6))
    for m, (i, j) in enumerate(_BORN):
        born[:, i, j] = born[:, j, i] = values[:, m]
    # eV per box to GPa, in the frame of the system
    born = _tensor(born) / volume * units.EV_PER_A3_TO_GPA
    born = np.einsum(
        "ia,jb,kc,ld,nabcd->nijkl", rotation, rotation, rotation, rotation, born
    )
    born = np.array([_voigt(b) for b in born])
    kt = units.BOLTZMANN * float(temperature)
    kinetic = np.zeros((6, 6))
    kinetic[[0, 1, 2], [0, 1, 2]] = 2.0
    kinetic[[3, 4, 5], [3, 4, 5]] = 1.0
    # the momenta of all the atoms, the center of mass among them, as the
    # Langevin thermostat brings each to the temperature
    kinetic *= len(reference) * kt / volume * units.EV_PER_A3_TO_GPA
    factor = volume / kt / units.EV_PER_A3_TO_GPA  # 1/GPa
    stress = np.stack(table["stress"].to_numpy())
    eye = np.eye(3)

    def under(voigt: np.ndarray) -> np.ndarray:
        """The term that makes the constants stress-strain coefficients under
        a mean stress (Wallace)."""
        mean = np.zeros((3, 3))
        for k, (a, b) in enumerate(_PAIRS):
            mean[a, b] = mean[b, a] = voigt[k]
        return _voigt(
            0.5
            * (
                np.einsum("ik,jl->ijkl", mean, eye)
                + np.einsum("jk,il->ijkl", mean, eye)
                + np.einsum("il,jk->ijkl", mean, eye)
                + np.einsum("jl,ik->ijkl", mean, eye)
            )
            - np.einsum("ij,kl->ijkl", mean, eye)
        )

    def constants(virials, borns, stresses):
        spread = np.cov(virials.T, bias=True)
        return (
            borns.mean(axis=0)
            - factor * spread
            + kinetic
            + under(stresses.mean(axis=0))
        )

    total = constants(virial, born, stress)
    parts = np.array(
        [
            constants(*part)
            for part in zip(
                np.array_split(virial, blocks),
                np.array_split(born, blocks),
                np.array_split(stress, blocks),
            )
        ]
    )
    errors = parts.std(axis=0, ddof=1) / np.sqrt(blocks)
    return (total + total.T) / 2, (errors + errors.T) / 2


def md_elastic_constants(
    system: System,
    potential: Calculator,
    temperature: float,
    *,
    pressure: float = 0.0,
    strain: float = 0.01,
    timestep: float = 0.001,
    equilibration: int = 10000,
    production: int = 20000,
    every: int = 10,
    blocks: int = 5,
    barostat: str = "tri",
    seed: int = 1,
    method: str | None = None,
) -> ElasticResult | SheetElasticResult:
    """Isothermal elastic constants of a crystal at a temperature, from
    molecular dynamics: from the mean stress under small strains, or from the
    fluctuations of the stress at the mean box. The dynamics run in MDAPY, or
    in LAMMPS for a LAMMPS calculator.

    Parameters
    ----------
    system : System
        The crystal, periodic in every direction, or a sheet: periodic along
        two vectors in the x-y plane and not along a third along z; with an
        ``element`` column.
    potential : Calculator
        The interaction: any calculator of energies, forces and virials.
    temperature : float64
        Temperature in K, positive.
    pressure : float64, optional
        Pressure in GPa; of a sheet, over the height of its box. Default 0.
    strain : float64, optional
        Magnitude of the strains, positive and negative; shears are
        engineering strains. Default 0.01.
    timestep : float64, optional
        Time step in ps. Default 0.001.
    equilibration : int32, optional
        Steps before each average. Default 10000.
    production : int32, optional
        Steps of each average. Default 20000.
    every : int32, optional
        Steps between the stresses averaged. Default 10.
    blocks : int32, optional
        Number of blocks of each average for its standard error. Default 5.
    barostat : {"iso", "aniso", "tri"}, optional
        How the box changes while it finds its mean shape under pressure; a
        sheet changes in its plane only. Default "tri".
    seed : int32, optional
        Seed of the starting velocities and of the thermostat of the
        strained runs. Default 1.
    method : {"strain", "fluctuation"}, optional
        From the mean stress of a run under each strain, or from one run at
        the mean box: the Born term, the fluctuations of the virial stress
        and the kinetic term; ``strain`` is then unused. Default None:
        "strain" for a crystal, "fluctuation" for a sheet, which wrinkles
        under a strain that compresses it.

    Returns
    -------
    ElasticResult or SheetElasticResult
        The (6, 6) elastic constants in GPa and their standard errors; of a
        sheet, the (3, 3) elastic constants per unit of its area in N/m and
        their standard errors.

    Raises
    ------
    InvalidParameter
        For a box that is neither periodic nor that of a sheet, a
        temperature, strain or numbers of steps that are not positive, fewer
        than two blocks, or the errors of ``MolecularDynamics``.
    """
    if not isinstance(potential, Calculator):
        raise InvalidParameter("potential must be a mdapy calculator")
    sheet = _is_sheet(system.box, "elastic constants")
    if method is None:
        method = "fluctuation" if sheet else "strain"
    if method not in ("strain", "fluctuation"):
        raise InvalidParameter(
            f'method must be "strain" or "fluctuation", not {method!r}'
        )
    if not temperature > 0:
        raise InvalidParameter(f"temperature must be positive, not {temperature!r}")
    if not strain > 0:
        raise InvalidParameter(f"strain must be positive, not {strain!r}")
    if min(int(equilibration), int(production), int(every)) < 1:
        raise InvalidParameter("equilibration, production and every must be positive")
    if int(blocks) < 2 or int(production) // int(every) < int(blocks):
        raise InvalidParameter("blocks must be at least 2, with a sample each")
    run = {"thermo": int(every)}
    # the mean box under pressure, and a configuration in it
    with MolecularDynamics(system, potential, timestep=timestep) as md:
        md.velocities(2 * temperature, seed=seed)
        thermal = {
            "temperature": temperature,
            "pressure": pressure,
            "barostat": barostat,
        }
        md.run(int(equilibration), ensemble="npt", **thermal, **run)
        # the box at _BOXES times: each frame keeps every atom, on every
        # process under MPI
        boxes_every = max(int(production) // _BOXES, 1)
        md.run(
            int(production), ensemble="npt", save_every=boxes_every, **thermal, **run
        )
        boxes = np.array([f.box.matrix for f in md.frames[1:]])
        last = md.system
    mean = Box(boxes.mean(axis=0), origin=last.box.origin, pbc=last.box.pbc)
    reference = last.with_box(mean).with_columns(
        positions=mean.to_cartesian(last.box.to_fractional(last["positions"]))
    )
    pairs = _SHEET_PAIRS if sheet else _PAIRS
    if method == "fluctuation":
        constants, errors = _fluctuations(
            reference,
            potential,
            temperature,
            timestep=timestep,
            equilibration=int(equilibration),
            production=int(production),
            every=int(every),
            blocks=int(blocks),
            seed=int(seed),
        )
        if sheet:  # the components in the plane, times the height of the box
            keep = [_PAIRS.index(pair) for pair in pairs]
            height = reference.box.volume / float(
                np.linalg.norm(np.cross(*reference.box.matrix[:2]))
            )
            scale = height * _N_PER_M
            return SheetElasticResult(
                constants[np.ix_(keep, keep)] * scale,
                errors[np.ix_(keep, keep)] * scale,
            )
        return ElasticResult(constants, errors)
    potential = for_small_strains(potential, reference)
    columns = [_PAIRS.index(pair) for pair in pairs]  # of the stress, in Voigt order
    constants, errors = np.zeros((len(pairs),) * 2), np.zeros((len(pairs),) * 2)
    for k, (a, b) in enumerate(pairs):
        means, spreads = [], []
        for sign in (1.0, -1.0):
            tensor = np.zeros((3, 3))
            tensor[a, b] = tensor[b, a] = sign * strain * (1 if a == b else 0.5)
            deformed = _strained(reference, tensor)
            with MolecularDynamics(deformed, potential, timestep=timestep) as md:
                # a Langevin thermostat, as a Nose-Hoover one, being
                # deterministic, does not bring all the vibrations of a crystal
                # to the temperature after the strain; the same noise for both
                # signs, which the difference of their stresses then cancels;
                # one run, one stream of noise
                start = md.step + int(equilibration)
                md.run(
                    int(equilibration) + int(production),
                    ensemble="nvt",
                    temperature=float(temperature),
                    thermostat="langevin",
                    thermostat_damping=100 * md.timestep,
                    seed=int(seed) + k + 1,
                    **run,
                )
                table = md.thermo.filter(md.thermo["step"] > start)
            stresses = np.stack(table["stress"].to_numpy())[:, columns]
            if sheet:  # the tension, N/m: the stress times the height of the box
                matrix = deformed.box.matrix
                area = float(np.linalg.norm(np.cross(matrix[0], matrix[1])))
                volume = table["volume"].to_numpy()[:, None]
                stresses = stresses * volume / area * _N_PER_M
            mean_stress, error = _averaged(stresses, int(blocks))
            means.append(mean_stress)
            spreads.append(error)
        constants[:, k] = (means[0] - means[1]) / (2 * strain)
        errors[:, k] = np.hypot(spreads[0], spreads[1]) / (2 * strain)
    # the constants are symmetric: the mean of the two estimates of each
    # entry off the diagonal, from independent runs
    constants = (constants + constants.T) / 2
    diagonal = np.diag(errors).copy()
    errors = np.hypot(errors, errors.T) / 2
    np.fill_diagonal(errors, diagonal)
    if sheet:
        return SheetElasticResult(constants, errors)
    return ElasticResult(constants, errors)
