# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The scattering of phonons for ``thermal_conductivity`` on a GPU: what
``_OnProcessor`` of ``_conductivity`` does on the processor, by the kernels
of src/cuda/phonon_scattering.cu."""

import functools
from collections.abc import Callable
from typing import Any

import numpy as np

from mdapy.calculators import _gpu
from mdapy.properties._boltzmann import _BESIDE, _CollisionMatrix, _elastic_points
from mdapy.properties._four_phonons import _Quartic
from mdapy.properties._phonons import _SAME_VELOCITY, _flat

# the bytes of the memory of the GPU for the collision matrix and the triplets
# at once; 0: what suits it
_BYTES = 0


def _advised(compute: Callable) -> Callable:
    """A method whose MemoryError on the GPU says what takes less."""

    @functools.wraps(compute)
    def wrapped(*args: Any, **options: Any) -> Any:
        try:
            return compute(*args, **options)
        except MemoryError as error:
            raise MemoryError(
                f"{error}. A coarser mesh and fewer temperatures at once take less, "
                "and so does the processor"
            ) from None

    return wrapped


class _OnDevice:
    """The scattering of the modes of the irreducible wave vectors on the
    GPU. The collision matrix stays there where it fits, and is solved there;
    otherwise its rows come to the host as they are finished."""

    @_advised
    def __init__(
        self,
        *,
        counts: np.ndarray,
        frequencies: np.ndarray,
        vectors: np.ndarray,
        occupations: np.ndarray,
        irreducible: np.ndarray,
        images: np.ndarray,
        bonds: dict[str, np.ndarray],
        terms: dict[str, np.ndarray],
        star: dict[str, np.ndarray | float] | None,
        sigma: float | None,
        variances: np.ndarray | None,
        scale: float,
        matrix: _CollisionMatrix | None,
        quartic: _Quartic | None,
        precision: str,
    ):
        self.__irreducible = irreducible
        self.__images = images
        self.__scale = scale
        self.__matrix = matrix
        self.__four = quartic
        self.__kernels = _gpu.cuda().PhononScattering(
            frequencies=np.ascontiguousarray(frequencies),
            vectors=_flat(vectors),
            occupations=np.ascontiguousarray(occupations),
            irreducible=irreducible.astype(np.int64),
            live=_SAME_VELOCITY,
            degenerate=_SAME_VELOCITY,
            counts=counts.astype(np.int64),
            bonds=bonds,
            terms=terms,
            star=star,
            sigma=sigma or 0.0,
            variances=variances,
            layout=None if matrix is None else matrix.layout,
            scale=scale,
            most=_BYTES,
            precision=precision,
            quartic=None if quartic is None else vars(quartic),
        )
        self.__rows = matrix is not None and not self.__kernels.keeps_matrix
        if self.__rows:
            matrix.reserve()
        self.at_once = self.__kernels.at_once

    @_advised
    def by_masses(self, slot: int) -> None:
        points, times = _elastic_points(self.__irreducible[slot], self.__images)
        self.__kernels.scatter_masses(slot, points.astype(np.int64), times, _BESIDE)

    @_advised
    def by_phonons(
        self, slot: int, second: np.ndarray, third: np.ndarray, times: np.ndarray
    ) -> None:
        self.__kernels.scatter(
            slot,
            np.ascontiguousarray(second, dtype=np.int64),
            np.ascontiguousarray(third, dtype=np.int64),
            np.ascontiguousarray(times),
        )

    @_advised
    def by_four_phonons(
        self, slot: int, quadruplets: np.ndarray, times: np.ndarray
    ) -> None:
        self.__kernels.scatter_four(slot, quadruplets, times)

    def finish(self, slot: int) -> None:
        if self.__rows:
            self.__matrix.put(slot, self.__kernels.rows())

    def rates(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        phonons, four, masses = self.__kernels.rates()
        if self.__four is not None:
            four = self.__four.scale * four
        return self.__scale * phonons, four, masses

    def solve(self, *arguments: np.ndarray) -> np.ndarray:
        if self.__rows:
            return self.__matrix.solve(*arguments)
        self.__kernels.symmetrize()
        return self.__matrix.solve(*arguments, self.__kernels.multiply)
