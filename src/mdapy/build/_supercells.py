# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The superlattices of a crystal and the groups of their sites.

A parent crystal is a lattice with rows (3, 3), S sites per cell and the
operations of its space group. A superlattice of n cells is written as an
integer matrix whose columns times the lattice are its vectors, in lower
triangular Hermite normal form. Its n S sites are numbered n' S + b, with n'
the parent translation and b the site of the parent cell.
"""

import itertools
from collections.abc import Iterator

import numpy as np


def hermite(columns: np.ndarray) -> np.ndarray:
    """(3, 3) the lower triangular Hermite normal form of the lattice spanned
    by the integer columns (3, K) of a matrix of rank 3."""
    m = [[int(x) for x in row] for row in columns]
    for i in range(3):
        for j in range(i + 1, len(m[0])):
            while m[i][j]:
                q = m[i][i] // m[i][j]
                for row in m:
                    row[i], row[j] = row[j], row[i] - q * row[j]
        if m[i][i] < 0:
            for row in m:
                row[i] = -row[i]
        for j in range(i):
            q = m[i][j] // m[i][i]
            for row in m:
                row[j] -= q * row[i]
    return np.array([row[:3] for row in m], dtype=np.int64)


def divisors(n: int) -> list[int]:
    return [d for d in range(1, n + 1) if n % d == 0]


def _all_hermite(n: int) -> Iterator[np.ndarray]:
    for a in divisors(n):
        for c in divisors(n // a):
            f = n // a // c
            for b, d, e in itertools.product(range(c), range(f), range(f)):
                yield np.array([[a, 0, 0], [b, c, 0], [d, e, f]], dtype=np.int64)


def superlattices(
    n: int, rotations: list[np.ndarray]
) -> Iterator[tuple[np.ndarray, list[np.ndarray]]]:
    """One superlattice of n cells of each set that the rotations, integer
    matrices on the columns, turn into each other, with all of the set."""
    seen: set[bytes] = set()
    for h in _all_hermite(n):
        if h.tobytes() in seen:
            continue
        images = {m.tobytes(): m for m in (hermite(w @ h) for w in rotations)}
        seen.update(images)
        yield h, list(images.values())


def contains(h: np.ndarray, other: np.ndarray) -> bool:
    """Whether the lattice of h contains that of other."""
    m = np.linalg.solve(h, other)
    return bool(np.abs(m - np.round(m)).max() < 1e-8)


def translations(h: np.ndarray) -> np.ndarray:
    """(n, 3) the parent translations inside a superlattice, in the order of
    the sites."""
    ranges = (range(h[i, i]) for i in range(3))
    return np.array(list(itertools.product(*ranges)), dtype=np.int64)


def number(h: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The index of each parent translation t (..., 3) modulo the
    superlattice."""
    t = t.copy()
    for i in range(2):
        t -= (t[..., i] // h[i, i])[..., None] * h[:, i]
    return (t[..., 0] * h[1, 1] + t[..., 1]) * h[2, 2] + t[..., 2] % h[2, 2]


def images(h: np.ndarray, target: np.ndarray, operation: tuple) -> np.ndarray:
    """(n S,) the site of the superlattice target to which an operation
    (rotation, site of each site, its parent translation) takes each site of
    h; target is the superlattice that the rotation makes of h."""
    rotation, sites, shifts = operation
    moved = translations(h) @ rotation.T
    return (
        number(target, moved[:, None, :] + shifts[None]) * len(sites) + sites
    ).ravel()


def group(
    h: np.ndarray, operations: list[tuple], variable: np.ndarray
) -> tuple[np.ndarray, int]:
    """The permutations (P, N) of the variable sites of a superlattice by the
    parent translations and the space group operations that keep it, the
    identity and the other translations first, and the number n of
    translations. variable (S,) bool marks the parent sites that vary."""
    t = translations(h)
    n, s = len(t), len(variable)
    # the variable sites of the superlattice, and the number of each among them
    chosen = np.flatnonzero(np.tile(variable, n))
    rank = np.full(n * s, -1, dtype=np.int64)
    rank[chosen] = np.arange(len(chosen))
    basis = np.arange(s)
    moves = np.array(
        [(number(h, t + shift)[:, None] * s + basis).ravel() for shift in t]
    )
    moves = rank[moves[:, chosen]]
    inverse = np.linalg.inv(h)
    points = {}
    for operation in operations:
        m = inverse @ operation[0] @ h
        if np.abs(m - np.round(m)).max() > 1e-8:
            continue
        point = rank[images(h, h, operation)[chosen]]
        points.setdefault(point.tobytes(), point)
    found = {move.astype(np.int32).tobytes(): None for move in moves}
    for point in points.values():
        for row in point[moves].astype(np.int32):
            found.setdefault(row.tobytes(), None)
    flat = np.frombuffer(b"".join(found), dtype=np.int32)
    return flat.reshape(len(found), len(chosen)), n


def _moebius(moves: np.ndarray) -> list[tuple[int, list[list[int]]]]:
    """The subgroups of the translations, permutations (n, N) of the sites, on
    which the Möbius function of the lattice of subgroups does not vanish: the
    products of elementary abelian groups, each as (its value, generators)."""
    n = len(moves)
    identity = tuple(range(moves.shape[1]))
    elements = [tuple(row) for row in moves.tolist()]

    def product(a: tuple, b: tuple) -> tuple:
        return tuple(a[i] for i in b)

    def powers(a: tuple, count: int) -> list[tuple]:
        found = [identity]
        for _ in range(count - 1):
            found.append(product(found[-1], a))
        return found

    total: list[tuple[int, list]] = [(1, [])]
    for p in divisors(n)[1:]:
        if any(p % q == 0 for q in range(2, p)):
            continue
        order_p = [
            a for a in elements if a != identity and powers(a, p + 1)[p] == identity
        ]
        part: list[tuple[int, list]] = [(1, [])]
        seen = {frozenset([identity])}
        level = [(frozenset([identity]), [])]
        rank = 0
        while level:
            rank += 1
            grown = []
            for subgroup, generators in level:
                for a in order_p:
                    if a in subgroup:
                        continue
                    larger = frozenset(
                        product(x, y) for x in subgroup for y in powers(a, p)
                    )
                    if larger in seen:
                        continue
                    seen.add(larger)
                    grown.append((larger, [*generators, list(a)]))
                    value = (-1) ** rank * p ** (rank * (rank - 1) // 2)
                    part.append((value, [*generators, list(a)]))
            level = grown
        total = [(m * v, g + more) for m, g in total for v, more in part]
    return total


def _classes(size: int, generators: list[list[int]]) -> tuple[list[int], list[int]]:
    """The orbit of each site under the generators, and a site of each
    orbit."""
    of = [-1] * size
    first = []
    for start in range(size):
        if of[start] >= 0:
            continue
        of[start] = len(first)
        stack = [start]
        while stack:
            i = stack.pop()
            for g in generators:
                if of[g[i]] < 0:
                    of[g[i]] = len(first)
                    stack.append(g[i])
        first.append(start)
    return of, first


def _normalized(of: list[int], first: list[int], row: list[int]) -> tuple:
    """The classes of the smallest group of translations holding those of
    ``of`` that the operation row maps onto itself: ``of`` and ``first`` of
    the classes merged until row takes each class into one."""
    parent = list(range(len(first)))

    def root(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    merged = True
    while merged:
        merged = False
        image: dict[int, int] = {}
        for i, j in enumerate(row):
            a, b = root(of[i]), root(of[j])
            other = root(image.setdefault(a, b))
            if other != b:
                parent[other] = b
                merged = True
    number_: dict[int, int] = {}
    classes, members = [-1] * len(of), []
    for i in range(len(of)):
        a = root(of[i])
        if a not in number_:
            number_[a] = len(members)
            members.append(i)
        classes[i] = number_[a]
    return classes, members


def count(
    permutations: np.ndarray,
    n: int,
    allowed: np.ndarray,
    lowest: list[int],
    highest: list[int],
    exchanges: list[list[int]],
) -> dict[tuple[int, ...], int]:
    """The number of arrangements that the search would find, by composition,
    without making them: Burnside's lemma over the group, with Möbius
    inversion over the translations to leave out those of a smaller cell.

    allowed (N, K) says which species a site may hold, lowest and highest (K,)
    bound the number of sites of each, and exchanges (E, K) are permutations of
    the species that make arrangements equivalent, the identity first. The
    keys are compositions (K,), of those that an exchange turns into each other
    the smallest."""
    size = permutations.shape[1]
    species = len(lowest)
    rows = permutations.tolist()
    sets = [tuple(k for k in range(species) if row[k]) for row in allowed.tolist()]
    inverses = []
    for exchange in exchanges:
        inverse = [0] * species
        for k, image in enumerate(exchange):
            inverse[image] = k
        inverses.append(inverse)
    cache: dict[tuple, dict] = {}

    def spread(cycles: tuple) -> dict:
        """{composition: number} of the fixed labelings of these cycles."""
        found = {(0,) * species: 1}
        for options in cycles:
            grown: dict[tuple, int] = {}
            for composition, number_ in found.items():
                for option in options:
                    total = tuple(a + b for a, b in zip(composition, option))
                    if all(a <= b for a, b in zip(total, highest)):
                        grown[total] = grown.get(total, 0) + number_
            found = grown
        return {
            c: m for c, m in found.items() if all(a >= b for a, b in zip(c, lowest))
        }

    sums: dict[tuple[int, ...], int] = {}
    for value, generators in _moebius(permutations[:n]):
        of, first = _classes(size, generators)
        tally: dict[tuple, int] = {}
        for row in rows:
            # what the operation and these translations keep, its conjugates
            # with the translations keep too
            classes, members = of, first
            if generators:
                classes, members = _normalized(of, first, row)
            quotient = [classes[row[i]] for i in members]
            lengths = []
            seen = [False] * len(members)
            for start in range(len(members)):
                length, i = 0, start
                while not seen[i]:
                    seen[i] = True
                    i = quotient[i]
                    length += 1
                if length:
                    lengths.append((length, sets[members[start]]))
            key = (size // len(members), tuple(sorted(lengths)))
            tally[key] = tally.get(key, 0) + 1
        for inverse in inverses:
            for (weight, key), times in tally.items():  # weight: sites in a class
                options = []
                for length, choices in key:
                    found = []
                    for k in choices:
                        composition = [0] * species
                        c = k
                        for _ in range(length):
                            composition[c] += weight
                            c = inverse[c]
                        if c == k:
                            found.append(tuple(composition))
                    options.append(tuple(found))
                cycles = tuple(sorted(options))
                if cycles not in cache:
                    cache[cycles] = spread(cycles)
                for composition, number_ in cache[cycles].items():
                    low = min(tuple(composition[k] for k in e) for e in exchanges)
                    sums[low] = sums.get(low, 0) + value * times * number_
    order = len(rows) * len(exchanges)
    return {c: m // order for c, m in sums.items() if m}
