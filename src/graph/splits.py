"""Assign stable CASEID priorities while preserving annual and overall split ratios."""

import itertools
from typing import Dict, Tuple

import numpy as np

CASEID_RANDOM_SPLIT_RATIOS = {"train": 8, "validation": 1, "test": 1}


def _largest_remainder_vector(total: int) -> Dict[str, int]:
    """Allocate a total in an 8:1:1 ratio using the largest-remainder method."""

    names = tuple(CASEID_RANDOM_SPLIT_RATIOS)
    denominator = sum(CASEID_RANDOM_SPLIT_RATIOS.values())
    counts = {name: total * CASEID_RANDOM_SPLIT_RATIOS[name] // denominator for name in names}
    remainders = {name: total * CASEID_RANDOM_SPLIT_RATIOS[name] % denominator for name in names}
    missing = total - sum(counts.values())
    order = sorted(names, key=lambda name: (-remainders[name], names.index(name)))
    for name in order[:missing]:
        counts[name] += 1
    return counts


def annual_counts(year_sizes) -> Dict[int, Dict[str, int]]:
    """Compute exact overall 8:1:1 quotas with less than one case of rounding error per annual cell."""

    names = tuple(CASEID_RANDOM_SPLIT_RATIOS)
    denominator = sum(CASEID_RANDOM_SPLIT_RATIOS.values())
    floors: Dict[int, Dict[str, int]] = {}
    fractions: Dict[int, Dict[str, int]] = {}
    row_needs: Dict[int, int] = {}
    for year in sorted(year_sizes):
        total = year_sizes[year]
        floors[year] = {name: total * CASEID_RANDOM_SPLIT_RATIOS[name] // denominator for name in names}
        fractions[year] = {name: total * CASEID_RANDOM_SPLIT_RATIOS[name] % denominator for name in names}
        row_needs[year] = total - sum(floors[year].values())

    global_target = _largest_remainder_vector(sum(year_sizes.values()))
    column_needs = tuple(
        global_target[name] - sum(floors[year][name] for year in sorted(year_sizes)) for name in names
    )
    states: Dict[Tuple[int, int, int], Tuple[int, Tuple[Tuple[int, ...], ...]]] = {(0, 0, 0): (0, ())}
    for year in sorted(year_sizes):
        choices = tuple(itertools.combinations(range(len(names)), row_needs[year]))
        next_states: Dict[Tuple[int, int, int], Tuple[int, Tuple[Tuple[int, ...], ...]]] = {}
        for used, (score, history) in states.items():
            for choice in choices:
                updated = tuple(used + (1 if column in choice else 0) for column, used in enumerate(used))
                if any(updated[index] > column_needs[index] for index in range(3)):
                    continue
                candidate = (
                    score + sum(fractions[year][names[index]] for index in choice),
                    history + (choice,),
                )
                current = next_states.get(updated)
                if (
                    current is None
                    or candidate[0] > current[0]
                    or (candidate[0] == current[0] and candidate[1] < current[1])
                ):
                    next_states[updated] = candidate
        states = next_states
    if column_needs not in states:
        raise RuntimeError("Cannot generate integer quotas satisfying both annual and overall 8:1:1 ratios")

    result = {year: dict(floors[year]) for year in sorted(year_sizes)}
    for year, choice in zip(sorted(year_sizes), states[column_needs][1]):
        for index in choice:
            result[year][names[index]] += 1
    return result


def _splitmix64_priority(caseids: np.ndarray, seed: int) -> np.ndarray:
    """Use fixed integer operations to assign stable CASEID priorities independent of input order."""

    with np.errstate(over="ignore"):
        values = np.asarray(caseids, dtype=np.uint64) + np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
        values = (values ^ (values >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        values = (values ^ (values >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return values ^ (values >> np.uint64(31))
