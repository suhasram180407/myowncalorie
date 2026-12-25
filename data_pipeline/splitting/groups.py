"""Deterministic grouped split with cross-split leakage assertions."""
from __future__ import annotations

import hashlib

from data_pipeline.deduplication.duplicates import duplicate_components, hamming

SPLITS = ("train", "val", "test")


def split_records(records: list[dict], *, seed: int = 42,
                  fractions: tuple[float, float, float] = (0.7, 0.15, 0.15),
                  max_distance: int = 4) -> dict[str, str]:
    """Keep caller-specified groups AND duplicate components indivisible.

    Fraction targets are approximate because whole groups cannot be split. Split
    assignments do not imply any training or independently evaluated model.
    """
    if len(fractions) != 3 or any(value < 0 for value in fractions) or abs(sum(fractions) - 1) > 1e-9:
        raise ValueError("fractions must be three nonnegative values summing to one")
    components = duplicate_components(records, max_distance=max_distance)
    index = {record["id"]: record for record in records}
    parent = {key: key for key in index}

    def root(key: str) -> str:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(first: str, second: str) -> None:
        parent[root(first)] = root(second)

    for component in components:
        for key in component[1:]:
            union(component[0], key)
    groups: dict[str, str] = {}
    for record in records:
        group = record.get("group_id")
        if group is None or not isinstance(group, str) or not group:
            raise ValueError("Explicit nonempty group_id required for each image")
        if group in groups:
            union(groups[group], record["id"])
        else:
            groups[group] = record["id"]
    linked: dict[str, list[str]] = {}
    for key in index:
        linked.setdefault(root(key), []).append(key)
    ordered = sorted((sorted(ids) for ids in linked.values()),
                     key=lambda ids: (-len(ids), hashlib.sha256(f"{seed}:{','.join(ids)}".encode()).hexdigest()))
    counts = {name: 0 for name in SPLITS}
    assignment = {}
    for ids in ordered:
        available = [name for name, fraction in zip(SPLITS, fractions) if fraction > 0]
        name = max(available, key=lambda split: (fractions[SPLITS.index(split)] * len(records) - counts[split],
                                                  -SPLITS.index(split)))
        for key in ids:
            assignment[key] = name
        counts[name] += len(ids)
    check_leakage(records, assignment, max_distance=max_distance)
    return dict(sorted(assignment.items()))


def check_leakage(records: list[dict], assignment: dict[str, str], *, max_distance: int = 4) -> None:
    ids = [record["id"] for record in records]
    if len(set(ids)) != len(ids) or set(ids) != set(assignment) or set(assignment.values()) - set(SPLITS):
        raise ValueError("Assignments must cover each unique ID with a known split")
    group_splits: dict[str, str] = {}
    for item in records:
        group = item.get("group_id")
        if not group:
            raise ValueError("Missing group_id")
        if group in group_splits and group_splits[group] != assignment[item["id"]]:
            raise ValueError(f"Group leakage: {group}")
        group_splits[group] = assignment[item["id"]]
    for index, left in enumerate(records):
        for right in records[:index]:
            if assignment[left["id"]] == assignment[right["id"]]:
                continue
            if left["sha256"] == right["sha256"]:
                raise ValueError("Exact duplicate leakage")
            if hamming(left["dhash"], right["dhash"]) <= max_distance:
                raise ValueError("Perceptual duplicate leakage")
