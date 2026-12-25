"""Exact byte hashes and orientation-normalized perceptual dHash clustering."""
from __future__ import annotations


def hamming(left: str, right: str) -> int:
    if len(left) != 16 or len(right) != 16:
        raise ValueError("Expected 64-bit hexadecimal dHash values")
    return (int(left, 16) ^ int(right, 16)).bit_count()


def duplicate_components(records: list[dict], *, max_distance: int = 4) -> list[list[str]]:
    """Connected components of exact or near-duplicate images, sorted by ID.

    dHash is a candidate signal, not proof of identical dishes: manually review
    near matches, especially flat/low-detail images. Transitive links remain in
    one component to avoid crossing split boundaries.
    """
    if not 0 <= max_distance <= 64:
        raise ValueError("max_distance must be between 0 and 64")
    items = sorted(records, key=lambda record: record["id"])
    ids = [item["id"] for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError("Image IDs must be unique")
    for item in items:
        if not item.get("sha256") or not item.get("dhash"):
            raise ValueError("Every record needs sha256 and dhash")
    parent = list(range(len(items)))

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for index, left in enumerate(items):
        for other in range(index):
            right = items[other]
            if left["sha256"] == right["sha256"] or hamming(left["dhash"], right["dhash"]) <= max_distance:
                parent[root(index)] = root(other)
    components: dict[int, list[str]] = {}
    for index, item in enumerate(items):
        components.setdefault(root(index), []).append(item["id"])
    return sorted(components.values(), key=lambda component: component[0])


def duplicate_pairs(records: list[dict], *, max_distance: int = 4) -> list[dict]:
    """Expose pairwise evidence; never silently assign semantic dish labels."""
    items = sorted(records, key=lambda record: record["id"])
    result = []
    for index, left in enumerate(items):
        for right in items[:index]:
            exact = left["sha256"] == right["sha256"]
            distance = hamming(left["dhash"], right["dhash"])
            if exact or distance <= max_distance:
                result.append({"ids": [right["id"], left["id"]], "exact": exact,
                               "dhash_distance": distance})
    return result
