"""Regroupe les sources liées et répartit des groupes entiers."""

from collections import Counter, defaultdict
import random


def group_rows(rows, links):
    """Fusionne transitivement les groupes déclarés, doublons et liens visuels."""
    parent = {row["id"]: row["id"] for row in rows}
    by_key = {}

    def root(identifier):
        while parent[identifier] != identifier:
            parent[identifier] = parent[parent[identifier]]
            identifier = parent[identifier]
        return identifier

    def merge(first, second):
        left, right = sorted((root(first), root(second)))
        parent[right] = left

    for row in rows:
        keys = [("hash", row["sha256"])]
        if row.get("reference_sha256"):
            keys.append(("hash", row["reference_sha256"]))
        if row.get("source_group"):
            keys.append(("source", row["source_group"]))
        for key in keys:
            merge(row["id"], by_key.setdefault(key, row["id"]))
    for first, second in links:
        merge(first, second)
    for row in rows:
        row["group"] = root(row["id"])


def assign_groups(rows, weights, seed):
    """Vise les proportions par nombre d'images avec des groupes indivisibles."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    if len(groups) < len(weights) or any(weight <= 0 for weight in weights.values()):
        raise ValueError("Groupes insuffisants ou proportions de partition invalides")
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda key: -len(groups[key]))
    total = sum(weights.values())
    targets = {key: len(rows) * weight / total for key, weight in weights.items()}
    counts = Counter()
    assignment = {}
    for index, group in enumerate(order):
        empty = [key for key in weights if not counts[key]]
        candidates = empty if len(order) - index == len(empty) else weights
        size = len(groups[group])
        # Choisir la plus petite augmentation de l'écart quadratique aux cibles.
        selected = min(candidates, key=lambda key: size - 2 * (targets[key] - counts[key]))
        assignment[group] = selected
        counts[selected] += size
    return assignment


def verify_groups(rows):
    partitions = defaultdict(set)
    domains = defaultdict(set)
    for row in rows:
        partitions[row["group"]].add(row["partition"])
        if row.get("domain"):
            if row["partition"] != "train":
                raise ValueError("Domaine A/B réservé au train")
            domains[row["group"]].add(row["domain"])
    if any(len(values) > 1 for values in (*partitions.values(), *domains.values())):
        raise ValueError("Chevauchement entre partitions ou domaines")
