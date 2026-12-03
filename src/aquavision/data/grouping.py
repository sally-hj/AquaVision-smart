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


def assign_groups(rows, weights, seed, initial=None):
    """Vise les proportions par nombre d'images avec des groupes indivisibles."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    if len(groups) < len(weights) or any(weight <= 0 for weight in weights.values()):
        raise ValueError("Groupes insuffisants ou proportions de partition invalides")
    assignment = dict(initial or {})
    order = sorted(groups.keys() - assignment.keys())
    random.Random(seed).shuffle(order)
    order.sort(key=lambda key: -len(groups[key]))
    total = sum(weights.values())
    targets = {key: len(rows) * weight / total for key, weight in weights.items()}
    counts = Counter()
    for group, split in assignment.items():
        counts[split] += len(groups[group])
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


def assign_rare_class_groups(rows, weights, seed, classes):
    """Réserve des groupes couvrant les classes rares, puis équilibre les tailles."""
    sizes = Counter(row["group"] for row in rows)
    labels = defaultdict(set)
    for row in rows:
        labels[row["group"]].update(box["class"] for box in row["boxes"])
    support = {name: {group for group, names in labels.items() if name in names}
               for name in classes}
    initial = {}
    covered = defaultdict(set)
    order = sorted(sizes)
    random.Random(seed).shuffle(order)
    rank = {group: index for index, group in enumerate(order)}
    rarity = sorted(classes, key=lambda name: (len(support[name]), name))
    for name in rarity:
        for split in sorted(weights, key=weights.get):
            if name in covered[split]:
                continue
            candidates = support[name] - initial.keys()
            if candidates:
                # Priorité aux groupes compacts couvrant d'autres classes rares.
                group = min(candidates, key=lambda key: (
                    sizes[key] / sum(1 / len(support[label])
                                    for label in sorted(labels[key] - covered[split])),
                    rank[key],
                ))
                initial[group] = split
                covered[split].update(labels[group])
    return assign_groups(rows, weights, seed, initial)
