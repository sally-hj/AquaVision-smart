"""Agrégations appariées sur un ensemble d'identifiants commun."""

from collections import defaultdict
import numpy as np

METHODS = ("raw", "classic", "V1", "V2", "V3")
METRICS = ("psnr", "ssim", "uiqm", "uciqe")


def aggregate(scores, groups, config, comparisons=None):
    ids = sorted(groups)
    expected = {(identifier, method) for identifier in ids for method in METHODS}
    if not ids or set(scores) != expected:
        raise ValueError("Scores incomplets ou méthodes désalignées.")
    by_group = defaultdict(list)
    for index, identifier in enumerate(ids):
        by_group[groups[identifier]].append(index)
    clusters = list(by_group.values())
    rng = np.random.default_rng(config["seed"])
    draws = rng.integers(len(clusters), size=(config["draws"], len(clusters)))
    sizes = np.array([len(cluster) for cluster in clusters])
    sample_sizes = sizes[draws].sum(axis=1)
    tail = (1 - config["confidence"]) / 2

    def interval(values):
        if not np.isfinite(values).all():
            return None
        sums = np.array([values[cluster].sum() for cluster in clusters])
        means = sums[draws].sum(axis=1) / sample_sizes
        return np.quantile(means, (tail, 1 - tail)).tolist()

    def column(method, metric):
        return np.array([scores[identifier, method][metric] for identifier in ids])

    raw = column("raw", "psnr")
    aggregate_metrics = {}
    for method in METHODS:
        statistics = {}
        for metric in METRICS:
            values = column(method, metric)
            invalid = int((~np.isfinite(values)).sum())
            statistics[metric] = {"mean": None if invalid else float(values.mean()),
                                  "non_finite": invalid}
            if comparisons is not None:
                statistics[metric]["std"] = (float(values.std(ddof=1))
                                              if not invalid and len(values) > 1 else None)
        psnr = column(method, "psnr")
        statistics["psnr"]["ci"] = interval(psnr)
        if method != "raw":
            with np.errstate(invalid="ignore"):
                delta = psnr - raw
            statistics["paired_psnr_gain_db"] = {
                "mean": float(delta.mean()) if np.isfinite(delta).all() else None,
                "ci": interval(delta),
                "non_finite": int((~np.isfinite(delta)).sum()),
            }
        aggregate_metrics[method] = statistics
    result = {"images": len(ids), "groups": len(clusters), "bootstrap": config,
              "methods": aggregate_metrics}
    if comparisons is not None:
        result["comparisons"] = {}
        for left, right in comparisons:
            metrics = {}
            for metric in METRICS:
                first, second = column(left, metric), column(right, metric)
                with np.errstate(invalid="ignore"):
                    delta = first - second
                equal = (first == second) | (np.abs(delta) <= 1e-12)
                counts = {"improved": int((~equal & (delta > 0)).sum()),
                          "degraded": int((~equal & (delta < 0)).sum()),
                          "tied": int(equal.sum())}
                counts["undefined"] = len(ids) - sum(counts.values())
                finite = np.isfinite(delta).all()
                values = {"mean": float(delta.mean()) if finite else None,
                          "std": float(delta.std(ddof=1)) if finite and len(ids) > 1 else None,
                          "non_finite": int((~np.isfinite(delta)).sum()),
                          **counts, "percent": {key: 100 * n / len(ids) for key, n in counts.items()}}
                if metric == "psnr":
                    values["ci"] = interval(delta)
                metrics[metric] = values
            result["comparisons"][f"{left}_minus_{right}"] = metrics
    return result
