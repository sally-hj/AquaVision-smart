"""Agrégations appariées sur un ensemble d'identifiants commun."""

from collections import defaultdict
import numpy as np

METHODS = ("raw", "classic", "V1", "V2", "V3")
METRICS = ("psnr", "ssim", "uiqm", "uciqe")


def aggregate(scores, groups, config):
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
    return {"images": len(ids), "groups": len(clusters), "bootstrap": config,
            "methods": aggregate_metrics}
