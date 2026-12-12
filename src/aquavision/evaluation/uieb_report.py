"""Tableaux, planches et graphiques du profil de réévaluation UIEB."""

import csv
import json
import math

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .group_statistics import METRICS, METHODS
from .uieb import REFERENCE_LABELS, comparison_sheet, write_csv, write_json

LABELS = {"raw": "Brute", "classic": "Classique", "V1": "V1", "V2": "V2", "V3": "V3"}
AXIS_LABELS = {"psnr": "PSNR (dB)", "ssim": "SSIM", "uiqm": "UIQM", "uciqe": "UCIQE"}


def save_figure(figure, path):
    for suffix in (".png", ".pdf"):
        figure.savefig(path.with_suffix(suffix), dpi=300, bbox_inches="tight")
    plt.close(figure)


def export_report(output):
    results = json.loads((output / "statistics.json").read_text())
    methods, comparisons = results["methods"], results["comparisons"]
    summary_rows = []
    for method in METHODS:
        for metric in METRICS:
            values = methods[method][metric]
            lo, hi = values.get("ci") or (None, None)
            summary_rows.append({"method": method, "metric": metric, "n": results["images"],
                                 "mean": values["mean"], "std": values["std"],
                                 "ci95_low": lo, "ci95_high": hi, "non_finite": values["non_finite"]})
    write_csv(output / "aggregate.csv", summary_rows)
    paired_rows = []
    for label, metrics in comparisons.items():
        for metric, values in metrics.items():
            lo, hi = values.get("ci") or (None, None)
            paired_rows.append({"comparison": label, "metric": metric, "n": results["images"],
                                "mean_delta": values["mean"], "std_delta": values["std"],
                                "ci95_low": lo, "ci95_high": hi,
                                **{key: values[key] for key in ("improved", "degraded", "tied", "undefined")},
                                **{f"{key}_pct": pct for key, pct in values["percent"].items()}})
    write_csv(output / "comparisons.csv", paired_rows)

    with (output / "scores.csv").open(newline="", encoding="utf-8") as file:
        scores = list(csv.DictReader(file))
    by_id = {(row["id"], row["method"]): row for row in scores}
    paired_scores = []
    for raw in (row for row in scores if row["method"] == "raw"):
        identifier = raw["id"]
        entry = {"id": identifier, "group": raw["group"]}
        for contrast in comparisons:
            left, right = contrast.split("_minus_")
            for metric in METRICS:
                a, b = (float(by_id[identifier, method][metric]) for method in (left, right))
                entry[f"{contrast}_{metric}"] = a - b
        paired_scores.append(entry)
    write_csv(output / "paired_scores.csv", paired_scores)

    figure_selection = output / "figure_selection.json"
    selection = json.loads(figure_selection.read_text())
    notes = [(identifier, "exemple fixe") for identifier in selection["representative_ids"]]
    figure_dir = output / "figures"
    for left, right in (("V2", "V1"), ("V3", "V2")):
        deltas = [(identifier, float(by_id[identifier, left]["psnr"]) - float(by_id[identifier, right]["psnr"]))
                  for identifier, method in by_id if method == left]
        low = sorted((item for item in deltas if math.isfinite(item[1]) and item[1] < 0),
                     key=lambda item: (item[1], item[0]))[:2]
        high = sorted((item for item in deltas if math.isfinite(item[1]) and item[1] > 0),
                      key=lambda item: (-item[1], item[0]))[:2]
        selection.setdefault("ablations", {})[f"{left}-{right}"] = {"gains": high, "degradations": low}
        if high or low:
            comparison_sheet(figure_dir / f"ablation-{left}-{right}.png", output,
                             [(identifier, f"{left}-{right} | delta PSNR {delta:+.2f} dB")
                              for identifier, delta in high + low], REFERENCE_LABELS)
        notes.extend((identifier, f"{left}-{right}") for identifier, _ in high + low)
    for method, examples in selection["extremes"].items():
        notes.extend((identifier, f"{method}-raw") for identifier, _ in
                     examples["gains"] + examples["degradations"])
    write_json(figure_selection, selection)
    write_csv(output / "visual_review.csv", [
        {"id": identifier, "selection": label, "method": method, "contours": "", "details_flou": "",
         "trames": "", "halos": "", "couleurs": "", "zones_sombres": "", "notes": ""}
        for identifier, label in dict.fromkeys(notes) for method in METHODS[1:]
    ])
    (output / "README.md").write_text(
        "# Réévaluation UIEB après consultation antérieure du test\n\n"
        "Sorties privées du profil CycleGAN officiel à 100 époques. "
        "Le plan, les poids et les versions figurent dans prepared.json et configuration.json.\n\n"
        "Les PNG RGB 128 × 128 sont classés dans images/ par condition. "
        "Le manifeste relie chaque PNG à une image source et au checkpoint éventuel. "
        "Les CSV contiennent les scores, écarts appariés, agrégats et voisins du train. "
        "Utiliser une copie de visual_review.csv pour consigner la lecture des planches.\n",
        encoding="utf-8",
    )

    with plt.rc_context({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42}):
        fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.8), layout="constrained")
        for axis, metric in zip(axes.flat, METRICS):
            for index, method in enumerate(METHODS, 1):
                values = [float(row[metric]) for row in scores if row["method"] == method]
                finite = [value for value in values if math.isfinite(value)]
                if finite:
                    axis.boxplot(finite, positions=[index], widths=0.55, manage_ticks=False)
                if len(finite) != len(values):
                    axis.text(index, 0.98, f"{len(values) - len(finite)} non finis",
                              transform=axis.get_xaxis_transform(), ha="center", va="top", fontsize=6)
            axis.set_xticks(range(1, 6), LABELS.values())
            axis.set_ylabel(AXIS_LABELS[metric])
            axis.grid(axis="y", alpha=0.22)
        save_figure(fig, figure_dir / "distributions")

        fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.5), layout="constrained")
        items = [(LABELS[method], methods[method]["psnr"]) for method in METHODS]
        paired = [(key.replace("_minus_", " − "), values["psnr"])
                  for key, values in comparisons.items()]
        for axis, entries, label in zip(axes, (items, paired), ("PSNR (dB)", "Écart apparié de PSNR (dB)")):
            for index, (_, row) in enumerate(entries):
                if row["ci"] is not None:
                    axis.hlines(index, *row["ci"], color="#286778", linewidth=1.5)
                    axis.plot(row["mean"], index, marker="o", color="#163642", markersize=4)
                else:
                    axis.text(0.02, index, "indisponible", transform=axis.get_yaxis_transform(), va="center")
            axis.set_yticks(range(len(entries)), [name for name, _ in entries])
            axis.invert_yaxis()
            axis.set_xlabel(label)
            axis.grid(axis="x", alpha=0.22)
        axes[1].axvline(0, color="0.5", linestyle="--", linewidth=1)
        save_figure(fig, figure_dir / "comparaisons-psnr")
