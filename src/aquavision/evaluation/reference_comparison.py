"""Comparaison appariée des générateurs officiels sur la validation UIEB."""

import csv
from itertools import combinations
import math
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity
import torch

from aquavision.data.cyclegan import display_image, load_image
from aquavision.training.cyclegan import save_json


def rgb_scores(pixels, target, ssim_config):
    mse = np.square(pixels.astype(np.float64) - target).mean()
    return {"psnr_db": 10 * math.log10(255 ** 2 / mse) if mse else math.inf,
            "ssim": float(structural_similarity(target, pixels, **ssim_config))}


def write_rows(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_sheet(path, samples):
    headers = list(samples[0][1])
    sheet = Image.new("RGB", (128 * len(headers), 24 + 150 * len(samples)), "white")
    draw = ImageDraw.Draw(sheet)
    for col, name in enumerate(headers):
        draw.text((128 * col + 3, 4), name, fill="black")
    for idx, (identifier, images) in enumerate(samples):
        y = idx * 150 + 24
        for col, rgb in enumerate(images.values()):
            sheet.paste(Image.fromarray(rgb), (128 * col, y))
        draw.text((3, y + 130), identifier, fill="black")
    sheet.save(path)


def paired_summary(values, tolerance=1e-12):
    counts = {"improved": sum(value > tolerance for value in values),
              "degraded": sum(value < -tolerance for value in values)}
    counts["tied"] = len(values) - sum(counts.values())
    return {**counts, "proportions": {key: count / len(values) for key, count in counts.items()},
            "mean_delta": mean(values) if all(map(math.isfinite, values)) else None}


@torch.inference_mode()
def compare_variants(pairs, generators, destination, provenance, config):
    scores, deltas, samples = [], [], {}
    variants = tuple(generators)
    comparisons = [(right, left) for left, right in combinations(variants, 2)]
    comparisons.extend((variant, "brute") for variant in variants)
    metrics = ("psnr_db", "ssim")
    for identifier, path, reference in pairs:
        source = load_image(path)
        brute = np.asarray(display_image(source))
        target = np.asarray(display_image(load_image(reference)))
        images = {"brute": brute}
        for label, generator in generators.items():
            output = generator(source.unsqueeze(0))[0]
            if not torch.isfinite(output).all():
                raise FloatingPointError(f"Sortie non finie : {identifier} / {label}")
            images[label] = np.asarray(display_image(output))
        samples[identifier] = {**images, "UIEB": target}
        matched = {method: rgb_scores(pixels, target, config["ssim"])
                   for method, pixels in images.items()}
        scores.extend({"id": identifier, "method": method, **values}
                      for method, values in matched.items())
        row = {"id": identifier}
        for left, right in comparisons:
            for metric in metrics:
                a, b = matched[left][metric], matched[right][metric]
                row[f"{left}_minus_{right}_{metric}"] = 0.0 if a == b else a - b
        deltas.append(row)

    write_rows(destination / "scores.csv", scores)
    write_rows(destination / "paired_deltas.csv", deltas)
    means = {}
    for label in ("brute", *generators):
        means[label] = {}
        for metric in metrics:
            values = [row[metric] for row in scores if row["method"] == label]
            means[label][metric] = mean(values) if all(map(math.isfinite, values)) else None
    paired = {key: paired_summary([row[key] for row in deltas]) for key in deltas[0] if key != "id"}

    selections = {"validation": list(samples)[:4]}
    previous, current = variants[-2:]
    for metric in metrics:
        key = f"{current}_minus_{previous}_{metric}"
        low = sorted(deltas, key=lambda row: (row[key], row["id"]))
        high = sorted(deltas, key=lambda row: (-row[key], row["id"]))
        selections[f"extremes-{metric}"] = [row["id"] for row in low[:2] + high[:2]]
    review_rows = []
    for name, ids in selections.items():
        write_sheet(destination / f"{name}.png", [(identifier, samples[identifier]) for identifier in ids])
        for number, identifier in enumerate(ids, 1):
            review_rows.append({"planche": name, "ligne": number, "id": identifier,
                                **dict.fromkeys(("contours", "textures", "trames", "halos", "zones_sombres",
                                                 "couleurs"), "")})
    write_rows(destination / "revue_visuelle.csv", review_rows)
    save_json(destination / "summary.json", {
        "validation_pairs": len(pairs), "checkpoints": provenance,
        "means_rgb_uint8": means, "paired": paired, "figures": selections,
        "geometry": config["geometry"], "ssim": config["ssim"],
    })
