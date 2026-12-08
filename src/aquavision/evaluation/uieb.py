"""Provenance, inférence et export de la comparaison UIEB."""

import csv
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import re
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw
from skimage.feature import hog
import torch

from aquavision.data.archives import sha256
from aquavision.data.cyclegan import checked_path, display_image, frozen_uieb, load_image
from aquavision.models.cyclegan import generator
from .group_statistics import METHODS, aggregate
from .image_quality import classic_restore, score_image


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def test_pairs(root, digest):
    manifest = root / "uieb_manifest.json"
    marker = json.loads((root / "FROZEN.json").read_text())
    if sha256(manifest) != digest or marker["manifest_sha256"][manifest.name] != digest:
        raise ValueError("Le manifeste de test diffère du gel approuvé.")
    selected = sorted((row for row in json.loads(manifest.read_text())
                       if row["partition"] == "test"), key=lambda row: row["id"])
    ids = [row["id"] for row in selected]
    if len(ids) != 150 or len(set(ids)) != 150 or not all(re.fullmatch(r"[\w.-]+", i) for i in ids):
        raise ValueError("Identifiants UIEB de test incomplets, ambigus ou invalides.")
    return [(row, checked_path(root, row, "path"), checked_path(root, row, "reference"))
            for row in selected]


def load_models(runs, frozen, config, training, device):
    models, provenance = {}, {}
    for variant, step in config["checkpoints"].items():
        folder = runs / f"full-{variant}-protocole-01"
        artifacts = {name: folder / name for name in ("best.pt", "summary.json", "history.json")}
        hashes = {name: sha256(path) for name, path in artifacts.items()}
        summary = json.loads(artifacts["summary.json"].read_text())
        history = json.loads(artifacts["history.json"].read_text())
        identity = {"run_id": "protocole-01", "mode": "full", "variant": variant,
                    "commit": config["training_commit"], "config": training,
                    "manifest_sha256": config["manifest_sha256"], "frozen_folder": frozen.name}
        validation = [row for row in history if "validation_psnr_db" in row]
        if ([row["step"] for row in history] != list(range(1, 9601))
                or [row["step"] for row in validation] != list(range(320, 9601, 320))
                or not all(math.isfinite(row["validation_psnr_db"]) for row in validation)
                or summary["identity"] != identity
                or (summary["completed_steps"], summary["completed_epochs"],
                    summary["validation_pairs"]) != (9600, 30, 100)):
            raise ValueError(f"Journaux incohérents : {variant}")
        best = max(validation, key=lambda row: row["validation_psnr_db"])
        state = torch.load(artifacts["best.pt"], map_location="cpu", weights_only=True)
        if (state["identity"] != identity or state["step"] != step or best["step"] != step
                or state["history"] != history[:step]
                or state["best"] != best["validation_psnr_db"]
                or summary["best_validation_psnr_db"] != best["validation_psnr_db"]):
            raise ValueError(f"Le checkpoint ne correspond pas à la sélection : {variant}")
        network = generator(training["model_width"], training["residual_blocks"])
        weights = {key.removeprefix("G_AB."): weight
                   for key, weight in state["trainer"]["networks"].items()
                   if key.startswith("G_AB.")}
        network.load_state_dict(weights)
        if not all(torch.isfinite(weight).all().item() for weight in weights.values()):
            raise ValueError(f"Poids non finis : {variant}")
        if any(sha256(artifacts[name]) != digest for name, digest in hashes.items()):
            raise ValueError(f"Artefact modifié pendant le contrôle : {variant}")
        models[variant] = network.to(device).eval()
        provenance[variant] = {"identity": identity, "step": step,
                               "validation_psnr_db": best["validation_psnr_db"],
                               "directory": str(folder), "sha256": hashes,
                               "training_sessions": summary["sessions"]}
    return models, provenance


def environment(device):
    return {"python": platform.python_version(), "platform": platform.platform(),
            "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "opencv": cv2.__version__,
            **{package: version(package) for package in ("Pillow", "numpy", "scipy", "scikit-image")},
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "gpu_total_bytes": (
                torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else None
            )}


def feature(rgb, config):
    descriptor = hog(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY),
                     orientations=config["orientations"],
                     pixels_per_cell=tuple(config["pixels_per_cell"]),
                     cells_per_block=tuple(config["cells_per_block"]),
                     block_norm="L2-Hys")
    norm = np.linalg.norm(descriptor)
    return (descriptor / norm).astype(np.float32) if norm else np.zeros_like(descriptor, dtype=np.float32)


def pixel_rgb(path):
    return np.asarray(display_image(load_image(path)))


def nearest(descriptor, pool):
    distances = np.linalg.norm(pool - descriptor, axis=1)
    index = int(distances.argmin())
    return index, float(distances[index])


def calibrate(frozen, digest, config, output):
    domains = frozen_uieb(frozen, digest)
    paths = domains["A"] + domains["B"]
    pool = np.stack([feature(pixel_rgb(path), config) for path in paths])
    distances = [nearest(feature(pixel_rgb(path), config), pool)[1]
                 for _, raw, ref in domains["val"] for path in (raw, ref)]
    np.save(output / "train_features.npy", pool, allow_pickle=False)
    return {"threshold": float(np.quantile(distances, config["threshold_quantile"])),
            "validation_queries": len(distances),
            "validation_distances": distances,
            "train_paths": [path.relative_to(frozen.resolve()).as_posix() for path in paths],
            "features_sha256": sha256(output / "train_features.npy")}


@torch.inference_mode()
def restore_all(brute, tensor, models, config, device):
    outputs = {"raw": brute, "classic": classic_restore(brute, config["gray_world"], config["clahe"])}
    for variant, model in models.items():
        result = model(tensor.unsqueeze(0).to(device))[0]
        if not torch.isfinite(result).all():
            raise FloatingPointError(f"Sortie non finie du générateur {variant}.")
        outputs[variant] = np.asarray(display_image(result))
    return outputs


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"Export sans lignes : {path}")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def comparison_sheet(path, output, examples):
    headers = (*METHODS, "reference")
    sheet = Image.new("RGB", (128 * len(headers), 24 + 148 * len(examples)), "white")
    draw = ImageDraw.Draw(sheet)
    for column, header in enumerate(headers):
        draw.text((128 * column + 4, 4), header, fill="black")
    for index, (identifier, note) in enumerate(examples):
        top = 24 + 148 * index
        for column, header in enumerate(headers):
            with Image.open(output / "images" / header / f"{identifier}.png") as image:
                sheet.paste(image, (128 * column, top))
        draw.text((4, top + 130), f"{identifier} | {note}", fill="black")
    sheet.save(path)


def draw_neighbors(path, output, frozen, neighbors):
    if not neighbors:
        return
    sheet = Image.new("RGB", (512, 154 * len(neighbors)), "white")
    pen = ImageDraw.Draw(sheet)
    for index, row in enumerate(neighbors):
        y = index * 154
        with Image.open(output / row["image"]) as query:
            sheet.paste(query, (0, y))
        sheet.paste(Image.fromarray(pixel_rgb(frozen / row["train_neighbor"])), (128, y))
        pen.text((0, y + 130), f'{row["id"]} {row["method"]} | {row["distance"]:.4f}', fill="black")
        pen.text((260, y + 12), Path(row["train_neighbor"]).name, fill="black")
    sheet.save(path)


def evaluate(frozen, output, pairs, models, config, plan, pool, device):
    started = perf_counter()
    for method in (*METHODS, "reference"):
        (output / "images" / method).mkdir(parents=True)
    scores, groups, score_rows, manifest, neighbors = {}, {}, [], [], []
    neighbors_cfg, calibration = config["neighbors"], plan["calibration"]
    train_paths = calibration["train_paths"]
    for row, raw, reference in pairs:
        identifier = row["id"]
        groups[identifier] = row["group"]
        try:
            tensor = load_image(raw)
            target = pixel_rgb(reference)
            images = restore_all(np.asarray(display_image(tensor)), tensor, models, config, device)
        except (OSError, ValueError, FloatingPointError) as error:
            raise ValueError(f"UIEB {identifier} : {error}") from error
        for method, rgb in {**images, "reference": target}.items():
            relative = f"images/{method}/{identifier}.png"
            Image.fromarray(rgb).save(output / relative)
            checkpoint = plan["checkpoints"].get(method)
            manifest.append({"id": identifier, "group": row["group"], "method": method,
                             "source": row["reference"] if method == "reference" else row["path"],
                             "source_sha256": row["reference_sha256"] if method == "reference" else row["sha256"],
                             "reference": row["reference"], "output": relative,
                             "output_sha256": sha256(output / relative),
                             "checkpoint": checkpoint["directory"] + "/best.pt" if checkpoint else None,
                             "checkpoint_step": checkpoint["step"] if checkpoint else None,
                             "checkpoint_sha256": checkpoint["sha256"]["best.pt"] if checkpoint else None})
            if method == "reference":
                continue
            values = score_image(rgb, target, config)
            issues = ["psnr=inf : sortie identique à la référence (MSE=0)"
                      if metric == "psnr" and value == math.inf else f"{metric} : calcul non fini"
                      for metric, value in values.items() if not math.isfinite(value)]
            scores[identifier, method] = values
            score_rows.append({"id": identifier, "group": row["group"], "method": method,
                               **values, "non_finite_reason": "; ".join(issues)})
            neighbor, distance = nearest(feature(rgb, neighbors_cfg), pool)
            neighbors.append({"id": identifier, "method": method, "image": relative,
                              "train_neighbor": train_paths[neighbor], "distance": distance,
                              "flagged": distance <= calibration["threshold"]})

    results = aggregate(scores, groups, config["bootstrap"])
    results["neighbor_threshold"] = calibration["threshold"]
    results["neighbor_flags"] = {m: {"count": sum(r["flagged"] for r in neighbors if r["method"] == m),
                                     "rate": sum(r["flagged"] for r in neighbors if r["method"] == m) / len(groups)}
                                 for m in METHODS}
    write_csv(output / "scores.csv", score_rows)
    write_csv(output / "neighbors.csv", neighbors)
    write_json(output / "output_manifest.json", manifest)
    write_json(output / "statistics.json", results)
    figures = output / "figures"
    figures.mkdir()
    visual = config["visual"]
    ids = sorted(groups)
    rng = np.random.default_rng(visual["seed"])
    random_ids = rng.choice(ids, size=visual["random_examples"], replace=False)
    comparison_sheet(figures / "representative.png", output, [(i, "tirage fixe") for i in random_ids])
    count = visual["extremes_per_direction_per_method"]
    extremes = {}
    for method in METHODS[1:]:
        deltas = [(i, scores[i, method]["psnr"] - scores[i, "raw"]["psnr"]) for i in ids]
        finite = [(i, d) for i, d in deltas if math.isfinite(d)]
        low = sorted(((i, d) for i, d in finite if d < 0), key=lambda x: (x[1], x[0]))[:count]
        high = sorted(((i, d) for i, d in finite if d > 0), key=lambda x: (-x[1], x[0]))[:count]
        extremes[method] = {"degradations": low, "gains": high, "excluded_non_finite": len(deltas) - len(finite)}
        if low or high:
            comparison_sheet(figures / f"extremes-{method}.png", output,
                             [(i, f"{method} | delta PSNR {d:+.2f} dB") for i, d in high + low])
    flagged = sorted((r for r in neighbors if r["flagged"]),
                     key=lambda r: (r["distance"], r["id"], r["method"]))
    draw_neighbors(figures / "neighbors-flagged.png", output, frozen, flagged[:visual["neighbor_examples"]])
    write_json(output / "figure_selection.json", {"representative_ids": random_ids.tolist(),
                                                  "extremes": extremes})
    write_json(output / "execution.json", {"runtime": environment(device),
                                           "seconds_evaluation_export": perf_counter() - started,
                                           "pairs": len(groups), "scores": len(score_rows),
                                           "images": len(manifest),
                                           "non_finite_rows": sum(bool(r["non_finite_reason"]) for r in score_rows)})
