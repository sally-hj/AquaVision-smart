"""Mesures et planches du pilote train/validation, sans données du test."""

from pathlib import Path
import shutil
from time import perf_counter

from PIL import Image, ImageDraw
import torch

from aquavision.evaluation.uieb import write_csv, write_json
from .restoration import estimate, measure, restore
from .trashcan import METHODS, checked_inputs, label_boxes


def restore_image(rgb, method, strategy, models, config, device):
    if method == "classic":
        from aquavision.evaluation.image_quality import classic_restore
        return classic_restore(rgb, config["gray_world"], config["clahe"])
    return restore(rgb, models[method], strategy, config["geometry"], device)


def save_png(path, rgb, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    Image.fromarray(rgb).save(path, format="PNG", compress_level=config["png_compress_level"])
    return perf_counter() - start


def sheet(root, paths, sample, columns, names, suffix, with_boxes):
    width, height = 192, 164
    for page, start in enumerate(range(0, len(sample), 5), 1):
        items = sample[start:start + 5]
        board = Image.new("RGB", (width * len(columns), 24 + height * len(items)), "white")
        draw = ImageDraw.Draw(board)
        for index, name in enumerate(columns):
            draw.text((index * width + 4, 5), name, fill="black")
        for row_index, (item, label) in enumerate(items):
            y = 24 + row_index * height
            for column, name in enumerate(columns):
                path = paths[item["id"]].get(name)
                if path is None:
                    draw.text((column * width + 4, y + 4), "Non disponible", fill="black")
                    continue
                with Image.open(path) as source:
                    image = source.convert("RGB")
                image.thumbnail((width, height - 18), Image.Resampling.LANCZOS)
                if with_boxes:
                    pen = ImageDraw.Draw(image)
                    for category, (x, cy, w, h) in label_boxes(label, item, len(names)):
                        x0, y0 = (x - w / 2) * image.width, (cy - h / 2) * image.height
                        x1, y1 = (x + w / 2) * image.width, (cy + h / 2) * image.height
                        pen.rectangle((x0, y0, x1, y1), outline="#ffe75a", width=1)
                        pen.text((x0, max(0, y0 - 10)), str(category), fill="#ffe75a",
                                 stroke_width=1, stroke_fill="black")
                board.paste(image, (column * width, y))
            draw.text((4, y + height - 16), f"{item['partition']} | {item['id']}", fill="black")
        board.save(root / f"{suffix}-{page:02d}.png")


def run_pilot(frozen, output, rows, names, selected, label_hashes, models, config, identity, device):
    by_id = {row["id"]: row for row in rows}
    sample, observations, failures = [], [], []
    paths = {}
    start = perf_counter()
    for identifier in selected:
        row = by_id[identifier]
        if row["partition"] not in ("train", "val"):
            raise ValueError("Le pilote est limité au train et à la validation.")
        _, label = checked_inputs(frozen, row, label_hashes[identifier], len(names))
        sample.append((row, label))
        paths[identifier] = {"Originale": frozen / row["path"]}

    for method in METHODS:
        if method != "classic":
            models[method].to(device)
        strategies = ("classic",) if method == "classic" else ("tiles", "native")
        for strategy in strategies:
            for row, label in sample:
                identifier = row["id"]
                rgb, _ = checked_inputs(frozen, row, label_hashes[identifier], len(names))
                try:
                    pixels, resources = measure(
                        lambda: restore_image(rgb, method, strategy, models, config, device),
                        torch.device("cpu") if method == "classic" else device)
                except (RuntimeError, ValueError) as error:
                    if strategy != "native":
                        raise
                    failures.append({"method": method, "strategy": strategy, "id": identifier, "reason": str(error)})
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    break
                if pixels.shape != rgb.shape or pixels.dtype != rgb.dtype:
                    raise ValueError(f"Géométrie ou type de sortie incohérent : {identifier}")
                name = "Classique" if method == "classic" else f"{method} {strategy}"
                path = output / "images" / f"{method}-{strategy}" / (Path(row["path"]).stem + ".png")
                encoding = save_png(path, pixels, config)
                paths[identifier][name] = path
                observations.append({"id": identifier, "partition": row["partition"], "method": method,
                                     "strategy": strategy, "width": row["width"], "height": row["height"],
                                     "bytes": path.stat().st_size, "label_bytes": len(label),
                                     "seconds_png": encoding, **resources})
        if method != "classic":
            models[method].cpu()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    columns = ["Originale", "Classique", *(f"{method} tiles" for method in METHODS[1:])]
    sheet(output, paths, sample, columns, names, "conditions", False)
    sheet(output, paths, sample, columns, names, "boites-yolo", True)
    for method in METHODS[1:]:
        sheet(output, paths, sample, ["Originale", f"{method} tiles", f"{method} native"],
              names, f"geometrie-{method}", True)
    failed = {(row["method"], row["strategy"]) for row in failures}
    report = {"identity": identity, "source_images": len(sample), "output_images": len(observations),
              "failures": failures, "seconds_total": perf_counter() - start,
              "local_free_bytes": shutil.disk_usage(output).free, "drive_free_bytes_in_kaggle": None,
              "estimates": estimate(rows, [row for row in observations
                                          if (row["method"], row["strategy"]) not in failed])}
    write_json(output / "pilot-report.json", report)
    write_csv(output / "pilot-mesures.csv", observations)
    write_csv(output / "revue-visuelle.csv",
              [{"id": i, "methode": method, "details_et_petits_objets": "", "raccords": "",
                "couleurs": "", "flou_trames_halos": "", "strategie_preferee": ""}
               for i in selected for method in METHODS[1:]])
    write_json(output / "classes.json", names)
    return report
