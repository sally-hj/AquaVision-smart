"""Prévisualise Mosaic ou compare les checkpoints exacts de l’époque 25."""

import argparse
import csv
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from aquavision.data.archives import sha256
from aquavision.data.preparation import write_json
from aquavision.detection.checkpoints import MAP_KEY, epoch_checkpoint, read_json, restore_snapshot
from aquavision.detection.dataset import load_frozen, prepare_original, source_reader


ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = ROOT / "configs/phase_05.json"
PILOT_CONFIG = ROOT / "configs/phase_05b_mosaic.json"
GENERATION = ROOT / "configs/phase_04.json"


def preview(train_list, names, config, policy, output):
    import torch
    from ultralytics.cfg import get_cfg
    from aquavision.detection.training import TrashCanDataset

    settings = {**config["training"], "mosaic": policy["mosaic"]}
    size = settings["imgsz"]
    random.seed(policy["seed"])
    np.random.seed(policy["seed"])
    torch.manual_seed(policy["seed"])
    dataset = TrashCanDataset(img_path=str(train_list), imgsz=size, batch_size=settings["batch"],
                              augment=True, hyp=get_cfg(overrides=settings), rect=False, cache=False,
                              stride=32, task="detect", data={"names": dict(enumerate(names)), "nc": len(names)})
    output.mkdir(parents=True, exist_ok=True)
    samples = {True: [], False: []}
    for index in random.sample(range(len(dataset)), min(len(dataset), 80)):
        sample = dataset[index]
        mixed = sample["ratio_pad"] is None
        if len(samples[mixed]) == (4 if mixed else 2):
            continue
        if tuple(sample["img"].shape[-2:]) != (size, size):
            raise ValueError("Géométrie incorrecte après augmentation.")
        samples[mixed].append(sample)
        if len(samples[True]) == 4 and len(samples[False]) == 2:
            break
    if len(samples[True]) != 4 or len(samples[False]) != 2:
        raise ValueError("Impossible de prévisualiser les deux branches Mosaic.")
    tile = 360
    panel = Image.new("RGB", (tile * 3, (tile + 24) * 2), "white")
    captions = ImageDraw.Draw(panel)
    for i, (mixed, sample) in enumerate([(k, row) for k, rows in samples.items() for row in rows]):
        img = Image.fromarray(sample["img"].permute(1, 2, 0).cpu().numpy())
        draw = ImageDraw.Draw(img)
        for category, (x, y, w, h) in zip(sample["cls"].flatten(), sample["bboxes"], strict=True):
            corners = [float(k) * size for k in (x - w / 2, y - h / 2, x + w / 2, y + h / 2)]
            draw.rectangle(corners, outline="#ffde36", width=2)
            draw.text((corners[0], max(0, corners[1] - 12)), names[int(category)], fill="#ffde36", stroke_width=1)
        col, row = i % 3, i // 3
        panel.paste(img.resize((tile, tile)), (col * tile, row * (tile + 24) + 24))
        label = "Mosaic" if mixed else "LetterBox"
        captions.text((col * tile + 5, row * (tile + 24) + 5),
                      f"{label} | {len(sample['cls'])} boîtes | 640 × 640", fill="black")
    panel.save(output / "apercu-mosaic.jpg", quality=92)
    write_json(output / "apercu-mosaic.json", {"seed_preview": policy["seed"], "mosaic_probability": policy["mosaic"],
                                             "mosaics": 4, "non_mosaics": 2, "source_partition": "train"})


def evaluate(weight, data, selected, names, config, save_dir, device, examples=()):
    from aquavision.detection.comparison import ComparisonValidator, operating_scores

    options = config["evaluation_future"]
    validator = ComparisonValidator(rows=selected, policy=options, example_ids=(e["id"] for e in examples),
                                    save_dir=save_dir, args={
        "data": str(data), "imgsz": config["training"]["imgsz"], "batch": 16, "device": device, "half": False,
        "conf": options["ap_min_confidence"], "iou": options["nms_iou"], "max_det": options["export_max_det"],
        "rect": False, "plots": False, "workers": 2, "verbose": False,
    })
    metrics = validator(model=str(weight))
    if validator.observed != {r["id"] for r in selected}:
        raise ValueError("La liste effectivement évaluée diffère de la liste prévue.")
    per_class = {}
    for i, category in enumerate(validator.metrics.box.ap_class_index):
        precision, recall, map50, ap = validator.metrics.box.class_result(i)
        per_class[names[int(category)]] = {"precision": float(precision), "recall": float(recall),
                                          "ap50": float(map50), "ap50_95": float(ap)}
    fixed = operating_scores(validator.matrix)
    fixed["by_class"] = dict(zip(names, fixed["by_class"], strict=True))
    return {"metrics": metrics, "by_class": per_class, "operating_point": fixed,
            "confusion": validator.matrix.tolist(), "example_predictions": validator.example_predictions}, validator.records


def visual_comparison(output, examples, validation, metrics):
    paths = {Path(name).name: name for name in validation}
    panels = output / "visuels-validation"
    panels.mkdir()
    for example in examples:
        path = paths[Path(example["path"]).name]
        with Image.open(path) as source:
            image = source.convert("RGB")
        w, h = image.size
        panel = Image.new("RGB", (3 * w, h + 25), "white")
        truth = image.copy()
        drawing = ImageDraw.Draw(truth)
        for box in example["boxes"]:
            x, y, bw, bh = box["xywh"]
            xyxy = ((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h)
            drawing.rectangle(xyxy, outline="#ffde36", width=2)
            drawing.text((xyxy[0], max(0, xyxy[1] - 12)), box["class"], fill="#ffde36", stroke_width=1)
        panel.paste(truth, (0, 25))
        header = ImageDraw.Draw(panel)
        header.text((5, 5), "Annotations | " + example["id"], fill="black")
        for col, (tag, label) in enumerate((("reference", "Référence"), ("mosaic", "Mosaic")), 1):
            result = image.copy()
            drawing = ImageDraw.Draw(result)
            for box in metrics[tag]["validation"]["example_predictions"][example["id"]]:
                xyxy = box["xyxy"]
                drawing.rectangle(xyxy, outline="#29ddff", width=2)
                text = f"{box['class']} {box['confidence']:.2f}"
                drawing.text((xyxy[0], max(0, xyxy[1] - 12)), text, fill="#29ddff", stroke_width=1)
            panel.paste(result, (col * w, 25))
            header.text((col * w + 5, 5), f"{label} · époque 25 · confiance ≥ 0,25", fill="black")
        panel.save(panels / Path(path).name, quality=94)


def compare(args, config, policy, yaml, validation, rows, names):
    from aquavision.detection.comparison import ap_inputs, historical_train_sample, map_at_weights, paired_bootstrap

    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        root = Path(temporary)
        ref, pilot = root / "reference", root / "mosaic"
        restore_snapshot(args.reference, policy["reference_snapshot_sha256"], ref)
        pilot_epoch = restore_snapshot(args.pilot, args.pilot_sha, pilot)
        epoch = policy["pause_epoch"]
        ref_weight, pilot_weight = epoch_checkpoint(ref, epoch), epoch_checkpoint(pilot, epoch)
        original, candidate = (read_json(run / "provenance.json") for run in (ref, pilot))
        same = ("frozen_manifest_sha256", "labels_sha256", "weights", "condition", "epochs", "seed", "batch")
        if (pilot_epoch != epoch or digest_or_none(ref_weight) != policy["reference_epoch_25_sha256"]
                or original["scope"] != "official-original" or candidate["scope"] != "pilot-mosaic"
                or candidate["pilot_config_sha256"] != sha256(PILOT_CONFIG)
                or any(original[k] != candidate[k] for k in same)
                or candidate["settings"] != {**original["settings"], "mosaic": policy["mosaic"]}):
            raise ValueError("Les deux checkpoints ne correspondent pas à la comparaison annoncée.")
        # Le ZIP pilote signé et la provenance ont été contrôlés avant la lecture PyTorch.
        import torch
        for weight in (ref_weight, pilot_weight):
            state = torch.load(weight, weights_only=False, map_location="cpu")
            if state["epoch"] != epoch - 1:
                raise ValueError("Le fichier de poids interne n’est pas celui de l’époque 25.")
            del state
        examples = read_json(ref / "validation-examples.json")
        if examples != read_json(pilot / "validation-examples.json"):
            raise ValueError("Les panneaux fixes doivent reprendre la sélection de référence.")
        stage = root / "report"
        stage.mkdir()
        val_rows = [row for row in rows if row["partition"] == "val"]
        train_rows = historical_train_sample(rows, policy["train_sample_sha256"])
        if len(val_rows) != 1082 or len(train_rows) != 602:
            raise ValueError("Effectifs d’évaluation différents du protocole.")
        paths = {Path(p).name: p for p in Path(read_json(yaml)["train"]).read_text().splitlines()}
        train_list = root / "train_diagnostic.txt"
        train_list.write_text("".join(paths[Path(row["path"]).name] + "\n" for row in train_rows), encoding="utf-8")
        train_yaml = root / "train_as_validation.yaml"
        write_json(train_yaml, {"train": str(train_list), "val": str(train_list), "names": names})
        records = {}
        metrics = {}
        for tag, weight in (("reference", ref_weight), ("mosaic", pilot_weight)):
            print(f"Évaluation {tag}, 1 082 images de validation et 602 images du train", flush=True)
            val_result, records[tag] = evaluate(weight, yaml, val_rows, names, config, root / f"val-{tag}",
                                                args.device, examples=examples)
            train_result, _ = evaluate(weight, train_yaml, train_rows, names, config, root / f"train-{tag}", args.device)
            metrics[tag] = {"validation": val_result, "train_sample": train_result,
                            "train_minus_validation_map50_95": train_result["metrics"][MAP_KEY] - val_result["metrics"][MAP_KEY]}
        groups = sorted({row["group"] for row in val_rows})
        for tag in metrics:
            rebuilt = map_at_weights(ap_inputs(records[tag], groups, len(names)), np.ones(len(groups), dtype=int))
            if not np.isclose(rebuilt, metrics[tag]["validation"]["metrics"][MAP_KEY], atol=1e-7, rtol=0):
                raise ValueError("L’AP reconstruite ne concorde pas avec l’évaluateur Ultralytics.")
        options = config["evaluation_future"]
        boot = paired_bootstrap(records["reference"], records["mosaic"], groups, len(names),
                                options["bootstrap_draws"], options["bootstrap_seed"])
        (stage / "bootstrap-deltas.csv").write_text("delta_map50_95\n" + "\n".join(map(str, boot.pop("deltas"))) + "\n")
        before, after = (metrics[tag]["validation"] for tag in ("reference", "mosaic"))
        gain = after["metrics"][MAP_KEY] - before["metrics"][MAP_KEY]
        recall_before, recall_after = (entry["operating_point"]["recall_micro"] for entry in (before, after))
        criteria = {"gain_ge_2_points": gain >= policy["minimum_map_gain"],
                    "ci95_lower_positive": boot["ci95"][0] > 0,
                    "recall_micro_maintained": recall_after >= recall_before}
        summary = {"epoch": epoch, "validation_images": len(val_rows), "train_sample_images": len(train_rows),
                   "train_sample_sha256": policy["train_sample_sha256"],
                   "checkpoint_sha256": {"reference": sha256(ref_weight), "mosaic": sha256(pilot_weight)},
                   "evaluator": {"ultralytics": version("ultralytics"), "device": args.device, "fp16": False,
                                 "settings": options, "confusion_axis": [*names, "fond"]},
                   "gain_map50_95": gain, "bootstrap": boot, "recall_micro": [recall_before, recall_after],
                   "criteria": criteria, "promising_at_epoch25": all(criteria.values())}
        write_json(stage / "decision.json", summary)
        write_json(stage / "metrics.json", metrics)
        with (stage / "par-classe.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["condition", "partition", "classe", "AP50", "AP50-95", "precision_native",
                             "rappel_natif", "TP_conf025", "FP_conf025", "FN_conf025"])
            for tag, partitions in metrics.items():
                for split in ("validation", "train_sample"):
                    report = partitions[split]
                    for name in names:
                        ap = report["by_class"].get(name, {})
                        errors = report["operating_point"]["by_class"][name]
                        writer.writerow([tag, split, name, *(ap.get(k) for k in ("ap50", "ap50_95", "precision", "recall")),
                                         *(errors[k] for k in ("tp", "fp", "fn"))])
        visual_comparison(stage, examples, validation, metrics)
        stage.rename(output)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def digest_or_none(path):
    return sha256(path) if path.is_file() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preview", "compare"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--pilot-sha")
    parser.add_argument("--device", choices=("0", "cpu"), default="0")
    args = parser.parse_args()
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    config, policy, generation = map(read_json, (BASE_CONFIG, PILOT_CONFIG, GENERATION))
    if version("ultralytics") != config["ultralytics"]:
        parser.error("Utiliser la version d’Ultralytics épinglée par le projet.")
    if args.stage == "compare" and not all((args.reference, args.pilot, args.pilot_sha)):
        parser.error("Fournir le ZIP de référence, le ZIP pilote à 25 et son SHA-256.")
    yaml, validation, audit = prepare_original(args.source, args.work.resolve(), generation, config)
    if args.stage == "preview":
        preview(Path(read_json(yaml)["train"]), audit["classes"], config, policy, args.output)
    else:
        with source_reader(args.source) as (read, _):
            rows, names, _, _ = load_frozen(read, generation, config)
        compare(args, config, policy, yaml, validation, rows, names)


if __name__ == "__main__":
    main()
