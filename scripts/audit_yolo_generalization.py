"""Mesure l’écart train–validation de deux checkpoints officiels, sans réentraînement."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from aquavision.data.archives import sha256
from aquavision.data.preparation import write_json
from aquavision.detection.checkpoints import MAP_KEY, read_json, restore_snapshot, run_epochs
from aquavision.detection.comparison import historical_train_sample
from aquavision.detection.dataset import load_frozen, prepare_original, source_reader
from aquavision.detection.restored import prepare_restored, restored_source
from audit_yolo_mosaic import evaluate

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "train-602-val-1082-fp32"


def audit(run, source, work, output, device):
    config = read_json(ROOT / "configs/phase_05.json")
    generation = read_json(ROOT / "configs/phase_04.json")
    pins = read_json(ROOT / "configs/phase_05_official.json")
    sample_sha = read_json(ROOT / "configs/phase_05b_mosaic.json")["train_sample_sha256"]
    provenance = read_json(run / "provenance.json")
    summary = read_json(run / "summary.json")
    rows = run_epochs(run, verify=True)
    condition = provenance["condition"]
    if (version("ultralytics") != config["ultralytics"] or len(rows) != 50
            or summary["status"] != "complete"
            or provenance["scope"] not in ("official-original", "official-restored")
            or provenance["config_sha256"] != pins["reference_config_sha256"]
            or provenance["settings"] != config["training"]):
        raise ValueError("Diagnostic réservé aux runs officiels terminés et à la version épinglée.")
    expected = summary["verified_checkpoints_sha256"]
    if any(sha256(run / "weights" / name) != expected[name] for name in ("best.pt", "last.pt")):
        raise ValueError("Empreinte de modèle différente du résumé vérifié.")

    if condition == "original":
        yaml, _, _ = prepare_original(source, work, generation, config)
        with source_reader(source) as (read, _):
            frozen, names, _, _ = load_frozen(read, generation, config)
    else:
        yaml, _, _ = prepare_restored(source, work, condition, generation, config, pins)
        with restored_source(source, condition) as (read, _, _):
            frozen, names, _, _ = load_frozen(lambda name: read(f"provenance/{name}"), generation, config)
    train = historical_train_sample(frozen, sample_sha)
    validation = [row for row in frozen if row["partition"] == "val"]
    if (len(train), len(validation)) != (602, 1082):
        raise ValueError("Échantillons de développement différents du plan.")
    sources = read_json(yaml)
    output.parent.mkdir(parents=True, exist_ok=True)
    results = {"protocol": PROTOCOL, "condition": condition, "seed": provenance["seed"],
               "device": device, "ultralytics": config["ultralytics"], "train_ids_sha256": sample_sha,
               "train_images": len(train), "validation_images": len(validation),
               "train_groups": len({r["group"] for r in train}), "validation_groups": len({r["group"] for r in validation}),
               "settings": config["evaluation_future"], "checkpoints": {}}
    with TemporaryDirectory(dir=output.parent) as temporary:
        scratch = Path(temporary)
        datasets = {}
        for split, selected in (("train", train), ("val", validation)):
            file_by_stem = {Path(f).stem: f for f in Path(sources[split]).read_text().splitlines()}
            selected = [{**row, "path": file_by_stem[Path(row["path"]).stem]} for row in selected]
            listing = scratch / f"{split}.txt"
            listing.write_text("".join(row["path"] + "\n" for row in selected), encoding="utf-8")
            data = scratch / f"{split}.yaml"
            write_json(data, {"train": str(listing), "val": str(listing), "names": names})
            datasets[split] = (data, selected)
        for tag, epoch in (("best", summary["best_epoch"]), ("last", summary["completed_epochs"])):
            alias = f"{tag}.pt"
            record = {"epoch": epoch, "sha256": expected[alias], "metrics": {}}
            for split, (data, selected) in datasets.items():
                print(f"Diagnostic {condition} graine {provenance['seed']} · {tag} · {split}", flush=True)
                scores, _ = evaluate(run / "weights" / alias, data, selected, names, config,
                                     scratch / f"{tag}-{split}", device)
                record["metrics"][split] = scores["metrics"]
            record["train_minus_val_map50_95"] = record["metrics"]["train"][MAP_KEY] - record["metrics"]["val"][MAP_KEY]
            results["checkpoints"][tag] = record
        results["validation_last_minus_best_map50_95"] = (
            results["checkpoints"]["last"]["metrics"]["val"][MAP_KEY]
            - results["checkpoints"]["best"]["metrics"]["val"][MAP_KEY])
        staged = scratch / output.name
        write_json(staged, results)
        staged.replace(output)
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    files = parser.add_mutually_exclusive_group(required=True)
    files.add_argument("--run", type=Path)
    files.add_argument("--archive", type=Path)
    parser.add_argument("--sha256")
    for name in ("source", "work", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--device", choices=("0", "cpu"), default="0")
    args = parser.parse_args()
    if args.run:
        audit(args.run, args.source, args.work.resolve(), args.output, args.device)
    else:
        if not args.sha256:
            parser.error("Renseigner le SHA-256 du ZIP officiel.")
        with TemporaryDirectory() as folder:
            run = Path(folder) / "run"
            restore_snapshot(args.archive, args.sha256, run)
            audit(run, args.source, args.work.resolve(), args.output, args.device)


if __name__ == "__main__":
    main()
