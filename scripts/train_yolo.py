"""Entraînement et validation YOLO sur les partitions de développement TrashCan."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.request import urlopen
from tempfile import TemporaryDirectory

from aquavision.data.archives import sha256 as file_sha256
from aquavision.data.preparation import write_json
from aquavision.detection.checkpoints import (
    MAP_KEY, best_epoch, make_snapshot, read_json, refresh_run, restore_snapshot, run_epochs,
)
from aquavision.detection.dataset import prepare_original
from aquavision.detection.restored import prepare_restored
from aquavision.generation.trashcan import METHODS

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/phase_05.json"
GENERATION = ROOT / "configs/phase_04.json"
MOSAIC = ROOT / "configs/phase_05b_mosaic.json"
OFFICIAL_APPROVAL = "AUTORISER_PHASE_5B"
CHECKPOINT_INTERVAL = 10


def environment(config):
    import torch
    import torchvision

    if version("ultralytics") != config["ultralytics"]:
        raise RuntimeError(f"Installer Ultralytics {config['ultralytics']}.")
    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise RuntimeError("Activer un accélérateur GPU NVIDIA dans Kaggle.")
    boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]], device="cuda:0")
    torchvision.ops.nms(boxes, torch.ones(1, device=boxes.device), 0.5)
    return {"python": sys.version.split()[0], "torch": version("torch"),
            "torchvision": version("torchvision"), "cuda": torch.version.cuda,
            "numpy": version("numpy"), "opencv": __import__("cv2").__version__,
            "pillow": version("pillow"), "ultralytics": version("ultralytics"),
            "gpu": torch.cuda.get_device_name(0),
            "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory}


def ensure_weights(path, config):
    expected = config["weights"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as directory:
            staged = Path(directory) / "yolov8n.pt"
            with urlopen(expected["url"], timeout=60) as stream, staged.open("xb") as output:
                shutil.copyfileobj(stream, output)
            if file_sha256(staged) != expected["sha256"]:
                raise ValueError("Le téléchargement du poids COCO a produit une empreinte inattendue.")
            staged.rename(path)
    if file_sha256(path) != expected["sha256"]:
        raise ValueError(f"Le fichier n’est pas le poids YOLOv8n COCO approuvé : {path}")
    return expected["sha256"]


def technical_provenance(config, batch, hardware):
    return {
        "scope": "technical-only", "condition": "original", "epochs": config["technical"]["epochs"],
        "seed": config["technical"]["seed"], "batch": batch, "hardware_and_versions": hardware,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "config_sha256": file_sha256(CONFIG), "frozen_manifest_sha256": read_json(GENERATION)["manifest_sha256"],
        "labels_sha256": config["labels_sha256"], "weights": config["weights"],
        "settings": {**config["training"], "batch": batch, "nbs": batch},
    }


def run_provenance(args, config, hardware):
    provenance = technical_provenance(config, args.batch, hardware)
    if args.stage in ("official-original", "official-restored", "pilot-mosaic"):
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--", "src", "scripts", "configs", "requirements"],
            cwd=ROOT, text=True,
        )
        if dirty.strip():
            raise ValueError("Les runs officiels exigent le code et la configuration du commit publié.")
        provenance.update(scope="official-original", seed=args.seed, epochs=config["official_epochs"],
                          checkpoint_interval=CHECKPOINT_INTERVAL)
        if args.stage != "pilot-mosaic":
            official = read_json(CONFIG.with_name("phase_05_official.json"))
            if (provenance["config_sha256"], provenance["frozen_manifest_sha256"]) != (
                official["reference_config_sha256"], official["frozen_manifest_sha256"]
            ):
                raise ValueError("Recette ou partition différente de la référence graine 42.")
            provenance["reference_commit"] = official["reference_commit"]
            if args.stage == "official-restored":
                provenance.update(scope="official-restored", condition=args.method,
                                  development_manifest_sha256=official["development_manifest_sha256"][args.method])
        if args.stage == "pilot-mosaic":
            policy = read_json(MOSAIC)
            provenance.update(scope="pilot-mosaic", pilot_config_sha256=file_sha256(MOSAIC),
                              checkpoint_milestones=policy["milestones"], keep_epochs=[policy["pause_epoch"]])
            provenance["settings"]["mosaic"] = policy["mosaic"]
    return provenance


def finish_technical(run, config, validation, history):
    from ultralytics import YOLO

    summary_path = run / "summary.json"
    best = refresh_run(run, history)
    epochs = config["technical"]["epochs"]
    complete = len(history) == epochs
    mean_seconds = sum(row["seconds"] for row in history) / len(history)
    options = config["evaluation_future"]
    if complete:
        paths = validation[:config["technical"]["validation_examples"]]
        examples = YOLO(run / "weights/best.pt").predict(
            source=paths, device=0, imgsz=config["training"]["imgsz"], rect=False,
            conf=options["operating_confidence"], iou=options["nms_iou"],
            max_det=options["export_max_det"], verbose=False,
        )
        folder = run / "validation-predictions"
        folder.mkdir(exist_ok=True)
        for result in examples:
            result.save(filename=str(folder / f"{Path(result.path).stem}.jpg"))
    summary = {
        "scope": "technical-only", "status": "complete" if complete else "paused",
        "completed_epochs": len(history), "target_epochs": epochs, "best_epoch": best["epoch"],
        "best_validation_map50_95": best["metrics"][MAP_KEY], "history": history,
        "official_estimate": {
            "status": "projection depuis les époques techniques mesurées",
            "epochs_per_run": config["official_epochs"],
            "runs": 15, "seconds_per_epoch_measured": round(mean_seconds, 3),
            "training_validation_hours_15_runs": round(mean_seconds * config["official_epochs"] * 15 / 3600, 2),
            "estimated_bytes_two_checkpoints_per_run": 15 * 2 * max(row["checkpoint_bytes"] for row in history),
            "estimated_bytes_three_checkpoints_per_run": 15 * 3 * max(row["checkpoint_bytes"] for row in history),
            "excluded": "transferts, compression, évaluations finales et pauses Kaggle",
        },
        "verified_checkpoints_sha256": {
            name: file_sha256(run / "weights" / name) for name in ("last.pt", "best.pt")
        },
    }
    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def train_detector(args, config):
    import torch
    from ultralytics import settings
    from aquavision.detection.reporting import archive_destination, publish_official_milestone, render_validation
    from aquavision.detection.training import PlannedPause, TrashCanTrainer

    hardware = environment(config)
    ensure_weights(args.weights, config)
    settings.update({name: False for name in ("wandb", "clearml", "comet", "dvc", "mlflow",
                                              "neptune", "raytune", "tensorboard")
                     if name in settings})
    run, work = args.run.resolve(), args.work.resolve()
    if work.is_relative_to(run) or run.is_relative_to(work):
        raise ValueError("Garder les données temporaires et les résultats dans deux dossiers distincts.")
    if shutil.disk_usage(run.parent if run.parent.exists() else Path.cwd()).free < 768 * 1024**2:
        raise OSError("Prévoir au moins 768 Mio libres pour les données de travail et les checkpoints.")
    provenance = run_provenance(args, config, hardware)
    pilot = provenance["scope"] == "pilot-mosaic"
    restored = provenance["scope"] == "official-restored"
    official = provenance["scope"] in ("official-original", "official-restored", "pilot-mosaic")
    epochs = provenance["epochs"]
    exports = args.exports.resolve() if official else None
    if official and (exports.is_relative_to(run) or run.is_relative_to(exports) or exports.is_relative_to(work)):
        raise ValueError("Placer les ZIP dans un dossier d’export distinct des données et du run.")
    if args.resume:
        if not run.is_dir() or read_json(run / "provenance.json") != provenance:
            raise ValueError("La reprise demande le même commit, gel, lot, poids COCO et environnement.")
        if (run / "summary.json").exists() and read_json(run / "summary.json")["status"] == "complete":
            final = archive_destination(exports, run, epochs) if official else None
            if final is None or final.with_suffix(".zip.sha256").is_file() and final.is_file():
                raise ValueError(f"Le run est terminé et protégé : {run}")
    else:
        run.mkdir(parents=True, exist_ok=False)
        write_json(run / "provenance.json", provenance)

    lock = run / ".running"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise RuntimeError(f"Verrou présent {lock}. Confirmer l’arrêt du processus avant d’intervenir.") from error
    try:
        history = run_epochs(run, verify=True)
        pause_after = args.until_epoch if official else config["technical"]["interrupt_after"] if args.pause else None
        target = pause_after or epochs
        milestones = provenance.get("checkpoint_milestones", range(CHECKPOINT_INTERVAL, epochs + 1, CHECKPOINT_INTERVAL))
        if pilot and target == epochs and (not history or history[-1]["epoch"] < read_json(MOSAIC)["pause_epoch"]):
            raise ValueError("La poursuite à 50 requiert l’état complet du pilote à partir de l’époque 25.")
        if official and history:
            latest = history[-1]["epoch"]
            if latest > target or (not pilot and latest < epochs and target == latest):
                raise ValueError(f"L’époque {latest} est déjà acquise. Indiquer une échéance ultérieure.")
        resume_weights = None
        if history:
            refresh_run(run, history)
            resume_weights = run / "weights/last.pt"
            checkpoint = torch.load(resume_weights, map_location="cpu", weights_only=False)
            if checkpoint["epoch"] != len(history) - 1 or not all(
                key in checkpoint for key in ("model_state", "optimizer", "scaler", "ema", "scheduler", "rng")
            ) or not checkpoint["optimizer"]["state"]:
                raise ValueError("L’état du dernier checkpoint n’est pas reprenable.")
            del checkpoint
        if restored:
            yaml, validation, audit = prepare_restored(
                args.source, work, args.method, read_json(GENERATION), config,
                read_json(CONFIG.with_name("phase_05_official.json")), example_count=6)
        else:
            yaml, validation, audit = prepare_original(args.source, work, read_json(GENERATION), config,
                                                       example_count=6 if official else 0)
        write_json(run / "dataset-audit.json", audit)
        if official:
            examples_file = run / "validation-examples.json"
            examples = audit["fixed_validation_examples"]
            if examples_file.is_file() and read_json(examples_file) != examples:
                raise ValueError("La sélection fixe de validation diffère de celle du run.")
            write_json(examples_file, examples)

            def export_boundary(saved):
                current = saved[-1]["epoch"]
                if current < epochs and current in milestones:
                    publish_official_milestone(run, provenance, saved, exports, status="checkpoint")

            if history:
                last = history[-1]["epoch"]
                archive = archive_destination(exports, run, last)
                if not archive.is_file() or not archive.with_suffix(".zip.sha256").is_file():
                    export_boundary(history)
        if len(history) < (target if official else epochs):
            options = {**provenance["settings"], "data": str(yaml), "epochs": epochs,
                       "seed": provenance["seed"], "device": "0", "task": "detect",
                       "project": str(run.parent), "name": run.name, "exist_ok": True,
                       "model": str(resume_weights or args.weights.resolve()),
                       "resume": str(resume_weights) if resume_weights else False}
            try:
                trainer = TrashCanTrainer(options, pause_after=pause_after if pause_after != epochs else None,
                                          required_counts={"train": 5048, "val": 1082},
                                          dataset_audit=audit,
                                          on_epoch_committed=export_boundary if official else None,
                                          progress_path=run / "progression.json" if official else None)
                for key, value in provenance["settings"].items():
                    if getattr(trainer.args, key) != value:
                        raise ValueError(f"Argument YOLO modifié : {key}")
                trainer.train()
            except PlannedPause as stop:
                print(stop, flush=True)
        history = run_epochs(run, verify=True)
        for alias, row in (("last.pt", history[-1]), ("best.pt", best_epoch(history))):
            checkpoint = torch.load(run / "weights" / alias, map_location="cpu", weights_only=False)
            if checkpoint["epoch"] != row["epoch"] - 1 or not checkpoint["optimizer"]["state"]:
                raise ValueError(f"Vérification de rechargement échouée pour {alias}.")
            del checkpoint
        if official:
            if len(history) == epochs:
                render_validation(run, validation, config)
                publish_official_milestone(run, provenance, history, exports, status="complete")
            print(json.dumps(read_json(run / "summary.json"), indent=2, ensure_ascii=False), flush=True)
        else:
            finish_technical(run, config, validation, history)
    finally:
        lock.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    probe = stages.add_parser("kaggle-check")
    probe.add_argument("--weights", type=Path, required=True)
    shared = argparse.ArgumentParser(add_help=False)
    for name in ("--source", "--run", "--work", "--weights"):
        shared.add_argument(name, type=Path, required=True)
    train = stages.add_parser("technical", parents=[shared])
    train.add_argument("--batch", type=int, choices=(16, 8), default=16)
    modes = train.add_mutually_exclusive_group()
    modes.add_argument("--pause", action="store_true")
    modes.add_argument("--resume", action="store_true")
    recipe = argparse.ArgumentParser(add_help=False, parents=[shared])
    recipe.set_defaults(batch=16)
    recipe.add_argument("--seed", type=int, required=True)
    recipe.add_argument("--until-epoch", type=int)
    recipe.add_argument("--exports", type=Path, required=True)
    recipe.add_argument("--approval", required=True)
    recipe.add_argument("--resume", action="store_true")
    stages.add_parser("official-original", parents=[recipe])
    restored = stages.add_parser("official-restored", parents=[recipe])
    restored.add_argument("--method", choices=METHODS, required=True)
    pilot = stages.add_parser("pilot-mosaic", parents=[shared])
    pilot.set_defaults(batch=16, seed=42)
    pilot.add_argument("--until-epoch", type=int, choices=(25, 50), default=25)
    pilot.add_argument("--exports", type=Path, required=True)
    pilot.add_argument("--approval", required=True)
    pilot.add_argument("--resume", action="store_true")
    export = stages.add_parser("snapshot")
    export.add_argument("--run", type=Path, required=True)
    export.add_argument("--zip", type=Path, required=True)
    restore = stages.add_parser("restore")
    restore.add_argument("--run", type=Path, required=True)
    restore.add_argument("--zip", type=Path, required=True)
    restore.add_argument("--sha256", required=True)
    args = parser.parse_args()
    config = read_json(CONFIG)
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path.cwd() / ".ultralytics-aquavision"))
    if args.stage == "kaggle-check":
        hardware = environment(config)
        digest = ensure_weights(args.weights, config)
        from ultralytics import YOLO
        model = YOLO(args.weights.resolve())
        if model.task != "detect" or len(model.names) != 80:
            raise ValueError("Le poids d’origine doit être un détecteur à 80 classes COCO.")
        print(json.dumps({"environment": hardware, "coco_sha256": digest, "coco_classes": len(model.names)},
                         indent=2))
    elif args.stage == "technical":
        if not re.fullmatch(r"tech-original-s42-[A-Za-z0-9][A-Za-z0-9_-]*", args.run.name):
            parser.error("Le dossier technique doit commencer par tech-original-s42-.")
        train_detector(args, config)
    elif args.stage == "pilot-mosaic":
        expected = "LANCER_PILOTE_MOSAIC" if args.until_epoch == 25 else "REPRENDRE_MOSAIC_50"
        if args.approval != expected or (args.until_epoch == 50 and not args.resume):
            parser.error("Vérifier le mode et l’autorisation du pilote Mosaic.")
        if not re.fullmatch(r"pilot-mosaic-original-s42-[A-Za-z0-9][A-Za-z0-9_-]*", args.run.name):
            parser.error("Utiliser un dossier distinct nommé pilot-mosaic-original-s42-…")
        train_detector(args, config)
    elif args.stage in ("official-original", "official-restored"):
        if args.approval != OFFICIAL_APPROVAL:
            parser.error("Attendre l’accord explicite avant le démarrage de la phase 5B.")
        condition = getattr(args, "method", "original")
        if args.seed not in config["seeds"] or not re.fullmatch(
            rf"official-{condition}-s{args.seed}-[A-Za-z0-9][A-Za-z0-9_-]*", args.run.name
        ):
            parser.error("Employer une graine officielle et son dossier official-<CONDITION>-s<GRAINE>-…")
        if args.until_epoch is None:
            args.until_epoch = config["official_epochs"]
        if args.until_epoch not in range(CHECKPOINT_INTERVAL, config["official_epochs"] + 1, CHECKPOINT_INTERVAL):
            parser.error("Choisir comme échéance 10, 20, 30, 40 ou 50.")
        train_detector(args, config)
    elif args.stage == "snapshot":
        print(f"Snapshot {args.zip} | SHA-256 {make_snapshot(args.run, args.zip)}")
    else:
        print(f"Dernière époque restaurée : {restore_snapshot(args.zip, args.sha256, args.run)}")


if __name__ == "__main__":
    main()
