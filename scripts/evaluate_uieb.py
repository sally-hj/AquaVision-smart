"""Prépare le plan UIEB, exécute le test autorisé et contrôle les exports."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aquavision.data.archives import sha256
from aquavision.data.images import safe_path
from aquavision.evaluation.group_statistics import METHODS
from aquavision.evaluation.uieb import (
    calibrate, environment, evaluate, load_models, test_pairs, write_json,
)


def verify_exports(folder, emit=True):
    execution = json.loads((folder / "execution.json").read_text())
    stats = json.loads((folder / "statistics.json").read_text())
    plan = json.loads((folder / "prepared.json").read_text())
    if sha256(folder / "configuration.json") != plan["configuration_sha256"]:
        raise ValueError("Configuration exportée modifiée.")
    manifest = json.loads((folder / "output_manifest.json").read_text())
    counts = Counter(row["method"] for row in manifest)
    ids = {row["id"] for row in manifest}
    expected = {(identifier, method) for identifier in ids for method in (*METHODS, "reference")}
    if (len(ids) != 150 or len(manifest) != 900
            or {(row["id"], row["method"]) for row in manifest} != expected):
        raise ValueError(f"Manifeste de sortie incomplet : {counts}")
    for row in manifest:
        if sha256(safe_path(folder, row["output"])) != row["output_sha256"]:
            raise ValueError(f"PNG modifié : {row['output']}")
    with (folder / "scores.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 750 or {(row["id"], row["method"]) for row in rows} != {
            (identifier, method) for identifier in ids for method in METHODS}:
        raise ValueError("Scores incomplets ou méthodes désalignées.")
    if not (folder / "figures/representative.png").is_file():
        raise ValueError("Planche représentative absente.")
    if emit:
        print(json.dumps({"execution": execution, "statistics": stats}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "test", "verify"))
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/phase_03.json")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--confirm-test", default="")
    parser.add_argument("--prepared-sha256", default="")
    args = parser.parse_args()
    if args.stage == "verify":
        marker = args.output / "COMPLETE.json"
        if not marker.is_file():
            parser.error("Évaluation incomplète, marqueur COMPLETE.json absent.")
        artifacts = json.loads(marker.read_text())
        if any(sha256(safe_path(args.output, name)) != digest for name, digest in artifacts.items()):
            parser.error("Empreinte d'un artefact principal incompatible.")
        verify_exports(args.output)
        return
    if not args.frozen or not args.runs:
        parser.error("Indiquer --frozen et --runs.")
    if args.stage == "test" and (
        args.confirm_test != "EVALUER_UIEB_TEST" or not args.prepared_sha256
    ):
        parser.error("Autorisation explicite et empreinte du plan préparé requises.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA indisponible. Choisir CPU explicitement ou un GPU.")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    device = torch.device(args.device)
    training = json.loads((ROOT / "configs/phase_02.json").read_text())
    config = json.loads(args.config.read_text())
    if (config["geometry"] != {"size": [128, 128], "interpolation": "Pillow BICUBIC",
                               "color": "RGB uint8", "resize_before_methods": True}
            or config["primary_metric"] != "psnr"
            or config["psnr"]["data_range"] != 255
            or (config["clahe"]["color_space"], config["clahe"]["channel"]) !=
            ("OpenCV uint8 LAB", "L")):
        parser.error("La configuration ne correspond pas à la géométrie ou aux conventions implémentées.")
    ref = {"manifest_sha256": training["manifest_sha256"],
           "training_commit": "a86911ffe11826156e2d94d534147f54b7bee44e",
           "checkpoints": {"V1": 9280, "V2": 5760, "V3": 7680}}
    if any(config[key] != value for key, value in ref.items()):
        parser.error("Gel UIEB ou checkpoints différents de la sélection de phase 2.")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    changed = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "src", "scripts/evaluate_uieb.py",
         "configs/phase_02.json"], cwd=ROOT, text=True,
    ).strip()
    if changed:
        parser.error("Publier le code avant de figer sa provenance.")
    frozen, runs = args.frozen.resolve(), args.runs.resolve()
    output = args.output.resolve()
    if output.is_relative_to(frozen) or output.is_relative_to(runs):
        parser.error("Choisir une sortie séparée des données figées et des runs.")
    plan_path, config_path = output / "prepared.json", output / "configuration.json"
    runtime = environment(device)
    if args.stage == "prepare":
        _, checkpoints = load_models(runs, frozen, config, training, torch.device("cpu"))
        output.mkdir(parents=True, exist_ok=False)
        write_json(config_path, config)
        calibration = calibrate(frozen, config["manifest_sha256"], config["neighbors"], output)
        write_json(plan_path, {
            "code_commit": commit, "runtime": runtime, "frozen": str(frozen),
            "manifest_sha256": config["manifest_sha256"],
            "frozen_marker_sha256": sha256(frozen / "FROZEN.json"),
            "configuration_sha256": sha256(config_path),
            "checkpoints": checkpoints, "calibration": calibration,
        })
        (output / "prepared.sha256").write_text(sha256(plan_path) + "\n")
        print(f"Plan sauvegardé avant test : {plan_path}\nSHA-256 : {sha256(plan_path)}")
        print(f"Seuil HOG calibré sur validation : {calibration['threshold']:.6f}")
        return

    if args.prepared_sha256 != sha256(plan_path):
        parser.error("Empreinte du plan différente de celle approuvée.")
    plan = json.loads(plan_path.read_text())
    if (config != json.loads(config_path.read_text()) or plan["configuration_sha256"] != sha256(config_path)
            or plan["code_commit"] != commit or plan["runtime"] != runtime
            or plan["frozen"] != str(frozen)
            or plan["frozen_marker_sha256"] != sha256(frozen / "FROZEN.json")):
        parser.error("La configuration, le code, le gel ou l'environnement a changé.")
    feature_path = output / "train_features.npy"
    if sha256(feature_path) != plan["calibration"]["features_sha256"]:
        parser.error("Empreinte du cache HOG incompatible.")
    models, checkpoints = load_models(runs, frozen, config, training, device)
    if checkpoints != plan["checkpoints"]:
        parser.error("Les poids ou leur provenance ont changé depuis la préparation.")
    pool = np.load(feature_path, allow_pickle=False)
    target = output / "test"
    target.mkdir(exist_ok=False)
    # Les octets des images de test sont lus pour la première fois après ce contrôle explicite.
    pairs = test_pairs(frozen, config["manifest_sha256"])
    for name in ("prepared.json", "configuration.json"):
        (target / name).write_bytes((output / name).read_bytes())
    evaluate(frozen, target, pairs, models, config, plan, pool, device)
    verify_exports(target)
    names = [
        "execution.json", "statistics.json", "scores.csv", "output_manifest.json",
        "neighbors.csv", "prepared.json", "configuration.json", "figure_selection.json",
    ]
    names += [path.relative_to(target).as_posix() for path in (target / "figures").glob("*.png")]
    write_json(target / "COMPLETE.json", {name: sha256(target / name) for name in names})


if __name__ == "__main__":
    main()
