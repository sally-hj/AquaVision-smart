"""Prépare, exécute et archive la réévaluation des modèles CycleGAN officiels."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import cv2
import numpy as np
import torch

from evaluate_uieb import ROOT, verify_exports
from aquavision.data.archives import sha256
from aquavision.data.cyclegan import frozen_uieb, load_image
from aquavision.data.images import safe_path
from aquavision.evaluation.reference_models import load_reference_models
from aquavision.evaluation.uieb import calibrate, environment, evaluate, test_pairs, test_rows, write_json
from aquavision.training.cyclegan import atomic_write

CHECK_TOKEN = "REEVALUER_UIEB_TEST"
MIN_FREE_BYTES = 256 * 1024**2
REPORT_FILES = ("execution.json", "statistics.json", "scores.csv", "aggregate.csv", "comparisons.csv", "paired_scores.csv",
                "neighbors.csv", "output_manifest.json", "figure_selection.json", "visual_review.csv",
                "prepared.json", "prepared.sha256", "configuration.json", "README.md")


def read_json(path):
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"Fichier absent ou vide : {path}")
    return json.loads(path.read_text())


def evaluation_config():
    historical = read_json(ROOT / "configs/phase_03.json")
    historical.pop("training_commit")
    profile = read_json(ROOT / "configs/phase_03_reference.json")
    return {**historical, **profile}


def check_space(path, minimum):
    free = shutil.disk_usage(path).free
    if free < minimum:
        raise OSError(f"Espace insuffisant dans {path} : {free:,} octets libres, {minimum:,} requis.")


def read_plan(output, expected, config):
    plan_file = output / "prepared.json"
    plan = read_json(plan_file)
    digest = sha256(plan_file)
    if (output / "prepared.sha256").read_text().strip() != digest:
        raise ValueError("L'empreinte de prepared.json ne concorde pas avec prepared.sha256.")
    if (any(plan[key] != value for key, value in expected.items())
            or sha256(output / "configuration.json") != plan["configuration_sha256"]
            or read_json(output / "configuration.json") != config):
        raise ValueError("Le code, les dépendances, les chemins, le gel ou la configuration ont changé.")
    return plan, digest


def prepare(output, args, config, training, identity, runtime):
    if output.exists():
        _, digest = read_plan(output, identity, config)
        print(f"Plan existant réutilisé : {digest}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    check_space(output.parent, MIN_FREE_BYTES)
    models, checkpoints = load_reference_models(args.runs, args.upstream, args.frozen, config, training)
    domains = frozen_uieb(args.frozen, config["manifest_sha256"])
    ids = [row["id"] for row in test_rows(args.frozen, config["manifest_sha256"])]
    selected = np.random.default_rng(config["visual"]["seed"]).choice(
        ids, size=config["visual"]["random_examples"], replace=False).tolist()
    with torch.inference_mode():
        elapsed = []
        for _, raw, _ in domains["val"][:3]:
            x = load_image(raw).unsqueeze(0)
            start = perf_counter()
            for name, model in models.items():
                result = model(x)
                if result.shape != x.shape or not torch.isfinite(result).all().item():
                    raise ValueError(f"Inférence CPU invalide sur validation pour {name}.")
            elapsed.append(perf_counter() - start)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "plan"
        staged.mkdir()
        write_json(staged / "configuration.json", config)
        calibration = calibrate(args.frozen, config["manifest_sha256"], config["neighbors"], staged, domains)
        prepared = {
            **identity, "runtime": runtime, "scope": config["scope"], "prior_test_consulted": True,
            "configuration_sha256": sha256(staged / "configuration.json"),
            "checkpoints": checkpoints, "calibration": calibration,
            "representative_ids": selected,
            "cpu_preflight": {"validation_pairs": len(elapsed), "seconds_for_three_generators": elapsed,
                              "projected_seconds_inference_only": len(ids) * sum(elapsed) / len(elapsed)},
        }
        write_json(staged / "prepared.json", prepared)
        digest = sha256(staged / "prepared.json")
        (staged / "prepared.sha256").write_text(digest + "\n")
        staged.rename(output)
    print(f"Plan préparé : {output}\nSHA-256 : {digest}")


def report_files(target):
    figures = sorted(path.relative_to(target).as_posix() for path in (target / "figures").iterdir()
                     if path.suffix in (".png", ".pdf") and path.is_file())
    required = {"figures/representative.png", "figures/distributions.png", "figures/distributions.pdf",
                "figures/comparaisons-psnr.png", "figures/comparaisons-psnr.pdf"}
    if not required.issubset(figures):
        raise ValueError("Planches ou graphiques scientifiques manquants.")
    return [*REPORT_FILES, *figures]


def verify(target):
    recorded = read_json(target / "COMPLETE.json")
    if set(recorded) != set(report_files(target)):
        raise ValueError("Le manifeste des artefacts est incomplet.")
    if any(sha256(safe_path(target, name)) != digest for name, digest in recorded.items()):
        raise ValueError("Empreinte d'un artefact d'évaluation incompatible.")
    if (target / "prepared.sha256").read_text().strip() != recorded["prepared.json"]:
        raise ValueError("L'empreinte du plan exporté est incompatible.")
    verify_exports(target, emit=False)
    print(f"900 PNG et 750 lignes de scores vérifiés : {target}")
    return recorded


def reevaluate(output, args, config, training, identity):
    plan, digest = read_plan(output, identity, config)
    if args.prepared_sha256 != digest:
        raise ValueError("L'empreinte fournie diffère du plan signé.")
    target = output / "test"
    if (target / "COMPLETE.json").is_file():
        verify(target)
        return
    if sha256(output / "train_features.npy") != plan["calibration"]["features_sha256"]:
        raise ValueError("Le cache HOG n'est pas celui du plan approuvé.")
    check_space(output, MIN_FREE_BYTES)
    target.mkdir(exist_ok=True)
    lock = target / ".running"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise ValueError(f"Un verrou existe : {lock}. Vérifier l'arrêt de l'autre exécution.") from error
    try:
        marker = target / "IN_PROGRESS.json"
        expected = {"prepared_sha256": digest, "profile": config["profile"]}
        if marker.exists():
            if read_json(marker) != expected:
                raise ValueError("Le dossier partiel appartient à un autre plan.")
        else:
            if any(path != lock for path in target.iterdir()):
                raise ValueError("Le dossier de test contient des fichiers sans plan de reprise.")
            atomic_write(marker, lambda path: write_json(path, expected))
        models, checkpoints = load_reference_models(args.runs, args.upstream, args.frozen, config, training)
        if checkpoints != plan["checkpoints"]:
            raise ValueError("La provenance des checkpoints diffère du plan.")
        # Premier accès aux octets du test, après vérification du jeton et du plan.
        pairs = test_pairs(args.frozen, config["manifest_sha256"])
        for name in ("prepared.json", "prepared.sha256", "configuration.json"):
            atomic_write(target / name, lambda path: shutil.copyfile(output / name, path))
        pool = np.load(output / "train_features.npy", allow_pickle=False)
        evaluate(args.frozen, target, pairs, models, config, plan, pool, torch.device("cpu"),
                 cache=target / "_pairs")
        from aquavision.evaluation.uieb_report import export_report
        export_report(target)
        verify_exports(target, emit=False)
        artifacts = {name: sha256(target / name) for name in report_files(target)}
        atomic_write(target / "COMPLETE.json", lambda path: write_json(path, artifacts))
        print(f"Réévaluation terminée : {target}")
    finally:
        lock.rmdir()


def export_archives(output):
    target = output / "test"
    recorded = verify(target)
    manifest = read_json(target / "output_manifest.json")
    destination = output / "exports"
    destination.mkdir(exist_ok=True)
    for label, paths in (
        ("leger", [*recorded, "COMPLETE.json"]),
        ("complet-prive", [*recorded, "COMPLETE.json", *(row["output"] for row in manifest)]),
    ):
        bundle = destination / f"{output.name}-{label}.zip"
        if not bundle.exists():
            check_space(destination, sum((target / name).stat().st_size for name in paths) + 1024**2)
            def archive(path):
                with ZipFile(path, "w", compression=ZIP_DEFLATED) as stream:
                    for name in paths:
                        source = safe_path(target, name)
                        compression = ZIP_STORED if source.suffix in (".png", ".pdf") else ZIP_DEFLATED
                        stream.write(source, name, compress_type=compression)
                with ZipFile(path) as stream:
                    if stream.testzip() is not None:
                        raise ValueError(f"Erreur CRC lors de la fabrication de {bundle}.")
            atomic_write(bundle, archive)
        else:
            with ZipFile(bundle) as stream:
                if (set(stream.namelist()) != set(paths) or stream.testzip() is not None
                        or json.loads(stream.read("COMPLETE.json")) != recorded):
                    raise ValueError(f"L'archive existante ne correspond pas à l'exécution : {bundle}")
        print(bundle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "test", "verify", "archive"))
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confirm-test", default="")
    parser.add_argument("--prepared-sha256", default="")
    args = parser.parse_args()
    if args.stage == "test" and (args.confirm_test != CHECK_TOKEN or not args.prepared_sha256):
        parser.error("Le test reste fermé. Fournir l'autorisation explicite et le SHA-256 du plan.")
    try:
        output = args.output.resolve()
        if args.stage == "verify":
            verify(output / "test")
            return
        if args.stage == "archive":
            export_archives(output)
            return
        for name in ("frozen", "runs", "upstream"):
            path = getattr(args, name)
            if path is None or not path.is_dir():
                raise FileNotFoundError(f"Dossier --{name} absent : {path}")
            setattr(args, name, path.resolve())
        if any(output.is_relative_to(path) or path.is_relative_to(output)
               for path in (args.frozen, args.runs, args.upstream)):
            raise ValueError("Choisir une sortie séparée des données figées, des poids et du code amont.")
        if not output.name.startswith("uieb-reference-100-"):
            raise ValueError("Nommer le dossier de sortie uieb-reference-100-<identifiant>.")
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        changed = subprocess.check_output(
            ["git", "status", "--porcelain", "--", "src", "configs", "requirements",
             "scripts/evaluate_uieb.py", "scripts/reevaluate_uieb_reference.py"], cwd=ROOT, text=True)
        if changed:
            raise ValueError("Publier les fichiers de code et de configuration avant de préparer ce profil.")
        training = read_json(ROOT / "configs/cyclegan_reference_v1.json")
        config = evaluation_config()
        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        runtime = {**environment(torch.device("cpu")), "matplotlib": version("matplotlib")}
        identity = {"code_commit": commit, "profile": config["profile"], "frozen": str(args.frozen),
                    "runs": str(args.runs), "software": {k: v for k, v in runtime.items() if k != "platform"},
                    "manifest_sha256": config["manifest_sha256"],
                    "frozen_marker_sha256": sha256(args.frozen / "FROZEN.json"),
                    "upstream_commit": training["upstream_commit"]}
        if args.stage == "prepare":
            prepare(output, args, config, training, identity, runtime)
        else:
            reevaluate(output, args, config, training, identity)
    except (KeyError, OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
