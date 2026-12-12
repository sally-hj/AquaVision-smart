"""Pilote TrashCan et génération ultérieure avec plan approuvé."""

import argparse
from collections import Counter
from hashlib import sha256 as digest_bytes
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import cv2
import torch

from export_trashcan_phase_04 import ROOT, archive
from aquavision.data.archives import sha256
from aquavision.evaluation.reference_models import load_reference_models
from aquavision.evaluation.uieb import environment, write_json
from aquavision.generation.batches import build_batch, chunks, image_identity, verify_batch
from aquavision.generation.pilot import run_pilot
from aquavision.generation.trashcan import METHODS, frozen_rows, read_json


def digest_json(data):
    return digest_bytes(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def configurations():
    cfg = read_json(ROOT / "configs/phase_04.json")
    phase3 = read_json(ROOT / "configs/phase_03.json")
    training = read_json(ROOT / "configs/cyclegan_reference_v1.json")
    official = read_json(ROOT / "configs/phase_03_reference.json")
    return {**cfg, "gray_world": phase3["gray_world"], "clahe": phase3["clahe"],
            "reference_checkpoints": official["checkpoints"], "reference_training": training}


def inputs(root, config):
    rows, names = frozen_rows(root, config)
    selection = read_json(root / "pilot_selection.json")
    transfer = read_json(root / "inputs.json")
    ids = [entry["id"] for entry in selection["images"]]
    by_id = {row["id"]: row for row in rows}
    if (selection["manifest_sha256"] != config["manifest_sha256"] or selection["pilot"] != config["pilot"]
            or not all(i in by_id for i in ids) or len(ids) != len(set(ids))
            or Counter(by_id[i]["partition"] for i in ids)
            != {part: config["pilot"]["per_partition"] for part in ("train", "val")}):
        raise ValueError("La sélection ne correspond pas au pilote train/validation approuvé.")
    if transfer["names"] != names or transfer["scope"] not in ("pilot", "full"):
        raise ValueError("Transfert TrashCan incohérent.")
    labels = transfer["labels_sha256"]
    expected = set(ids) if transfer["scope"] == "pilot" else set(by_id)
    if set(labels) != expected:
        raise ValueError("Les empreintes d'annotations du transfert sont incomplètes.")
    return rows, names, ids, labels, transfer["scope"]


def model_inputs(args, cfg, selected):
    # Le chargeur officiel attend l'empreinte du gel UIEB d'entraînement.
    training = cfg["reference_training"]
    model_config = {"manifest_sha256": training["manifest_sha256"],
                    "checkpoints": {tag: cfg["reference_checkpoints"][tag] for tag in selected}}
    return load_reference_models(args.runs, args.upstream, args.frozen, model_config, training)


def pilot_identity(root, ids, labels, cfg, commit):
    return {"code_commit": commit, "config": cfg, "selection_sha256": sha256(root / "pilot_selection.json"),
            "pilot_labels_sha256": digest_json({i: labels[i] for i in ids}), "ids": ids}


def pilot(args, cfg, identity, rows, names, ids, labels, device):
    destination = args.output / "pilote"
    args.output.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        if shutil.disk_usage(args.output).free < 256 * 1024**2:
            raise OSError("Prévoir au moins 256 Mio libres dans le dossier de travail Kaggle.")
        models, sources = model_inputs(args, cfg, METHODS[1:])
        with TemporaryDirectory(dir=args.output) as temp:
            stage = Path(temp) / "pilote"
            stage.mkdir()
            report = run_pilot(args.frozen, stage, rows, names, ids, labels, models, cfg, identity, device)
            report["runtime"] = environment(device)
            report["checkpoints"] = sources
            write_json(stage / "pilot-report.json", report)
            shutil.copyfile(args.frozen / "pilot_selection.json", stage / "pilot_selection.json")
            stage.rename(destination)
    report_path = destination / "pilot-report.json"
    if read_json(report_path)["identity"] != identity:
        raise ValueError("Le dossier de pilote existant appartient à une autre configuration.")
    bundle = args.output / "trashcan-pilote-rapport.zip"
    if not bundle.exists():
        archive(bundle, [(path, path.name) for path in sorted(destination.iterdir()) if path.is_file()], {})
    print(f"Rapport : {report_path}\nSHA-256 à examiner : {sha256(report_path)}")
    print(json.dumps(read_json(report_path)["estimates"]["full_28848"], indent=2))


def build_plan(args, cfg, identity, names, labels, device):
    if not args.pilot_report or not args.approved_pilot_sha or not args.strategy:
        raise ValueError("Indiquer le rapport du pilote, son SHA approuvé et la stratégie retenue.")
    report = read_json(args.pilot_report)
    digest = sha256(args.pilot_report)
    if digest != args.approved_pilot_sha or report["identity"] != identity:
        raise ValueError("Rapport de pilote différent de celui qui a été approuvé.")
    if args.strategy not in report["estimates"]["full_28848"]:
        raise ValueError("Le pilote n'a pas terminé cette stratégie sur les 30 images.")
    if not args.review_note.strip():
        raise ValueError("Consigner un motif de choix après revue visuelle du pilote.")
    projections = report["estimates"]["by_method"]
    combinations = [(m, "classic" if m == "classic" else args.strategy, part)
                    for m in METHODS for part in ("train", "val", "test")
                    if not (m == "classic" and args.no_p2_classic and part != "test")]
    predictions = [projections[f"{method}-{strategy}"]["per_partition"][partition]
                   for method, strategy, partition in combinations]
    image_count = sum(cfg["partition_counts"][partition] for _, _, partition in combinations)
    resources = {key: round(sum(p[key] for p in predictions), 3)
                 for key in ("bytes", "label_bytes", "seconds_generation", "seconds_png")}
    resources["estimated_archives_bytes"] = round(resources["bytes"] + resources["label_bytes"] + image_count * 2048)
    data = {"identity": identity, "pilot_report_sha256": digest, "strategy": args.strategy,
            "review_note": args.review_note, "p2_classic": not args.no_p2_classic,
            "planned_images": image_count, "estimated_resources": resources,
            "labels_sha256": digest_json(labels), "classes": names,
            "runtime": {k: v for k, v in environment(device).items() if k != "platform"},
            "checkpoints": {m: {**cfg["reference_checkpoints"][m],
                                "artifact_sha256": report["checkpoints"][m]["sha256"]}
                for m in METHODS[1:]}}
    for m, spec in data["checkpoints"].items():
        if spec["sha256"] != spec["artifact_sha256"]["best_psnr.pt"]:
            raise ValueError(f"Checkpoint du rapport de pilote inattendu : {m}")
    output = args.output / "plan"
    args.output.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if read_json(output / "plan.json") != data:
            raise ValueError("Un autre plan existe déjà. Utiliser un nouveau dossier de sortie.")
    else:
        with TemporaryDirectory(dir=args.output) as temp:
            stage = Path(temp) / "plan"
            stage.mkdir()
            write_json(stage / "plan.json", data)
            write_json(stage / "dataset.yaml", {"train": "images/train", "val": "images/val",
                                                "test": "images/test", "names": names})
            (stage / "plan.sha256").write_text(sha256(stage / "plan.json") + "\n")
            stage.rename(output)
    print(f"Plan proposé : {output / 'plan.json'}\nSHA-256 : {sha256(output / 'plan.json')}")


def approved_plan(args, identity, labels):
    plan = read_json(args.plan)
    digest = sha256(args.plan)
    if (digest != args.approved_plan_sha or plan["identity"] != identity
            or plan["labels_sha256"] != digest_json(labels)):
        raise ValueError("Le SHA, les entrées, le code ou le pilote ne correspondent pas au plan.")
    return plan, digest


def locate_batches(args, cfg, plan, digest, rows, labels, method, partition):
    parts = chunks(rows, partition, cfg["shard_size"])
    strategy = "classic" if method == "classic" else plan["strategy"]
    checkpoint = plan["checkpoints"].get(method)
    for index, batch in enumerate(parts, 1):
        name = f"trashcan-{digest[:16]}-{method}-{partition}-{index:03d}"
        spec = {"name": name, "plan_sha256": digest, "method": method, "partition": partition,
                "strategy": strategy, "images": len(batch), "index": index, "total_lots": len(parts)}
        local = args.output / "lots" / f"{name}.zip"
        matches = [path for root in args.completed_root for path in root.rglob(local.name)]
        matches.extend(path.parents[2] for root in args.completed_root
                       for path in root.rglob(f"metadata/{name}/batch.json"))
        if local.is_file():
            matches.insert(0, local)
        if matches:
            expected = [image_identity(row, labels[row["id"]], method, strategy, checkpoint, digest)
                        for row in batch]
            manifests = [verify_batch(path, spec, expected) for path in dict.fromkeys(matches)]
            if any(manifest != manifests[0] for manifest in manifests[1:]):
                raise ValueError(f"Plusieurs copies différentes du lot {name}.")
            yield batch, spec, manifests[0]
        else:
            yield batch, spec, None


def next_batches(args, cfg, identity, rows, labels, device):
    plan, digest = approved_plan(args, identity, labels)
    runtime = environment(device)
    hardware_fields = {"gpu", "gpu_total_bytes"}
    if any(runtime[key] != value for key, value in plan["runtime"].items() if key not in hardware_fields):
        raise ValueError("Reprendre avec les mêmes versions logicielles que le plan approuvé.")
    if args.method == "classic" and args.partition != "test" and not plan["p2_classic"]:
        raise ValueError("Ce plan réserve le comparateur classique au test P1.")
    if args.limit < 1:
        raise ValueError("Le nombre de nouveaux lots doit être positif.")
    method = args.method
    checkpoint = plan["checkpoints"].get(method)
    locations = list(locate_batches(args, cfg, plan, digest, rows, labels, method, args.partition))
    pending = [(batch, spec) for batch, spec, manifest in locations if manifest is None]
    print(f"{len(locations) - len(pending)}/{len(locations)} lots existants vérifiés pour {method}/{args.partition}.")
    if not pending:
        return
    models = {}
    if method != "classic":
        models, trained = model_inputs(args, cfg, (method,))
        if trained[method]["sha256"] != checkpoint["artifact_sha256"]:
            raise ValueError("Poids ou fichiers de provenance différents du pilote.")
        models[method].to(device)
    for batch, spec in pending[:args.limit]:
        output = build_batch(args.frozen, args.output, batch, labels,
                             {"config": cfg, "spec": spec, "checkpoint": checkpoint, "runtime": runtime},
                             args.plan, models, device)
        print(f"Lot vérifié à sauvegarder : {output} | SHA-256 {sha256(output)}", flush=True)


def inventory(args, cfg, identity, rows, labels):
    plan, digest = approved_plan(args, identity, labels)
    manifest, completed, missing = [], [], []
    for method in METHODS:
        partitions = ("test",) if method == "classic" and not plan["p2_classic"] else ("train", "val", "test")
        for partition in partitions:
            for _, spec, entries in locate_batches(args, cfg, plan, digest, rows, labels, method, partition):
                if entries is None:
                    missing.append(spec["name"])
                else:
                    completed.append(spec["name"])
                    manifest.extend(entries)
    suffix = digest_json({"plan": digest, "completed": completed})[:16]
    target = args.output / f"inventaire-{suffix}"
    args.output.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with TemporaryDirectory(dir=args.output) as temp:
            staged = Path(temp) / "inventory"
            staged.mkdir()
            write_json(staged / "manifest.json", manifest)
            write_json(staged / "inventaire.json", {"plan_sha256": digest, "lots_verifies": completed,
                                                   "lots_manquants": missing, "images_verifiees": len(manifest),
                                                   "images_attendues": plan["planned_images"]})
            (staged / "fiche-donnees.md").write_text(
                "# TrashCan Instance restauré\n\n"
                f"Plan SHA-256 : {digest}. Images vérifiées : {len(manifest)}. Lots manquants : {len(missing)}.\n\n"
                "Les identifiants, séquences, partitions et labels YOLO proviennent du gel de phase 1. "
                "Le manifeste décrit les pixels générés et leur provenance. "
                "Source à créditer : auteurs de TrashCan, dont Hong et al., et JAMSTEC. Usage privé.\n",
                encoding="utf-8")
            staged.rename(target)
    print(f"Inventaire : {target} | {len(manifest)} images | {len(missing)} lots manquants.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "pilot", "plan", "generate", "inventory"))
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot-report", type=Path)
    parser.add_argument("--approved-pilot-sha", default="")
    parser.add_argument("--strategy", choices=("tiles", "native"))
    parser.add_argument("--review-note", default="")
    parser.add_argument("--no-p2-classic", action="store_true")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--approved-plan-sha", default="")
    parser.add_argument("--confirm-full", default="")
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--partition", choices=("train", "val", "test"))
    parser.add_argument("--completed-root", type=Path, action="append", default=[])
    parser.add_argument("--limit", type=int, default=1)
    args = parser.parse_args()
    if args.stage == "generate" and (args.confirm_full != "GENERER_TRASHCAN"
            or not all((args.plan, args.approved_plan_sha, args.method, args.partition))):
        parser.error("Génération complète désactivée. Un plan et son SHA approuvé sont requis.")
    if args.stage == "inventory" and not all((args.plan, args.approved_plan_sha)):
        parser.error("Indiquer le plan et son SHA pour l'inventaire.")
    try:
        cfg = configurations()
        rows, names, ids, labels, scope = inputs(args.frozen, cfg)
        if any(args.output.resolve().is_relative_to(path.resolve()) or path.resolve().is_relative_to(args.output.resolve())
               for path in (args.frozen, args.runs, args.upstream, *args.completed_root)):
            raise ValueError("Placer les sorties hors des dossiers d'entrée et d'archives durables.")
        if args.stage == "check":
            print(json.dumps({"scope": scope, "partitions": cfg["partition_counts"], "pilot_ids": ids,
                              "classes": names, "cuda": torch.cuda.is_available()}, indent=2))
            return
        if args.stage != "inventory" and not torch.cuda.is_available():
            raise ValueError("Activer un GPU CUDA Kaggle pour le pilote ou la production.")
        if args.stage in ("plan", "generate", "inventory") and scope != "full":
            raise ValueError("Rattacher les entrées complètes après revue du pilote.")
        if args.stage == "pilot" and scope != "pilot":
            raise ValueError("Utiliser l'export isolé du pilote, contenant uniquement les 30 images.")
        for root in args.completed_root:
            if not root.is_dir():
                raise FileNotFoundError(f"Dossier de lots durables absent : {root}")
        status = subprocess.check_output(["git", "status", "--porcelain", "--", "src", "configs", "scripts"],
                                         cwd=ROOT, text=True).strip()
        if status:
            raise ValueError("Utiliser un commit publié et un checkout propre.")
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        device = torch.device("cuda:0")
        torch.backends.cudnn.benchmark = False
        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        identity = pilot_identity(args.frozen, ids, labels, cfg, commit)
        if args.stage == "pilot":
            pilot(args, cfg, identity, rows, names, ids, labels, device)
        elif args.stage == "plan":
            build_plan(args, cfg, identity, names, labels, device)
        elif args.stage == "inventory":
            inventory(args, cfg, identity, rows, labels)
        else:
            next_batches(args, cfg, identity, rows, labels, device)
    except (OSError, ValueError, KeyError, RuntimeError, BadZipFile) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
