"""Enchaîne une ou plusieurs graines officielles et vérifie leurs exports."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from aquavision.data.preparation import write_json
from aquavision.detection.checkpoints import best_epoch, read_json, restore_snapshot, run_epochs
from aquavision.detection.reporting import archive_destination
from aquavision.generation.trashcan import METHODS
from train_yolo import CONFIG, OFFICIAL_APPROVAL

ROOT = CONFIG.parent.parent


def verify_export(archive, digest, destination, condition, seed, commit, recipe, pins):
    epoch = restore_snapshot(archive, digest, destination)
    p = read_json(destination / "provenance.json")
    scope = "official-original" if condition == "original" else "official-restored"
    expected = {
        "scope": scope, "condition": condition, "seed": seed, "commit": commit,
        "config_sha256": pins["reference_config_sha256"], "reference_commit": pins["reference_commit"],
        "frozen_manifest_sha256": pins["frozen_manifest_sha256"], "labels_sha256": recipe["labels_sha256"],
        "settings": recipe["training"], "weights": recipe["weights"], "epochs": recipe["official_epochs"],
        "batch": recipe["training"]["batch"],
    }
    if condition != "original":
        expected["development_manifest_sha256"] = pins["development_manifest_sha256"][condition]
    if any(p.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Le snapshot ne correspond pas à {condition}, graine {seed} et commit {commit}.")
    return epoch


def verify_final(run, recipe):
    import torch

    summary = read_json(run / "summary.json")
    history = run_epochs(run, verify=True)
    best = best_epoch(history)
    provenance = read_json(run / "provenance.json")
    audit = read_json(run / "dataset-audit.json")
    if (len(history), summary["status"], summary["completed_epochs"], summary["best_epoch"],
            summary["best_validation_map50_95"], summary["condition"], summary["seed"]) != (
            recipe["official_epochs"], "complete", recipe["official_epochs"], best["epoch"],
            best["metrics"]["metrics/mAP50-95(B)"], provenance["condition"], provenance["seed"]):
        raise ValueError("Journal final incomplet ou meilleur checkpoint incohérent.")
    if (audit["checked_payload_partitions"], audit["checked_images"], len(audit["classes"])) != (
        ["train", "val"], 6130, 14
    ):
        raise ValueError("Audit de développement incomplet.")
    visuals = read_json(run / "validation-visuals.json")
    if len(visuals) != 6 or any(not (run / "validation-predictions" / row["file"]).is_file() for row in visuals):
        raise ValueError("Panneaux fixes de validation incomplets.")
    for alias, row in (("best.pt", best), ("last.pt", history[-1])):
        if summary["verified_checkpoints_sha256"][alias] != row["checkpoint_sha256"]:
            raise ValueError(f"Empreinte annoncée incohérente pour {alias}.")
        state = torch.load(run / "weights" / alias, weights_only=False, map_location="cpu")
        if state["epoch"] + 1 != row["epoch"] or not state["optimizer"]["state"] or (
            set(("scheduler", "model_state", "ema", "rng", "scaler")) - state.keys()
        ):
            raise ValueError(f"Checkpoint incomplet : {alias}.")
    return summary


def train(command, logfile):
    with logfile.open("a", encoding="utf-8") as stream, subprocess.Popen(
        [str(arg) for arg in command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    ) as process:
        for line in process.stdout:
            stream.write(line)
            stream.flush()
            if "\x1b[K" not in line:
                print(line, end="", flush=True)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)


def one_run(args, seed, attached, recipe, pins, commit):
    run = args.base / "runs" / f"official-{args.condition}-s{seed}-{args.series}"
    exports = args.base / "exports" / args.condition
    final = archive_destination(exports, run, recipe["official_epochs"])
    sidecar = final.with_suffix(".zip.sha256")
    identity = (args.condition, seed, commit, recipe, pins)
    scope = "official-original" if args.condition == "original" else "official-restored"
    if final.is_file() and sidecar.is_file():
        with TemporaryDirectory(dir=args.base) as folder:
            checked = Path(folder) / "controle"
            verify_export(final, sidecar.read_text().split()[0], checked, *identity)
            return verify_final(checked, recipe)
    if attached:
        archive, digest = attached
        if run.exists():
            raise FileExistsError(f"Le run local existe déjà. Retirer cette entrée de REPRISE : {run}")
        with TemporaryDirectory(dir=args.base) as folder:
            checked = Path(folder) / "controle"
            epoch = verify_export(archive, digest, checked, *identity)
            if epoch == recipe["official_epochs"]:
                return verify_final(checked, recipe)
            run.parent.mkdir(parents=True, exist_ok=True)
            checked.rename(run)
    command = [sys.executable, ROOT / "scripts/train_yolo.py", scope, "--source", args.source,
               "--run", run, "--work", args.base / "data" / args.condition, "--weights", args.weights,
               "--seed", seed, "--until-epoch", recipe["official_epochs"], "--exports", exports,
               "--approval", OFFICIAL_APPROVAL]
    if scope == "official-restored":
        command.extend(("--method", args.condition))
    if run.exists():
        command.append("--resume")
    print(f"Graine {seed} · suivi {run / 'progression.json'}", flush=True)
    train(command, args.base / f"{run.name}.log")
    with TemporaryDirectory(dir=args.base) as folder:
        checked = Path(folder) / "controle"
        verify_export(final, sidecar.read_text().split()[0], checked, *identity)
        return verify_final(checked, recipe)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=("original", *METHODS), required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--series", default="01")
    for name in ("source", "base", "weights"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--resume-zip", nargs=3, action="append", default=[], metavar=("SEED", "ZIP", "SHA256"))
    parser.add_argument("--approval", required=True)
    args = parser.parse_args()
    seeds = {43, 44} if args.condition == "original" else {42, 43, 44}
    if (args.approval != OFFICIAL_APPROVAL or not set(args.seeds) <= seeds
            or len(set(args.seeds)) != len(args.seeds)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.series)):
        parser.error("Vérifier l’autorisation, les graines indépendantes et le nom de série.")
    resumptions = {}
    for seed, archive, digest in args.resume_zip:
        seed = int(seed)
        if seed not in args.seeds or seed in resumptions or not re.fullmatch(r"[0-9a-f]{64}", digest):
            parser.error("Chaque reprise doit désigner une graine demandée et un SHA-256 valide.")
        resumptions[seed] = (Path(archive), digest)
    recipe, pins = read_json(CONFIG), read_json(CONFIG.with_name("phase_05_official.json"))
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    args.base.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        summary = one_run(args, seed, resumptions.get(seed), recipe, pins, commit)
        write_json(args.base / f"controle-{args.condition}-s{seed}-{args.series}.json", summary)
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
