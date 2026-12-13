"""Journaux d’époques et sauvegardes atomiques du run technique."""

import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

from aquavision.data.archives import sha256 as file_sha256
from aquavision.data.images import safe_path
from aquavision.data.preparation import write_json

MAP_KEY = "metrics/mAP50-95(B)"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_epochs(run, verify=False):
    history = []
    for folder in sorted((run / "epochs").glob("[0-9][0-9][0-9]")):
        row = read_json(folder / "metrics.json")
        weights = folder / "checkpoint.pt"
        if (folder.name != f"{len(history) + 1:03d}" or row["epoch"] != len(history) + 1
                or not weights.is_file() or row["checkpoint_bytes"] != weights.stat().st_size):
            raise ValueError(f"Époque ou checkpoint incomplet : {folder}")
        if verify and file_sha256(weights) != row["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint modifié : {weights}")
        history.append(row)
    return history


def best_epoch(history):
    """Maximum de mAP, avec la première époque en cas d’égalité."""
    if not history or any(not math.isfinite(row["metrics"][MAP_KEY]) for row in history):
        raise ValueError("mAP50–95 de validation absente ou non finie.")
    return max(history, key=lambda row: (row["metrics"][MAP_KEY], -row["epoch"]))


def replace_link(source, target):
    with TemporaryDirectory(dir=target.parent) as directory:
        link = Path(directory) / target.name
        os.link(source, link)
        link.replace(target)


def persist_epoch(run, state, row, save):
    """Publie ensemble les poids et les métriques d’une époque."""
    root = run / "epochs"
    root.mkdir(exist_ok=True)
    destination = root / f"{row['epoch']:03d}"
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=root) as directory:
        stage = Path(directory) / "epoch"
        stage.mkdir()
        weights = stage / "checkpoint.pt"
        save(state, weights)
        row = {**row, "checkpoint_bytes": weights.stat().st_size, "checkpoint_sha256": file_sha256(weights)}
        write_json(stage / "metrics.json", row)
        stage.rename(destination)
    return row


def refresh_run(run, history):
    """Rétablit les alias et le CSV à partir des époques entièrement sauvegardées."""
    best = best_epoch(history)
    weights = run / "weights"
    weights.mkdir(exist_ok=True)
    for name, row in (("last.pt", history[-1]), ("best.pt", best)):
        replace_link(run / "epochs" / f"{row['epoch']:03d}" / "checkpoint.pt", weights / name)
    with TemporaryDirectory(dir=run) as directory:
        path = Path(directory) / "results.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["epoch", "seconds", *history[0]["metrics"]])
            writer.writeheader()
            for row in history:
                writer.writerow({"epoch": row["epoch"], "seconds": row["seconds"], **row["metrics"]})
        path.replace(run / "results.csv")
    return best


def make_snapshot(run, destination):
    """Archive l’état durable et les visuels. Les alias seront reconstruits."""
    rows = run_epochs(run, verify=True)
    if not rows or (run / ".running").exists():
        raise ValueError("Attendre un point d’arrêt sauvegardé avant d’archiver le run.")
    files = [run / "provenance.json", run / "results.csv"]
    for row in rows:
        folder = run / "epochs" / f"{row['epoch']:03d}"
        files.extend([folder / "checkpoint.pt", folder / "metrics.json"])
    files.extend(p for p in (run / "summary.json", run / "args.yaml", run / "resume.json",
                            run / "execution.json", run / "dataset-audit.json") if p.is_file())
    files.extend(p for p in (run / "validation-predictions").glob("*.jpg") if p.is_file())
    index = {p.relative_to(run).as_posix(): file_sha256(p) for p in files}
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destination.parent).free < sum(p.stat().st_size for p in files) + 1024**2:
        raise OSError("Espace insuffisant pour créer le snapshot.")
    with TemporaryDirectory(dir=destination.parent) as directory:
        stage = Path(directory) / destination.name
        with ZipFile(stage, "w", compression=ZIP_STORED) as archive:
            archive.writestr("snapshot.json", json.dumps(index, sort_keys=True))
            for path in files:
                archive.write(path, path.relative_to(run).as_posix())
        with ZipFile(stage) as archive:
            for name, expected in index.items():
                with archive.open(name) as stream:
                    digest = sha256()
                    while block := stream.read(1024 * 1024):
                        digest.update(block)
                if digest.hexdigest() != expected:
                    raise ValueError(f"Le fichier a changé pendant la sauvegarde : {name}")
        stage.rename(destination)
    return file_sha256(destination)


def restore_snapshot(source, expected_sha256, run):
    if run.exists():
        raise FileExistsError(run)
    if file_sha256(source) != expected_sha256:
        raise ValueError("Le SHA-256 du snapshot est différent de celui enregistré.")
    run.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(source) as archive, TemporaryDirectory(dir=run.parent) as directory:
        index = json.loads(archive.read("snapshot.json"))
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != (set(index) | {"snapshot.json"}):
            raise ValueError("Membres du snapshot invalides.")
        stage = Path(directory) / "run"
        if shutil.disk_usage(run.parent).free < sum(archive.getinfo(name).file_size for name in index) + 64 * 1024**2:
            raise OSError("Espace insuffisant pour restaurer le snapshot.")
        for name, expected in index.items():
            target = safe_path(stage, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = sha256()
            with archive.open(name) as stream, target.open("xb") as output:
                while block := stream.read(1024 * 1024):
                    output.write(block)
                    digest.update(block)
            if digest.hexdigest() != expected:
                raise ValueError(f"Fichier modifié dans le snapshot : {name}")
        history = run_epochs(stage, verify=True)
        refresh_run(stage, history)
        stage.rename(run)
    return history[-1]["epoch"]
