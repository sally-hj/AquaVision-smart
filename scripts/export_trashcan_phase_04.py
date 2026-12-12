"""Transfert privé des entrées TrashCan et des meilleurs checkpoints."""

import argparse
from hashlib import sha256 as digest_bytes
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aquavision.data.archives import sha256
from aquavision.data.images import safe_path
from aquavision.evaluation.reference_models import CHECKPOINT, RUN_FILES
from aquavision.generation.trashcan import METADATA, choose_pilot, frozen_rows, label_boxes, read_json


def archive(destination, files, extra):
    if destination.exists():
        raise FileExistsError(f"Archive existante conservée : {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    needed = sum(path.stat().st_size for path, _ in files) + 32 * 1024**2
    if shutil.disk_usage(destination.parent).free < needed:
        raise OSError(f"Espace temporaire insuffisant : {needed:,} octets nécessaires.")
    with TemporaryDirectory(dir=destination.parent) as temp:
        path = Path(temp) / destination.name
        with ZipFile(path, "w", compression=ZIP_STORED) as stream:
            for src, target in files:
                stream.write(src, target)
            for name, value in extra.items():
                stream.writestr(name, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
        with ZipFile(path) as stream:
            if (broken := stream.testzip()) is not None:
                raise ValueError(f"CRC incorrect : {broken}")
        path.rename(destination)
    print(f"{destination} ({destination.stat().st_size:,} octets)")


def export_data(root, output, config, scope, pilot_selection=None):
    rows, names = frozen_rows(root, config)
    prefix = Path(root.name)
    if scope == "pilot":
        selected = choose_pilot(root, rows, config)
    else:
        selected = read_json(pilot_selection)
        if selected["manifest_sha256"] != config["manifest_sha256"] or selected["pilot"] != config["pilot"]:
            raise ValueError("La sélection du pilote n'appartient pas au gel ou aux paramètres actuels.")
        selected = selected["images"]
    selected_ids = {row["id"] for row in selected}
    scope_rows = [row for row in rows if scope == "full" or row["id"] in selected_ids]
    files = [(root / name, prefix / name) for name in METADATA]
    labels = {}
    for row in scope_rows:
        path = safe_path(root, row["path"])
        label = safe_path(root, row["label"])
        payload = label.read_bytes()
        label_boxes(payload, row, len(names))
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Source TrashCan modifiée : {row['id']}")
        labels[row["id"]] = digest_bytes(payload).hexdigest()
        files.extend(((path, prefix / row["path"]), (label, prefix / row["label"])))
    pilot = {"manifest_sha256": config["manifest_sha256"], "pilot": config["pilot"], "images": selected}
    archive(output, files, {
        (prefix / "pilot_selection.json").as_posix(): pilot,
        (prefix / "inputs.json").as_posix(): {"scope": scope, "labels_sha256": labels, "names": names},
    })


def export_weights(runs, output, checkpoints):
    files = []
    for variant, spec in checkpoints.items():
        folder = runs / spec["run"]
        for name in RUN_FILES:
            path = folder / name
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(f"Fichier de provenance absent ou vide : {path}")
            files.append((path, Path("runs") / spec["run"] / name))
        if (sha256(folder / CHECKPOINT) != spec["sha256"]
                or read_json(folder / "verified.json")["sha256"][CHECKPOINT] != spec["sha256"]):
            raise ValueError(f"Meilleur checkpoint inattendu : {variant}")
    archive(output, files, {})


def extract(path, target):
    if target.exists():
        if (target / ".source-sha256").read_text().strip() != sha256(path):
            raise ValueError(f"Dossier extrait d'une autre archive : {target}")
        print(f"Archive déjà extraite : {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp, ZipFile(path) as stream:
        stage = Path(temp) / "output"
        stage.mkdir()
        entries = stream.infolist()
        if len({item.filename for item in entries}) != len(entries):
            raise ValueError(f"Entrées en double dans {path}")
        if shutil.disk_usage(target.parent).free < sum(item.file_size for item in entries) + 32 * 1024**2:
            raise OSError(f"Espace insuffisant pour extraire {path}")
        for item in entries:
            destination = safe_path(stage, item.filename)
            if item.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with stream.open(item) as src, destination.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
        (stage / ".source-sha256").write_text(sha256(path) + "\n")
        stage.rename(target)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="stage", required=True)
    data = subparsers.add_parser("data")
    data.add_argument("--frozen", type=Path, required=True)
    data.add_argument("--output", type=Path, required=True)
    data.add_argument("--scope", choices=("pilot", "full"), default="pilot")
    data.add_argument("--pilot-selection", type=Path)
    weights = subparsers.add_parser("weights")
    weights.add_argument("--runs", type=Path, required=True)
    weights.add_argument("--output", type=Path, required=True)
    unpack = subparsers.add_parser("extract")
    unpack.add_argument("--archive", type=Path, required=True)
    unpack.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.stage == "data":
            if args.scope == "full" and args.pilot_selection is None:
                parser.error("Indiquer --pilot-selection pour l'export complet des entrées.")
            export_data(args.frozen, args.output, read_json(ROOT / "configs/phase_04.json"),
                        args.scope, args.pilot_selection)
        elif args.stage == "weights":
            export_weights(args.runs, args.output, read_json(ROOT / "configs/phase_03_reference.json")["checkpoints"])
        else:
            extract(args.archive, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
