"""Écriture atomique et vérification de lots TrashCan indépendants."""

from hashlib import sha256 as digest_bytes
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

from PIL import Image
import torch

from aquavision.data.archives import sha256
from aquavision.data.images import safe_path
from aquavision.evaluation.uieb import write_json
from .pilot import restore_image, save_png
from .restoration import measure
from .trashcan import checked_inputs, read_json


def chunks(rows, partition, limit):
    filtered = [row for row in rows if row["partition"] == partition]
    return [filtered[i:i + limit] for i in range(0, len(filtered), limit)]


def member_names(row):
    stem = Path(row["path"]).stem
    partition = row["partition"]
    return f"images/{partition}/{stem}.png", f"labels/{partition}/{stem}.txt"


def image_identity(row, label_hash, method, strategy, checkpoint, plan_sha):
    return {
        "id": row["id"], "partition": row["partition"], "group": row["group"],
        "source_sequence": row["source_group"], "method": method, "strategy": strategy,
        "source": row["path"], "source_sha256": row["sha256"],
        "width": row["width"], "height": row["height"],
        "output_width": row["width"], "output_height": row["height"],
        "label_source": row["label"], "label_sha256": label_hash,
        "output": member_names(row)[0], "label": member_names(row)[1],
        "checkpoint": checkpoint, "generation_plan_sha256": plan_sha,
    }


def check_record(record, expected):
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Provenance d'image incompatible : {expected['id']}")


def verify_batch(path, spec, expected):
    meta = f"metadata/{spec['name']}"
    def verify(read):
        actual = json.loads(read(f"{meta}/batch.json"))
        manifest = json.loads(read(f"{meta}/manifest.json"))
        if actual != spec or len(manifest) != len(expected):
            raise ValueError(f"Lot incompatible ou incomplet : {path}")
        plan = read(f"{meta}/configuration.json")
        if digest_bytes(plan).hexdigest() != spec["plan_sha256"]:
            raise ValueError(f"Configuration modifiée dans {path}")
        for record, row in zip(manifest, expected):
            check_record(record, row)
            if (digest_bytes(read(row["output"])).hexdigest() != record["output_sha256"]
                    or digest_bytes(read(row["label"])).hexdigest() != row["label_sha256"]):
                raise ValueError(f"Image ou annotation corrompue dans {path} : {row['id']}")
        read(f"{meta}/README.md")
        return manifest

    if path.is_dir():
        return verify(lambda name: safe_path(path, name).read_bytes())
    with ZipFile(path) as stream:
        names = [name for row in expected for name in (row["output"], row["label"])]
        names += [f"{meta}/{name}" for name in ("batch.json", "manifest.json", "configuration.json", "README.md")]
        if set(stream.namelist()) != set(names) or len(stream.namelist()) != len(names):
            raise ValueError(f"Membres de ZIP incompatibles : {path}")
        return verify(stream.read)


def build_batch(frozen, output, rows, label_hashes, args, plan_file, models, device):
    config, spec, checkpoint = args["config"], args["spec"], args["checkpoint"]
    method, strategy, plan_sha = spec["method"], spec["strategy"], spec["plan_sha256"]
    plan_bytes = plan_file.read_bytes()
    if digest_bytes(plan_bytes).hexdigest() != plan_sha:
        raise ValueError("Le plan a changé avant la génération du lot.")
    work = output / "en-cours" / spec["name"]
    work.mkdir(parents=True, exist_ok=True)
    archive = output / "lots" / f"{spec['name']}.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    expected = [image_identity(row, label_hashes[row["id"]], method, strategy, checkpoint, plan_sha) for row in rows]
    if archive.exists():
        verify_batch(archive, spec, expected)
        return archive
    lock = work / ".running"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise ValueError(f"Verrou présent : {lock}. Confirmer l'arrêt avant de le retirer.") from error
    try:
        if archive.exists():
            verify_batch(archive, spec, expected)
            return archive
        # RGB non compressé avec marge, en comptant le travail et le ZIP final.
        still_needed = sum(row["width"] * row["height"] * 3 + 8192 for row, target in zip(rows, expected)
                           if not (work / Path(target["output"]).stem).exists())
        archive_needed = sum(row["width"] * row["height"] * 3 + 8192 for row in rows)
        if shutil.disk_usage(work).free < still_needed + archive_needed + 16 * 1024**2:
            raise OSError("Stockage Kaggle insuffisant pour terminer et archiver le lot.")
        entries, records = [], []
        for row, target in zip(rows, expected):
            folder = work / Path(target["output"]).stem
            if not folder.exists():
                rgb, label = checked_inputs(frozen, row, label_hashes[row["id"]], config["classes"])
                pixels, resources = measure(
                    lambda: restore_image(rgb, method, strategy, models, config, device),
                    torch.device("cpu") if method == "classic" else device)
                if pixels.shape != rgb.shape or pixels.dtype != rgb.dtype:
                    raise ValueError(f"Géométrie incohérente : {row['id']}")
                with TemporaryDirectory(dir=work) as temp:
                    stage = Path(temp) / "image"
                    stage.mkdir()
                    encoding = save_png(stage / "out.png", pixels, config)
                    (stage / "label.txt").write_bytes(label)
                    record = {**target, "output_sha256": sha256(stage / "out.png"),
                              "bytes": (stage / "out.png").stat().st_size, "seconds_png": encoding,
                              "runtime": args.get("runtime"), **resources}
                    write_json(stage / "image.json", record)
                    stage.rename(folder)
            record = read_json(folder / "image.json")
            check_record(record, target)
            if (sha256(folder / "out.png") != record["output_sha256"]
                    or sha256(folder / "label.txt") != target["label_sha256"]):
                raise ValueError(f"Image ou label local corrompu, conservé : {folder}")
            with Image.open(folder / "out.png") as image:
                if image.size != (row["width"], row["height"]) or image.mode != "RGB":
                    raise ValueError(f"PNG invalide : {folder}")
                image.verify()
            entries.extend(((folder / "out.png", target["output"]), (folder / "label.txt", target["label"])))
            records.append(record)
        meta = f"metadata/{spec['name']}"
        with TemporaryDirectory(dir=archive.parent) as temp:
            staged = Path(temp) / archive.name
            with ZipFile(staged, "w", compression=ZIP_STORED) as stream:
                for file, name in entries:
                    stream.write(file, name)
                stream.writestr(f"{meta}/batch.json", json.dumps(spec, indent=2, allow_nan=False))
                stream.writestr(f"{meta}/manifest.json", json.dumps(records, indent=2, allow_nan=False))
                stream.writestr(f"{meta}/configuration.json", plan_bytes)
                stream.writestr(f"{meta}/README.md",
                                "# AquaVision Smart · TrashCan Instance\n\n"
                                "Lot privé. Créditer les auteurs de TrashCan et JAMSTEC. "
                                "Les chemins images/ et labels/ sont relatifs à la condition. "
                                "La phase de détection utilise les partitions figées.\n")
            verify_batch(staged, spec, expected)
            staged.rename(archive)
        # Les copies de travail de ce lot sont déjà dans le ZIP vérifié.
        for target in expected:
            folder = work / Path(target["output"]).stem
            for name in ("out.png", "label.txt", "image.json"):
                (folder / name).unlink()
            folder.rmdir()
    finally:
        lock.rmdir()
    return archive
