"""Assemble et contrôle les entrées TrashCan à partir du gel et du plan 4C."""

from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory, TemporaryFile
from zipfile import ZipFile

from PIL import Image

from aquavision.data.archives import sha256 as file_sha256
from aquavision.data.images import safe_path
from aquavision.data.preparation import write_json
from aquavision.generation.trashcan import METHODS, METADATA, frozen_rows, label_boxes

PARTITIONS = ("train", "val", "test")
DEVELOPMENT = ("train", "val")
SOURCE_METADATA = (*METADATA, "inputs.json")


def json_sha256(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@contextmanager
def source_reader(path):
    """Accepte le ZIP d’origine ou une entrée Kaggle contenant le gel."""
    path = path.resolve(strict=True)
    if path.is_dir():
        markers = list(path.rglob("FROZEN.json"))
        if len(markers) == 1:
            frozen = markers[0].parent
            yield lambda name: safe_path(frozen, name).read_bytes(), frozen
            return
        archives = list(path.rglob("trashcan-fige-complet.zip"))
        if markers or len(archives) != 1:
            raise ValueError(f"Gel TrashCan introuvable ou ambigu sous {path}")
        path = archives[0]
    with ZipFile(path) as archive:
        names = archive.namelist()
        markers = [name for name in names if Path(name).name == "FROZEN.json"]
        if len(markers) != 1 or len(names) != len(set(names)):
            raise ValueError(f"Contenu ZIP source ambigu : {path}")
        root = Path(markers[0]).parent
        yield lambda name: archive.read((root / name).as_posix()), None


def load_frozen(read, generation, config):
    metadata = {name: read(name) for name in SOURCE_METADATA}
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for name in METADATA:
            target = safe_path(root, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(metadata[name])
        rows, names = frozen_rows(root, generation)
    transfer = json.loads(metadata["inputs.json"])
    labels = transfer["labels_sha256"]
    if (transfer["scope"] != "full" or transfer["names"] != names
            or set(labels) != {row["id"] for row in rows}
            or json_sha256(labels) != config["labels_sha256"]):
        raise ValueError("Annotations ou ordre des classes différents du gel approuvé.")
    return rows, names, labels, metadata


def validate_pair(row, pixels, label, image_sha, label_sha, image_format, classes):
    if sha256(pixels).hexdigest() != image_sha or sha256(label).hexdigest() != label_sha:
        raise ValueError(f"Image ou label modifié : {row['id']}")
    label_boxes(label, row, classes)
    with Image.open(BytesIO(pixels)) as image:
        if image.format != image_format or image.size != (row["width"], row["height"]):
            raise ValueError(f"Format ou dimensions inattendues : {row['id']}")
        if image_format == "PNG" and image.mode != "RGB":
            raise ValueError(f"PNG restauré hors RGB : {row['id']}")
        image.load()


def dataset_summary(rows, names, checked):
    return {
        "classes": names,
        "images_by_partition": dict(Counter(row["partition"] for row in rows)),
        "groups_by_partition": {p: len({row["group"] for row in rows if row["partition"] == p})
                                for p in PARTITIONS},
        "empty_labels_by_partition": dict(Counter(row["partition"] for row in rows if not row["objects"])),
        "objects_by_partition": {p: sum(row["objects"] for row in rows if row["partition"] == p)
                                 for p in PARTITIONS},
        "checked_payload_partitions": list(checked),
        "checked_images": sum(row["partition"] in checked for row in rows),
    }


def fixed_validation_examples(rows, root, names, count):
    """Choisit des vues positives de validation en couvrant classes et groupes."""
    candidates = []
    for row in sorted(rows, key=lambda item: item["id"]):
        if row["partition"] != "val" or not row["objects"]:
            continue
        boxes = label_boxes(safe_path(root, row["label"]).read_bytes(), row, len(names))
        classes = {class_id for class_id, _ in boxes}
        candidates.append((row, boxes, classes))
    selected = []
    covered = set()
    while candidates and len(selected) < count:
        row, boxes, classes = max(candidates, key=lambda item: len(item[2] - covered))
        selected.append({"id": row["id"], "group": row["group"], "path": row["path"],
                         "boxes": [{"class": names[class_id], "xywh": list(coords)} for class_id, coords in boxes]})
        covered.update(classes)
        candidates = [item for item in candidates if item[0]["group"] != row["group"]]
    if len(selected) != count:
        raise ValueError("Groupes de validation annotés insuffisants pour le panneau fixe.")
    return selected


def prepare_original(source, work, generation, config, example_count=0):
    """Vérifie et expose uniquement le train et la validation à Ultralytics."""
    work.mkdir(parents=True, exist_ok=True)
    with source_reader(source) as (read, frozen):
        rows, names, labels, _ = load_frozen(read, generation, config)
        root = frozen if frozen is not None else work / "original-developpement"
        development = [row for row in rows if row["partition"] in DEVELOPMENT]
        if frozen is None and not root.exists():
            if shutil.disk_usage(work).free < 384 * 1024**2:
                raise OSError("Prévoir 384 Mio libres pour préparer les originaux de développement.")
            with TemporaryDirectory(dir=work) as temporary:
                staged = Path(temporary) / "original"
                for row in development:
                    data = {"path": read(row["path"]), "label": read(row["label"])}
                    validate_pair(row, data["path"], data["label"], row["sha256"],
                                  labels[row["id"]], "JPEG", len(names))
                    for key, content in data.items():
                        target = safe_path(staged, row[key])
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(content)
                staged.rename(root)
        else:
            for row in development:
                validate_pair(row, safe_path(root, row["path"]).read_bytes(),
                              safe_path(root, row["label"]).read_bytes(),
                              row["sha256"], labels[row["id"]], "JPEG", len(names))
    for partition in DEVELOPMENT:
        images = [str(safe_path(root, row["path"])) for row in development if row["partition"] == partition]
        (work / f"{partition}.txt").write_text("\n".join(images) + "\n", encoding="utf-8")
    yaml = work / "development.yaml"
    write_json(yaml, {"train": str(work / "train.txt"), "val": str(work / "val.txt"), "names": names})
    summary = dataset_summary(rows, names, DEVELOPMENT)
    if example_count:
        examples = fixed_validation_examples(development, root, names, example_count)
        summary["fixed_validation_examples"] = examples
    validation = [str(safe_path(root, row["path"])) for row in development if row["partition"] == "val"]
    return yaml, validation, summary


def check_archive_member_names(archive, expected):
    names = archive.namelist()
    if len(names) != len(set(names)) or set(names) != set(expected):
        raise ValueError(f"Membres incomplets, étrangers ou répétés dans {archive.filename}")


def build_restored(source, grouped, plan_path, report_path, output, method, generation, config,
                   partitions=PARTITIONS):
    """Lit un lot à la fois et écrit une racine directement exploitable par YOLO."""
    if method not in METHODS:
        raise ValueError(f"Méthode de restauration inconnue : {method}")
    approved = config["generation_plan_sha256"]
    plan_bytes = plan_path.read_bytes()
    if sha256(plan_bytes).hexdigest() != approved:
        raise ValueError("Le plan de production n’a pas le SHA-256 approuvé.")
    plan = json.loads(plan_bytes)
    report = json.loads(report_path.read_text())
    if (plan["strategy"], plan["p2_classic"], plan["labels_sha256"], report["plan_sha256"],
            report["statut"]) != ("native", True, config["labels_sha256"], approved, "conforme"):
        raise ValueError("Plan et rapport de phase 4 incompatibles avec la phase 5.")
    paths = sorted(grouped.glob("*.zip"))
    reports = {item["nom"]: item for item in report["archives_groupees"] if item["methode"] == method}
    if len(reports) != len(paths) or len(paths) != len(PARTITIONS):
        raise ValueError(f"Trois archives groupées sont attendues : {grouped}")
    if {p.name for p in paths} != reports.keys():
        raise ValueError("Noms d’archives différents du rapport CPU de phase 4.")
    if output.exists():
        raise FileExistsError(f"Le dossier de destination existe déjà : {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < sum(p.stat().st_size for p in paths) + 256 * 1024**2:
        raise OSError("Espace insuffisant pour assembler cette condition.")

    with source_reader(source) as (read, _):
        rows, names, labels, metadata = load_frozen(read, generation, config)
    if names != plan["classes"] or names != report["classes"]:
        raise ValueError("L’ordre des classes diffère entre le gel, le plan et le rapport.")
    seen = set()
    restored = []
    with TemporaryDirectory(dir=output.parent) as directory:
        stage = Path(directory) / "dataset"
        for archive_path in paths:
            info = reports[archive_path.name]
            partition = info["partition"]
            if partition not in partitions:
                continue
            if file_sha256(archive_path) != info["sha256"]:
                raise ValueError(f"Empreinte d’archive incorrecte : {archive_path}")
            part = [row for row in rows if row["partition"] == partition]
            limit = generation["shard_size"]
            with ZipFile(archive_path) as archive:
                index = json.loads(archive.read("index.json"))
                entries = index["lots"]
                if (index["plan_sha256"], index["method"], index["partition"], len(entries)) != (
                    approved, method, partition, len(range(0, len(part), limit))
                ):
                    raise ValueError(f"Index de transport incompatible : {archive_path}")
                check_archive_member_names(archive, ["index.json", *(item["name"] for item in entries)])
                for i, entry in enumerate(entries, 1):
                    chunk = part[(i - 1) * limit:i * limit]
                    name = f"trashcan-{approved[:16]}-{method}-{partition}-{i:03d}"
                    if (entry["name"], entry["images"]) != (f"{name}.zip", len(chunk)):
                        raise ValueError(f"Lot hors du plan : {entry['name']}")
                    with TemporaryFile() as buffer, archive.open(entry["name"]) as stream:
                        digest = sha256()
                        while block := stream.read(1024 * 1024):
                            digest.update(block)
                            buffer.write(block)
                        if digest.hexdigest() != entry["sha256"]:
                            raise ValueError(f"Empreinte du lot incorrecte : {name}")
                        with ZipFile(buffer) as lot:
                            restored.extend(extract_lot(lot, stage, name, chunk, labels, plan,
                                                        approved, method, partition, seen))
            print(f"{method}/{partition} · {len(part)} paires image/label vérifiées", flush=True)
        if seen != {row["id"] for row in rows if row["partition"] in partitions}:
            raise ValueError("Couverture incomplète par rapport au gel.")
        provenance = stage / "provenance"
        for name, content in {**metadata, "plan.json": plan_bytes}.items():
            target = safe_path(provenance, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        write_json(provenance / "manifest.json", restored)
        summary = dataset_summary(rows, names, partitions)
        summary.update({"method": method, "plan_sha256": approved,
                        "transport": [entry for entry in reports.values() if entry["partition"] in partitions]})
        write_json(provenance / "audit.json", summary)
        write_json(stage / "dataset.yaml", {**{p: f"images/{p}" for p in partitions}, "names": names})
        stage.rename(output)
    return summary


def extract_lot(lot, stage, name, chunk, labels, plan, approved, method, partition, seen):
    meta = f"metadata/{name}"
    spec = json.loads(lot.read(f"{meta}/batch.json"))
    manifest = json.loads(lot.read(f"{meta}/manifest.json"))
    strategy = "classic" if method == "classic" else "native"
    if (spec["name"], spec["plan_sha256"], spec["method"], spec["partition"],
            spec["strategy"], spec["images"], len(manifest)) != (
            name, approved, method, partition, strategy, len(chunk), len(chunk)):
        raise ValueError(f"Manifeste du lot incompatible : {name}")
    if sha256(lot.read(f"{meta}/configuration.json")).hexdigest() != approved:
        raise ValueError(f"Plan embarqué différent : {name}")
    paths = [f"{meta}/{file}" for file in ("batch.json", "manifest.json", "configuration.json", "README.md")]
    result = []
    for record, row in zip(manifest, chunk):
        stem = Path(row["path"]).stem
        image = f"images/{partition}/{stem}.png"
        label = f"labels/{partition}/{stem}.txt"
        ident = row["id"]
        expected = {
            "id": ident, "group": row["group"], "partition": partition,
            "source_sequence": row["source_group"], "source_sha256": row["sha256"],
            "source": row["path"], "label_source": row["label"], "method": method, "strategy": strategy,
            "width": row["width"], "height": row["height"],
            "output_width": row["width"], "output_height": row["height"],
            "generation_plan_sha256": approved, "checkpoint": plan["checkpoints"].get(method),
            "output": image, "label": label, "label_sha256": labels[ident],
        }
        if ident in seen or any(record.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Identifiant dupliqué ou provenance incompatible : {ident}")
        pixels, annotation = lot.read(image), lot.read(label)
        validate_pair(row, pixels, annotation, record["output_sha256"], labels[ident], "PNG", len(plan["classes"]))
        for relative, content in ((image, pixels), (label, annotation)):
            target = safe_path(stage, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(content)
        paths.extend((image, label))
        seen.add(ident)
        result.append({**expected, "output_sha256": record["output_sha256"]})
    check_archive_member_names(lot, paths)
    return result
