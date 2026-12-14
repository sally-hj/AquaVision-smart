"""Transport privé et préparation train/validation des quatre conditions P2."""

from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

from aquavision.data.archives import sha256
from aquavision.data.images import safe_path
from aquavision.data.preparation import write_json
from .dataset import (
    DEVELOPMENT, SOURCE_METADATA, check_archive_member_names, dataset_summary,
    fixed_validation_examples, json_sha256, load_frozen, validate_pair,
)

FIELDS = ("id", "group", "partition", "width", "height", "method", "output", "label",
          "output_sha256", "label_sha256")
METADATA = ("development.json", "README.md", "dataset.yaml",
            *(f"provenance/{name}" for name in SOURCE_METADATA))
COUNTS = {"train": 5048, "val": 1082}


def development_manifest(audited, method):
    return sorted(({key: row[key] for key in FIELDS} for row in audited
                   if row["method"] == method and row["partition"] in DEVELOPMENT),
                  key=lambda row: row["id"])


def verified_manifest(read, entries, method, generation, config, official):
    digest = json_sha256(entries)
    if digest != official["development_manifest_sha256"][method]:
        raise ValueError(f"Manifeste train/validation hors de l’audit 4D pour {method}.")
    rows, names, labels, _ = load_frozen(read, generation, config)
    development = {row["id"]: row for row in rows if row["partition"] in DEVELOPMENT}
    if ({entry["id"] for entry in entries}, len(entries)) != (development.keys(), len(development)):
        raise ValueError("Identifiants P2 incomplets ou répétés.")
    for entry in entries:
        row = development[entry["id"]]
        part = row["partition"]
        image = f"images/{part}/{Path(row['path']).stem}.png"
        label = f"labels/{part}/{Path(row['label']).name}"
        if any(entry[key] != row[key] for key in ("group", "partition", "width", "height")) or (
            entry["method"], entry["output"], entry["label"], entry["label_sha256"]
        ) != (method, image, label, labels[row["id"]]):
            raise ValueError(f"Provenance restaurée différente du gel : {row['id']}")
    if Counter(entry["partition"] for entry in entries) != COUNTS:
        raise ValueError("Effectifs P2 train/validation inattendus.")
    return rows, development, names, digest


def validate_restored(read, entries, development, names, output=None):
    for entry in entries:
        image, label = entry["output"], entry["label"]
        pixels, annotation = read(image), read(label)
        validate_pair(development[entry["id"]], pixels, annotation, entry["output_sha256"],
                      entry["label_sha256"], "PNG", len(names))
        if output is not None:
            for relative, content in ((image, pixels), (label, annotation)):
                path = safe_path(output, relative)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)


def pack_development(assembly, destination, entries, method, generation, config, official):
    if destination.exists() or destination.with_suffix(".zip.sha256").exists():
        raise FileExistsError(destination)
    read = lambda name: safe_path(assembly, name).read_bytes()
    _, development, names, digest = verified_manifest(
        lambda name: read(f"provenance/{name}"), entries, method, generation, config, official)
    paths = [entry[key] for entry in entries for key in ("output", "label")]
    destination.parent.mkdir(parents=True, exist_ok=True)
    required = sum(safe_path(assembly, path).stat().st_size for path in paths) + 128 * 1024**2
    if shutil.disk_usage(destination.parent).free < required:
        raise OSError(f"Espace insuffisant pour exporter {destination}.")
    with TemporaryDirectory(dir=destination.parent) as directory:
        staged = Path(directory) / destination.name
        with ZipFile(staged, "w", compression=ZIP_STORED) as archive:
            archive.writestr("development.json", json.dumps(entries, ensure_ascii=False))
            archive.writestr("dataset.yaml", json.dumps({"train": "images/train", "val": "images/val",
                                                        "names": names}))
            archive.writestr("README.md", f"# TrashCan P2 · {method}\n\n"
                             "Train et validation issus du gel AquaVision Smart et de l’audit 4D.\n"
                             f"Empreinte de la liste de développement `{digest}`.\n"
                             "Utilisation privée pour l’étude académique. Respecter les conditions de TrashCan.\n")
            for name in SOURCE_METADATA:
                member = f"provenance/{name}"
                archive.writestr(member, read(member))

            def checked_copy(name):
                content = read(name)
                archive.writestr(name, content)
                return content

            validate_restored(checked_copy, entries, development, names)
        fingerprint = sha256(staged)
        staged.rename(destination)
    destination.with_suffix(".zip.sha256").write_text(f"{fingerprint}  {destination.name}\n", encoding="utf-8")
    return fingerprint


@contextmanager
def restored_source(source, method):
    source = source.resolve(strict=True)
    if source.is_dir():
        unpacked = list(source.rglob("development.json"))
        archives = list(source.rglob(f"trashcan-p2-{method}-developpement.zip"))
        if len(unpacked) == 1 and not archives:
            root = unpacked[0].parent
            yield lambda name: safe_path(root, name).read_bytes(), root, None
            return
        if unpacked or len(archives) != 1:
            raise ValueError(f"Entrée restaurée absente ou ambiguë : {source}")
        source = archives[0]
    with ZipFile(source) as archive:
        yield archive.read, None, archive


def prepare_restored(source, work, method, generation, config, official, example_count=0):
    work.mkdir(parents=True, exist_ok=True)
    with restored_source(source, method) as (read, root, archive):
        entries = json.loads(read("development.json"))
        rows, development, names, digest = verified_manifest(
            lambda name: read(f"provenance/{name}"), entries, method, generation, config, official)
        if archive is not None:
            check_archive_member_names(archive, [*METADATA, *(e[key] for e in entries for key in ("output", "label"))])
            root = work / digest
            if not root.exists():
                required = sum(info.file_size for info in archive.infolist()) + 128 * 1024**2
                if shutil.disk_usage(work).free < required:
                    raise OSError("Espace insuffisant pour préparer train et validation restaurés.")
                with TemporaryDirectory(dir=work) as directory:
                    staged = Path(directory) / "dataset"
                    validate_restored(read, entries, development, names, output=staged)
                    staged.rename(root)
            else:
                validate_restored(lambda name: safe_path(root, name).read_bytes(), entries, development, names)
        else:
            validate_restored(read, entries, development, names)
    lists = {}
    for partition in DEVELOPMENT:
        lists[partition] = [str(safe_path(root, e["output"])) for e in entries if e["partition"] == partition]
        (work / f"{partition}.txt").write_text("\n".join(lists[partition]) + "\n", encoding="utf-8")
    yaml = work / "development.yaml"
    write_json(yaml, {**{p: str(work / f"{p}.txt") for p in DEVELOPMENT}, "names": names})
    audit = dataset_summary(rows, names, DEVELOPMENT)
    audit.update(method=method, development_manifest_sha256=digest)
    if example_count:
        examples = [{**development[e["id"]], "path": e["output"], "label": e["label"]} for e in entries]
        audit["fixed_validation_examples"] = fixed_validation_examples(examples, root, names, example_count)
    return yaml, lists["val"], audit
