"""Produit un aperçu vérifiable puis publie une préparation immuable sur Drive."""

from collections import Counter, defaultdict
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import tempfile

from PIL import Image, ImageDraw

from .archives import check_space, inventory, sha256, unpack
from .grouping import verify_groups
from .images import safe_path
from .trashcan import audit_trashcan, export_trashcan, verify_yolo_box
from .uieb import audit_uieb, export_uieb


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def fingerprint(data):
    # Préserve l'ordre des cibles et classes, qui intervient dans les décisions.
    return hashlib.sha256(json.dumps(data, ensure_ascii=False).encode()).hexdigest()


def summaries(rows):
    return {
        "images_by_partition": dict(Counter(row.get("partition", "unassigned") for row in rows)),
        "images_by_domain": dict(Counter(row["domain"] for row in rows if row.get("domain"))),
    }


def cross_dataset_matches(uieb, trashcan):
    by_hash = defaultdict(list)
    for row in uieb:
        for key in ("sha256", "reference_sha256"):
            by_hash[row[key]].append(row["id"])
    return [{"trashcan": row["id"], "uieb": sorted(set(by_hash[row["sha256"]]))}
            for row in trashcan if row["sha256"] in by_hash]


def make_figures(output, roots, uieb, trashcan, uieb_report):
    """Trace des aperçus privés. Les images d'origine restent intactes."""
    figures = output / "figures"
    figures.mkdir()
    by_id = {row["id"]: row for row in uieb}
    def crosses(hit):
        left, right = by_id[hit["first"]], by_id[hit["second"]]
        return (left.get("partition"), left["domain"]) != (
            right.get("partition"), right["domain"])

    review_pairs = {tuple(sorted(pair)) for pair in uieb_report["visual_review_pairs"]}
    candidates = sorted(uieb_report["visual_candidates"], key=lambda hit: (
        tuple(sorted((hit["first"], hit["second"]))) not in review_pairs, not crosses(hit),
    ))[:6]
    if candidates:
        sheet = Image.new("RGB", (960, 180 * len(candidates)), "white")
        for index, hit in enumerate(candidates):
            for column, key in enumerate(("first", "second")):
                row = by_id[hit[key]]
                _panel(sheet, (480 * column, 180 * index), roots["uieb_raw"] / row["path"],
                       f'{row["id"]} dHash={hit["distance"]} / {row.get("partition", "?")}')
        sheet.save(figures / "uieb_voisins.jpg")

    samples = [row for row in uieb if row.get("partition") == "train"][:3] or uieb[:3]
    if samples:
        sheet = Image.new("RGB", (960, 180 * len(samples)), "white")
        for index, row in enumerate(samples):
            _panel(sheet, (0, 180 * index), roots["uieb_raw"] / row["path"], f'{row["id"]} brute')
            _panel(sheet, (480, 180 * index), roots["uieb_reference"] / row["reference"],
                   f'{row["id"]} référence')
        sheet.save(figures / "uieb_paires.jpg")
    draw_trashcan_figure(figures / "trashcan_boites.jpg", roots["trashcan"], trashcan)


def draw_trashcan_figure(destination, archive_root, trashcan):
    examples = [row for row in trashcan if row["boxes"]
                and row.get("partition", row["official_partition"]) == "train"]
    examples.sort(key=lambda row: not any(box["clipped"] for box in row["boxes"]))
    examples = examples[:8]
    if examples:
        sheet = Image.new("RGB", (960, 180 * ((len(examples) + 1) // 2)), "white")
        for index, row in enumerate(examples):
            _panel(sheet, (480 * (index % 2), 180 * (index // 2)),
                   archive_root / row["path"], row["id"], row["boxes"])
        sheet.save(destination)


def _panel(sheet, offset, path, title, boxes=()):
    with Image.open(path) as source:
        image = source.convert("RGB")
    image.thumbnail((470, 153))
    draw = ImageDraw.Draw(image)
    width, height = image.size
    for box in boxes:
        x, y, w, h = box["coordinates"]
        left, top = (x - w / 2) * width, (y - h / 2) * height
        color = "cyan" if box["clipped"] else "yellow"
        draw.rectangle((left, top, (x + w / 2) * width, (y + h / 2) * height),
                       outline=color, width=2)
        draw.text((left, top), box["class"], fill=color, stroke_fill="black", stroke_width=1)
    sheet.paste(image, offset)
    ImageDraw.Draw(sheet).text((offset[0], offset[1] + 155), title, fill="black")


def publish(staging, destination, writer):
    """Publie d'un seul bloc. Chaque tentative possède un dossier indépendant."""
    if destination.exists():
        return
    lock = destination.with_name(destination.name + ".lock")
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise ValueError(f"Publication déjà en cours ou interrompue : {lock}") from error
    try:
        if not destination.exists():
            writer(staging)
            if destination.exists():
                raise ValueError(f"Destination apparue pendant la publication : {destination}")
            staging.rename(destination)
    finally:
        lock.rmdir()


def save_frozen(output, preview, roots, uieb, trashcan, mapping, token):
    for name in ("archives.json", "configuration.json", "audit.json", "resume.json", "proposal.json"):
        shutil.copyfile(preview / name, output / name)
    shutil.copytree(preview / "figures", output / "figures")
    uieb_records = list(export_uieb(uieb, roots["uieb_raw"], roots["uieb_reference"], output))
    trash_records = list(export_trashcan(trashcan, roots["trashcan"], output, mapping))
    for row in trash_records:
        relative = row["annotation"]
        target = output / "trashcan/coco" / relative
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(safe_path(roots["trashcan"], relative), target)
        row["annotation"] = target.relative_to(output).as_posix()
    write_json(output / "uieb_manifest.json", uieb_records)
    write_json(output / "trashcan_manifest.json", trash_records)
    # JSON est un sous-ensemble de YAML. Les chemins sont relatifs à trashcan/.
    write_json(output / "trashcan/dataset.yaml", {
        "train": "images/train", "val": "images/val", "test": "images/test",
        "names": list(mapping),
    })
    verify_exports(output, uieb_records, trash_records, mapping)
    write_json(output / "FROZEN.json", {
        "review_token": token,
        "manifest_sha256": {name: sha256(output / name) for name in
                            ("uieb_manifest.json", "trashcan_manifest.json")},
    })


def verify_exports(output, uieb, trashcan, mapping):
    """Vérifie les références écrites, leur intégrité et les labels normalisés."""
    verify_groups(uieb)
    verify_groups(trashcan)
    for row in uieb + trashcan:
        if sha256(safe_path(output, row["path"])) != row["sha256"]:
            raise ValueError(f"Image exportée différente : {row['id']}")
    for row in uieb:
        if sha256(safe_path(output, row["reference"])) != row["reference_sha256"]:
            raise ValueError(f"Référence exportée différente : {row['id']}")
    for row in trashcan:
        if not safe_path(output, row["annotation"]).is_file():
            raise ValueError(f"Annotation COCO absente : {row['id']}")
        lines = safe_path(output, row["label"]).read_text(encoding="utf-8").splitlines()
        if len(lines) != row["objects"]:
            raise ValueError(f"Nombre de boîtes différent : {row['id']}")
        for line in lines:
            first, *rest = line.split()
            if int(first) not in mapping.values():
                raise ValueError(f"Classe YOLO invalide : {row['id']}")
            verify_yolo_box(tuple(map(float, rest)))


def validate_config(config):
    ui, trash = config["uieb"], config["trashcan"]
    if set(ui["partitions"]) != {"train", "val", "test"} or set(ui["domains"]) != {"A", "B"}:
        raise ValueError("UIEB : partitions train/val/test et domaines A/B requis.")
    if ui["training_resolution_px"] != 128:
        raise ValueError("UIEB : la fiche prévoit 128 px au futur chargement.")
    if trash["official_conflicts"] not in {"block", "holdout_priority", "rare_classes"}:
        raise ValueError("TrashCan : politique de conflit inconnue.")
    weights = trash.get("rare_class_partitions", {"train": 70, "val": 15, "test": 15})
    if set(weights) != {"train", "val", "test"}:
        raise ValueError("TrashCan : cibles train/val/test requises pour rare_classes.")
    if trash["variant"] not in {"instance_version", "material_version"}:
        raise ValueError("TrashCan : variante inconnue.")
    if trash["classes"] is not None and not isinstance(trash["classes"], list):
        raise ValueError("TrashCan : classes doit être une liste ordonnée de noms ou null.")
    if not 0 < trash["create_from_train_fraction"] < 0.5:
        raise ValueError("TrashCan : fraction de partition manquante hors limites.")


def prepare(drive, work_root, config, commit, review_token=None):
    validate_config(config)
    raw_root = drive / "data/raw"
    records = inventory(raw_root)
    for key, expected in config["expected_archive_bytes"].items():
        if records[key]["bytes"] != expected:
            raise ValueError(f"{records[key]['path']} : taille officielle attendue {expected} octets.")
    provenance = {
        "commit": commit, "python": platform.python_version(),
        "packages": {name: version(name) for name in ("Pillow", "rarfile")},
    }
    identity = {"configuration": config, "provenance": provenance, "archives": records}
    run_id = fingerprint(identity)
    reserve = config["storage_reserve_bytes"]
    check_space(drive, reserve)
    work_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="aquavision-", dir=work_root) as temp:
        passwords = {key: os.environ.get("AQUAVISION_" + key.upper() + "_PASSWORD")
                     for key in ("uieb_raw", "uieb_reference")}
        roots = unpack(raw_root, Path(temp), records, passwords, reserve)
        uieb, ui_report, blockers = audit_uieb(roots["uieb_raw"], roots["uieb_reference"],
                                               config["uieb"], config["seed"])
        trashcan, trash_report, trash_blockers = audit_trashcan(
            roots["trashcan"], config["trashcan"], config["seed"])
        blockers.extend(trash_blockers)
        overlaps = cross_dataset_matches(uieb, trashcan)
        if overlaps:
            blockers.append("Images identiques entre UIEB et TrashCan : examiner les recoupements.")
        summary = {"run_id": run_id, "provenance": provenance, "eligible_to_freeze": not blockers,
                   "uieb": summaries(uieb), "trashcan": summaries(trashcan),
                   "blockers": blockers}
        audit = {"uieb": ui_report, "trashcan": trash_report, "cross_dataset_exact": overlaps}
        proposal = {
            "uieb": [{key: row[key] for key in ("id", "group", "partition", "domain")}
                     for row in uieb if "partition" in row],
            "trashcan": [{key: row[key] for key in ("id", "group", "partition", "official_partition")}
                         for row in trashcan if "partition" in row],
            "yolo_mapping": trash_report.get("yolo_mapping", {}),
        }
        token = fingerprint({"run_id": run_id, "proposal": proposal}) if not blockers else None
        summary["review_token"] = token
        out = drive / "data/prepared/phase_01"
        out.mkdir(parents=True, exist_ok=True)
        preview = out / f"apercu-{run_id}"
        frozen = out / f"fige-{run_id}"

        if review_token is not None and not preview.is_dir():
            raise ValueError("Aucun aperçu existant pour cette configuration, ce code et ces archives.")

        def save_preview(staging):
            for name, data in (("archives", records), ("configuration", config), ("audit", audit),
                               ("resume", summary), ("proposal", proposal)):
                write_json(staging / f"{name}.json", data)
            make_figures(staging, roots, uieb, trashcan, ui_report)

        with tempfile.TemporaryDirectory(prefix=".pending-", dir=out) as pending:
            staging = Path(pending) / "output"
            staging.mkdir()
            publish(staging, preview, save_preview)
            print(f"Aperçu Drive : {preview}", flush=True)
            if review_token is not None:
                original = json.loads((preview / "resume.json").read_text(encoding="utf-8"))
                saved = json.loads((preview / "proposal.json").read_text(encoding="utf-8"))
                if (not token or review_token != token or original["review_token"] != token
                        or saved != proposal):
                    raise ValueError("Gel refusé : relire l’aperçu et confirmer son jeton exact.")
                if frozen.exists():
                    marker = json.loads((frozen / "FROZEN.json").read_text(encoding="utf-8"))
                    if marker["review_token"] != token or any(
                        sha256(frozen / name) != digest
                        for name, digest in marker["manifest_sha256"].items()
                    ):
                        raise ValueError("Gel existant incohérent. Aucun remplacement effectué.")
                    print(f"Préparation déjà figée : {frozen}", flush=True)
                else:
                    required = sum(path.stat().st_size for root in roots.values()
                                   for path in root.rglob("*") if path.is_file())
                    check_space(drive, required + reserve)
                    staging.mkdir(exist_ok=True)
                    publish(staging, frozen, lambda folder: save_frozen(
                        folder, preview, roots, uieb, trashcan, proposal["yolo_mapping"], token))
                    print(f"Préparation figée : {frozen}", flush=True)
        return summary
