"""Inspecte les annotations COCO TrashCan et prépare la détection YOLO."""

from collections import Counter, defaultdict
import hashlib
import json
import math
import re
import shutil

from .grouping import assign_groups, assign_rare_class_groups, group_rows, verify_groups
from .images import describe_image, duplicates, image_paths, safe_path


def yolo_box(box, width, height, clip=False):
    """Convertit [x, y, largeur, hauteur] en pixels en centre/tailles normalisés."""
    x, y, w, h = box
    if not all(math.isfinite(value) for value in box) or min(w, h, width, height) <= 0:
        raise ValueError("Boîte non finie ou surface nulle")
    right, bottom = min(width, x + w), min(height, y + h)
    left, top = max(0, x), max(0, y)
    changed = (left, top, right, bottom) != (x, y, x + w, y + h)
    excess = max(0, -x, -y, x + w - width, y + h - height)
    if (changed and (not clip or excess >= 1)) or right <= left or bottom <= top:
        raise ValueError("Boîte hors image")
    coordinates = [(left + right) / (2 * width), (top + bottom) / (2 * height),
                   (right - left) / width, (bottom - top) / height]
    verify_yolo_box(coordinates)
    return coordinates, changed


def verify_yolo_box(coordinates):
    x, y, width, height = coordinates
    if (min(width, height) <= 0
            or not all(0 <= value <= 1 for value in coordinates)
            or min(x - width / 2, y - height / 2) < -1e-9
            or max(x + width / 2, y + height / 2) > 1 + 1e-9):
        raise ValueError("Boîte YOLO invalide")


def _coco_files(root, config):
    if config["annotations"]:
        return {split: safe_path(root, path) for split, path in config["annotations"].items()}
    files = {}
    for path in sorted(root.rglob("*.json")):
        match = re.fullmatch(r"instances_(train|val|test)(?:_trashcan)?\.json", path.name)
        if not match:
            continue
        split = match[1]
        if split in files:
            raise ValueError(f"Plusieurs fichiers COCO pour {split}. Renseigner annotations.")
        files[split] = path
    return files


def _index_images(paths):
    by_name = defaultdict(list)
    for path in paths:
        by_name[path.name].append(path)
    return by_name


def _match_image(root, index, name, split):
    path = safe_path(root, name)
    if path.is_file() and path in index[path.name]:
        return path
    path = safe_path(root / split, name)
    if path.is_file() and path in index[path.name]:
        return path
    candidates = index[path.name]
    if len(candidates) != 1:
        raise ValueError(f"Image absente ou ambiguë : {name}")
    return candidates[0]


def _sequence(item, name, config):
    match = re.search(config["sequence_regex"], name, re.IGNORECASE)
    group = next((str(item[field]) for field in ("video_id", "sequence_id")
                  if item.get(field) not in (None, "")), match[1] if match else None)
    if group is None:
        return None
    number = re.fullmatch(r"(?:vid(?:eo)?[_-]?)?([0-9]+)", group, re.IGNORECASE)
    return f"vid_{int(number[1])}" if number else group.casefold()


def audit_trashcan(archive_root, config, seed):
    roots = sorted(path for path in archive_root.rglob(config["variant"]) if path.is_dir())
    readmes = sorted(path for path in archive_root.rglob("*")
                     if path.is_file() and path.name.casefold().startswith("readme"))
    report = {
        "variant": config["variant"],
        "structure": sorted(path.relative_to(archive_root).as_posix()
                            for path in archive_root.rglob("*") if path.is_dir())[:150],
        "readmes": {p.relative_to(archive_root).as_posix(): p.read_text(
            encoding="utf-8", errors="replace")[:16000] for p in readmes[:10]},
        "issues": [], "clipped_boxes": [], "dropped_boxes": [],
    }
    if len(roots) != 1:
        return [], report, ["TrashCan : dossier de variante absent ou ambigu."]
    root = roots[0]
    try:
        files = _coco_files(root, config)
    except ValueError as error:
        return [], report, [f"TrashCan : {error}"]
    report["annotation_files"] = {key: path.relative_to(archive_root).as_posix()
                                  for key, path in files.items()}
    if "train" not in files or set(files) - {"train", "val", "test"}:
        return [], report, ["TrashCan : annotations COCO train non détectées. Voir la structure."]
    index = _index_images(image_paths(root))
    categories, rows, used = {}, [], set()
    all_counts, counts_by_split = Counter(), defaultdict(Counter)
    issues = report["issues"]
    for split, annotation_path in sorted(files.items()):
        try:
            coco = json.loads(annotation_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as error:
            issues.append(f"{annotation_path.name} : {error}")
            continue
        if not isinstance(coco, dict) or not all(isinstance(coco.get(k), list)
                                                for k in ("images", "annotations", "categories")):
            issues.append(f"{annotation_path.name} : structure COCO attendue.")
            continue
        names = {item["id"]: item["name"] for item in coco["categories"]}
        if len(names) != len(coco["categories"]) or len(set(names.values())) != len(names):
            issues.append(f"{annotation_path.name} : catégories dupliquées.")
        for identifier, name in names.items():
            if categories.setdefault(identifier, name) != name:
                issues.append(f"Catégorie incohérente entre partitions : {identifier}")
        by_image = {}
        for item in coco["images"]:
            try:
                path = _match_image(root, index, item["file_name"], split)
                if path in used or item["id"] in by_image:
                    raise ValueError("Image référencée plusieurs fois")
                info = describe_image(path)
                if (info["width"], info["height"]) != (item["width"], item["height"]):
                    raise ValueError("Dimensions COCO différentes des dimensions décodées")
                used.add(path)
                name = path.relative_to(root).as_posix()
                sequence = config.get("sequence_overrides", {}).get(
                    name, _sequence(item, path.name, config))
                row = {
                    "dataset": "TrashCan", "version": f"1.0/{config['variant']}",
                    "id": name, "path": path.relative_to(archive_root).as_posix(),
                    "source_group": sequence,
                    "official_partition": split, "coco_image_id": item["id"],
                    "annotation": annotation_path.relative_to(archive_root).as_posix(),
                    "boxes": [], **info,
                }
                by_image[item["id"]] = row
                rows.append(row)
            except (KeyError, OSError, ValueError) as error:
                issues.append(f"{split}/{item.get('file_name')} : {error}")

        annotation_ids = set()
        for annotation in coco["annotations"]:
            identifier = annotation.get("id")
            label = f"{split}/{identifier}"
            if identifier is None or identifier in annotation_ids:
                issues.append(f"{label} : identifiant annotation absent ou dupliqué")
                continue
            annotation_ids.add(identifier)
            row = by_image.get(annotation.get("image_id"))
            name = names.get(annotation.get("category_id"))
            if name is None or row is None:
                issues.append(f"{label} : catégorie ou image inconnue")
                continue
            all_counts[name] += 1
            counts_by_split[split][name] += 1
            try:
                coordinates, clipped = yolo_box(annotation["bbox"], row["width"], row["height"],
                                                clip=config["clip_boxes"])
            except (KeyError, ValueError, TypeError) as error:
                message = f"{label} ({row['id']}) : {error}"
                if config["drop_invalid_boxes"]:
                    report["dropped_boxes"].append(message)
                else:
                    issues.append(message)
                continue
            if clipped:
                x, y, w, h = annotation["bbox"]
                width, height = row["width"], row["height"]
                left, top = max(0, x), max(0, y)
                report["clipped_boxes"].append({
                    "annotation": label, "image": row["id"], "class": name,
                    "image_size": [width, height], "original_xywh": annotation["bbox"],
                    "clipped_xywh": [left, top, min(width, x + w) - left,
                                     min(height, y + h) - top],
                    "yolo_xywh": coordinates,
                })
            row["boxes"].append({"class": name, "coordinates": coordinates, "clipped": clipped})

    rows.sort(key=lambda row: row["id"])
    unused = sorted(path.relative_to(archive_root).as_posix()
                    for paths in index.values() for path in paths if path not in used)
    report["images_without_coco_entry"] = unused
    report["classes"] = [
        {"coco_id": identifier, "name": name, "waste": name.casefold().startswith("trash"),
         "objects": all_counts[name],
         "by_official_partition": {split: counts_by_split[split][name] for split in sorted(files)}}
        for identifier, name in sorted(categories.items(), key=lambda item: str(item[0]))
    ]
    proposed = sorted(item["name"] for item in report["classes"] if item["waste"])
    selected = config["classes"] if config["classes"] is not None else proposed
    mapping = {name: index for index, name in enumerate(selected)}
    report["proposed_waste_classes"] = proposed
    report["yolo_mapping"] = mapping
    report["unknown_sequence_images"] = [row["id"] for row in rows if row["source_group"] is None]
    report["unknown_sequence_count"] = len(report["unknown_sequence_images"])
    report["exact_duplicates"] = duplicates((row["id"], row["sha256"]) for row in rows)
    blockers = []
    if not mapping or len(mapping) != len(selected) or set(mapping) - set(categories.values()):
        blockers.append("TrashCan : sélectionner des classes présentes et distinctes.")
    unknown_overrides = set(config.get("sequence_overrides", {})) - {row["id"] for row in rows}
    if unknown_overrides:
        blockers.append(f"TrashCan : identifiants de séquence inconnus : {sorted(unknown_overrides)}")
    if issues or unused or not rows:
        blockers.append("TrashCan : vérifier les problèmes d’image/annotation et de boîtes.")

    for row in rows:
        row["boxes"] = [box for box in row["boxes"] if box["class"] in mapping]
    group_rows(rows, [])
    report["official_image_counts"] = dict(Counter(row["official_partition"] for row in rows))
    if rows:
        propose_partitions(rows, files, config, seed, report, blockers)
    return rows, report, blockers


def propose_partitions(rows, files, config, seed, report, blockers):
    official = defaultdict(set)
    for row in rows:
        official[row["group"]].add(row["official_partition"])
    conflicts = {group: sorted(splits) for group, splits in official.items() if len(splits) > 1}
    report["official_conflicts"] = conflicts
    mapping = report["yolo_mapping"]
    by_sequence = defaultdict(set)
    by_group = defaultdict(set)
    for row in rows:
        for box in row["boxes"]:
            name = box["class"]
            if row["source_group"] is not None:
                by_sequence[name].add(row["source_group"])
            by_group[name].add(row["group"])
    report["sequences_by_class"] = {name: len(by_sequence[name]) for name in mapping}
    report["independent_groups_by_class"] = {name: len(by_group[name]) for name in mapping}

    comparisons = {}
    proposals = {}
    errors = {}
    try:
        proposals["holdout_priority"] = holdout_assignment(rows, files, config, seed, official)
    except ValueError as error:
        errors["holdout_priority"] = str(error)
    try:
        weights = config.get("rare_class_partitions", {"train": 70, "val": 15, "test": 15})
        proposals["rare_classes"] = assign_rare_class_groups(rows, weights, seed, mapping)
    except ValueError as error:
        errors["rare_classes"] = str(error)

    for policy, assignment in proposals.items():
        comparisons[policy] = summarize_assignment(rows, assignment, mapping)
    report["partition_comparison"] = comparisons
    report["partition_comparison_errors"] = errors
    report["group_assignments"] = proposals
    policy = config["official_conflicts"]
    if conflicts and policy == "block":
        blockers.append("TrashCan : recoupements officiels. Examiner puis choisir une politique.")
        return
    selected = "holdout_priority" if policy == "block" else policy
    if selected not in proposals:
        blockers.append(f"TrashCan : {errors.get(selected, 'proposition indisponible')}")
        return
    for row in rows:
        row["partition"] = proposals[selected][row["group"]]
    verify_groups(rows)
    result = comparisons[selected]
    report["official_to_final"] = result["official_to_proposed"]
    report["images_without_selected_objects"] = result["images_without_selected_objects"]
    report["selected_objects_by_partition"] = result["objects_by_class"]
    if any(not sum(counts.values()) for counts in result["objects_by_class"].values()):
        blockers.append("TrashCan : une partition est vide ou sans objet retenu.")
    report["selected_classes_absent_from_train"] = result["absent_classes"]["train"]
    if report["selected_classes_absent_from_train"]:
        blockers.append("TrashCan : certaines classes retenues sont absentes du train.")


def holdout_assignment(rows, files, config, seed, official):
    priority = {"train": 0, "val": 1, "test": 2}
    final = {group: max(splits, key=priority.get) for group, splits in official.items()}
    missing = [split for split in ("val", "test") if split not in files]
    if missing:
        train = [row for row in rows if final[row["group"]] == "train"]
        weights = {split: config["create_from_train_fraction"] for split in missing}
        weights["train"] = 1 - sum(weights.values())
        final.update(assign_groups(train, weights, seed))
    return final


def summarize_assignment(rows, assignment, mapping):
    splits = ("train", "val", "test")
    images, moved, empty = Counter(), Counter(), Counter()
    groups, sequences, objects = defaultdict(set), defaultdict(set), defaultdict(Counter)
    for row in rows:
        split = assignment[row["group"]]
        images[split] += 1
        moved[f'{row["official_partition"]}->{split}'] += 1
        groups[split].add(row["group"])
        if row["source_group"] is not None:
            sequences[split].add(row["source_group"])
        empty[split] += not row["boxes"]
        objects[split].update(box["class"] for box in row["boxes"])
    absent = {split: [name for name in mapping if not objects[split][name]] for split in splits}
    return {
        "images": {split: images[split] for split in splits},
        "sequences": {split: len(sequences[split]) for split in splits},
        "groups": {split: len(groups[split]) for split in splits},
        "objects_by_class": {split: {name: objects[split][name] for name in mapping}
                             for split in splits},
        "absent_classes": absent, "all_classes_covered": not any(absent.values()),
        "images_without_selected_objects": dict(empty),
        "official_to_proposed": dict(moved),
    }


def export_trashcan(rows, archive_root, output, mapping):
    for row in sorted(rows, key=lambda item: item["id"]):
        original = safe_path(archive_root, row["path"])
        prefix = hashlib.sha256(row["id"].encode()).hexdigest()[:16]
        filename = f"{prefix}_{original.name}"
        image = output / "trashcan/images" / row["partition"] / filename
        label = output / "trashcan/labels" / row["partition"] / image.with_suffix(".txt").name
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        if image.exists() or label.exists():
            raise ValueError(f"Collision de noms d’export YOLO : {filename}")
        shutil.copyfile(original, image)
        label.write_text("".join(
            f'{mapping[box["class"]]} ' + " ".join(format(x, ".17g") for x in box["coordinates"]) + "\n"
            for box in row["boxes"]
        ), encoding="utf-8")
        record = {key: value for key, value in row.items() if key != "boxes"}
        record.update(path=image.relative_to(output).as_posix(),
                      label=label.relative_to(output).as_posix(), objects=len(row["boxes"]))
        yield record
