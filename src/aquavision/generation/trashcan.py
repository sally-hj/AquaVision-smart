"""Entrées figées et sélection reproductible du pilote TrashCan."""

from collections import Counter
from hashlib import sha256 as digest_bytes
import io
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image

from aquavision.data.archives import sha256
from aquavision.data.grouping import verify_groups
from aquavision.data.images import safe_path
from aquavision.data.trashcan import verify_yolo_box


METHODS = ("classic", "V1", "V2", "V3")
METADATA = ("FROZEN.json", "trashcan_manifest.json", "trashcan/dataset.yaml")


def read_json(path):
    if not path.is_file():
        raise FileNotFoundError(f"Fichier requis absent : {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def frozen_rows(root, config):
    marker = read_json(root / METADATA[0])
    manifest = root / METADATA[1]
    digest = config["manifest_sha256"]
    if (sha256(root / METADATA[0]) != config["frozen_marker_sha256"]
            or marker["manifest_sha256"].get(manifest.name) != digest or sha256(manifest) != digest):
        raise ValueError("Le gel TrashCan ne correspond pas aux empreintes approuvées.")
    rows = sorted(read_json(manifest), key=lambda row: row["id"])
    if (Counter(row["partition"] for row in rows) != config["partition_counts"]
            or len({row["id"] for row in rows}) != len(rows)
            or len({row["group"] for row in rows}) != config["groups"]
            or len({Path(row["path"]).stem for row in rows}) != len(rows)
            or any((row["dataset"], row["version"]) != ("TrashCan", "1.0/instance_version") for row in rows)):
        raise ValueError("Partitions, identifiants ou version TrashCan incohérents.")
    verify_groups(rows)
    names = read_json(root / METADATA[2])["names"]
    if len(names) != config["classes"] or len(set(names)) != len(names):
        raise ValueError("Le fichier de classes ne correspond pas à TrashCan Instance.")
    return rows, names


def label_boxes(data, row, classes):
    boxes = []
    for line in data.decode("utf-8").splitlines():
        tag, *values = line.split()
        category = int(tag)
        coordinates = tuple(map(float, values))
        if len(coordinates) != 4 or not 0 <= category < classes:
            raise ValueError(f"Label YOLO invalide : {row['id']}")
        verify_yolo_box(coordinates)
        boxes.append((category, coordinates))
    if len(boxes) != row["objects"]:
        raise ValueError(f"Nombre de boîtes différent : {row['id']}")
    return boxes


def load_image_bytes(data, row):
    if digest_bytes(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Image source modifiée : {row['id']}")
    with Image.open(io.BytesIO(data)) as image:
        if image.size != (row["width"], row["height"]):
            raise ValueError(f"Dimensions source différentes : {row['id']}")
        return np.asarray(image.convert("RGB"))


def checked_inputs(root, row, label_hash, classes):
    data = safe_path(root, row["label"]).read_bytes()
    label_boxes(data, row, classes)
    if digest_bytes(data).hexdigest() != label_hash:
        raise ValueError(f"Octets du label différents de l'export : {row['id']}")
    image = load_image_bytes(safe_path(root, row["path"]).read_bytes(), row)
    return image, data


def choose_pilot(root, rows, config):
    """15 par partition, en couvrant formats, classes, petits objets et textures."""
    spec = config["pilot"]
    rng = random.Random(spec["seed"])
    selected = []
    for part in ("train", "val"):
        candidates = []
        formats = sorted({(r["width"], r["height"]) for r in rows if r["partition"] == part})
        for size in formats:
            pool = [r for r in rows if r["partition"] == part and (r["width"], r["height"]) == size]
            rng.shuffle(pool)
            for row in pool[:spec["candidates_per_format"]]:
                label = safe_path(root, row["label"]).read_bytes()
                boxes = label_boxes(label, row, config["classes"])
                rgb = load_image_bytes(safe_path(root, row["path"]).read_bytes(), row)
                gray = rgb[::4, ::4].mean(axis=2)
                area = min((w * h * row["width"] * row["height"] for _, (_, _, w, h) in boxes),
                           default=float("inf"))
                candidates.append({"id": row["id"], "partition": part, "group": row["group"],
                                   "format": list(size), "classes": sorted({c for c, _ in boxes}),
                                   "small_object": area <= spec["small_box_area_px"],
                                   "mean_intensity": float(gray.mean()), "contrast": float(gray.std())})
        if len(candidates) < spec["per_partition"]:
            raise ValueError(f"Nombre de candidats au pilote insuffisant dans {part}.")
        med_light = np.median([x["mean_intensity"] for x in candidates])
        med_contrast = np.median([x["contrast"] for x in candidates])
        counts, seen_classes, groups = Counter(), set(), set()
        for item in candidates:
            item["visibility_proxy"] = ("low" if item["mean_intensity"] < med_light else "high") + (
                "-flat" if item["contrast"] < med_contrast else "-contrast")
        for _ in range(spec["per_partition"]):
            def priority(item):
                return (item["group"] not in groups, -counts[tuple(item["format"])],
                        len(set(item["classes"]) - seen_classes),
                        -counts[item["small_object"]], -counts[item["visibility_proxy"]])
            best = max(candidates, key=priority)
            candidates.remove(best)
            groups.add(best["group"])
            seen_classes.update(best["classes"])
            counts.update((tuple(best["format"]), best["small_object"], best["visibility_proxy"]))
            selected.append(best)
    return selected
