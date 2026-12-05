"""Lecture du gel UIEB et transformations communes à la phase 2."""

from collections import Counter
import json
import random

from PIL import Image
import torch

from .archives import sha256
from .grouping import verify_groups
from .images import safe_path


def frozen_uieb(root, expected_sha):
    marker = json.loads((root / "FROZEN.json").read_text())
    path = root / "uieb_manifest.json"
    digest = sha256(path)
    if digest != marker["manifest_sha256"]["uieb_manifest.json"] or digest != expected_sha:
        raise ValueError("Empreinte UIEB incompatible avec le gel approuvé.")
    rows = json.loads(path.read_text())
    verify_groups(rows)
    if (len({row["id"] for row in rows}) != 890 or len(rows) != 890
            or any(row["dataset"] != "UIEB" for row in rows)
            or Counter((row["partition"], row["domain"]) for row in rows) !=
            {("train", "A"): 320, ("train", "B"): 320, ("val", None): 100, ("test", None): 150}):
        raise ValueError("Partitions ou domaines UIEB inattendus.")
    domains = {"A": [], "B": [], "val": []}
    for row in rows:
        if row["partition"] == "test":
            continue
        if row["partition"] == "val":
            domains["val"].append((row["id"], checked_path(root, row, "path"),
                                   checked_path(root, row, "reference")))
        else:
            key = "path" if row["domain"] == "A" else "reference"
            if row[key] != row["domain_path"]:
                raise ValueError(f"Chemin du domaine incohérent : {row['id']}")
            domains[row["domain"]].append(checked_path(root, row, key))
    return domains


def checked_path(root, row, key):
    path = safe_path(root, row[key])
    if sha256(path) != row["sha256" if key == "path" else "reference_sha256"]:
        raise ValueError(f"Image différente du manifeste : {row['id']} / {key}")
    return path


def load_image(path):
    with Image.open(path) as image:
        rgb = image.convert("RGB").resize((128, 128), Image.Resampling.BICUBIC)
        values = torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8)
    return values.reshape(128, 128, 3).permute(2, 0, 1).float().div_(127.5).sub_(1)


def display_image(tensor):
    rgb = tensor.detach().cpu().clamp(-1, 1).add(1).mul(127.5).round().to(torch.uint8)
    pixels = rgb.permute(1, 2, 0).contiguous().numpy().tobytes()
    return Image.frombytes("RGB", (rgb.shape[2], rgb.shape[1]), pixels)


def epoch_paths(domains, seed, epoch):
    """Une permutation indépendante par domaine, reconstructible à la reprise."""
    output = []
    for index, domain in enumerate(("A", "B")):
        paths = list(domains[domain])
        random.Random(seed + 2 * epoch + index).shuffle(paths)
        output.append(paths)
    return output
