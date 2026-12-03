"""Inventaire CPU et rapprochements visuels d'images."""

from collections import defaultdict
from pathlib import Path

from PIL import Image

from .archives import sha256


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".ppm"}


def image_paths(root):
    return sorted(path for path in root.rglob("*")
                  if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
                  and "__MACOSX" not in path.relative_to(root).parts
                  and not path.name.startswith("._"))


def describe_image(path, visual=False):
    with Image.open(path) as image:
        image.load()
        width, height = image.size
        info = {"width": width, "height": height, "mode": image.mode,
                "sha256": sha256(path)}
        if visual:
            sample = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
            bits = [sample[y * 9 + x] > sample[y * 9 + x + 1]
                    for y in range(8) for x in range(8)]
            info["dhash"] = sum(bit << i for i, bit in enumerate(bits))
        return info


def duplicates(items):
    by_hash = defaultdict(list)
    for identifier, digest in items:
        by_hash[digest].append(identifier)
    return [ids for ids in by_hash.values() if len(ids) > 1]


def visual_candidates(rows, max_distance):
    """Compare les empreintes 64 bits des brutes UIEB, sans modèle externe."""
    if not 0 <= max_distance <= 64:
        raise ValueError("Distance dHash hors intervalle 0–64")
    hits = []
    for index, left in enumerate(rows):
        for right in rows[index + 1:]:
            distance = (left["dhash"] ^ right["dhash"]).bit_count()
            if distance <= max_distance:
                hits.append({"first": left["id"], "second": right["id"], "distance": distance})
    return sorted(hits, key=lambda item: (item["distance"], item["first"], item["second"]))


def safe_path(base, relative):
    path = (base / Path(relative)).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError(f"Chemin hors du dossier de données : {relative}")
    return path
