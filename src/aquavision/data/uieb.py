"""Inventorie les paires UIEB et propose des domaines disjoints."""

from collections import Counter, defaultdict
import hashlib
import struct
import shutil

from PIL import Image

from .grouping import assign_groups, group_rows, verify_groups
from .images import describe_image, duplicates, image_paths, safe_path, visual_candidates


def index_images(root):
    files, conflicts = {}, []
    for path in image_paths(root):
        key = path.stem.casefold()
        if key in files:
            conflicts.append([files[key].relative_to(root).as_posix(),
                              path.relative_to(root).as_posix()])
        else:
            files[key] = path
    return files, conflicts


def audit_uieb(raw_root, reference_root, config, seed):
    raw, raw_conflicts = index_images(raw_root)
    references, reference_conflicts = index_images(reference_root)
    missing_reference = sorted(raw.keys() - references.keys())
    missing_raw = sorted(references.keys() - raw.keys())
    report = {
        "raw_images": len(raw) + len(raw_conflicts),
        "reference_images": len(references) + len(reference_conflicts),
        "missing_reference": missing_reference, "missing_raw": missing_raw,
        "ambiguous_stems": {"raw": raw_conflicts, "reference": reference_conflicts},
        "unreadable": [], "pairs_found": len(raw.keys() & references.keys()),
    }
    blockers = []
    if missing_reference or missing_raw or raw_conflicts or reference_conflicts:
        blockers.append("UIEB : correspondances absentes ou identifiants ambigus.")

    metadata = {}
    for kind, files, root in (("raw", raw, raw_root), ("reference", references, reference_root)):
        metadata[kind] = {}
        for key, path in files.items():
            try:
                metadata[kind][key] = describe_image(path, visual=kind == "raw")
            except (OSError, ValueError) as error:
                report["unreadable"].append({"kind": kind, "file": path.relative_to(root).as_posix(),
                                             "error": str(error)})
    report["dimensions_and_modes"] = {
        kind: dict(Counter(f'{item["width"]}x{item["height"]} {item["mode"]}'
                           for item in files.values()))
        for kind, files in metadata.items()
    }
    report["exact_duplicates"] = duplicates(
        (f"{kind}/{key}", info["sha256"])
        for kind, files in metadata.items() for key, info in files.items()
    )

    unknown = set(config["scene_groups"]) - raw.keys()
    if unknown:
        blockers.append(f"UIEB : identifiants de scène inconnus : {sorted(unknown)}")
    rows = []
    for key in sorted(metadata["raw"].keys() & metadata["reference"].keys()):
        rows.append({
            "dataset": "UIEB", "version": "890-pairs", "id": key,
            "path": raw[key].relative_to(raw_root).as_posix(),
            "reference": references[key].relative_to(reference_root).as_posix(),
            "reference_sha256": metadata["reference"][key]["sha256"],
            "reference_dimensions": [metadata["reference"][key]["width"],
                                     metadata["reference"][key]["height"]],
            "source_group": config["scene_groups"].get(key), "domain": None,
            **metadata["raw"][key],
        })
    report["readable_pairs"] = len(rows)
    report["pairs_with_different_dimensions"] = [
        row["id"] for row in rows
        if [row["width"], row["height"]] != row["reference_dimensions"]
    ]
    if report["unreadable"] or len(rows) != config["expected_pairs"]:
        blockers.append("UIEB : images illisibles ou nombre de paires différent de l’attendu.")

    global_review = review_raw_images(raw, config, metadata["raw"])
    hits = global_review["visual_candidates"]
    reviews = config.get("visual_reviews", [])
    by_id = {row["id"]: row for row in rows}
    links = [(group[0], member) for group in global_review["pixel_duplicates"]
             for member in group[1:] if group[0] in by_id and member in by_id]
    reviewed = []
    for review in reviews:
        first, second = review["pair"]
        if first == second or first not in by_id or second not in by_id:
            blockers.append(f"UIEB : paire de revue invalide : {first} / {second}")
            continue
        if review["decision"] == "group":
            links.append((first, second))
        elif review["decision"] != "reject":
            blockers.append(f"UIEB : décision inconnue : {review['decision']}")
            continue
        reviewed.append({
            **review,
            "dhash_distance": (by_id[first]["dhash"] ^ by_id[second]["dhash"]).bit_count(),
            "raw_comparison": compare_review_files(raw[first], raw[second],
                                                  metadata["raw"][first], metadata["raw"][second]),
            "reference_comparison": compare_review_files(
                references[first], references[second],
                metadata["reference"][first], metadata["reference"][second]),
        })
    group_rows(rows, links)
    report.update(global_review)
    report["visual_review_pairs"] = [review["pair"] for review in reviewed]
    report["visual_reviews"] = reviewed
    report["automatically_joined_links"] = sum(
        len(group) - 1 for group in global_review["pixel_duplicates"]
    )
    report["declared_scene_images"] = sum(bool(row["source_group"]) for row in rows)
    report["group_sizes"] = dict(Counter(row["group"] for row in rows))
    if report["pixel_review_conflicts"]:
        blockers.append("UIEB : une décision de rejet contredit des pixels identiques.")
    if report["pending_visual_candidates"]:
        blockers.append("UIEB : terminer la revue visuelle globale avant la répartition.")
    if not blockers:
        try:
            partition_uieb(rows, config, seed)
            crossings = visual_crossings(rows, hits, reviewed)
            report["visual_candidates_crossing_partition_or_domain"] = len(crossings)
        except ValueError as error:
            blockers.append(f"UIEB : {error}")
    for review in reviewed:
        review["placement"] = [
            {key: by_id[identifier].get(key) for key in ("id", "group", "partition", "domain")}
            for identifier in review["pair"]
        ]
    return rows, report, blockers


def decoded_pixels(path):
    with Image.open(path) as image:
        return image.size, image.convert("RGBA").tobytes()


def review_raw_images(paths, config, metadata, fingerprint_cache=None):
    """Repère les doublons et candidats sur toutes les brutes, avant répartition."""
    buckets = defaultdict(list)
    rows = []
    for identifier, info in metadata.items():
        digest = info["sha256"]
        key = fingerprint_cache.get(digest) if fingerprint_cache is not None else None
        if key is None:
            size, pixels = decoded_pixels(paths[identifier])
            hasher = hashlib.sha256(struct.pack(">II", *size))
            hasher.update(pixels)
            key = hasher.hexdigest()
            if fingerprint_cache is not None:
                fingerprint_cache[digest] = key
        buckets[key].append(identifier)
        rows.append({"id": identifier, "dhash": info["dhash"]})

    confirmed = []
    for identifiers in buckets.values():
        if len(identifiers) < 2:
            continue
        # Confirmer chaque candidat par comparaison réelle, indépendamment du hash.
        remaining = identifiers
        while remaining:
            first, *others = remaining
            original = decoded_pixels(paths[first])
            equal, remaining = [first], []
            for other in others:
                (equal if decoded_pixels(paths[other]) == original else remaining).append(other)
            if len(equal) > 1:
                confirmed.append(sorted(equal))

    memberships = {identifier: index for index, group in enumerate(confirmed)
                   for identifier in group}
    decisions = {frozenset(review["pair"]): review["decision"]
                 for review in config.get("visual_reviews", [])}
    hits = visual_candidates(rows, config["review_distance"])
    pending = []
    for hit in hits:
        first, second = hit["first"], hit["second"]
        identical = first in memberships and memberships[first] == memberships.get(second)
        if not identical and frozenset((first, second)) not in decisions:
            pending.append({"number": len(pending) + 1, **hit})
    conflicts = [sorted(pair) for pair, decision in decisions.items()
                 if decision == "reject" and all(name in memberships for name in pair)
                 and len({memberships[name] for name in pair}) == 1]
    return {
        "review_distance": config["review_distance"],
        "pixel_method": "SHA-256(dimensions + RGBA), confirmé sur pixels décodés",
        "pixel_duplicates": sorted(confirmed),
        "previous_visual_reviews": config.get("visual_reviews", []),
        "pixel_review_conflicts": sorted(conflicts),
        "visual_candidates": hits,
        "pending_visual_candidates": pending,
        "comparison_705_828": (
            compare_review_files(paths["705_img_"], paths["828_img_"],
                                 metadata["705_img_"], metadata["828_img_"])
            if {"705_img_", "828_img_"} <= metadata.keys() else None
        ),
    }


def compare_review_files(left, right, left_info, right_info):
    """Compare les octets, puis les dimensions et pixels convertis en RGBA."""
    if left_info["sha256"] == right_info["sha256"]:
        return "doublon exact"
    if decoded_pixels(left) == decoded_pixels(right):
        return "pixels décodés identiques"
    return "pixels différents"


def partition_uieb(rows, config, seed):
    split = assign_groups(rows, config["partitions"], seed)
    train = [row for row in rows if split[row["group"]] == "train"]
    domains = assign_groups(train, config["domains"], seed + 1)
    for row in rows:
        row["partition"] = split[row["group"]]
        row["domain"] = domains.get(row["group"])
    verify_groups(rows)


def visual_crossings(rows, hits, reviews):
    by_id = {row["id"]: row for row in rows}
    decisions = {frozenset(review["pair"]): review["decision"] for review in reviews}
    crossings = []
    for hit in hits:
        first, second = hit["first"], hit["second"]
        left, right = by_id[first], by_id[second]
        if (left["partition"], left["domain"]) != (right["partition"], right["domain"]):
            crossings.append({**hit,
                              "decision": decisions.get(frozenset((first, second)))})
    return crossings


def export_uieb(rows, raw_root, reference_root, output):
    """Copie les octets originaux et retourne des références relatives au run."""
    def copy(base, relative, kind):
        source = safe_path(base, relative)
        target = output / "uieb" / kind / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        return target.relative_to(output).as_posix()

    for row in rows:
        record = dict(row)
        record["path"] = copy(raw_root, row["path"], "raw")
        record["reference"] = copy(reference_root, row["reference"], "reference")
        record["domain_path"] = {"A": record["path"], "B": record["reference"]}.get(row["domain"])
        yield record
