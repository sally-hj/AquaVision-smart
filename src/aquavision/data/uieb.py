"""Inventorie les paires UIEB et propose des domaines disjoints."""

from collections import Counter
import shutil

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

    hits = visual_candidates(rows, config["review_distance"])
    if not 0 <= config["merge_distance"] <= config["review_distance"]:
        raise ValueError("UIEB : merge_distance doit être entre 0 et review_distance")
    links = [(hit["first"], hit["second"]) for hit in hits
             if hit["distance"] <= config["merge_distance"]]
    group_rows(rows, links)
    report["visual_candidates"] = hits
    report["automatically_joined_links"] = len(links)
    report["declared_scene_images"] = sum(bool(row["source_group"]) for row in rows)
    report["group_sizes"] = dict(Counter(row["group"] for row in rows))
    if not blockers:
        try:
            split = assign_groups(rows, config["partitions"], seed)
            train = [row for row in rows if split[row["group"]] == "train"]
            domains = assign_groups(train, config["domains"], seed + 1)
            for row in rows:
                row["partition"] = split[row["group"]]
                row["domain"] = domains.get(row["group"])
            verify_groups(rows)
            report["visual_candidates_crossing_partition_or_domain"] = sum(
                left["partition"] != right["partition"] or left["domain"] != right["domain"]
                for left, right in _candidate_rows(rows, hits)
            )
        except ValueError as error:
            blockers.append(f"UIEB : {error}")
    return rows, report, blockers


def _candidate_rows(rows, hits):
    by_id = {row["id"]: row for row in rows}
    return ((by_id[hit["first"]], by_id[hit["second"]]) for hit in hits)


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
