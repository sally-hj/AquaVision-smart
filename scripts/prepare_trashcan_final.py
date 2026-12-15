"""Build the private test-only transport and lock the downstream evaluation design."""
import argparse
from hashlib import sha256 as digest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_STORED
import json
import shutil

from aquavision.data.archives import sha256
from aquavision.data.images import safe_path
from aquavision.data.preparation import write_json
from aquavision.detection.checkpoints import read_json, restore_snapshot
from aquavision.detection.dataset import build_restored, load_frozen, source_reader, validate_pair
from aquavision.generation.trashcan import METHODS

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ("original", *METHODS)
P2 = ("classic", "V1", "V2")


def design(seeds):
    runs = [{"protocol": p, "domain": d, "seed": s, "checkpoint": f"{'original' if p == 'P1' else d}-s{s}"}
            for p, domains in (("P1", DOMAINS), ("P2", P2)) for d, s in product(domains, seeds)]
    contrasts = [[f"P1-{d}", "P1-original"] for d in METHODS]
    contrasts += [[f"P2-{d}", f"P1-{d}"] for d in P2]
    contrasts += [[f"P2-{d}", "P1-original"] for d in P2]
    contrasts += [["P1-V2", "P1-V1"], ["P2-V2", "P2-V1"], ["P1-V3", "P1-V2"]]
    return runs, contrasts


def locked_weight(root, condition, seed, output, recipe, pins):
    candidates = list(root.rglob(f"official-{condition}-s{seed}-01-epoque-050.zip"))
    if len(candidates) != 1:
        raise ValueError(f"Expected one final snapshot for {condition}, seed {seed}. Got {candidates}.")
    archive = candidates[0]
    expected, filename = archive.with_suffix(".zip.sha256").read_text().split()
    if filename != archive.name:
        raise ValueError("Snapshot name differs from sidecar.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        unpacked = Path(directory) / "run"
        if restore_snapshot(archive, expected, unpacked) != 50:
            raise ValueError("Incomplete training run.")
        provenance = read_json(unpacked / "provenance.json")
        summary = read_json(unpacked / "summary.json")
        aliases = read_json(unpacked / "checkpoint-aliases.json")
        if (provenance["seed"], provenance["condition"], provenance["settings"], provenance["config_sha256"],
            provenance["weights"], provenance["labels_sha256"], provenance["frozen_manifest_sha256"]) != (
                seed, condition, recipe["training"], pins["reference_config_sha256"], recipe["weights"],
                recipe["labels_sha256"], pins["frozen_manifest_sha256"]):
            raise ValueError("Checkpoint provenance differs from the official recipe.")
        if condition != "original" and provenance["development_manifest_sha256"] != pins["development_manifest_sha256"][condition]:
            raise ValueError("Wrong restoration domain.")
        best = unpacked / "weights/best.pt"
        identity = sha256(best)
        if (summary["status"], summary["best_epoch"], summary["verified_checkpoints_sha256"]["best.pt"]) != (
                "complete", aliases["best.pt"]["epoch"], identity):
            raise ValueError("Best checkpoint selection is inconsistent.")
        if condition == "original" and seed == 42 and identity != pins["reference_best_sha256"]:
            raise ValueError("Original reference differs from verified S42.")
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(best, output)
        return {"file": f"weights/{output.name}", "sha256": identity, "archive_sha256": expected,
                "epoch": summary["best_epoch"], "validation_map": summary["best_validation_map50_95"],
                "commit": provenance["commit"], "scope": provenance["scope"]}


def add_domain(stage, domain, rows, read, label_hashes, archive_dir=None):
    result = []
    for row in rows:
        stem = Path(row["path"]).stem
        ext = ".jpg" if domain == "original" else ".png"
        rel = f"domains/{domain}/images/test/{stem}{ext}"
        label = f"domains/{domain}/labels/test/{stem}.txt"
        if domain == "original":
            image_bytes, label_bytes = read(row["path"]), read(row["label"])
            image_sha = row["sha256"]
        else:
            image_bytes = safe_path(archive_dir, f"images/test/{stem}.png").read_bytes()
            label_bytes = safe_path(archive_dir, f"labels/test/{stem}.txt").read_bytes()
            image_sha = digest(image_bytes).hexdigest()
        label_sha = label_hashes[row["id"]]
        validate_pair(row, image_bytes, label_bytes, image_sha, label_sha, "JPEG" if domain == "original" else "PNG", 14)
        for filename, payload in ((rel, image_bytes), (label, label_bytes)):
            target = safe_path(stage, filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
        result.append({"id": row["id"], "group": row["group"], "partition": "test", "path": rel,
                       "label": label, "sha256": image_sha, "label_sha256": label_sha,
                       "width": row["width"], "height": row["height"], "objects": row["objects"]})
    return result


def build(data, source, audit, output):
    recipe = read_json(ROOT / "configs/phase_05.json")
    pins = read_json(ROOT / "configs/phase_05_official.json")
    generation = read_json(ROOT / "configs/phase_04.json")
    output.mkdir(parents=True, exist_ok=True)
    target = output / "aquavision-trashcan-final-input.zip"
    if target.exists():
        raise FileExistsError(target)
    if shutil.disk_usage(output).free < 6 * 1024**3:
        raise OSError("At least 6 GiB of temporary space required.")
    if sha256(audit / "manifest.json") != pins["phase_04_manifest_sha256"]:
        raise ValueError("Phase 4 inventory integrity check failed.")
    with TemporaryDirectory(dir=output) as folder:
        tmp = Path(folder)
        stage = tmp / "sealed"
        weights = {f"{c}-s{s}": locked_weight(data / "YOLO", c, s, stage / "weights" / f"{c}-s{s}.pt", recipe, pins)
                   for c, s in product(("original", *P2), recipe["seeds"])}
        with source_reader(source) as (read, _):
            all_rows, names, labels, _ = load_frozen(read, generation, recipe)
            rows = [r for r in all_rows if r["partition"] == "test"]
            if len(rows) != 1082 or len(names) != 14:
                raise ValueError("Unexpected test counts.")
            domains = {"original": add_domain(stage, "original", rows, read, labels)}
        certified = read_json(audit / "manifest.json")
        for method in METHODS:
            with TemporaryDirectory(dir=tmp) as transient:
                assembled = Path(transient) / method
                build_restored(source, data / method, data / "plan/plan.json", audit / "rapport-verification.json",
                               assembled, method, generation, recipe, partitions=("test",))
                domains[method] = add_domain(stage, method, rows, None, labels, assembled)
            check = {r["id"]: r["output_sha256"] for r in certified if r["partition"] == "test" and r["method"] == method}
            if check != {r["id"]: r["sha256"] for r in domains[method]}:
                raise ValueError(f"Restored payload differs from phase 4D for {method}.")
        runs, contrasts = design(recipe["seeds"])
        representatives = []
        seen = set()
        for row in sorted(rows, key=lambda r: digest(("42:" + r["id"]).encode()).digest()):
            if row["objects"] and row["group"] not in seen:
                representatives.append(row["id"])
                seen.add(row["group"])
                if len(representatives) == 4:
                    break
        plan = {"version": 1, "seeds": recipe["seeds"], "classes": names, "weights": weights, "domains": domains,
                "runs": runs, "contrasts": contrasts, "evaluation": recipe["evaluation_future"],
                "runtime": {"imgsz": 640, "batch": 16, "half": False, "rect": False, "ultralytics": recipe["ultralytics"]},
                "statistics": "Percentile sequence bootstrap, common draws, macro AP per seed then seed mean, sample SD across seeds",
                "ap_convention": "Ultralytics 101-point integral, top 100 after NMS for AP, up to 300 for operating counts",
                "visual": {"representatives": representatives, "min_iou": .5, "seed": 42, "ranking_domain": "P1-V1",
                           "rules": ["Most correct matches", "Most missed annotations", "Most false detections",
                                     "Most missed small annotations"], "tie_break": "image ID"},
                "frozen_sha256": pins["frozen_manifest_sha256"], "phase4_plan_sha256": recipe["generation_plan_sha256"],
                "omitted": "P2 V3 retraining was deferred before any downstream test scoring."}
        write_json(stage / "evaluation-plan.json", plan)
        sha = sha256(stage / "evaluation-plan.json")
        (stage / "evaluation-plan.sha256").write_text(sha + "\n")
        staged_zip = tmp / target.name
        with ZipFile(staged_zip, "w", compression=ZIP_STORED) as out:
            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    out.write(path, path.relative_to(stage))
        archive_sha = sha256(staged_zip)
        staged_zip.rename(target)
        shutil.copyfile(stage / "evaluation-plan.json", output / "evaluation-plan.json")
        (output / "evaluation-plan.sha256").write_text(sha + "\n")
        target.with_suffix(".zip.sha256").write_text(f"{archive_sha}  {target.name}\n")
        print("Approved-plan candidate SHA-256:", sha, flush=True)
        print("Private input:", target, "| ZIP SHA-256:", archive_sha, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "source", "phase4-audit", "output"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    args = parser.parse_args()
    build(args.data, args.source, args.phase4_audit, args.output)
