"""Execute the approved TrashCan test plan and export paired, resumable results."""
import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import gzip
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile, ZIP_STORED

import numpy as np
import torch
from PIL import Image, ImageDraw
from ultralytics import __version__ as ultralytics_version
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.metrics import box_iou

from aquavision.data.archives import sha256
from aquavision.data.images import safe_path
from aquavision.data.preparation import write_json
from aquavision.detection.comparison import ComparisonValidator, ap_inputs, map_at_weights, operating_scores
from aquavision.detection.series import publish_progress, series_lock
from aquavision.detection.dataset import validate_pair
from aquavision.generation.trashcan import label_boxes
from prepare_trashcan_final import design, DOMAINS, P2


def confirm_plan(root, approved, verify_files):
    marker = root / "evaluation-plan.json"
    plan = json.loads(marker.read_text())
    identity = sha256(marker)
    if (root / "evaluation-plan.sha256").read_text().strip() != identity:
        raise ValueError("The plan SHA-256 sidecar differs from the plan bytes.")
    if approved is not None and approved != identity:
        raise ValueError(f"Approved SHA does not match the plan: {identity}")
    if (plan["runs"], plan["contrasts"]) != design([42, 43, 44]) or plan["seeds"] != [42, 43, 44]:
        raise ValueError("Invalid run matrix or contrasts.")
    if len(plan["classes"]) != 14 or len(set(plan["classes"])) != 14 or set(plan["domains"]) != set(DOMAINS):
        raise ValueError("Unexpected classes or domains.")
    if set(plan["weights"]) != {r["checkpoint"] for r in plan["runs"]}:
        raise ValueError("Wrong checkpoint inventory.")
    fields = ("id", "partition", "group", "width", "height", "objects", "label_sha256")
    reference = [tuple(row[k] for k in fields) for row in plan["domains"]["original"]]
    if len(reference) != 1082 or len({r[0] for r in reference}) != 1082 or {r[1] for r in reference} != {"test"}:
        raise ValueError("Test identifiers are not unique and complete.")
    for domain, rows in plan["domains"].items():
        if [tuple(row[k] for k in fields) for row in rows] != reference:
            raise ValueError(f"Unpaired test manifest for {domain}.")
        if verify_files:
            for row in rows:
                image = safe_path(root, row["path"]).read_bytes()
                label = safe_path(root, row["label"]).read_bytes()
                validate_pair(row, image, label, row["sha256"], row["label_sha256"],
                              "JPEG" if domain == "original" else "PNG", 14)
    if verify_files:
        for weight in plan["weights"].values():
            if sha256(safe_path(root, weight["file"])) != weight["sha256"]:
                raise ValueError(f"Checkpoint integrity failure: {weight['file']}")
    return plan, identity


@contextmanager
def transport(source, working):
    if source.is_dir():
        plans = list(source.rglob("evaluation-plan.json"))
        if len(plans) == 1:
            yield plans[0].parent
            return
        matches = list(source.rglob("aquavision-trashcan-final-input.zip"))
        if plans or len(matches) != 1:
            raise ValueError("Select the directory containing exactly one final input.")
        source = matches[0]
    staging = working / "private-test"
    with ZipFile(source) as archive:
        plan_name = "evaluation-plan.json"
        plan = json.loads(archive.read(plan_name))
        allowed = {plan_name, "evaluation-plan.sha256", *(w["file"] for w in plan["weights"].values())}
        allowed.update(row[k] for rows in plan["domains"].values() for row in rows for k in ("path", "label"))
        if len(archive.namelist()) != len(allowed) or set(archive.namelist()) != allowed:
            raise ValueError("Unexpected archive members.")
        if not staging.exists():
            required = sum(info.file_size for info in archive.infolist())
            if shutil.disk_usage(working).free < required + 1024**3:
                raise OSError("Insufficient Kaggle working storage.")
            with TemporaryDirectory(dir=working) as folder:
                prepared = Path(folder) / "test"
                for name in allowed:
                    target = safe_path(prepared, name)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(name) as src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                prepared.rename(staging)
        if (staging / plan_name).read_bytes() != archive.read(plan_name):
            raise ValueError("Working directory already contains another test plan.")
    yield staging


def operational_matches(target, predicted, ious, min_iou):
    candidates = [(int(a), int(b)) for a, b in np.argwhere(ious >= min_iou)]
    candidates.sort(key=lambda pair: (target[pair[0]] != predicted[pair[1]], -ious[pair]))
    gt_used, pred_used, matches = set(), set(), []
    for a, b in candidates:
        if a not in gt_used and b not in pred_used:
            matches.append((a, b))
            gt_used.add(a)
            pred_used.add(b)
    return matches


class FinalValidator(ComparisonValidator):
    def __init__(self, *, root, **kwargs):
        super().__init__(**kwargs)
        self.root = root
        self.cases = {}
        self.small = Counter()

    def update_metrics(self, preds, batch):
        cap = self.policy["coco_max_det"]
        # Cap AP at 100 after NMS. Keep the full export budget for fixed-threshold counts.
        capped = [{k: v[:cap] for k, v in pred.items()} for pred in preds]
        DetectionValidator.update_metrics(self, capped, batch)
        native_tp = self.metrics.stats["tp"][-len(preds):]
        for idx, (full, ap_pred, tp) in enumerate(zip(preds, capped, native_tp, strict=True)):
            target = self._prepare_batch(idx, batch)
            row = self.rows[Path(target["im_file"]).name]
            image_id = row["id"]
            if image_id in self.observed or tuple(target["ori_shape"]) != (row["height"], row["width"]):
                raise ValueError("Repeated image or altered source geometry.")
            self.observed.add(image_id)
            gt = target["cls"].cpu().numpy().astype(int)
            targets = label_boxes(safe_path(self.root, row["label"]).read_bytes(), row, self.nc)
            if len(gt) != row["objects"] or list(gt) != [tag for tag, _ in targets]:
                raise ValueError("Ground truth differs from frozen labels.")
            self.records.append((row["group"], gt.tolist(), ap_pred["cls"].cpu().int().tolist(),
                                 ap_pred["conf"].cpu().tolist(), np.asarray(tp).tolist()))
            keep = full["conf"] >= self.policy["operating_confidence"]
            pred = {k: v[keep] for k, v in full.items()}
            classes = pred["cls"].cpu().numpy().astype(int)
            overlaps = box_iou(target["bboxes"], pred["bboxes"]).cpu().numpy()
            matches = operational_matches(gt, classes, overlaps, self.policy["matching_iou"])
            correct = {a for a, b in matches if gt[a] == classes[b]}
            by_prediction = {b: a for a, b in matches}
            used = {b for _, b in matches}
            used_gt = {a for a, _ in matches}
            for a, b in matches:
                self.matrix[gt[a], classes[b]] += 1
            for a in set(range(len(gt))) - used_gt:
                self.matrix[gt[a], self.nc] += 1
            for b in set(range(len(classes))) - used:
                self.matrix[self.nc, classes[b]] += 1
            is_small = {i for i, (_, xywh) in enumerate(targets)
                        if xywh[2] * row["width"] * xywh[3] * row["height"] < self.policy["small_box_area_native_px"]}
            self.small.update(target=len(is_small), tp=len(is_small & correct))
            native = self.scale_preds(pred, target)["bboxes"].cpu().tolist() if len(classes) else []
            self.cases[image_id] = {
                "tp": len(correct), "fn": len(gt) - len(correct), "fp": len(classes) - len(correct),
                "small_fn": len(is_small - correct), "misclassified": len(matches) - len(correct),
                "boxes": [{"class": int(c), "score": float(s), "xyxy": box,
                           "match": ("unmatched" if pos not in by_prediction else
                                     "correct" if by_prediction[pos] in correct else "wrong class")}
                          for pos, (c, s, box) in enumerate(zip(classes, pred["conf"].cpu().tolist(), native, strict=True))],
            }


def run_key(run):
    return f"{run['protocol']}-{run['domain']}-s{run['seed']}"


def evaluate(root, plan, run, work, device):
    rows = plan["domains"][run["domain"]]
    source_list = work / "test.txt"
    source_list.write_text("".join(str(safe_path(root, row["path"])) + "\n" for row in rows))
    dataset = work / "test.yaml"
    write_json(dataset, {"train": str(source_list), "val": str(source_list), "names": plan["classes"]})
    policy = plan["evaluation"]
    abs_rows = [{**r, "path": str(safe_path(root, r["path"]))} for r in rows]
    validator = FinalValidator(root=root, rows=abs_rows, policy=policy, save_dir=work / "validator",
                               args={"data": str(dataset), "imgsz": plan["runtime"]["imgsz"],
                                     "batch": plan["runtime"]["batch"], "device": device, "half": False,
                                     "conf": policy["ap_min_confidence"], "iou": policy["nms_iou"],
                                     "max_det": policy["export_max_det"], "rect": False,
                                     "plots": False, "workers": 2, "verbose": False})
    weight = safe_path(root, plan["weights"][run["checkpoint"]]["file"])
    score = validator(model=str(weight))
    if validator.observed != {row["id"] for row in rows}:
        raise ValueError("The evaluated images differ from the final plan.")
    operating = operating_scores(validator.matrix)
    order = {int(cls): idx for idx, cls in enumerate(validator.metrics.box.ap_class_index)}
    truth = validator.matrix[:-1].sum(axis=1).tolist()
    categories = []
    for idx, name in enumerate(plan["classes"]):
        category = dict(operating["by_class"][idx], name=name, support=truth[idx])
        category["f1"] = 2 * category["tp"] / max(1, 2 * category["tp"] + category["fp"] + category["fn"])
        category["ap50"] = float(validator.metrics.box.ap50[order[idx]]) if idx in order else None
        category["ap50_95"] = float(validator.metrics.box.ap[order[idx]]) if idx in order else None
        categories.append(category)
    return {"key": run_key(run), "run": run, "checkpoint_sha256": plan["weights"][run["checkpoint"]]["sha256"],
            "mAP50": float(score["metrics/mAP50(B)"]), "mAP50_95": float(score["metrics/mAP50-95(B)"]),
            "precision": operating["precision_micro"], "recall": operating["recall_micro"],
            "f1": 2 * operating["tp"] / max(1, 2 * operating["tp"] + operating["fp"] + operating["fn"]),
            **{k: operating[k] for k in ("tp", "fp", "fn")}, "confusion": validator.matrix.tolist(),
            "small_total": validator.small["target"], "small_tp": validator.small["tp"],
            "small_recall": validator.small["tp"] / max(1, validator.small["target"]),
            "classes": categories, "cases": validator.cases, "records": validator.records}


def csv_report(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def load_eval(path, sha, run, plan):
    sidecar = path.with_suffix(".sha256")
    if not sidecar.is_file() or sidecar.read_text().strip() != sha256(path):
        raise ValueError(f"Corrupted or missing evaluation receipt: {path.name}")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        data = json.load(stream)
    if (data["plan_sha256"], data["run"], data["checkpoint_sha256"]) != (sha, run, plan["weights"][run["checkpoint"]]["sha256"]):
        raise ValueError("The saved result does not belong to this plan and checkpoint.")
    return data


def bootstrap(plan, data):
    groups = sorted({r["group"] for r in plan["domains"]["original"]})
    n = len(groups)
    category_count = len(plan["classes"])
    rng = np.random.default_rng(plan["evaluation"]["bootstrap_seed"])
    draws = plan["evaluation"]["bootstrap_draws"]
    weights = [np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(draws)]
    samples = {}
    reference = None
    for record in data:
        pred = [(group, np.asarray(gt, dtype=int), np.asarray(cls, dtype=int), np.asarray(conf),
                 np.asarray(hit, dtype=bool).reshape(-1, 10)) for group, gt, cls, conf, hit in record["records"]]
        inp = ap_inputs(pred, groups, category_count)
        if reference is None:
            reference = inp[0]
        if not np.array_equal(reference, inp[0]):
            raise ValueError("Bootstrap sequences do not contain the same labels across runs.")
        reconstructed = map_at_weights(inp, np.ones(n, dtype=int))
        if reconstructed is None or not np.isclose(reconstructed, record["mAP50_95"], atol=1e-7, rtol=0):
            raise ValueError(f"Native and reconstructed AP differ for {record['key']}.")
        samples[record["key"]] = [map_at_weights(inp, weight) for weight in weights]
        print(f"Bootstrap {record['key']} ({draws} draws)", flush=True)
    return samples, {"groups": n, "draws": draws, "seed": plan["evaluation"]["bootstrap_seed"],
                     "draws_without_class": dict(zip(plan["classes"], np.sum(
                         np.stack([reference @ weight == 0 for weight in weights]), axis=0).tolist(), strict=True))}


def panels(root, plan, data, out):
    methods = ["P1-original", "P1-classic", "P1-V1", "P1-V2", "P1-V3", "P2-classic", "P2-V1", "P2-V2"]
    items = {d["key"]: d for d in data}
    reference = items["P1-V1-s42"]["cases"]
    ids = [(x, "Prespecified") for x in plan["visual"]["representatives"]]
    seen = {x for x, _ in ids}
    for field, title in zip(("tp", "fn", "fp", "small_fn"), plan["visual"]["rules"], strict=True):
        candidates = sorted(reference, key=lambda image: (-reference[image][field], image))
        candidate = next((x for x in candidates if x not in seen and reference[x][field] > 0), None)
        if candidate:
            ids.append((candidate, title))
            seen.add(candidate)
    index = {d: {row["id"]: row for row in rows} for d, rows in plan["domains"].items()}
    out.mkdir(exist_ok=True)
    for number, (image_id, reason) in enumerate(ids, 1):
        row = index["original"][image_id]
        w, h = row["width"], row["height"]
        canvas = Image.new("RGB", (4 * w, 2 * (h + 26)), "white")
        for i, method in enumerate(methods):
            domain = method.split("-", 1)[1]
            row = index[domain][image_id]
            with Image.open(safe_path(root, row["path"])) as source:
                image = source.convert("RGB")
            draw = ImageDraw.Draw(image)
            targets = label_boxes(safe_path(root, row["label"]).read_bytes(), row, len(plan["classes"]))
            for tag, (x, y, bw, bh) in targets:
                box = ((x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h)
                draw.rectangle(box, outline="#57eeff", width=2)
                draw.text((box[0], box[1]), "GT " + plan["classes"][tag], fill="#57eeff", stroke_width=1)
            for pred in items[f"{method}-s42"]["cases"][image_id]["boxes"]:
                box = pred["xyxy"]
                state = pred.get("match", "prediction")
                color = {"correct":"#b9f263", "wrong class":"#ffad55", "unmatched":"#ff7999"}.get(state, "#ffd166")
                draw.rectangle(box, outline=color, width=2)
                draw.text((box[0], max(0, box[1]-12)), f"{plan['classes'][pred['class']]} {pred['score']:.2f} | {state}",
                          fill=color, stroke_width=1)
            x, y = i % 4 * w, i // 4 * (h+26)
            canvas.paste(image, (x, y+26))
            ImageDraw.Draw(canvas).text((x+4, y+6), f"{method} | seed 42 | {reason}", fill="#092540")
        canvas.save(out / f"case-{number:02d}.jpg", quality=92)
    write_json(out / "selection.json", [{"id": i, "reason": r} for i, r in ids])


def summarize(root, plan, data, out, identity):
    fields = ("mAP50", "mAP50_95", "precision", "recall", "f1", "tp", "fp", "fn", "small_recall", "small_total")
    scores = [{"model": f"{d['run']['protocol']}-{d['run']['domain']}", "seed": d["run"]["seed"],
               **{k: d[k] for k in fields}} for d in data]
    csv_report(out / "runs.csv", scores)
    csv_report(out / "per-class.csv", [{"run": d["key"], **c} for d in data for c in d["classes"]])
    write_json(out / "confusion.json", {d["key"]: d["confusion"] for d in data})
    samples, sampling = bootstrap(plan, data)
    models = {}
    for model in dict.fromkeys(r["model"] for r in scores):
        group = [r for r in scores if r["model"] == model]
        pool = np.mean([samples[f"{model}-s{seed}"] for seed in plan["seeds"]], axis=0)
        models[model] = (group, pool)
    contrasts = []
    for a, b in plan["contrasts"]:
        first, b1 = models[a]
        second, b2 = models[b]
        paired = [x["mAP50_95"] - y["mAP50_95"] for x, y in zip(first, second, strict=True)]
        low, high = np.quantile(b1-b2, [0.025, 0.975])
        contrasts.append({"first": a, "second": b, "delta_map50_95": float(np.mean(paired)),
                          "sd_seed_delta": float(np.std(paired, ddof=1)), "ci95_low": float(low), "ci95_high": float(high)})
    overview = []
    for model, (group, pool) in models.items():
        lo, hi = np.quantile(pool, [0.025, 0.975])
        overview.append({"model": model, **{f"{metric}_{stat}": float(function([item[metric] for item in group]))
                         for metric in fields for stat, function in (("mean", np.mean), ("sd", lambda a: np.std(a, ddof=1)))},
                         "ci95_low": float(lo), "ci95_high": float(hi)})
    csv_report(out / "benchmark.csv", overview)
    csv_report(out / "contrasts.csv", contrasts)
    panels(root, plan, data, out / "visuals-private")
    write_json(out / "summary.json", {"plan_sha256": identity, "evaluations": len(data), "bootstrap": sampling,
                                     "class_objects": {c["name"]: c["support"] for c in data[0]["classes"]},
                                     "benchmark": overview, "contrasts": contrasts, "units": "fractions"})


def export_zip(destination, directory, paths):
    with TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / destination.name
        with ZipFile(staged, "w", compression=ZIP_STORED) as out:
            for path in sorted(paths):
                if path.is_file():
                    out.write(path, path.relative_to(directory))
        staged.replace(destination)


def execute(root, plan, identity, output, device, resume_zip=None):
    runs = output / "runs"
    runs.mkdir(exist_ok=True)
    authorized = {run_key(r) for r in plan["runs"]}
    if resume_zip:
        with ZipFile(resume_zip) as archive:
            allowed = {f"runs/{key}{suffix}" for key in authorized for suffix in (".json.gz", ".json.sha256")}
            names = archive.namelist()
            if len(set(names)) != len(names) or not set(names) <= allowed:
                raise ValueError("Unexpected resume archive contents.")
            for name in names:
                path = safe_path(output, name)
                content = archive.read(name)
                if path.exists() and path.read_bytes() != content:
                    raise ValueError(f"Conflicting resume artifact: {name}")
                if not path.exists():
                    path.write_bytes(content)
    start = monotonic()
    complete = []
    new = 0
    for run in plan["runs"]:
        key = run_key(run)
        path = runs / f"{key}.json.gz"
        if path.exists():
            data = load_eval(path, identity, run, plan)
        else:
            print(f"Evaluating {key} ({len(complete)+1}/{len(plan['runs'])})", flush=True)
            t0 = monotonic()
            with TemporaryDirectory(dir=output) as directory:
                stage = Path(directory)
                data = {**evaluate(root, plan, run, stage, device), "plan_sha256": identity}
                data["inference_wall_seconds"] = monotonic() - t0
                staged = stage / path.name
                with gzip.open(staged, "wt", encoding="utf-8", compresslevel=3) as stream:
                    json.dump(data, stream, separators=(",", ":"), allow_nan=False)
                staged.replace(path)
            path.with_suffix(".sha256").write_text(sha256(path) + "\n")
            new += 1
            export_zip(output / "trashcan-resume.zip", output, list(runs.iterdir()))
        complete.append(data)
        pending = len(plan["runs"]) - len(complete)
        publish_progress(output / "progress.json", {"status": "inference", "completed": len(complete),
                         "total": len(plan["runs"]), "latest": key, "percent": 100*len(complete)/len(plan["runs"]),
                         "eta_seconds": round((monotonic()-start) / new * pending) if new else None})
    publish_progress(output / "progress.json", {"status": "bootstrap", "completed": len(complete), "total": len(complete)})
    stats_start = monotonic()
    summarize(root, plan, complete, output, identity)
    write_json(output / "evaluation-runtime.json", {
        "plan_sha256": identity, "device": device, "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if device=="0" else None, "ultralytics": ultralytics_version,
        "inference_wall_seconds": {record["key"]: record.get("inference_wall_seconds") for record in complete},
        "paired_statistics_wall_seconds": monotonic() - stats_start,
    })
    for name in ("evaluation-plan.json", "evaluation-plan.sha256"):
        shutil.copyfile(root / name, output / name)
    files = [p for p in output.rglob("*") if p.is_file() and (
             p.parent.name == "visuals-private" or p.name in ("runs.csv", "per-class.csv", "benchmark.csv", "contrasts.csv",
                                                              "summary.json", "confusion.json", "evaluation-plan.json",
                                                              "evaluation-plan.sha256", "evaluation-runtime.json"))]
    export_zip(output / "trashcan-final-results-private.zip", output, files)
    (output / "trashcan-final-results-private.zip.sha256").write_text(
        sha256(output / "trashcan-final-results-private.zip")+"  trashcan-final-results-private.zip\n")
    publish_progress(output / "progress.json", {"status": "complete", "completed": len(complete), "total": len(complete)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "evaluate"))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--approve-sha")
    parser.add_argument("--resume-zip", type=Path)
    parser.add_argument("--device", choices=("0", "cpu"), default="0")
    args = parser.parse_args()
    if args.stage == "evaluate" and not args.approve_sha:
        parser.error("Explicit plan SHA approval is required before inference.")
    args.output.mkdir(parents=True, exist_ok=True)
    with series_lock(args.output), transport(args.input, args.output) as root:
        plan, identity = confirm_plan(root, args.approve_sha, verify_files=True)
        if ultralytics_version != plan["runtime"]["ultralytics"]:
            raise ValueError("Install the frozen Ultralytics version.")
        if args.device == "0" and not torch.cuda.is_available():
            raise ValueError("Enable the Kaggle GPU.")
        print(f"Plan SHA-256: {identity} | {len(plan['runs'])} runs | 1,082 paired images | 12 checkpoints", flush=True)
        if args.stage == "evaluate":
            execute(root, plan, identity, args.output, args.device, args.resume_zip)


if __name__ == "__main__":
    main()
