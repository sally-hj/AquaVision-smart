"""Recompute the approved test metrics from archived predictions, without inference."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from ultralytics.utils.metrics import ap_per_class

from aquavision.data.archives import sha256
from aquavision.detection.comparison import operating_scores
from aquavision.generation.trashcan import label_boxes
from evaluate_trashcan_final import bootstrap, run_key
from prepare_trashcan_final import design

ROOT = Path(__file__).resolve().parents[1]
MAP = "metrics/mAP50-95(B)"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(archive, name):
    return json.loads(archive.read(name))


def compare(actual, expected, label):
    if isinstance(actual, dict):
        require(actual.keys() == expected.keys(), f"Different fields in {label}")
        for key, value in actual.items():
            compare(value, expected[key], f"{label}.{key}")
    elif isinstance(actual, (tuple, list)):
        require(len(actual) == len(expected), f"Different counts in {label}")
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            compare(a, b, f"{label}[{i}]")
    elif isinstance(actual, float):
        require(np.isclose(actual, float(expected), rtol=0, atol=1e-10), f"{label}: {actual} != {expected}")
    else:
        require(actual == expected, f"{label}: {actual} != {expected}")


def audit_input(plan, package, official, plan_bytes, original):
    recipe = json.loads((ROOT / "configs/phase_05.json").read_text())
    pins = json.loads((ROOT / "configs/phase_05_official.json").read_text())
    require(plan["evaluation"] == recipe["evaluation_future"], "Threshold mismatch with frozen recipe")
    require(plan["runtime"] == {"imgsz": 640, "batch": 16, "half": False, "rect": False,
                                "ultralytics": recipe["ultralytics"]}, "Runtime mismatch")
    require(plan["frozen_sha256"] == pins["frozen_manifest_sha256"]
            and plan["phase4_plan_sha256"] == recipe["generation_plan_sha256"], "Frozen archive identity mismatch")
    fields = ("id", "partition", "group", "width", "height", "objects", "label_sha256")
    labels = {}
    checks = {}
    with ZipFile(package) as z:
        require(z.read("evaluation-plan.json") == plan_bytes, "Different plan in local input")
        for domain, rows in plan["domains"].items():
            require([tuple(row[k] for k in fields) for row in rows] ==
                    [tuple(row[k] for k in fields) for row in original], f"Unpaired manifest: {domain}")
            for row in rows:
                raw = z.read(row["path"])
                raw_label = z.read(row["label"])
                require(digest(raw) == row["sha256"] and digest(raw_label) == row["label_sha256"],
                        f"Restored frame or annotation checksum mismatch: {row['id']}")
                with Image.open(BytesIO(raw)) as image:
                    require(image.size == (row["width"], row["height"]), f"Geometry mismatch: {row['id']}")
                    image.verify()
                if domain == "original":
                    labels[row["id"]] = label_boxes(raw_label, row, len(plan["classes"]))
                    require(len(labels[row["id"]]) == row["objects"], f"Label count mismatch: {row['id']}")
        reference = json.loads((ROOT / "report/tables/verified_results.json").read_text())
        for key, item in plan["weights"].items():
            condition, seed = key.split("-s")
            run = next(r for r in reference["yolo"][condition] if r["seed"] == int(seed))
            compare([item["sha256"], item["archive_sha256"], item["epoch"], item["validation_map"], item["commit"]],
                    [run["sha256"]["best.pt"], run["zip_sha256"], run["best_epoch"], run["best"][MAP], run["commit"]], key)
            require(digest(z.read(item["file"])) == item["sha256"], f"Wrong checkpoint bytes in package: {key}")
            existing = list(official.rglob(f"official-{condition}-s{seed}-01-epoque-050.zip"))
            require(len(existing) == 1, f"Expected one official ZIP for {key}")
            require(sha256(existing[0]) == item["archive_sha256"], f"Official ZIP SHA mismatch: {key}")
            with ZipFile(existing[0]) as source:
                member = f"epochs/{item['epoch']:03d}/checkpoint.pt"
                require(digest(source.read(member)) == item["sha256"], f"Official best checkpoint differs: {key}")
            checks[key] = item["sha256"]
    return labels, checks


def recheck_operating(cases, images, labels, policy, nc):
    matrix = np.zeros((nc + 1, nc + 1), dtype=int)
    small_total = small_tp = 0
    differences = []
    for image_id, case in cases.items():
        row = images[image_id]
        w, h = row["width"], row["height"]
        targets, truth, small = [], [], set()
        for i, (category, (x, y, bw, bh)) in enumerate(labels[image_id]):
            truth.append(category)
            targets.append(((x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h))
            if bw*w*bh*h < policy["small_box_area_native_px"]:
                small.add(i)
        detections = case["boxes"]
        predicted = [p["class"] for p in detections]
        require(all(policy["operating_confidence"] <= p["score"] <= 1 and 0 <= p["class"] < nc
                    and min(p["xyxy"]) >= 0 and p["xyxy"][2] <= w and p["xyxy"][3] <= h for p in detections),
                "Invalid confidence, class or coordinates in operating prediction")
        a = np.asarray(targets, dtype=float).reshape(-1, 4)
        b = np.asarray([p["xyxy"] for p in detections], dtype=float).reshape(-1, 4)
        inter = np.maximum(0, np.minimum(a[:,None,2:], b[None,:,2:]) -
                           np.maximum(a[:,None,:2], b[None,:,:2])).prod(axis=-1)
        union = ((a[:,2:]-a[:,:2]).prod(axis=1)[:,None] +
                 (b[:,2:]-b[:,:2]).prod(axis=1)[None,:] - inter)
        overlaps = np.divide(inter, union, where=union>0, out=np.zeros_like(inter))
        candidates = sorted(np.argwhere(overlaps >= policy["matching_iou"]).tolist(),
                            key=lambda pair: (truth[pair[0]] != predicted[pair[1]], -overlaps[tuple(pair)]))
        ground, used, correctly_detected = set(), set(), set()
        states = ["unmatched"] * len(detections)
        for gt, pred in candidates:
            if gt in ground or pred in used:
                continue
            ground.add(gt)
            used.add(pred)
            matrix[truth[gt], predicted[pred]] += 1
            same = truth[gt] == predicted[pred]
            if same:
                correctly_detected.add(gt)
            states[pred] = "correct" if same else "wrong class"
        for gt in set(range(len(truth))) - ground:
            matrix[truth[gt], nc] += 1
        for pred in set(range(len(predicted))) - used:
            matrix[nc, predicted[pred]] += 1
        tp = len(correctly_detected)
        native = [tp, len(predicted)-tp, len(truth)-tp, len(small-correctly_detected), len(ground)-tp]
        archived = [case[k] for k in ("tp","fp","fn","small_fn","misclassified")]
        archived_states = [d["match"] for d in detections]
        if native != archived or states != archived_states:
            differences.append({"id":image_id, "native_counts":native, "archived_counts":archived,
                                "native_states":states, "archived_states":archived_states,
                                "clipped_edge":any(x1==0 or y1==0 or x2==w or y2==h
                                                   for x1,y1,x2,y2 in b)})
        small_total += len(small)
        small_tp += len(small & correctly_detected)
    return matrix, small_tp, small_total, differences


def recheck_run(record, labels, images, plan):
    boxes, truths, confidence, predicted = [], [], [], []
    require(set(record["cases"]) == set(images) and len(record["records"]) == len(images), "Different evaluated IDs")
    for image_id, (group, gt, pred, conf, tp) in zip(record["cases"], record["records"], strict=True):
        compare([group, gt], [images[image_id]["group"], [cls for cls, _ in labels[image_id]]], image_id)
        require(len(pred) == len(conf) == len(tp) <= plan["evaluation"]["coco_max_det"]
                and all(0 <= c < len(plan["classes"]) for c in pred)
                and all(0.00099999 <= score <= 1 for score in conf), "Invalid ranked AP predictions")
        boxes.extend(tp)
        confidence.extend(conf)
        predicted.extend(pred)
        truths.extend(gt)
    result = ap_per_class(np.asarray(boxes, dtype=bool), np.asarray(confidence, dtype=np.float32),
                          np.asarray(predicted), np.asarray(truths))
    aps, order = result[5:7]
    compare([float(aps[:, 0].mean()), float(aps.mean())], [record["mAP50"], record["mAP50_95"]], record["key"])
    nc = len(plan["classes"])
    native, native_small_tp, small_count, differences = recheck_operating(
        record["cases"], images, labels, plan["evaluation"], nc)
    matrix = np.asarray(record["confusion"],dtype=int)
    compare(matrix[:-1].sum(axis=1).tolist(), np.bincount(truths,minlength=nc).tolist(), "Confusion row supports")
    flat = [p for case in record["cases"].values() for p in case["boxes"]]
    compare(matrix[:, :-1].sum(axis=0).tolist(), np.bincount([p["class"] for p in flat],minlength=nc).tolist(),
            "Confusion column detections")
    compare(matrix.diagonal()[:-1].tolist(),
            np.bincount([p["class"] for p in flat if p["match"]=="correct"],minlength=nc).tolist(),
            "Confusion diagonal from archived matches")
    small_tp = small_count - sum(case["small_fn"] for case in record["cases"].values())
    compare([small_tp, small_count, small_tp/small_count],
            [record[k] for k in ("small_tp","small_total","small_recall")], "Archived small-object counts")
    if not differences:
        compare(native.tolist(), matrix.tolist(), "Identical native and archived matrix")
    agg = operating_scores(matrix)
    for field in ("tp","fp","fn"):
        compare(agg[field], record[field], f"{record['key']} {field}")
    compare([agg["precision_micro"], agg["recall_micro"], 2*agg["tp"]/(2*agg["tp"]+agg["fp"]+agg["fn"])],
            [record[k] for k in ("precision", "recall", "f1")], f"{record['key']} operating metrics")
    for cls, row in enumerate(record["classes"]):
        idx = list(order).index(cls)
        expected = dict(agg["by_class"][cls], name=plan["classes"][cls], support=int(matrix[cls].sum()))
        expected["f1"] = 2*expected["tp"]/max(1, 2*expected["tp"]+expected["fp"]+expected["fn"])
        expected.update(ap50=float(aps[idx,0]), ap50_95=float(aps[idx].mean()))
        compare(expected, row, f"{record['key']} {row['name']}")
    return {"differences":differences, "native_tp":int(native.diagonal()[:-1].sum()),
            "archived_tp":agg["tp"], "native_small_tp":native_small_tp, "archived_small_tp":small_tp}


def csv_matches(archive, name, expected):
    actual = list(csv.DictReader(StringIO(archive.read(name).decode())))
    compare(len(actual), len(expected), name)
    for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
        typed = {k: float(a[k]) if isinstance(v, (int,float)) else a[k] for k,v in e.items()}
        require(set(typed) == set(a), f"Unexpected columns in {name}")
        compare(typed, e, f"{name} row {i+1}")


def audit(final, resume, package, official, approved):
    final_sha = sha256(final)
    compare(final.with_suffix(".zip.sha256").read_text().split(), [final_sha, final.name], "Final ZIP sidecar")
    resume_sha = sha256(resume)
    with ZipFile(final) as z, ZipFile(resume) as receipts:
        for item in (z, receipts):
            require(len(set(item.namelist())) == len(item.namelist()) and item.testzip() is None, "ZIP integrity failure")
        plan_bytes = z.read("evaluation-plan.json")
        compare(digest(plan_bytes), approved, "Plan SHA-256")
        compare(z.read("evaluation-plan.sha256").decode().strip(), approved, "Plan sidecar")
        plan = json.loads(plan_bytes)
        runs, contrasts = design([42,43,44])
        compare([plan["runs"], plan["contrasts"], plan["seeds"]], [runs, contrasts, [42,43,44]], "Frozen design")
        images = {r["id"]: r for r in plan["domains"]["original"]}
        require(len(images) == len(plan["domains"]["original"]) == 1082
                and len({r["group"] for r in images.values()}) == 79 and sum(r["objects"] for r in images.values()) == 907
                and {r["partition"] for r in images.values()} == {"test"} and len(set(plan["classes"])) == 14,
                "Held-out inventory differs from frozen counts")
        labels, checkpoints = audit_input(plan, package, official, plan_bytes, plan["domains"]["original"])
        print("Verified input, five paired domains and 12 official checkpoints", flush=True)
        saved = []
        native_crosscheck = {}
        for run in runs:
            key = run_key(run)
            path = f"runs/{key}.json"
            raw = receipts.read(path+".gz")
            compare(digest(raw), receipts.read(path+".sha256").decode().strip(), f"{key} receipt")
            data = json.loads(gzip.decompress(raw))
            compare([data["key"], data["plan_sha256"], data["run"], data["checkpoint_sha256"]],
                    [key, approved, run, checkpoints[run["checkpoint"]]], f"{key} provenance")
            native_crosscheck[key] = recheck_run(data, labels, images, plan)
            saved.append(data)
        compare(len(receipts.namelist()), 48, "Resume member count")
        count = Counter(plan["classes"][cls] for target in labels.values() for cls, _ in target)
        summary = load(z, "summary.json")
        compare(dict(count), summary["class_objects"], "Test class counts")
        compare([summary["evaluations"], summary["plan_sha256"]], [24, approved], "Summary")
        runtime = load(z, "evaluation-runtime.json")
        compare(runtime["plan_sha256"], approved, "Runtime plan")
        compare(runtime["ultralytics"], plan["runtime"]["ultralytics"], "Runtime version")
        compare(runtime["inference_wall_seconds"], {d["key"]:d["inference_wall_seconds"] for d in saved}, "Runtime totals")
        fields = ("mAP50","mAP50_95","precision","recall","f1","tp","fp","fn","small_recall","small_total")
        row_scores = [dict(model=d["key"].rsplit("-s",1)[0], seed=d["run"]["seed"], **{k:d[k] for k in fields}) for d in saved]
        csv_matches(z, "runs.csv", row_scores)
        by_class = [dict(run=d["key"], **c) for d in saved for c in d["classes"]]
        csv_matches(z, "per-class.csv", by_class)
        compare(load(z, "confusion.json"), {r["key"]:r["confusion"] for r in saved}, "Exported matrices")
        selection = load(z, "visuals-private/selection.json")
        preferred = next(r["cases"] for r in saved if r["key"] == "P1-V1-s42")
        chosen = [{"id": key, "reason":"Prespecified"} for key in plan["visual"]["representatives"]]
        for field, reason in zip(("tp","fn","fp","small_fn"), plan["visual"]["rules"], strict=True):
            previous = {r["id"] for r in chosen}
            eligible = [key for key, item in preferred.items() if key not in previous and item[field]>0]
            chosen.append({"id": min(eligible, key=lambda key: (-preferred[key][field], key)), "reason":reason})
        compare(selection, chosen, "Visual selection")
        visual_details = []
        for i, case in enumerate(selection, 1):
            image_id = case["id"]
            with Image.open(BytesIO(z.read(f"visuals-private/case-{i:02d}.jpg"))) as image:
                row = images[image_id]
                compare(image.size, (4*row["width"],2*(row["height"]+26)), f"Panel {i} geometry")
                image.load()
            visual_details.append({**case, "classes":[plan["classes"][c] for c,_ in labels[image_id]],
                                   "runs":{r["key"]:r["cases"][image_id] for r in saved if r["run"]["seed"]==42}})
        print("Verified operating metrics, per-class AP, 24 receipts, and eight panels", flush=True)
        samples, sampling = bootstrap(plan, saved)
        compare(sampling, summary["bootstrap"], "Bootstrap membership")
        groups = {}
        for model in dict.fromkeys(r["model"] for r in row_scores):
            entries = [r for r in row_scores if r["model"] == model]
            pools = np.asarray([samples[f"{model}-s{seed}"] for seed in (42,43,44)])
            groups[model] = (entries, pools.mean(axis=0))
        recalculated = []
        for model, (entries, pool) in groups.items():
            lo, hi = np.quantile(pool, [0.025,0.975])
            agg = {"model":model, "ci95_low":float(lo), "ci95_high":float(hi)}
            for field in fields:
                values = [r[field] for r in entries]
                agg.update({field+"_mean":float(np.mean(values)), field+"_sd":float(np.std(values, ddof=1))})
            recalculated.append(agg)
        paired = []
        for a, b in contrasts:
            x, px = groups[a]
            y, py = groups[b]
            difference = [u["mAP50_95"]-v["mAP50_95"] for u,v in zip(x,y,strict=True)]
            lo, hi = np.quantile(px-py,[.025,.975])
            paired.append({"first":a,"second":b,"delta_map50_95":float(np.mean(difference)),
                           "sd_seed_delta":float(np.std(difference,ddof=1)),"ci95_low":float(lo),"ci95_high":float(hi)})
        interval_errors = []
        for found, original_rows in ((recalculated, summary["benchmark"]), (paired, summary["contrasts"])):
            for a, b in zip(found, original_rows, strict=True):
                for k in ("ci95_low","ci95_high"):
                    interval_errors.append(abs(a[k]-b[k]))
                compare({k:v for k,v in a.items() if not k.startswith("ci95_")},
                        {k:v for k,v in b.items() if not k.startswith("ci95_")}, "Non-bootstrap aggregate")
        max_error = max(interval_errors)
        print(f"Largest bootstrap endpoint difference (fraction): {max_error:.12g}", flush=True)
        require(max_error <= 1e-6, "Bootstrap interval changed beyond 0.0001 percentage point")
        csv_matches(z, "benchmark.csv", summary["benchmark"])
        csv_matches(z, "contrasts.csv", summary["contrasts"])
    return dict(final_sha256=final_sha, resume_sha256=resume_sha, plan_sha256=approved, checkpoints=checkpoints,
                verified_images=len(images), sequences=79, objects=907, small_objects=191, figures=visual_details,
                evaluations=24, class_rows=336, bootstrap=sampling, benchmark=recalculated, contrasts=paired,
                evaluation_runtime=runtime, native_crosscheck=native_crosscheck,
                max_bootstrap_endpoint_error=max_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("final", "resume", "input", "official", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--plan-sha", required=True)
    args = parser.parse_args()
    result = audit(args.final, args.resume, args.input, args.official, args.plan_sha)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(f"Archive and paired recalculation verified: {args.output}")


if __name__ == "__main__":
    main()
