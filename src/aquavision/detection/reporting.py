"""Courbes, panneaux de validation et exports du run YOLO officiel."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image, ImageDraw

from aquavision.data.archives import sha256 as file_sha256
from aquavision.data.preparation import write_json
from .checkpoints import MAP_KEY, best_epoch, epoch_checkpoint, make_snapshot, read_json


def plot_history(run, history):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(12, 8), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2).ravel()
    epochs = [row["epoch"] for row in history]
    panels = [
        ("Pertes train", [(f"train/{label}_loss", label) for label in ("box", "cls", "dfl")]),
        ("Pertes validation", [(f"val/{label}_loss", label) for label in ("box", "cls", "dfl")]),
        ("Précision moyenne", [("metrics/mAP50(B)", "mAP50"), (MAP_KEY, "mAP50–95")]),
        ("Détection en validation", [("metrics/precision(B)", "Précision"), ("metrics/recall(B)", "Rappel")]),
    ]
    for axis, (title, metrics) in zip(axes, panels):
        for key, label in metrics:
            if key in history[0]["metrics"]:
                axis.plot(epochs, [row["metrics"][key] for row in history], marker=".", label=label)
        axis.set(title=title, xlabel="Époque")
        axis.grid(alpha=0.25)
        if axis.lines:
            axis.legend()
    with TemporaryDirectory(dir=run) as staging:
        target = Path(staging) / "curves.png"
        figure.savefig(target, dpi=130)
        target.replace(run / target.name)


def render_validation(run, validation_paths, config):
    from ultralytics import YOLO

    examples = read_json(run / "validation-examples.json")
    paths = {Path(filename).name: filename for filename in validation_paths}
    sources = [paths[Path(example["path"]).name] for example in examples]
    policy = config["evaluation_future"]
    best = YOLO(run / "weights/best.pt")
    results = best.predict(source=sources, device="cpu", imgsz=config["training"]["imgsz"],
                           rect=False, conf=policy["operating_confidence"], iou=policy["nms_iou"],
                           max_det=policy["export_max_det"], verbose=False)
    folder = run / "validation-predictions"
    folder.mkdir(exist_ok=True)
    visual_checks = []
    for example, path, result in zip(examples, sources, results, strict=True):
        with Image.open(path) as image:
            truth = image.convert("RGB")
        predicted = Image.fromarray(result.plot(pil=False)[..., ::-1])
        w, h = truth.size
        draw = ImageDraw.Draw(truth)
        for box in example["boxes"]:
            x, y, bw, bh = box["xywh"]
            rectangle = ((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h)
            draw.rectangle(rectangle, outline="#ffdf4a", width=2)
            draw.text((rectangle[0], max(0, rectangle[1] - 13)), box["class"], fill="#ffdf4a", stroke_width=1)
        panel = Image.new("RGB", (2 * w, h + 32), "white")
        panel.paste(truth, (0, 32))
        panel.paste(predicted, (w, 32))
        header = ImageDraw.Draw(panel)
        header.text((4, 4), "Annotations | " + example["id"], fill="black")
        header.text((w + 4, 4), f"best.pt | confiance >= {policy['operating_confidence']:.2f}", fill="black")
        file = f"{Path(path).stem}.jpg"
        panel.save(folder / file, quality=92)
        visual_checks.append({"id": example["id"], "group": example["group"], "file": file,
                              "annotations": len(example["boxes"]), "predictions": len(result.boxes)})
    write_json(run / "validation-visuals.json", visual_checks)


def archive_destination(exports, run, epoch):
    return exports / f"{run.name}-epoque-{epoch:03d}.zip"


def publish_official_milestone(run, provenance, history, exports, status):
    """Publie un ZIP vérifié depuis une frontière d’époque cohérente."""
    best, last = best_epoch(history), history[-1]
    aliases = {
        name: {"epoch": row["epoch"], "path": epoch_checkpoint(run, row["epoch"]).relative_to(run).as_posix(),
               "sha256": row["checkpoint_sha256"]}
        for name, row in (("last.pt", last), ("best.pt", best))
    }
    summary = {
        "scope": provenance["scope"], "condition": provenance["condition"], "seed": provenance["seed"],
        "status": status, "completed_epochs": last["epoch"], "target_epochs": provenance["epochs"],
        "best_epoch": best["epoch"], "best_validation_map50_95": best["metrics"][MAP_KEY],
        "best_validation_metrics": best["metrics"],
        "measured_seconds_train_and_validation": round(sum(row["seconds"] for row in history), 3),
        "measured_seconds_validation": round(sum(row["validation_seconds"] for row in history), 3),
        "peak_allocated_bytes": max((row["gpu_peak_allocated_bytes"] or 0) for row in history),
        "peak_reserved_bytes": max((row["gpu_peak_reserved_bytes"] or 0) for row in history),
        "amp_skipped_total": last.get("amp_skipped_total"), "amp_scale": last.get("amp_scale"),
        "verified_checkpoints_sha256": {name: info["sha256"] for name, info in aliases.items()},
    }
    write_json(run / "summary.json", summary)
    write_json(run / "checkpoint-aliases.json", aliases)
    plot_history(run, history)
    destination = archive_destination(exports, run, last["epoch"])
    sidecar = destination.with_suffix(".zip.sha256")
    if destination.exists():
        digest = file_sha256(destination)
        if sidecar.is_file() and sidecar.read_text(encoding="utf-8").split()[0] != digest:
            raise ValueError(f"Le ZIP existant a changé : {destination}")
        with ZipFile(destination) as saved:
            if (saved.read("summary.json") != (run / "summary.json").read_bytes()
                    or saved.read("provenance.json") != (run / "provenance.json").read_bytes()
                    or saved.read("checkpoint-aliases.json") != (run / "checkpoint-aliases.json").read_bytes()):
                raise ValueError(f"Un autre export utilise déjà ce nom : {destination}")
    else:
        digest = make_snapshot(run, destination, boundary_epoch=last["epoch"])
    with TemporaryDirectory(dir=exports) as staging:
        target = Path(staging) / sidecar.name
        target.write_text(f"{digest}  {destination.name}\n", encoding="utf-8")
        target.replace(sidecar)
    print(f"ZIP vérifié : {destination} | SHA-256 {digest}", flush=True)
    return summary
