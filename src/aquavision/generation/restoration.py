"""Inférence CycleGAN par tuiles ou à dimensions natives."""

from collections import defaultdict
from time import perf_counter

import numpy as np
import torch

from aquavision.data.cyclegan import display_image


def to_tensor(rgb):
    return torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div_(127.5).sub_(1)


def padded_size(length, tile, stride):
    extra = max(0, length - tile)
    return tile + ((extra + stride - 1) // stride) * stride


def pad_rgb(rgb, height, width):
    dy, dx = height - rgb.shape[0], width - rgb.shape[1]
    top, left = dy // 2, dx // 2
    padded = np.pad(rgb, ((top, dy - top), (left, dx - left), (0, 0)), mode="reflect")
    return padded, top, left


def predict(model, batch, device):
    result = model(batch.to(device)).cpu()
    if result.shape != batch.shape or not torch.isfinite(result).all().item():
        raise ValueError("Le générateur a produit une forme inattendue ou des pixels non finis.")
    return result


@torch.inference_mode()
def restore(rgb, model, strategy, geometry, device):
    height, width = rgb.shape[:2]
    if strategy == "native":
        multiple = geometry["native_multiple"]
        padded, top, left = pad_rgb(rgb, ((height + multiple - 1) // multiple) * multiple,
                                    ((width + multiple - 1) // multiple) * multiple)
        output = predict(model, to_tensor(padded).unsqueeze(0), device)[0]
    elif strategy == "tiles":
        tile = geometry["tile_size"]
        stride = tile - geometry["overlap"]
        h, w = padded_size(height, tile, stride), padded_size(width, tile, stride)
        padded, top, left = pad_rgb(rgb, h, w)
        x = to_tensor(padded)
        positions = [(i, j) for i in range(0, h - tile + 1, stride) for j in range(0, w - tile + 1, stride)]
        window = torch.hann_window(tile, periodic=False, dtype=torch.float32)
        window = torch.outer(window, window).clamp_min_(geometry["window_floor"])
        output, weights = torch.zeros_like(x), torch.zeros((h, w), dtype=torch.float32)
        for start in range(0, len(positions), geometry["tile_batch"]):
            batch_positions = positions[start:start + geometry["tile_batch"]]
            batch = torch.stack([x[:, i:i + tile, j:j + tile] for i, j in batch_positions])
            for patch, (i, j) in zip(predict(model, batch, device), batch_positions):
                output[:, i:i + tile, j:j + tile] += patch * window
                weights[i:i + tile, j:j + tile] += window
        output /= weights
    else:
        raise ValueError(f"Stratégie inconnue : {strategy}")
    return np.asarray(display_image(output[:, top:top + height, left:left + width]))


def measure(operation, device):
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    result = operation()
    if gpu:
        torch.cuda.synchronize(device)
    return result, {
        "seconds_generation": perf_counter() - started,
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if gpu else None,
        "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if gpu else None,
    }


def estimate(rows, measurements):
    """Extrapole par format, ou par partition et format si ce groupe a été observé."""
    counts, timings = defaultdict(int), defaultdict(list)
    for row in rows:
        counts[row["partition"], row["width"], row["height"]] += 1
    for item in measurements:
        timings[item["method"], item["strategy"]].append(item)
    estimates = {}
    fields = ("bytes", "label_bytes", "seconds_generation", "seconds_png")
    for (method, strategy), items in timings.items():
        by_part = {}
        for (partition, width, height), n in counts.items():
            pool = [x for x in items if (x["width"], x["height"]) == (width, height)]
            subset = [x for x in pool if x["partition"] == partition] or pool
            if not subset:
                raise ValueError(f"Le pilote ne couvre pas le format {width} × {height}.")
            current = by_part.setdefault(partition, {key: 0.0 for key in (*fields, "bytes_low", "bytes_high")})
            for key in fields:
                current[key] += n * sum(x[key] for x in subset) / len(subset)
            current["bytes_low"] += n * min(x["bytes"] for x in subset)
            current["bytes_high"] += n * max(x["bytes"] for x in subset)
        estimates[f"{method}-{strategy}"] = {
            "per_partition": by_part,
            "totals": {key: round(sum(sub[key] for sub in by_part.values()), 3) for key in
                       (*fields, "bytes_low", "bytes_high")},
            "pilot_means": {key: sum(x[key] for x in items) / len(items) for key in fields},
            "pilot_peak_allocated_bytes": max((x["gpu_peak_allocated_bytes"] or 0 for x in items), default=0),
            "pilot_peak_reserved_bytes": max((x["gpu_peak_reserved_bytes"] or 0 for x in items), default=0),
        }
    scenarios = {}
    for strategy in ("tiles", "native"):
        keys = ["classic-classic", *(f"{m}-{strategy}" for m in ("V1", "V2", "V3"))]
        if all(k in estimates for k in keys):
            scenarios[strategy] = {key: round(sum(estimates[k]["totals"][key] for k in keys), 3)
                                   for key in (*fields, "bytes_low", "bytes_high")}
            scenario = scenarios[strategy]
            scenario["zip_metadata_margin_bytes"] = sum(counts.values()) * len(keys) * 2048
            scenario["estimated_archives_bytes"] = round(
                scenario["bytes"] + scenario["label_bytes"] + scenario["zip_metadata_margin_bytes"])
    return {"by_method": estimates, "full_28848": scenarios}
