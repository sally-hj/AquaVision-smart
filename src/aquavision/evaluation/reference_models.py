"""Contrôle des checkpoints CycleGAN officiels et chargement de G_A seul."""

import importlib
import json
import math

import torch

from aquavision.data.archives import sha256
from aquavision.training.reference_cyclegan import official_model

CHECKPOINT = "best_psnr.pt"
RUN_FILES = (CHECKPOINT, "history.json", "summary.json", "verified.json")


def load_reference_models(runs, upstream, frozen, config, training):
    official_model(upstream, training)
    networks = importlib.import_module("models.networks")
    models, provenance = {}, {}
    files = {}
    for spec in config["checkpoints"].values():
        folder = runs / spec["run"]
        files[spec["run"]] = {name: folder / name for name in RUN_FILES}
    missing = [str(path) for artifacts in files.values() for path in artifacts.values()
               if not path.is_file() or not path.stat().st_size]
    if missing:
        raise FileNotFoundError("Fichiers d'entraînement absents ou vides :\n" + "\n".join(missing))
    for variant, spec in config["checkpoints"].items():
        cfg = dict(training)
        if variant in ("V2", "V3"):
            cfg["edge_weight"] = 1
        if variant == "V3":
            cfg["color_weight"] = 0.1
        expected = {"commit": spec["commit"], "config": cfg, "mode": "full",
                    "variant": f"{variant}-reference", "run_id": spec["run"],
                    "frozen_folder": frozen.name, "manifest_sha256": config["manifest_sha256"],
                    "upstream_commit": cfg["upstream_commit"]}
        artifacts = files[spec["run"]]
        hashes = {name: sha256(path) for name, path in artifacts.items()}
        if hashes[CHECKPOINT] != spec["sha256"]:
            raise ValueError(f"SHA-256 différent pour {variant} : {artifacts[CHECKPOINT]}")
        summary, history, verified = (
            json.loads(artifacts[name].read_text()) for name in ("summary.json", "history.json", "verified.json")
        )
        actual_steps = [row["step"] for row in history]
        validation = [row for row in history if "validation_psnr_db" in row]
        if (summary["identity"] != expected
                or (summary["completed_steps"], summary["completed_epochs"], summary["validation_pairs"])
                != (32_000, 100, 100)
                or actual_steps != list(range(1, 32_001))
                or [row["step"] for row in validation] != list(range(320, 32_001, 320))
                or not all(row["epoch"] == (row["step"] - 1) // 320 + 1 for row in history)
                or not all(math.isfinite(row["validation_psnr_db"])
                           and math.isfinite(row["validation_ssim"]) for row in validation)):
            raise ValueError(f"Configuration, provenance ou journal 100 époques incohérent pour {variant}.")
        best = max(validation, key=lambda row: row["validation_psnr_db"])
        if (best != verified["best"] or hashes[CHECKPOINT] != verified["sha256"][CHECKPOINT]
                or (best["step"], best["epoch"]) != (spec["step"], spec["epoch"])
                or (summary["best_step"], summary["best_epoch"], summary["best_validation_psnr_db"])
                != (best["step"], best["epoch"], best["validation_psnr_db"])):
            raise ValueError(f"Meilleur PSNR ou vérification Kaggle incohérent pour {variant}.")
        state = torch.load(artifacts[CHECKPOINT], map_location="cpu", weights_only=True)
        if (state["identity"] != expected or (state["step"], state["epoch"]) != (spec["step"], spec["epoch"])
                or state["history"] != history[:spec["step"]] or state["best"] != best["validation_psnr_db"]):
            raise ValueError(f"Le checkpoint {variant} ne correspond pas à la sélection sur validation.")
        weights = {name.removeprefix("G_A."): tensor for name, tensor in state["trainer"]["networks"].items()
                   if name.startswith("G_A.")}
        generator = networks.define_G(3, 3, cfg["generator_width"], cfg["generator"],
                                      norm="instance", use_dropout=False)
        generator.load_state_dict(weights, strict=True)
        if not all(torch.isfinite(weight).all().item() for weight in weights.values()):
            raise ValueError(f"Poids du générateur A→B non finis pour {variant}.")
        models[variant] = generator.requires_grad_(False).eval()
        provenance[variant] = {"identity": expected, "step": best["step"], "epoch": best["epoch"],
                               "validation_psnr_db": best["validation_psnr_db"],
                               "validation_ssim": best["validation_ssim"], "filename": CHECKPOINT,
                               "directory": str(artifacts[CHECKPOINT].parent), "sha256": hashes,
                               "training_sessions": summary["sessions"]}
        del state, weights
    return models, provenance
