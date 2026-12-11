"""CycleGAN officiel V1, V2 ou V3 sur le gel UIEB et comparaison sur validation."""

import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aquavision.data.archives import sha256
from aquavision.data.cyclegan import display_image, epoch_paths, frozen_uieb, load_image
from aquavision.evaluation.reference_comparison import compare_variants, rgb_scores, write_rows, write_sheet
from aquavision.models.cyclegan import generator
from aquavision.training.cyclegan import check_run_space, run_training, save_json
from aquavision.training.reference_cyclegan import ReferenceTrainer, official_model

OFFICIAL_BASELINES = {
    "V1": {
        "commit": "e05d5e11bf6d9455844d43c26d78f162a92da228",
        "run_id": "uieb-100-01", "step": 11_840,
        "sha256": "18ee092e07863587a388968775534bf487ad2d1a0b467dc7d901d964fefb03e8",
    },
    "V2": {
        "commit": "32f419d4fd103575c3650a58675fe8e3844fcd6e",
        "run_id": "uieb-100-v2-01", "step": 8320,
        "sha256": "9a5a640196e8bd818977360ef872dee2a5b8b659f4dbc8c78d748e58a19208f4",
    },
}


def state_at(path, identity, step=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["identity"] != identity or (step is not None and state["step"] != step):
        raise ValueError(f"Identité ou pas inattendu : {path}")
    return state


def verify(trainer, run, identity):
    summary = json.loads((run / "summary.json").read_text())
    history = json.loads((run / "history.json").read_text())
    validation = [row for row in history if "validation_psnr_db" in row]
    if (summary["identity"] != identity or summary["validation_pairs"] != 100
            or summary["completed_steps"] != 32_000 or summary["completed_epochs"] != 100
            or [row["step"] for row in history] != list(range(1, 32_001))
            or [row["step"] for row in validation] != list(range(320, 32_001, 320))
            or not all(math.isfinite(x) for row in history for x in row.values())
            or any("validation_ssim" not in row for row in validation)):
        raise ValueError("Historique incomplet, incompatible ou non fini.")
    best = max(validation, key=lambda row: row["validation_psnr_db"])
    if (summary["best_step"], summary["best_validation_psnr_db"]) != (
        best["step"], best["validation_psnr_db"]
    ):
        raise ValueError("Meilleur checkpoint incohérent avec le résumé.")
    for setting, prefix in (("edge_weight", "edges"), ("color_weight", "color")):
        if setting in identity["config"] and any(
                row.get(f"{prefix}_{direction}", -1) < 0 for row in history for direction in ("AB", "BA")):
            raise ValueError(f"Historique incomplet : pertes {prefix} absentes ou négatives.")
    hashes = {}
    for name, step in (("latest.pt", 32_000), ("best_psnr.pt", best["step"]),
                       ("epoch-050.pt", 16_000), ("epoch-100.pt", 32_000)):
        path = run / name
        state = state_at(path, identity, step)
        trainer.restore(state["trainer"])
        completed = step // 320
        if (state["history"] != history[:step]
                or not trainer.generators.state or not trainer.discriminators.state
                or any(scheduler.last_epoch != completed for scheduler in trainer.schedulers.values())
                or any(len(pool) != identity["config"]["pool_size"]
                       for pool in state["trainer"]["pools"].values())
                or not all(torch.isfinite(p).all().item() for p in trainer.net.parameters())):
            raise ValueError(f"État de reprise incohérent : {name}")
        hashes[name] = sha256(path)
        del state
    return best, hashes


def old_generator(path, manifest):
    state = torch.load(path, map_location="cpu", weights_only=True)
    identity = state["identity"]
    if (identity["variant"] != "V1" or identity["mode"] != "full"
            or identity["manifest_sha256"] != manifest
            or identity["run_id"] not in ("protocole-01", "budget100-01")):
        raise ValueError("Ancienne V1 incompatible avec le gel.")
    best = max((row for row in state["history"] if "validation_psnr_db" in row),
               key=lambda row: row["validation_psnr_db"])
    if best["step"] != state["step"]:
        raise ValueError("Utiliser le best.pt sélectionné sur validation de l'ancienne V1.")
    cfg = identity["config"]
    net = generator(cfg["model_width"], cfg["residual_blocks"])
    net.load_state_dict({key.removeprefix("G_AB."): value
                         for key, value in state["trainer"]["networks"].items()
                         if key.startswith("G_AB.")})
    return net.eval(), {"identity": identity, "step": state["step"], "sha256": sha256(path)}


def official_baseline(path, trainer, identity, variant):
    baseline = OFFICIAL_BASELINES[variant]
    digest = sha256(path)
    if digest != baseline["sha256"]:
        raise ValueError(f"Fournir le best_psnr.pt vérifié du run officiel {baseline['run_id']}.")
    config = identity["config"].copy()
    config.pop("color_weight", None)
    if variant == "V1":
        config.pop("edge_weight", None)
    expected = {**identity, "commit": baseline["commit"], "config": config,
                "variant": f"{variant}-reference", "run_id": baseline["run_id"],
                "frozen_folder": "fige-4e198c6dfda3f7ec53fd65b9ff3f48045a1c0a19e55eab8b9d7ea31be273dca4"}
    state = state_at(path, expected, baseline["step"])
    weights = {key.removeprefix("G_A."): tensor
               for key, tensor in state["trainer"]["networks"].items() if key.startswith("G_A.")}
    trainer.validation_generator.load_state_dict(weights, strict=True)
    return trainer.validation_generator.eval(), {"identity": expected, "step": state["step"], "sha256": digest}


@torch.inference_mode()
def compare(pairs, trainer, run, identity, old):
    # Métriques homogènes sur les pixels RGB 8 bits effectivement affichés.
    from aquavision.evaluation.image_quality import classic_restore

    config = json.loads((ROOT / "configs/phase_03.json").read_text())
    path = run / "best_psnr.pt"
    state = state_at(path, identity)
    trainer.restore(state["trainer"])
    trainer.validation_generator.eval()
    old_net, old_provenance = old_generator(old, identity["manifest_sha256"]) if old else (None, None)
    destination = run / ("comparaison-avec-ancienne" if old else "comparaison")
    destination.mkdir(exist_ok=False)
    scores, samples = [], []
    for identifier, raw, ref in pairs:
        x = load_image(raw).unsqueeze(0)
        brute, target = np.asarray(display_image(x[0])), np.asarray(display_image(load_image(ref)))
        images = {"brute": brute,
                  "classique": classic_restore(brute, config["gray_world"], config["clahe"])}
        if old_net is not None:
            images["ancienne_V1"] = np.asarray(display_image(old_net(x)[0]))
        generated = trainer.validation_generator(x.to(trainer.device))[0]
        if not torch.isfinite(generated).all():
            raise FloatingPointError(f"Sortie non finie : {identifier}")
        images["reference_V1"] = np.asarray(display_image(generated))
        for method, pixels in images.items():
            scores.append({"id": identifier, "method": method, **rgb_scores(pixels, target, config["ssim"])})
        if len(samples) < 4:
            samples.append((identifier, {**images, "UIEB": target}))
    write_rows(destination / "scores.csv", scores)
    headers = list(samples[0][1])
    write_sheet(destination / "validation.png", samples)
    means = {}
    for method in headers[:-1]:
        rows = [row for row in scores if row["method"] == method]
        means[method] = {}
        for metric in ("psnr_db", "ssim"):
            values = np.array([row[metric] for row in rows])
            means[method][metric] = float(values.mean()) if np.isfinite(values).all() else None
    save_json(destination / "summary.json", {
        "validation_pairs": len(pairs), "means_rgb_uint8": means,
        "current": {"step": state["step"], "sha256": sha256(path)},
        "old": old_provenance, "validation_ids_displayed": [item[0] for item in samples],
        "classic_config": {key: config[key] for key in ("geometry", "gray_world", "clahe", "ssim")},
    })
    print(json.dumps(means, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "train", "verify", "compare"))
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--variant", choices=("V1", "V2", "V3"), default="V1")
    parser.add_argument("--old-best", type=Path)
    parser.add_argument("--v1-best", type=Path)
    parser.add_argument("--v2-best", type=Path)
    args = parser.parse_args()
    cfg = json.loads((ROOT / "configs/cyclegan_reference_v1.json").read_text())
    if args.variant != "V1":
        weights = json.loads((ROOT / "configs/phase_02.json").read_text())["weights"]
        cfg["edge_weight"] = weights["edges"]
        if cfg["edge_weight"] != 1 or args.old_best:
            parser.error("V2 et V3 attendent le coefficient de contours 1 et les variantes officielles.")
        if args.variant == "V3":
            cfg["color_weight"] = weights["color"]
            if cfg["color_weight"] != 0.1:
                parser.error("V3 attend le coefficient de couleur 0,1.")
    baselines = {tag: path for tag, path in (("V1", args.v1_best), ("V2", args.v2_best)) if path is not None}
    required = {"V1": set(), "V2": {"V1"}, "V3": {"V1", "V2"}}[args.variant]
    if set(baselines) != (required if args.stage == "compare" else set()):
        parser.error("Pour comparer V2, fournir --v1-best. Pour comparer V3, ajouter --v2-best.")
    if (cfg["epochs"], cfg["constant_epochs"], cfg["decay_epochs"],
        cfg["image_size"], cfg["batch_size"]) != (100, 50, 50, 128, 1):
        parser.error("Budget et dimensions incompatibles avec la V1 de référence.")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "src", "scripts/train_reference_v1.py", "configs"],
        cwd=ROOT, text=True,
    ).strip()
    if dirty:
        parser.error("Les fichiers du projet doivent correspondre au commit chargé.")
    official_model(args.upstream, cfg)
    domains = frozen_uieb(args.frozen, cfg["manifest_sha256"])
    if args.stage == "check":
        print(json.dumps({"data": {k: len(v) for k, v in domains.items()}, "config": cfg,
                          "commit": commit, "upstream": str(args.upstream.resolve()),
                          "frozen": str(args.frozen.resolve()), "run": str(args.run.resolve())}, indent=2))
        return
    if args.stage == "train" and not torch.cuda.is_available():
        parser.error("GPU CUDA Kaggle requis pour l'entraînement.")
    torch.set_num_threads(2)
    device = torch.device("cuda:0" if args.stage == "train" else "cpu")
    run = args.run.resolve()
    identity = {"commit": commit, "upstream_commit": cfg["upstream_commit"], "config": cfg,
                "mode": "smoke" if args.smoke else "full", "variant": f"{args.variant}-reference",
                "run_id": run.name, "frozen_folder": args.frozen.name,
                "manifest_sha256": cfg["manifest_sha256"]}
    if args.stage != "train":
        if args.smoke or (run / ".running").exists():
            parser.error("Arrêter l'entraînement complet avant de vérifier ou comparer.")
        trainer = ReferenceTrainer(cfg, device, args.upstream, run)
        if args.stage == "verify":
            best, hashes = verify(trainer, run, identity)
            save_json(run / "verified.json", {"best": best, "sha256": hashes})
            print(json.dumps({"best": best, "sha256": hashes}, indent=2))
        else:
            best, hashes = verify(trainer, run, identity)
            print("Meilleur pas :", best["step"])
            if args.variant == "V1":
                compare(domains["val"], trainer, run, identity, args.old_best)
            else:
                path = run / "best_psnr.pt"
                trainer.restore(state_at(path, identity, best["step"])["trainer"])
                generators, provenance = {}, {}
                for tag, baseline in baselines.items():
                    generators[tag], provenance[tag] = official_baseline(
                        baseline, ReferenceTrainer(cfg, device, args.upstream, run), identity, tag)
                generators[args.variant] = trainer.validation_generator.eval()
                provenance[args.variant] = {"identity": identity, "step": best["step"],
                                            "sha256": hashes["best_psnr.pt"]}
                destination = run / ("comparaison-" + "-".join(tag.lower() for tag in generators))
                if destination.exists():
                    raise FileExistsError(destination)
                with TemporaryDirectory(dir=run) as temporary:
                    staged = Path(temporary) / "comparaison"
                    staged.mkdir()
                    compare_variants(
                        domains["val"], generators, staged, provenance,
                        json.loads((ROOT / "configs/phase_03.json").read_text()),
                    )
                    staged.rename(destination)
        return
    run.parent.mkdir(parents=True, exist_ok=True)
    free = check_run_space(run.parent, cfg["min_free_bytes"])
    if args.resume:
        if not run.is_dir() or json.loads((run / "run_identity.json").read_text()) != identity:
            parser.error("Dossier à reprendre incompatible avec ce commit ou ce profil.")
        if not any((run / name).is_file() for name in
                   ("latest.pt", "best_psnr.pt", "epoch-050.pt", "epoch-100.pt")):
            parser.error("Aucun checkpoint reprenable.")
        if (run / "summary.json").is_file():
            summary = json.loads((run / "summary.json").read_text())
            if summary["completed_steps"] == (2 if args.smoke else 32_000):
                parser.error("Run terminé. Passer à la vérification.")
    else:
        run.mkdir(exist_ok=False)
    lock = run / ".running"
    lock.mkdir()
    try:
        if not args.resume:
            save_json(run / "run_identity.json", identity)
        environment = {"python": platform.python_version(), "torch": str(torch.__version__),
                       "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device),
                       "gpu_memory": torch.cuda.get_device_properties(device).total_memory,
                       "free_bytes_at_start": free,
                       **{name: version(name) for name in ("Pillow", "numpy", "scikit-image")}}
        print(json.dumps({"identity": identity, "environment": environment}, indent=2), flush=True)
        trainer = ReferenceTrainer(cfg, device, args.upstream, run)
        if args.variant != "V1" and not args.resume:
            paths = [items[0] for items in epoch_paths(domains, cfg["seed"], 0)]
            batch = [load_image(path).unsqueeze(0).to(device) for path in paths]
            audits = [("edge", "contours_audit.json")]
            if args.variant == "V3":
                audits.append(("color", "couleur_audit.json"))
            for term, filename in audits:
                audit = trainer.audit_regularizer(*batch, term)
                audit["train_images"] = [path.name for path in paths]
                save_json(run / filename, audit)
                print(json.dumps(audit, indent=2), flush=True)
        result = run_training(trainer, domains, run, identity,
                              2 if args.smoke else 32_000, args.resume, environment)
        print(json.dumps(result, indent=2))
    finally:
        lock.rmdir()


if __name__ == "__main__":
    main()
