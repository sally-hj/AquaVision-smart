"""Contrôle des données et entraînement CycleGAN sur CUDA."""

import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import re
import subprocess
import sys

from PIL import Image, __version__ as pillow_version
import numpy
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aquavision.data.cyclegan import display_image, frozen_uieb, load_image
from aquavision.training.cyclegan import Trainer, atomic_write, check_run_space, run_training, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/phase_02.json")
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--variant", choices=("V1", "V2", "V3"))
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--until-step", type=int, help="Cible cumulative de l'essai court")
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--initial-sha256", help="Empreinte attendue des quatre réseaux à neuf")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    if args.check_data:
        domains = frozen_uieb(args.frozen, config["manifest_sha256"])
        print({key: len(paths) for key, paths in domains.items()}, flush=True)
        if args.preview:
            identifier, raw, reference = domains["val"][0]
            tensors = [load_image(path) for path in (domains["A"][0], domains["B"][0], raw, reference)]
            sheet = Image.new("RGB", (512, 128))
            for index, tensor in enumerate(tensors):
                sheet.paste(display_image(tensor), (128 * index, 0))
            sheet.save(args.preview)
            print(f"A, B, validation brute et référence ({identifier}) : {args.preview}")
        return

    if not torch.cuda.is_available():
        parser.error("GPU CUDA indisponible. Choisir un runtime GPU gratuit dans Colab.")
    if not (args.variant and args.run_root and args.run_id and
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_id)):
        parser.error("Variante, racine et identifiant de run valide requis.")
    if args.mode == "smoke" and not (args.until_step and 1 <= args.until_step <= 20):
        parser.error("Un essai court exige --until-step entre 1 et 20.")
    if args.mode == "full" and args.until_step is not None:
        parser.error("--until-step est réservé à l'essai court.")
    if any(config[key] < 1 for key in (
        "batch_size", "epochs", "checkpoint_steps", "checkpoint_seconds",
        "model_width", "residual_blocks", "smoke_validation_pairs",
    )):
        parser.error("Les budgets, fréquences et dimensions doivent être positifs.")

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "src", "scripts/train_cyclegan.py"],
        cwd=ROOT, text=True,
    )
    if dirty.strip():
        parser.error("Publier les changements de code avant un run traçable.")
    if config.get("validation_ssim"):
        from skimage.metrics import structural_similarity  # Vérifie l'import avant le lancement.

        if not callable(structural_similarity):
            parser.error("SSIM indisponible.")
    domains = frozen_uieb(args.frozen, config["manifest_sha256"])
    device = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(device)
    free, _ = torch.cuda.mem_get_info(device)
    identity = {
        "run_id": args.run_id, "mode": args.mode, "variant": args.variant,
        "commit": commit, "config": config, "frozen_folder": args.frozen.name,
        "manifest_sha256": config["manifest_sha256"],
    }
    environment = {
        "python": platform.python_version(),
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "pillow": pillow_version, "numpy": numpy.__version__, "gpu": props.name,
        "gpu_total_bytes": props.total_memory, "gpu_free_bytes_at_start": free,
    }
    if config.get("validation_ssim"):
        environment["scikit_image"] = version("scikit-image")
    args.run_root.mkdir(parents=True, exist_ok=True)
    environment["drive_free_bytes_at_start"] = check_run_space(
        args.run_root, config.get("min_free_bytes", 0),
    )
    run = args.run_root / f"{args.mode}-{args.variant}-{args.run_id}"
    if args.resume:
        if not run.is_dir() or not any((run / name).is_file() for name in (
            "latest.pt", "best.pt", *(f"epoch-{epoch:03}.pt"
                                      for epoch in config.get("milestone_epochs", []))
        )):
            parser.error(f"Aucun checkpoint de reprise dans {run}")
    else:
        run.mkdir(parents=True, exist_ok=False)
    lock = run / ".running"
    lock.mkdir()
    try:
        if not args.resume:
            save_json(run / "run_identity.json", identity)
        print(json.dumps({**identity, "environment": environment}), flush=True)
        torch.backends.cudnn.benchmark = False
        trainer = Trainer(config, args.variant, device)
        if args.initial_sha256:
            initial = trainer.initialization_digest()
            if initial != args.initial_sha256:
                raise ValueError("Initialisation différente du plan expérimental.")
            environment["initial_weights_sha256"] = initial
        end = args.until_step or math.ceil(len(domains["A"]) / config["batch_size"]) * config["epochs"]
        summary = run_training(trainer, domains, run, identity, end, args.resume, environment)
        summary.update(gpu_free_bytes_at_start=free,
                       gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
        atomic_write(run / "summary.json", lambda path: path.write_text(
            json.dumps(summary, indent=2) + "\n"))
        print(json.dumps(summary, indent=2))
    finally:
        lock.rmdir()


if __name__ == "__main__":
    main()
