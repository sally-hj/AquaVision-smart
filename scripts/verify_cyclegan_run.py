"""Vérifie les journaux et recharge les checkpoints d'un run complet CycleGAN."""

import argparse
import json
import math
from pathlib import Path
import sys

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aquavision.training.cyclegan import Trainer, lr_factor


def verify_run(folder, expected, train_size=320, validation_size=100):
    summary = json.loads((folder / "summary.json").read_text())
    history = json.loads((folder / "history.json").read_text())
    cfg = expected["config"]
    per_epoch = math.ceil(train_size / cfg["batch_size"])
    total = per_epoch * cfg["epochs"]
    if (summary["identity"] != expected or summary["completed_steps"] != total
            or summary["completed_epochs"] != cfg["epochs"]
            or summary["validation_pairs"] != validation_size):
        raise ValueError("Résumé incompatible avec le run complet attendu.")
    if [row["step"] for row in history] != list(range(1, total + 1)):
        raise ValueError("Historique des pas incomplet.")
    losses = {"G_total", "adversarial", "cycle", "identity", "D_A", "D_B"}
    if expected["variant"] in ("V2", "V3"):
        losses.add("edges")
    if expected["variant"] == "V3":
        losses.add("color")
    for row in history:
        if not losses <= row.keys() or {"edges", "color"} & (row.keys() - losses):
            raise ValueError(f"Termes de perte inattendus au pas {row['step']}.")
        if not all(math.isfinite(value) for value in row.values()):
            raise ValueError(f"Valeur non finie au pas {row['step']}.")
    validation = [row for row in history if "validation_psnr_db" in row]
    if [row["step"] for row in validation] != list(range(per_epoch, total + 1, per_epoch)):
        raise ValueError("Une fin d'époque manque dans le journal de validation.")
    best = max(validation, key=lambda row: row["validation_psnr_db"])
    if cfg.get("validation_ssim") and any("validation_ssim" not in row for row in validation):
        raise ValueError("SSIM manquant à une fin d'époque.")
    if "lr_schedule" in cfg:
        constant = cfg["lr_schedule"]["constant_epochs"]
        for row in history:
            completed = (row["step"] - 1) // per_epoch
            expected_lr = cfg["learning_rate"] * lr_factor(completed, constant, cfg["epochs"])
            if not math.isclose(row["learning_rate"], expected_lr, rel_tol=1e-10):
                raise ValueError(f"Taux inattendu au pas {row['step']}.")
    if best["validation_psnr_db"] != summary["best_validation_psnr_db"]:
        raise ValueError("Le meilleur PSNR du résumé diffère de l'historique.")

    trainer = Trainer(cfg, expected["variant"], torch.device("cpu"))
    checkpoints = [("latest.pt", total), ("best.pt", best["step"])]
    checkpoints.extend((f"epoch-{epoch:03}.pt", per_epoch * epoch)
                       for epoch in cfg.get("milestone_epochs", []))
    for filename, step in checkpoints:
        checkpoint = torch.load(folder / filename, map_location="cpu", weights_only=True)
        if (checkpoint["identity"] != expected or checkpoint["step"] != step
                or checkpoint["history"] != history[:step]
                or checkpoint["best"] != max(row["validation_psnr_db"]
                                             for row in validation if row["step"] <= step)):
            raise ValueError(f"{filename} ne correspond pas à l'historique.")
        trainer.restore(checkpoint["trainer"])
        if trainer.schedulers and any(item.last_epoch != step // per_epoch
                                      for item in trainer.schedulers.values()):
            raise ValueError(f"Position du scheduler incohérente : {filename}.")
        if not trainer.generators.state or not trainer.discriminators.state:
            raise ValueError(f"{filename} ne contient pas les états Adam.")
        if not all(torch.isfinite(p).all().item() for p in trainer.net.parameters()):
            raise ValueError(f"Poids non finis dans {filename}.")
        with Image.open(folder / f"val-{step:06}.png") as image:
            image.load()
        del checkpoint

    return {
        "variant": expected["variant"], "completed_steps": total,
        "completed_epochs": cfg["epochs"], "validation_pairs": validation_size,
        "best_step": best["step"], "best_validation_psnr_db": best["validation_psnr_db"],
        "checkpoints_reloaded_on_cpu": [name for name, _ in checkpoints],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/phase_02.json")
    parser.add_argument("--commit", required=True)
    parser.add_argument("--variant", choices=("V1", "V2", "V3"), required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    expected = {"run_id": args.run_id, "mode": "full", "variant": args.variant,
                "commit": args.commit, "config": config, "frozen_folder": args.frozen.name,
                "manifest_sha256": config["manifest_sha256"]}
    torch.set_num_threads(2)
    folder = args.run_root / f"full-{args.variant}-{args.run_id}"
    print(json.dumps(verify_run(folder, expected), indent=2))


if __name__ == "__main__":
    main()
