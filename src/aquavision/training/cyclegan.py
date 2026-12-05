"""Étapes d'optimisation, validation et reprise du CycleGAN."""

from itertools import chain
import json
import math
from pathlib import Path
import random
import tempfile
from time import perf_counter

from PIL import Image, ImageDraw
import torch

from aquavision.data.cyclegan import display_image, epoch_paths, load_image
from aquavision.losses.cyclegan import discriminator_loss, generator_losses
from aquavision.models.cyclegan import build_networks


class Trainer:
    def __init__(self, config, variant, device):
        self.config, self.variant, self.device = config, variant, device
        random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        self.net = build_networks(config["model_width"], config["residual_blocks"]).to(device)
        self.generators = torch.optim.Adam(
            chain(self.net["G_AB"].parameters(), self.net["G_BA"].parameters()),
            lr=config["learning_rate"], betas=tuple(config["adam_betas"]),
        )
        self.discriminators = torch.optim.Adam(
            chain(self.net["D_A"].parameters(), self.net["D_B"].parameters()),
            lr=config["learning_rate"], betas=tuple(config["adam_betas"]),
        )

    def step(self, a, b):
        self.net.train()
        for name in ("D_A", "D_B"):
            self.net[name].requires_grad_(False)
        self.generators.zero_grad(set_to_none=True)
        loss, terms, fake_a, fake_b = generator_losses(
            self.net, a, b, self.variant, self.config["weights"],
        )
        for name in ("D_A", "D_B"):
            self.net[name].requires_grad_(True)
        d_terms = discriminator_loss(self.net, a, b, fake_a, fake_b)
        values = {"G_total": loss, **terms, **d_terms}
        numbers = {name: value.detach().item() for name, value in values.items()}
        if not all(math.isfinite(value) for value in numbers.values()):
            raise FloatingPointError(f"Pertes non finies : {numbers}")
        loss.backward()
        self.discriminators.zero_grad(set_to_none=True)
        sum(d_terms.values()).backward()
        gradients = [parameter.grad for parameter in self.net.parameters()]
        if any(gradient is None for gradient in gradients) or not torch.stack(
            [torch.isfinite(gradient).all() for gradient in gradients]
        ).all().item():
            raise FloatingPointError("Gradient absent ou non fini.")
        self.generators.step()
        self.discriminators.step()
        return numbers

    def state(self):
        return {
            "networks": self.net.state_dict(),
            "generators": self.generators.state_dict(),
            "discriminators": self.discriminators.state_dict(),
            "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
            "cuda_rng": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
        }

    def restore(self, state):
        self.net.load_state_dict(state["networks"])
        self.generators.load_state_dict(state["generators"])
        self.discriminators.load_state_dict(state["discriminators"])
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["python_rng"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], self.device)


def atomic_write(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="saving-", delete=False) as temp:
        staging = Path(temp.name)
    try:
        writer(staging)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


@torch.inference_mode()
def validate(generator, pairs, device, destination=None):
    """PSNR moyen par image et planche fixe brute / générée / référence."""
    generator.eval()
    scores, examples = [], []
    for identifier, raw, reference in pairs:
        a, b = load_image(raw), load_image(reference)
        restored = generator(a.unsqueeze(0).to(device))[0].cpu()
        if not torch.isfinite(restored).all():
            raise FloatingPointError(f"Validation non finie : {identifier}")
        mse = ((restored - b) / 2).square().mean().item()
        scores.append(-10 * math.log10(max(mse, 1e-12)))
        if destination is not None and len(examples) < 4:
            examples.append((identifier, [display_image(t) for t in (a, restored, b)]))
    if destination is not None:
        sheet = Image.new("RGB", (384, 150 * len(examples)), "white")
        draw = ImageDraw.Draw(sheet)
        for row, (identifier, images) in enumerate(examples):
            for column, (label, image) in enumerate(zip(("Brute", "Generee", "UIEB"), images)):
                sheet.paste(image, (128 * column, row * 150))
                draw.text((128 * column + 3, row * 150 + 130), f"{label} {identifier}", fill="black")
        atomic_write(destination, lambda path: sheet.save(path, format="PNG"))
    return sum(scores) / len(scores)


def run_training(trainer, domains, run, identity, end_step, resume, environment=None):
    cfg = trainer.config
    size = cfg["batch_size"]
    if size < 1 or size > len(domains["A"]) or min(cfg["epochs"], end_step) < 1:
        raise ValueError("Budget ou taille de lot invalide.")
    per_epoch = math.ceil(len(domains["A"]) / size)
    latest = run / "latest.pt"
    step, history, best, elapsed = 0, [], None, 0.0
    sessions = []
    if resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Checkpoint incompatible avec ce run, son code ou ses données.")
        trainer.restore(state["trainer"])
        step, history, best, elapsed = state["step"], state["history"], state["best"], state["seconds"]
        sessions = state["sessions"]
        del state
    if step >= end_step or end_step > per_epoch * cfg["epochs"]:
        raise ValueError(f"Cible {end_step} incompatible avec l'étape {step} et le budget.")
    first_step = step
    sessions.append({"started_from_step": step, **(environment or {})})
    last_save = session_start = perf_counter()
    validation = domains["val"]
    if identity["mode"] == "smoke":
        validation = validation[:cfg["smoke_validation_pairs"]]
    for epoch in range(step // per_epoch, math.ceil(end_step / per_epoch)):
        a_paths, b_paths = epoch_paths(domains, cfg["seed"], epoch)
        for batch in range(step % per_epoch, per_epoch):
            start = perf_counter()
            offset = batch * size
            a, b = [torch.stack([load_image(path) for path in paths[offset:offset + size]])
                    .to(trainer.device) for paths in (a_paths, b_paths)]
            losses = trainer.step(a, b)
            if trainer.device.type == "cuda":
                torch.cuda.synchronize(trainer.device)
            step += 1
            row = {"step": step, "epoch": epoch + 1, "step_seconds": perf_counter() - start,
                   **losses}
            history.append(row)
            boundary = step % per_epoch == 0 or step == end_step
            improved = False
            if boundary:
                row["validation_psnr_db"] = validate(
                    trainer.net["G_AB"], validation, trainer.device, run / f"val-{step:06}.png",
                )
                improved = best is None or row["validation_psnr_db"] > best
                if improved:
                    best = row["validation_psnr_db"]
            print(json.dumps(row), flush=True)
            if boundary or step % cfg["checkpoint_steps"] == 0 or (
                    perf_counter() - last_save >= cfg["checkpoint_seconds"]):
                state = {"identity": identity, "step": step, "epoch": epoch + 1,
                         "history": history, "best": best, "trainer": trainer.state(),
                         "seconds": elapsed + perf_counter() - session_start,
                         "sessions": sessions}
                atomic_write(latest, lambda path: torch.save(state, path))
                if improved:
                    atomic_write(run / "best.pt", lambda path: torch.save(state, path))
                atomic_write(run / "history.json", lambda path: path.write_text(
                    json.dumps(history, indent=2), encoding="utf-8"))
                last_save = perf_counter()
            if step == end_step:
                durations = [item["step_seconds"] for item in history[1:] or history]
                summary = {"identity": identity, "resumed_from_step": first_step,
                           "completed_steps": step, "completed_epochs": step // per_epoch,
                           "sessions": sessions,
                           "seconds_through_last_update": state["seconds"],
                           "validation_pairs": len(validation), "best_validation_psnr_db": best,
                           "mean_step_seconds_excluding_first": sum(durations) / len(durations),
                           "projected_seconds_excluding_validation_and_checkpoints":
                               per_epoch * cfg["epochs"] * sum(durations) / len(durations)}
                atomic_write(run / "summary.json", lambda path: path.write_text(
                    json.dumps(summary, indent=2), encoding="utf-8"))
                return summary
