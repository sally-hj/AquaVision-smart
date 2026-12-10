"""Étapes d'optimisation, validation et reprise du CycleGAN."""

import hashlib
from itertools import chain
import json
import math
from pathlib import Path
import random
import shutil
import traceback
import tempfile
from time import perf_counter

from PIL import Image, ImageDraw
import torch

from aquavision.data.cyclegan import display_image, epoch_paths, load_image
from aquavision.losses.cyclegan import discriminator_loss, generator_losses
from aquavision.models.cyclegan import build_networks


def lr_factor(completed_epochs, constant_epochs, total_epochs):
    """Facteur de l'époque suivante après completed_epochs transitions."""
    return max(0.0, min(1.0, (total_epochs - completed_epochs)
                        / (total_epochs - constant_epochs)))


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

        self.schedulers = {}
        if "lr_schedule" in config:
            constant = config["lr_schedule"]["constant_epochs"]
            if not 0 < constant < config["epochs"]:
                raise ValueError("Durée constante du scheduler invalide.")
            for name in ("generators", "discriminators"):
                self.schedulers[name] = torch.optim.lr_scheduler.LambdaLR(
                    getattr(self, name),
                    lambda epoch: lr_factor(epoch, constant, config["epochs"]),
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

    @property
    def validation_generator(self):
        return self.net["G_AB"]

    def initialization_digest(self):
        digest = hashlib.sha256()
        for name, value in self.net.state_dict().items():
            digest.update(name.encode())
            digest.update(value.detach().cpu().numpy().tobytes())
        return digest.hexdigest()

    def state(self):
        return {
            "networks": self.net.state_dict(),
            "generators": self.generators.state_dict(),
            "discriminators": self.discriminators.state_dict(),
            "schedulers": {name: item.state_dict() for name, item in self.schedulers.items()},
            "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
            "cuda_rng": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
        }

    def restore(self, state):
        self.net.load_state_dict(state["networks"])
        self.generators.load_state_dict(state["generators"])
        self.discriminators.load_state_dict(state["discriminators"])
        scheduler_states = state.get("schedulers", {})
        if scheduler_states.keys() != self.schedulers.keys():
            raise ValueError("États de scheduler incompatibles.")
        for name, scheduler in self.schedulers.items():
            scheduler.load_state_dict(scheduler_states[name])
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
def validate(generator, pairs, device, destination=None, with_ssim=False):
    """PSNR moyen par image et planche fixe brute / générée / référence."""
    generator.eval()
    if with_ssim:
        from skimage.metrics import structural_similarity
    scores, structures, examples = [], [], []
    for identifier, raw, reference in pairs:
        a, b = load_image(raw), load_image(reference)
        restored = generator(a.unsqueeze(0).to(device))[0].cpu()
        if not torch.isfinite(restored).all():
            raise FloatingPointError(f"Validation non finie : {identifier}")
        mse = ((restored - b) / 2).square().mean().item()
        scores.append(-10 * math.log10(max(mse, 1e-12)))
        if with_ssim:
            structures.append(float(structural_similarity(
                ((b + 1) / 2).permute(1, 2, 0).numpy(),
                ((restored + 1) / 2).permute(1, 2, 0).numpy(),
                data_range=1, channel_axis=-1, gaussian_weights=True, sigma=1.5,
                use_sample_covariance=False,
            )))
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
    metrics = {"validation_psnr_db": sum(scores) / len(scores)}
    if with_ssim:
        if not all(math.isfinite(value) for value in structures):
            raise FloatingPointError("SSIM de validation non fini.")
        metrics["validation_ssim"] = sum(structures) / len(structures)
    return metrics


def check_run_space(path, minimum):
    free = shutil.disk_usage(path).free
    if free < minimum:
        raise OSError(f"Espace insuffisant dans {path} : {free} octets libres, {minimum} requis.")
    return free


def save_json(path, data):
    atomic_write(path, lambda tmp: tmp.write_text(json.dumps(data, indent=2)))


def run_training(trainer, domains, run, identity, end_step, resume, environment=None):
    cfg = trainer.config
    size = cfg["batch_size"]
    if size < 1 or size > len(domains["A"]) or min(cfg["epochs"], end_step) < 1:
        raise ValueError("Budget ou taille de lot invalide.")
    per_epoch = math.ceil(len(domains["A"]) / size)
    total = per_epoch * cfg["epochs"]
    latest = run / "latest.pt"
    best_path = run / cfg.get("best_checkpoint", "best.pt")
    step, history, best, elapsed = 0, [], None, 0.0
    sessions = []
    milestones = set(cfg.get("milestone_epochs", [])) if identity["mode"] == "full" else set()
    if resume:
        # Si Drive a coupé entre deux écritures, best ou un jalon peut être en avance.
        candidates = [latest, best_path,
                      *(run / f"epoch-{epoch:03}.pt" for epoch in sorted(milestones))]
        state = None
        for path in candidates:
            if not path.is_file():
                continue
            candidate = torch.load(path, map_location="cpu", weights_only=True)
            if candidate["identity"] != identity:
                raise ValueError(f"Checkpoint incompatible avec ce run : {path.name}")
            if state is None or candidate["step"] > state["step"]:
                state = candidate
        if state is None:
            raise ValueError("Aucun checkpoint de reprise trouvé.")
        trainer.restore(state["trainer"])
        step, history, best, elapsed = state["step"], state["history"], state["best"], state["seconds"]
        sessions = state["sessions"]
        if step % per_epoch == 0 and step // per_epoch in milestones:
            milestone = run / f"epoch-{step // per_epoch:03}.pt"
            if not milestone.exists():
                atomic_write(milestone, lambda path: torch.save(state, path))
        if step == end_step == total:
            # Réexporter les métadonnées si l'interruption suit le dernier checkpoint.
            atomic_write(latest, lambda path: torch.save(state, path))
            return finish_run(run, identity, state, per_epoch, len(domains["val"]), step, total)
        del state
    if step >= end_step or end_step > total:
        raise ValueError(f"Cible {end_step} incompatible avec l'étape {step} et le budget.")
    first_step = step
    sessions.append({"started_from_step": step, **(environment or {})})
    last_save = session_start = perf_counter()
    validation = domains["val"]
    if identity["mode"] == "smoke":
        validation = validation[:cfg["smoke_validation_pairs"]]

    try:
        for epoch in range(step // per_epoch, math.ceil(end_step / per_epoch)):
            a_paths, b_paths = epoch_paths(domains, cfg["seed"], epoch)
            for batch in range(step % per_epoch, per_epoch):
                start = perf_counter()
                offset = batch * size
                a, b = [torch.stack([load_image(path) for path in paths[offset:offset + size]])
                        .to(trainer.device) for paths in (a_paths, b_paths)]
                lr = trainer.generators.param_groups[0]["lr"]
                losses = trainer.step(a, b)
                if trainer.device.type == "cuda":
                    torch.cuda.synchronize(trainer.device)
                step += 1
                row = {"step": step, "epoch": epoch + 1, "step_seconds": perf_counter() - start,
                       "learning_rate": lr, **losses}
                history.append(row)
                epoch_end = step % per_epoch == 0
                boundary = epoch_end or step == end_step
                improved = False
                if boundary:
                    row.update(validate(
                        trainer.validation_generator, validation, trainer.device, run / f"val-{step:06}.png",
                        with_ssim=cfg.get("validation_ssim", False),
                    ))
                    improved = best is None or row["validation_psnr_db"] > best
                    if improved:
                        best = row["validation_psnr_db"]
                if epoch_end:
                    for scheduler in trainer.schedulers.values():
                        scheduler.step()
                print(json.dumps(row), flush=True)
                if boundary or step % cfg["checkpoint_steps"] == 0 or (
                        perf_counter() - last_save >= cfg["checkpoint_seconds"]):
                    check_run_space(run, cfg.get("min_free_bytes", 0))
                    state = {"identity": identity, "step": step, "epoch": epoch + 1,
                             "history": history, "best": best, "trainer": trainer.state(),
                             "seconds": elapsed + perf_counter() - session_start,
                             "sessions": sessions}
                    if improved:
                        atomic_write(best_path, lambda path: torch.save(state, path))
                    if epoch_end and epoch + 1 in milestones:
                        atomic_write(run / f"epoch-{epoch + 1:03}.pt",
                                     lambda path: torch.save(state, path))
                    atomic_write(latest, lambda path: torch.save(state, path))
                    save_json(run / "history.json", history)
                    last_save = perf_counter()
                if step == end_step:
                    return finish_run(run, identity, state, per_epoch, len(validation), first_step, total)
    except (Exception, KeyboardInterrupt):
        diagnostic = {"last_step_in_memory": step, "traceback": traceback.format_exc(),
                      "last_logged_steps": history[-10:]}
        try:
            with (run / "diagnostics.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(diagnostic) + "\n")
        except OSError as error:
            print(f"Diagnostic Drive indisponible : {error}", flush=True)
        raise


def finish_run(run, identity, state, per_epoch, validation_pairs, first_step, total):
    history, step = state["history"], state["step"]
    best = max((row for row in history if "validation_psnr_db" in row),
               key=lambda row: row["validation_psnr_db"])
    durations = [item["step_seconds"] for item in history[1:] or history]
    mean = sum(durations) / len(durations)
    summary = {"identity": identity, "resumed_from_step": first_step,
               "completed_steps": step, "completed_epochs": step // per_epoch,
               "sessions": state["sessions"], "seconds_through_last_update": state["seconds"],
               "validation_pairs": validation_pairs, "best_validation_psnr_db": state["best"],
               "best_step": best["step"], "best_epoch": best["epoch"],
               "mean_step_seconds_excluding_first": mean,
               "projected_seconds_excluding_validation_and_checkpoints":
                   total * mean}
    save_json(run / "history.json", history)
    save_json(run / "summary.json", summary)
    return summary
