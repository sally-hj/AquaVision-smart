"""Adaptation du trainer YOLO épinglé pour la validation et la reprise."""

from copy import deepcopy
from datetime import datetime, timezone
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch
from ultralytics.data.augment import Compose, Format, LetterBox, RandomFlip
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer

from aquavision.data.preparation import write_json
from .checkpoints import MAP_KEY, best_epoch, persist_epoch, prune_checkpoints, refresh_run, run_epochs
from .mosaic import MosaicCrop, TrainMosaic


class PlannedPause(Exception):
    """Arrêt volontaire après la publication d’une époque complète."""


class TrashCanDataset(YOLODataset):
    def build_transforms(self, hyp=None):
        # Composition explicite pour exclure les augmentations implicites d’Albumentations.
        transforms = [LetterBox(new_shape=(self.imgsz, self.imgsz), scaleup=True)]
        if self.augment:
            if hyp.mosaic:
                transforms = [TrainMosaic(self, imgsz=self.imgsz, p=hyp.mosaic), MosaicCrop(self.imgsz)]
            transforms.append(RandomFlip(p=hyp.fliplr, direction="horizontal"))
        transforms.append(Format(bbox_format="xywh", normalize=True, batch_idx=True, bgr=0.0))
        return Compose(transforms)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


class TrashCanTrainer(DetectionTrainer):
    """Sélection stricte sur validation et snapshots complets en fin d’époque."""

    def __init__(self, overrides, pause_after=None, required_counts=None, dataset_audit=None,
                 on_epoch_committed=None, progress_path=None):
        self.pause_after = pause_after
        self.required_counts = required_counts
        self.dataset_audit = dataset_audit
        self.resume_state = None
        self.epoch_metrics = None
        self.on_epoch_committed = on_epoch_committed
        self.progress_path = progress_path
        self.previous_epoch_row = None
        super().__init__(overrides=overrides)
        self.add_callback("on_train_start", self.check_applied_settings)
        self.add_callback("on_train_epoch_start", self.start_epoch_measurement)
        self.add_callback("on_train_batch_end", self.check_batch_loss)

    def check_resume(self, overrides):
        super().check_resume(overrides)
        if self.resume:
            # Ces chemins peuvent changer quand un snapshot est rattaché à une autre session.
            for key in ("project", "name", "data", "exist_ok"):
                setattr(self.args, key, overrides[key])
            self.args.save_dir = str(Path(overrides["project"]) / overrides["name"])

    def build_dataset(self, img_path, mode="train", batch=None):
        stride = max(int(self.model.stride.max()), 32)
        return TrashCanDataset(img_path=img_path, imgsz=self.args.imgsz,
                               batch_size=batch, augment=mode == "train", hyp=self.args,
                               rect=False, cache=False, stride=stride,
                               task="detect", data=self.data, prefix=f"{mode}: ")

    def check_applied_settings(self, _):
        names = ("train", "val")
        loaders = (self.train_loader, self.test_loader)
        counts = {name: len(loader.dataset) for name, loader in zip(names, loaders)}
        if self.required_counts is not None and counts != self.required_counts:
            raise ValueError(f"Ultralytics a chargé des effectifs inattendus : {counts}")
        loaded_labels = {
            name: {"boxes": sum(len(record["cls"]) for record in loader.dataset.labels),
                   "empty": sum(not len(record["cls"]) for record in loader.dataset.labels)}
            for name, loader in zip(names, loaders)
        }
        if self.dataset_audit is not None:
            expected_labels = {
                name: {"boxes": self.dataset_audit["objects_by_partition"][name],
                       "empty": self.dataset_audit["empty_labels_by_partition"].get(name, 0)}
                for name in names
            }
            if loaded_labels != expected_labels:
                raise ValueError(f"Le chargeur Ultralytics a modifié le nombre de boîtes ou de labels vides : {loaded_labels}")
        if self.batch_size != self.args.batch or self.accumulate != 1:
            raise ValueError("Le lot effectif ou l’accumulation diffère du protocole.")
        if self.device.type == "cuda" and bool(self.amp) != bool(self.args.amp):
            raise ValueError("Le contrôle de compatibilité Ultralytics a désactivé AMP.")
        if type(self.optimizer).__name__ != self.args.optimizer:
            raise ValueError("Optimiseur effectif différent de la configuration.")
        if any(not math.isclose(group["initial_lr"], self.args.lr0) for group in self.optimizer.param_groups):
            raise ValueError("Le LR initial effectif diffère de la configuration.")
        expected_decay = sorted((0.0, 0.0, self.args.weight_decay))
        if sorted(group["weight_decay"] for group in self.optimizer.param_groups) != expected_decay:
            raise ValueError("La pénalisation de poids effective diffère de la configuration.")
        applied = {
            "args": dict(vars(self.args)), "loaded_images": counts, "loaded_labels": loaded_labels,
            "device": str(self.device),
            "torch": torch.__version__, "cuda": torch.version.cuda, "numpy": np.__version__,
            "images_per_batch": int(self.batch_size), "accumulate": self.accumulate, "amp": bool(self.amp),
            "optimizer": type(self.optimizer).__name__, "start_epoch": self.start_epoch + 1,
            "geometrie": f"LetterBox {self.args.imgsz} carré, proportions conservées",
            "classes": dict(self.model.names),
            "optimizer_groups": [{k: g[k] for k in ("lr", "initial_lr", "weight_decay", "betas")}
                                 for g in self.optimizer.param_groups],
        }
        if self.device.type == "cuda":
            applied.update({"gpu": torch.cuda.get_device_name(self.device),
                            "gpu_total_bytes": torch.cuda.get_device_properties(self.device).total_memory})
        if self.resume_state is not None:
            self.scheduler.load_state_dict(self.resume_state["scheduler"])
            restore_rng(self.resume_state["rng"])
            write_json(self.save_dir / "resume.json", {
                "epoch_reprise": self.start_epoch + 1,
                "scheduler_last_epoch": self.scheduler.last_epoch,
                "optimizer_state_entries": len(self.optimizer.state),
                "ema_updates": self.ema.updates, "grad_scaler": self.scaler.state_dict(),
            })
            self.resume_state = None
        write_json(self.save_dir / "execution.json", applied)

    def start_epoch_measurement(self, _):
        self.measure_started = monotonic()
        self.batches_seen = 0
        self.last_heartbeat = self.measure_started
        history = run_epochs(self.save_dir)
        self.previous_epoch_row = history[-1] if history else None
        self.seconds_per_epoch = (sum(row["seconds"] for row in history) / len(history)) if history else None
        self.report_progress("train")
        self.train_loader.generator.manual_seed(self.args.seed * 10000 + self.epoch)
        self.train_loader.reset()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def check_batch_loss(self, _):
        if not bool(torch.isfinite(self.loss.detach()).all()):
            raise ValueError(f"Perte non finie à l’époque {self.epoch + 1}.")
        self.batches_seen += 1
        if self.progress_path and monotonic() - self.last_heartbeat >= 15:
            self.report_progress("train")
            self.last_heartbeat = monotonic()

    def report_progress(self, status, row=None):
        if self.progress_path is None:
            return
        target = self.pause_after or self.epochs
        latest = row or self.previous_epoch_row
        completed = latest["epoch"] if latest else 0
        remaining = max(0, (target - completed) * self.seconds_per_epoch) if self.seconds_per_epoch else None
        if remaining is not None and status in ("train", "validation"):
            remaining = max(0, remaining - (monotonic() - self.measure_started))
        data = {"status": status, "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "epoch": self.epoch + 1, "completed_epochs": completed,
                "budget_epochs": self.epochs, "stop_epoch": target, "batch": self.batches_seen,
                "batches_per_epoch": len(self.train_loader), "remaining_seconds": round(remaining) if remaining is not None else None,
                "seconds_per_epoch": self.seconds_per_epoch,
                "last_validation": {k: v for k, v in latest["metrics"].items() if k.startswith("metrics/")}
                if latest else {}}
        if row:
            data["amp_skipped_epoch"] = row["amp_skipped_epoch"]
        with TemporaryDirectory(dir=self.progress_path.parent) as folder:
            staged = Path(folder) / self.progress_path.name
            write_json(staged, data)
            staged.replace(self.progress_path)

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        if tuple(batch["img"].shape[-2:]) != (self.args.imgsz, self.args.imgsz):
            raise ValueError("La toile du batch doit être carrée à la résolution configurée.")
        return batch

    def validate(self):
        started = monotonic()
        self.report_progress("validation")
        metrics, native_fitness = super().validate()
        self.validation_seconds = monotonic() - started
        score = float(metrics[MAP_KEY])
        if not math.isfinite(score) or not math.isclose(score, float(native_fitness), abs_tol=1e-10):
            raise ValueError("Le fitness effectif ne correspond pas à la mAP50–95 de validation.")
        return metrics, score

    def save_metrics(self, metrics):
        self.epoch_metrics = {key: float(value) for key, value in metrics.items()}
        if not all(math.isfinite(value) for value in self.epoch_metrics.values()):
            raise ValueError("Métrique de validation ou d’entraînement non finie.")

    def save_model(self):
        elapsed = monotonic() - self.measure_started
        epoch = self.epoch + 1
        steps = [int(state["step"]) for state in self.optimizer.state.values() if "step" in state]
        history = run_epochs(self.save_dir)
        skipped = self.ema.updates - max(steps, default=0) if len(set(steps)) <= 1 else None
        previous_skipped = history[-1].get("amp_skipped_total") if history else 0
        skipped_epoch = skipped - previous_skipped if skipped is not None and previous_skipped is not None else None
        row = {"epoch": epoch, "seconds": round(elapsed, 3), "metrics": self.epoch_metrics,
               "validation_seconds": round(self.validation_seconds, 3),
               "ema_updates": self.ema.updates, "amp_scale": self.scaler.get_scale(),
               "optimizer_steps_min": min(steps, default=0), "optimizer_steps_max": max(steps, default=0),
               "amp_skipped_epoch": skipped_epoch, "amp_skipped_total": skipped,
               "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device)
               if self.device.type == "cuda" else None,
               "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device)
               if self.device.type == "cuda" else None}
        best = best_epoch([*history, row])
        state = {
            "epoch": self.epoch, "best_fitness": best["metrics"][MAP_KEY],
            "ema": deepcopy(self.ema.ema).float(), "updates": self.ema.updates,
            "model_state": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(), "scheduler": self.scheduler.state_dict(),
            "rng": rng_state(), "train_args": dict(vars(self.args)),
        }
        committed = persist_epoch(self.save_dir, state, row, torch.save)
        history.append(committed)
        refresh_run(self.save_dir, history)
        prune_checkpoints(self.save_dir, history)
        average = sum(r["seconds"] for r in history) / epoch
        self.seconds_per_epoch = average
        eta = round(((self.pause_after or self.epochs) - epoch) * average)
        status = "paused" if epoch == self.pause_after else "complete" if epoch == self.epochs else "saved"
        self.report_progress(status, committed)
        print(f"Époque validée {epoch}/{self.epochs} ({epoch / self.epochs:.0%}) · "
              f"reste estimé {eta} s · mAP50–95 {self.epoch_metrics[MAP_KEY]:.4f} · "
              f"AMP pas sautés : {skipped_epoch} · échelle : {self.scaler.get_scale():g}", flush=True)
        if self.on_epoch_committed is not None:
            try:
                self.on_epoch_committed(history)
            finally:
                restore_rng(state["rng"])
        if epoch == self.pause_after:
            raise PlannedPause(f"Pause volontaire après l’époque {epoch} sauvegardée.")

    def _load_checkpoint_state(self, checkpoint):
        super()._load_checkpoint_state(checkpoint)
        self.model.load_state_dict(checkpoint["model_state"], strict=True)
        self.resume_state = checkpoint

    def final_eval(self):
        # Les métriques sont calculées à chaque époque. Garder last.pt reprenable.
        return None
