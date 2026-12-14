"""État lisible et verrou de session pour une série d’entraînements Kaggle."""

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

from aquavision.data.preparation import write_json


@contextmanager
def series_lock(base):
    with (base / ".serie-yolo.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Une série YOLO est déjà active dans cette session.") from error
        yield lock.fileno()


def progress_point(condition, seeds, epochs, complete, seed, phase, point, rate=None):
    finished = len(complete)
    current = point.get("completed_epochs", 0)
    batches = point.get("batches_per_epoch", 0)
    partial = 0.0
    if point.get("status") in ("train", "validation") and batches:
        partial = min(1.0, point.get("batch", 0) / batches)
    total = len(seeds) * epochs
    trained = min(total, finished * epochs + min(epochs, current + partial))
    pending = len(seeds) - finished - (seed is not None)
    remaining = point.get("remaining_seconds")
    rate = rate or point.get("seconds_per_epoch")
    if remaining is not None and current < epochs and remaining > 0:
        rate = remaining / max(1, epochs - current - partial)
    if phase == "complete":
        eta = 0
    elif rate is not None:
        current_eta = remaining if remaining is not None else max(0, epochs - current - partial) * rate
        eta = round(max(0, pending) * epochs * rate + (current_eta if seed is not None else 0))
    else:
        eta = None
    return {
        "condition": condition, "seeds": seeds, "verified_seeds": list(complete),
        "seed": seed, "phase": phase, "epoch": point.get("epoch"), "epochs_per_seed": epochs,
        "completed_epochs_current": current, "batch": point.get("batch"),
        "last_validation": point.get("last_validation", {}),
        "overall_percent": round(100 * trained / total, 2),
        "remaining_epoch_seconds_estimate": eta,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trainer_updated_at_utc": point.get("updated_at_utc"),
    }


def publish_progress(path, state):
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        write_json(staged, state)
        staged.replace(path)
