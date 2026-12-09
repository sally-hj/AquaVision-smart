"""Pilote V2 train/validation : protocole, gradients initiaux et revue aveugle."""

import argparse
import csv
import json
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aquavision.data.archives import sha256
from aquavision.data.cyclegan import display_image, epoch_paths, frozen_uieb, load_image
from aquavision.losses.cyclegan import generator_losses
from aquavision.models.cyclegan import generator
from aquavision.training.cyclegan import Trainer


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_rows(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def settings(spec):
    base = read(ROOT / "configs/phase_02_100_epochs.json")
    base.pop("lr_schedule")
    base.update(epochs=spec["epochs"], milestone_epochs=[])
    if any(base[key] != spec[key] for key in ("seed", "batch_size", "learning_rate")):
        raise ValueError("Les réglages communs diffèrent de ceux du protocole.")
    return {label: {**base, "weights": {**base["weights"], "edges": weight}}
            for label, weight in spec["edges"].items()}


def probe(configs, domains, count, device):
    trainer = Trainer(configs["A"], "V2", device)
    digest = trainer.initialization_digest()
    if digest != Trainer(configs["B"], "V2", device).initialization_digest():
        raise ValueError("Les quatre réseaux ne partagent pas la même initialisation.")
    for name in ("D_A", "D_B"):
        trainer.net[name].requires_grad_(False)
    params_ab = tuple(trainer.net["G_AB"].parameters())
    params_ba = tuple(trainer.net["G_BA"].parameters())
    params = params_ab + params_ba
    paths_a, paths_b = epoch_paths(domains, configs["A"]["seed"], 0)
    rows = []
    for index, (path_a, path_b) in enumerate(zip(paths_a[:count], paths_b[:count]), 1):
        a, b = [load_image(path).unsqueeze(0).to(device) for path in (path_a, path_b)]
        _, terms, _, _ = generator_losses(trainer.net, a, b, "V2", configs["A"]["weights"])
        for name, term in terms.items():
            gradients = torch.autograd.grad(term, params, retain_graph=True)
            squares = torch.stack([grad.detach().square().sum() for grad in gradients])
            norm_ab = squares[:len(params_ab)].sum().sqrt().item()
            norm_ba = squares[len(params_ab):].sum().sqrt().item()
            norm = float(np.hypot(norm_ab, norm_ba))
            raw = term.item()
            weights = [configs[key]["weights"][name] for key in ("A", "B")]
            if not np.isfinite([raw, norm]).all() or (name == "edges" and min(norm_ab, norm_ba) <= 0):
                raise ValueError(f"Diagnostic de gradient inattendu : {name}, lot {index}")
            rows.append(dict(batch=index, train_a=path_a.name, train_b=path_b.name, term=name,
                             raw=raw, raw_grad_l2=norm, raw_grad_l2_G_AB=norm_ab,
                             raw_grad_l2_G_BA=norm_ba, weighted_A=raw * weights[0],
                             weighted_B=raw * weights[1], grad_l2_A=norm * weights[0],
                             grad_l2_B=norm * weights[1]))
    if digest != trainer.initialization_digest():
        raise ValueError("Les poids ont changé pendant la mesure.")
    return digest, rows


def final_model(path, config, plan, steps, run_id):
    state = torch.load(path, map_location="cpu", weights_only=True)
    identity = state["identity"]
    if (state["step"] != steps or identity["config"] != config
            or identity["variant"] != "V2" or identity["mode"] != "full"
            or identity["commit"] != plan["commit"] or identity["run_id"] != run_id
            or identity["frozen_folder"] != plan["frozen_folder"]
            or state["sessions"][0].get("initial_weights_sha256") != plan["initial_weights_sha256"]):
        raise ValueError(f"Checkpoint final incohérent : {path}")
    model = generator(config["model_width"], config["residual_blocks"])
    model.load_state_dict({key.removeprefix("G_AB."): value
                           for key, value in state["trainer"]["networks"].items()
                           if key.startswith("G_AB.")})
    return model.eval()


@torch.inference_mode()
def compare(output, domains, models, plan, metric_config):
    rows, key, ratings = [], [], []
    pictures = {}
    for identifier, raw, reference in domains["val"]:
        tensor = load_image(raw)
        ref = display_image(load_image(reference))
        conditions = {"raw": display_image(tensor)}
        for label, model in models.items():
            prediction = model(tensor.unsqueeze(0))[0]
            if not torch.isfinite(prediction).all():
                raise FloatingPointError(f"Sortie non finie : {identifier} / {label}")
            conditions[label] = display_image(prediction)
        scores = {}
        for label, picture in conditions.items():
            pixels, target = np.asarray(picture), np.asarray(ref)
            scores[label] = {
                "psnr": float(peak_signal_noise_ratio(target, pixels, data_range=255)),
                "ssim": float(structural_similarity(target, pixels, **metric_config["ssim"])),
            }
        rows.append({"id": identifier,
                     **{f"{label}_{name}": value for label, values in scores.items()
                        for name, value in values.items()},
                     **{f"delta_B_A_{name}": scores["B"][name] - scores["A"][name]
                        for name in ("psnr", "ssim")}})
        if identifier in plan["visual_ids"]:
            pictures[identifier] = (conditions, ref)

    rng = random.Random(plan["spec"]["visual_seed"] + 1)
    positions = [False, True] * (len(plan["visual_ids"]) // 2)
    rng.shuffle(positions)
    for number, (identifier, swap) in enumerate(zip(plan["visual_ids"], positions), 1):
        order = ("B", "A") if swap else ("A", "B")
        conditions, ref = pictures[identifier]
        sheet = Image.new("RGB", (512, 152), "white")
        draw = ImageDraw.Draw(sheet)
        for col, (title, picture) in enumerate(zip(
            ("Brute", "X", "Y", "Reference"),
            (conditions["raw"], conditions[order[0]], conditions[order[1]], ref),
        )):
            draw.text((128 * col + 3, 3), title, fill="black")
            sheet.paste(picture, (128 * col, 24))
        sheet.save(output / f"aveugle-{number:02}.png")
        key.append(dict(planche=number, id=identifier, X=order[0], Y=order[1]))
        ratings.append(dict(planche=number, details_X_Y="", halos_X_Y="",
                            bruit_X_Y="", couleurs_X_Y="", preference_X_Y_egal="", notes=""))
    write_rows(output / "grille_aveugle.csv", ratings)
    write_rows(output / "cle_A_B_a_ouvrir_apres_revue.csv", key)
    write_rows(output / "scores_par_image.csv", rows)
    means = {}
    for field in rows[0].keys() - {"id"}:
        values = np.array([row[field] for row in rows])
        means[field] = float(values.mean()) if np.isfinite(values).all() else None
    criteria = plan["spec"]["decision"]
    delta_s, delta_p = means["delta_B_A_ssim"], means["delta_B_A_psnr"]
    write(output / "summary.json", {
        "pairs": len(rows), "final_step": plan["spec"]["steps"], "means": means,
        "numerical_criteria_met": delta_s is not None and delta_p is not None
        and delta_s >= criteria["min_ssim_gain"] and delta_p >= -criteria["max_psnr_drop_db"],
        "visual_review_required": True,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train", "compare"))
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=("A", "B"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    changed = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "src", "scripts", "configs"], cwd=ROOT, text=True,
    )
    if changed.strip():
        parser.error("Publier le code et les configurations avant le pilote.")
    spec = read(ROOT / "configs/pilot_v2_edges.json")
    if (spec["epochs"], spec["batch_size"], spec["steps"], spec["visual_sample_size"]) != (5, 1, 1600, 12):
        parser.error("Le budget ou le nombre de vignettes ne correspond pas au pilote.")

    configs = settings(spec)
    digest = configs["A"]["manifest_sha256"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    output = args.output
    if args.stage == "prepare":
        if not torch.cuda.is_available():
            parser.error("Choisir un GPU Colab pour la mesure des gradients.")
        domains = frozen_uieb(args.frozen, digest)
        assert len(domains["A"]) == len(domains["B"]) == 320 and len(domains["val"]) == 100
        visual_ids = random.Random(spec["visual_seed"]).sample(
            sorted(item[0] for item in domains["val"]), spec["visual_sample_size"])
        initial_hash, rows = probe(configs, domains, spec["probe_batches"], torch.device("cuda", 0))
        output.mkdir(parents=True, exist_ok=False)
        for label, cfg in configs.items():
            write(output / f"config-{label}.json", cfg)
        write_rows(output / "probe_gradients.csv", rows)
        write(output / "plan.json", {"commit": commit, "spec": spec, "visual_ids": visual_ids,
                                     "manifest_sha256": digest, "frozen_folder": args.frozen.name,
                                     "initial_weights_sha256": initial_hash,
                                     "probe_gpu": torch.cuda.get_device_name(0),
                                     "configs": {k: sha256(output / f"config-{k}.json") for k in configs}})
        print("Plan et gradients :", output)
        return
    plan = read(output / "plan.json")
    if (plan["commit"] != commit or plan["spec"] != spec or plan["manifest_sha256"] != digest
            or plan["frozen_folder"] != args.frozen.name
            or any(plan["configs"][label] != sha256(output / f"config-{label}.json")
                   or read(output / f"config-{label}.json") != cfg for label, cfg in configs.items())):
        parser.error("Code, gel ou configuration différents du plan sauvegardé.")
    if args.stage == "train":
        if args.arm is None:
            parser.error("Indiquer --arm A ou --arm B.")
        command = [sys.executable, str(ROOT / "scripts/train_cyclegan.py"),
                   "--frozen", str(args.frozen), "--config", str(output / f"config-{args.arm}.json"),
                   "--variant", "V2", "--mode", "full", "--run-root", str(output),
                   "--run-id", spec["run_ids"][args.arm],
                   "--initial-sha256", plan["initial_weights_sha256"]]
        subprocess.run(command + (["--resume"] if args.resume else []), check=True)
        return
    domains = frozen_uieb(args.frozen, digest)
    paths = {key: output / f"full-V2-{run_id}" / "latest.pt"
             for key, run_id in spec["run_ids"].items()}
    models = {key: final_model(path, configs[key], plan, spec["steps"], spec["run_ids"][key])
              for key, path in paths.items()}
    destination = output / "comparaison"
    destination.mkdir(exist_ok=False)
    compare(destination, domains, models, plan, read(ROOT / "configs/phase_03.json"))
    write(destination / "provenance.json", {"plan_sha256": sha256(output / "plan.json"),
                                           "checkpoints": {key: sha256(path) for key, path in paths.items()}})
    print("Comparaison :", destination)


if __name__ == "__main__":
    main()
