"""Brancher le CycleGAN officiel au suivi et à la validation AquaVision."""

import importlib
import math
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace

import torch


def official_model(upstream, config):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(upstream), *args], text=True).strip()

    if git("rev-parse", "HEAD") != config["upstream_commit"] or git("status", "--porcelain"):
        raise ValueError("Checkout officiel différent du commit épinglé ou modifié.")
    sys.path.insert(0, str(upstream.resolve()))
    module = importlib.import_module("models.cycle_gan_model")
    if not module.__file__ or not Path(module.__file__).resolve().is_relative_to(upstream.resolve()):
        raise ImportError("Le module CycleGAN ne provient pas du checkout officiel.")
    return module.CycleGANModel


class ReferenceTrainer:
    def __init__(self, config, device, upstream, run):
        self.config, self.device = config, device
        random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        opt = SimpleNamespace(
            isTrain=True, continue_train=False, device=device, checkpoints_dir=str(run),
            name="upstream", preprocess="resize", direction="AtoB", input_nc=3, output_nc=3,
            ngf=config["generator_width"], ndf=config["discriminator_width"],
            netG=config["generator"], netD=config["discriminator"], n_layers_D=3,
            norm="instance", no_dropout=True, init_type="normal", init_gain=0.02,
            pool_size=config["pool_size"], gan_mode="lsgan", lr=config["learning_rate"],
            beta1=0.5, lambda_A=config["lambda_A"], lambda_B=config["lambda_B"],
            lambda_identity=config["lambda_identity"], lr_policy="linear", epoch_count=1,
            n_epochs=config["constant_epochs"], n_epochs_decay=config["decay_epochs"], verbose=False,
        )
        self.model = official_model(upstream, config)(opt)
        # Même initialisation officielle, avec choix explicite de l'appareil.
        # init_net() en amont sélectionne CUDA dès qu'il est disponible.
        networks = importlib.import_module("models.networks")
        for name in self.model.model_names:
            network = getattr(self.model, f"net{name}").to(device)
            networks.init_weights(network, opt.init_type, opt.init_gain)
        self.model.print_networks(opt.verbose)
        torch.backends.cudnn.benchmark = False
        self.net = torch.nn.ModuleDict({key: getattr(self.model, f"net{key}")
                                        for key in self.model.model_names})
        self.generators = self.model.optimizer_G
        self.discriminators = self.model.optimizer_D
        # Adam existe avant le déplacement dans le constructeur officiel.
        # Rattacher ses groupes aux paramètres réellement utilisés, avant tout état.
        self.generators.param_groups[0]["params"] = list(self.net["G_A"].parameters()) + list(
            self.net["G_B"].parameters())
        self.discriminators.param_groups[0]["params"] = list(self.net["D_A"].parameters()) + list(
            self.net["D_B"].parameters())
        self.model.schedulers = [networks.get_scheduler(optimizer, opt)
                                 for optimizer in self.model.optimizers]
        self.schedulers = dict(zip(("G", "D"), self.model.schedulers))
        self.generators.register_step_pre_hook(self.check_gradients)
        self.discriminators.register_step_pre_hook(self.check_gradients)

    def check_gradients(self, optimizer, args, kwargs):
        parameters = [p for group in optimizer.param_groups for p in group["params"]]
        names = ("loss_G",) if optimizer is self.generators else ("loss_D_A", "loss_D_B")
        values = [getattr(self.model, name).detach() for name in names]
        if any(p.grad is None for p in parameters) or not torch.stack([
            *(torch.isfinite(p.grad).all() for p in parameters),
            *(torch.isfinite(value).all() for value in values),
        ]).all().item():
            raise FloatingPointError("Perte ou gradient officiel absent ou non fini.")

    @property
    def validation_generator(self):
        return self.net["G_A"]

    def step(self, a, b):
        self.net.train()
        self.model.set_input({"A": a, "B": b, "A_paths": []})
        self.model.optimize_parameters()
        numbers = {"G_total": self.model.loss_G.detach().item(), **{
            key: getattr(self.model, f"loss_{key}").detach().item() for key in self.model.loss_names
        }}
        if not all(math.isfinite(value) for value in numbers.values()):
            raise FloatingPointError(f"Pertes non finies : {numbers}")
        return numbers

    def state(self):
        return {
            "networks": self.net.state_dict(),
            "generators": self.generators.state_dict(),
            "discriminators": self.discriminators.state_dict(),
            "schedulers": {key: scheduler.state_dict() for key, scheduler in self.schedulers.items()},
            "pools": {key: [image.detach().cpu() for image in getattr(self.model, key).images]
                      for key in ("fake_A_pool", "fake_B_pool")},
            "torch_rng": torch.get_rng_state(),
            "python_rng": random.getstate(),
            "cuda_rng": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
        }

    def restore(self, state):
        self.net.load_state_dict(state["networks"])
        self.generators.load_state_dict(state["generators"])
        self.discriminators.load_state_dict(state["discriminators"])
        for key, scheduler in self.schedulers.items():
            scheduler.load_state_dict(state["schedulers"][key])
        for key, images in state["pools"].items():
            pool = getattr(self.model, key)
            if len(images) > pool.pool_size:
                raise ValueError("Mémoire d'images incompatible avec ce profil.")
            pool.images = [image.to(self.device) for image in images]
            pool.num_imgs = len(images)
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["python_rng"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], self.device)
