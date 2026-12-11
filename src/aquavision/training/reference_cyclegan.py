"""Brancher le CycleGAN officiel au suivi et à la validation AquaVision."""

import importlib
import math
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace

import torch

from aquavision.losses.cyclegan import color_loss, edge_loss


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


def with_regularization(model_class, edge_weight, color_weight=None):
    class RegularizedCycleGAN(model_class):
        def generator_objectives(self):
            # Adapté de CycleGANModel.backward_G au commit épinglé.
            # Copyright (c) 2017 Jun-Yan Zhu et Taesung Park, voir third_party/cyclegan/LICENSE.
            self.idt_A = self.netG_A(self.real_B)
            self.idt_B = self.netG_B(self.real_A)
            self.loss_idt_A = self.criterionIdt(self.idt_A, self.real_B) * self.opt.lambda_B * self.opt.lambda_identity
            self.loss_idt_B = self.criterionIdt(self.idt_B, self.real_A) * self.opt.lambda_A * self.opt.lambda_identity
            self.loss_G_A = self.criterionGAN(self.netD_A(self.fake_B), True)
            self.loss_G_B = self.criterionGAN(self.netD_B(self.fake_A), True)
            self.loss_cycle_A = self.criterionCycle(self.rec_A, self.real_A) * self.opt.lambda_A
            self.loss_cycle_B = self.criterionCycle(self.rec_B, self.real_B) * self.opt.lambda_B
            base = (self.loss_G_A + self.loss_G_B + self.loss_cycle_A + self.loss_cycle_B
                    + self.loss_idt_A + self.loss_idt_B)
            self.loss_edges_AB = edge_loss(self.real_A, self.fake_B)
            self.loss_edges_BA = edge_loss(self.real_B, self.fake_A)
            return base

        def color_objectives(self):
            self.loss_color_AB = color_loss(self.fake_B, self.real_B)
            self.loss_color_BA = color_loss(self.fake_A, self.real_A)

        def backward_G(self):
            base = self.generator_objectives()
            self.loss_G = base + edge_weight * (self.loss_edges_AB + self.loss_edges_BA)
            if color_weight is not None:
                self.color_objectives()
                self.loss_G = self.loss_G + color_weight * (self.loss_color_AB + self.loss_color_BA)
            self.loss_G.backward()

    return RegularizedCycleGAN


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
        model_class = official_model(upstream, config)
        if "edge_weight" in config:
            model_class = with_regularization(model_class, config["edge_weight"], config.get("color_weight"))
        self.model = model_class(opt)
        if "edge_weight" in config:
            self.model.loss_names.extend(("edges_AB", "edges_BA"))
        if "color_weight" in config:
            self.model.loss_names.extend(("color_AB", "color_BA"))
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

    def audit_regularizer(self, a, b, term):
        """Normes L2 réelles sur chaque générateur, sans mise à jour des poids."""
        self.net.train()
        model = self.model
        model.set_input({"A": a, "B": b, "A_paths": []})
        try:
            model.forward()
            base = model.generator_objectives()
            if term == "color":
                base = base + self.config["edge_weight"] * (model.loss_edges_AB + model.loss_edges_BA)
                model.color_objectives()
            weight = self.config[f"{term}_weight"]
            prefix = "edges" if term == "edge" else "color"
            result = {"weight": weight, "base_G": base.item(), "directions": {}}
            for name, net in (("AB", self.net["G_A"]), ("BA", self.net["G_B"])):
                parameters = tuple(net.parameters())
                loss = getattr(model, f"loss_{prefix}_{name}")
                weighted = loss * weight
                term_grads = torch.autograd.grad(weighted, parameters, retain_graph=True)
                base_grads = torch.autograd.grad(base, parameters, retain_graph=True)
                term_norm = sum(g.detach().double().square().sum() for g in term_grads).sqrt().item()
                base_norm = sum(g.detach().double().square().sum() for g in base_grads).sqrt().item()
                values = (loss.item(), weighted.item(), term_norm, base_norm)
                if not all(math.isfinite(value) for value in (*values, result["base_G"])) or term_norm <= 0:
                    raise FloatingPointError(f"Gradient {term} invalide dans la direction {name} : {values}")
                result["directions"][name] = dict(zip(
                    (f"{term}_loss", "weighted_loss", f"{term}_gradient_l2", "base_gradient_l2"), values))
                result["directions"][name]["gradient_ratio"] = term_norm / base_norm if base_norm else None
            return result
        finally:
            # Libérer le graphe de la mesure avant la première mise à jour.
            for name in ("fake_A", "fake_B", "rec_A", "rec_B", "idt_A", "idt_B",
                         *(f"loss_{name}" for name in model.loss_names)):
                if hasattr(model, name):
                    delattr(model, name)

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
