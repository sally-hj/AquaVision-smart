"""Objectif non apparié et termes additionnels différentiables."""

from torch.nn import functional as F


def adversarial(scores, real):
    return (scores - float(real)).square().mean()


def edge_loss(source, generated):
    def luminance(image):
        return 0.299 * image[:, 0] + 0.587 * image[:, 1] + 0.114 * image[:, 2]

    x, y = luminance(source), luminance(generated)
    return (F.l1_loss(x[:, :, 1:] - x[:, :, :-1], y[:, :, 1:] - y[:, :, :-1])
            + F.l1_loss(x[:, 1:] - x[:, :-1], y[:, 1:] - y[:, :-1])) / 2


def color_loss(generated, target_domain):
    # Compare des statistiques globales, sans alignement spatial ni paire d'images.
    def chroma(image):
        means = image.mean(dim=(0, 2, 3))
        return means - means.mean()

    return F.l1_loss(chroma(generated), chroma(target_domain))


def generator_losses(net, a, b, variant, weights):
    fake_b, fake_a = net["G_AB"](a), net["G_BA"](b)
    terms = {
        "adversarial": adversarial(net["D_B"](fake_b), True)
        + adversarial(net["D_A"](fake_a), True),
        "cycle": F.l1_loss(net["G_BA"](fake_b), a) + F.l1_loss(net["G_AB"](fake_a), b),
        "identity": F.l1_loss(net["G_AB"](b), b) + F.l1_loss(net["G_BA"](a), a),
    }
    if variant in ("V2", "V3"):
        terms["edges"] = edge_loss(a, fake_b) + edge_loss(b, fake_a)
    if variant == "V3":
        terms["color"] = color_loss(fake_b, b) + color_loss(fake_a, a)
    total = sum(value * weights[name] for name, value in terms.items())
    return total, terms, fake_a, fake_b


def discriminator_loss(net, a, b, fake_a, fake_b):
    losses = {}
    for domain, real, fake in (("A", a, fake_a), ("B", b, fake_b)):
        discriminator = net[f"D_{domain}"]
        losses[f"D_{domain}"] = 0.5 * (adversarial(discriminator(real), True)
                                      + adversarial(discriminator(fake.detach()), False))
    return losses
