"""Générateurs résiduels et discriminateurs locaux inspirés de CycleGAN."""

from torch import nn


def conv_block(source, target, kernel, stride=1, padding=0, leaky=False):
    return [nn.Conv2d(source, target, kernel, stride, padding),
            nn.InstanceNorm2d(target),
            nn.LeakyReLU(0.2) if leaky else nn.ReLU()]


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.ReflectionPad2d(1), *conv_block(channels, channels, 3),
            nn.ReflectionPad2d(1), nn.Conv2d(channels, channels, 3), nn.InstanceNorm2d(channels),
        )

    def forward(self, x):
        return x + self.layers(x)


def generator(width, blocks):
    layers = [nn.ReflectionPad2d(3), *conv_block(3, width, 7),
              *conv_block(width, 2 * width, 3, 2, 1),
              *conv_block(2 * width, 4 * width, 3, 2, 1)]
    layers.extend(ResidualBlock(4 * width) for _ in range(blocks))
    for source, target in ((4 * width, 2 * width), (2 * width, width)):
        layers.extend([nn.Upsample(scale_factor=2, mode="nearest"),
                       *conv_block(source, target, 3, padding=1)])
    return nn.Sequential(*layers, nn.ReflectionPad2d(3), nn.Conv2d(width, 3, 7), nn.Tanh())


def discriminator(width):
    return nn.Sequential(
        nn.Conv2d(3, width, 4, 2, 1), nn.LeakyReLU(0.2),
        *conv_block(width, 2 * width, 4, 2, 1, leaky=True),
        *conv_block(2 * width, 4 * width, 4, 2, 1, leaky=True),
        *conv_block(4 * width, 8 * width, 4, 1, 1, leaky=True),
        nn.Conv2d(8 * width, 1, 4, 1, 1),
    )


def build_networks(width, blocks):
    networks = nn.ModuleDict({
        "G_AB": generator(width, blocks), "G_BA": generator(width, blocks),
        "D_A": discriminator(width), "D_B": discriminator(width),
    })
    for layer in networks.modules():
        if isinstance(layer, nn.Conv2d):
            nn.init.normal_(layer.weight, mean=0, std=0.02)
            nn.init.zeros_(layer.bias)
    return networks
