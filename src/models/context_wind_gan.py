from __future__ import annotations

from torch import nn

from .discriminator import WindProfileDiscriminator
from .generator import ContextWindGenerator


class ContextWindGAN(nn.Module):
    def __init__(self, generator: ContextWindGenerator, discriminator: WindProfileDiscriminator) -> None:
        super().__init__()
        self.generator = generator
        self.discriminator = discriminator
