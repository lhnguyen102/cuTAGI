"""Legacy blocks for old scripts. A new net writes the skip in the forward
of a Module: return self.main(x) + x."""

from pytagi.stealth.module import Layer, Module
from pytagi.stealth.sequential import Sequential


class LayerBlock(Sequential):
    """A chain of layers: Sequential under its legacy name."""


class ResNetBlock(Module):
    """main_block(x) + shortcut(x), or + x without a shortcut."""

    def __init__(
        self, main_block: Layer | Module, shortcut: Layer | Module | None = None
    ):
        self.main_block = main_block
        self.shortcut = shortcut

    def forward(self, x):
        skip = x if self.shortcut is None else self.shortcut(x)
        return self.main_block(x) + skip
