from pytagi.stealth.module import Layer, Module


class Sequential(Module):
    """A chain of layers and Modules: the output of each is the input of the
    next. They are named "0", "1", ... as in torch.nn.Sequential."""

    def __init__(self, *layers: Layer | Module):
        self.layers = layers

    def named_children(self):
        return [(str(i), layer) for i, layer in enumerate(self.layers)]

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
