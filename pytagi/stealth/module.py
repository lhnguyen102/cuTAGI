import json
import weakref

import cutagi_stealth
import numpy as np

from pytagi.stealth.graph import add_fan_out, graph_text
from pytagi.stealth.moments import (
    Moments,
    MomentsDelta,
    TracedMoments,
    record_call,
)
from pytagi.stealth.observation import ObservationModel


class Layer:
    """A layer: one node of the graph. Inside Module.forward, calling it on
    one or more TracedMoments records the node and returns its output."""

    _cpp_backend: cutagi_stealth.Layer

    def __call__(self, *inputs: TracedMoments) -> TracedMoments:
        return record_call(self._cpp_backend, inputs)


class Module:
    """A net: layers and Modules set as attributes, and a forward() that
    calls them and the primitives of TracedMoments, as torch.nn.Module.

    Calling the net on arrays runs it. The first call for some input shapes,
    in train or eval mode, traces forward on TracedMoments and plans the
    buffers; later calls with the same shapes, mode and keep_edges reuse the
    plan, so forward must not branch on data. Inside the forward of another Module,
    calling it records its layers.

    A layer with parameters runs at most once per forward pass. A subclass
    does not need to call Module.__init__.
    """

    def forward(self, *inputs: TracedMoments):
        """Returns a TracedMoments, or a tuple of them for several outputs."""
        raise NotImplementedError

    def named_children(self) -> list[tuple[str, "Layer | Module"]]:
        """The public attributes that are layers or Modules, in the order
        they were set."""
        return [
            (name, value)
            for name, value in vars(self).items()
            if not name.startswith("_") and isinstance(value, (Layer, Module))
        ]

    def named_layers(self, prefix: str = ""):
        """(path, layer) of every layer, depth first: "block.linear"."""
        for name, child in self.named_children():
            if isinstance(child, Module):
                yield from child.named_layers(f"{prefix}{name}.")
            else:
                yield prefix + name, child

    def __call__(self, *inputs):
        """Inside a forward: records the layers on the TracedMoments inputs.

        Otherwise runs the net: net(mu_x) or net(mu_x, var_x) for one input,
        net(Moments, Moments, ...) for one Moments per input; a missing var
        is zero. Returns Moments, or a tuple of Moments for several outputs.
        """
        if inputs and isinstance(inputs[0], TracedMoments):
            return self.forward(*inputs)
        if all(isinstance(x, Moments) for x in inputs):
            pairs = [(x.mu, x.var) for x in inputs]
        else:
            mu_x, var_x = inputs if len(inputs) == 2 else (*inputs, None)
            pairs = [(mu_x, var_x)]
        outputs = tuple(
            Moments(*output) for output in self._backend.forward(pairs)
        )
        self._outputs = outputs
        return outputs[0] if len(outputs) == 1 else outputs

    @property
    def _backend(self) -> cutagi_stealth.Net:
        backend = vars(self).get("_net")
        if backend is None:
            layers = [
                (path, layer._cpp_backend)
                for path, layer in self.named_layers()
            ]
            # A weak reference: the C++ Net cannot take part in Python's
            # cycle collection, so a strong one would keep the module alive.
            module = weakref.ref(self)
            backend = cutagi_stealth.Net(
                layers, lambda shapes: module()._trace(shapes)
            )
            self._net = backend
        return backend

    def _trace(self, input_shapes):
        tracer = cutagi_stealth.Tracer()
        inputs = [
            TracedMoments(tracer, tracer.input(shape)) for shape in input_shapes
        ]
        outputs = self.forward(*inputs)
        if not isinstance(outputs, tuple):
            outputs = (outputs,)
        for output in outputs:
            tracer.output(output._edge)
        return tracer.finish()

    def to_device(self, device: str):
        """Moves the parameters to "cpu" or "cuda". A new net is on the CPU."""
        self._backend.to_device(device)
        self._device = device

    @property
    def device(self) -> str:
        """ "cpu" or "cuda": where the parameters are."""
        return vars(self).get("_device", "cpu")

    def train(self):
        """Forward passes from now on are for training. The default."""
        self._backend.train()

    def eval(self):
        """Forward passes from now on are for evaluation: no observe,
        set_delta_z or backward after them, and they keep fewer buffers."""
        self._backend.eval()

    @property
    def output_shape(self) -> tuple[int, ...] | None:
        """Shape of the output of the last forward pass; of the first output
        if there were several."""
        outputs = vars(self).get("_outputs")
        return outputs[0].mu.shape if outputs else None

    def graph(self, format: str = "text") -> str:
        """The nodes that the last forward pass ran, in call order, with the
        edge each one writes: #0 is the first net input.

        A node is named by the path of its layer; "<path>#<id>" if the layer
        runs at several nodes, "<kind>#<id>" for a primitive or a net input.

        Args:
            format: "text", a table for print, or "json": {"nodes": [{id,
                name, layer, reads, shape, kernel, params}], "outputs": [id],
                "fan_out": [{id, readers}]}. fan_out holds the edges that are
                read more than once, by nodes (readers) or as a net output
                (outputs): backward sums the deltas that reach them.
        """
        if format not in ("text", "json"):
            raise ValueError(f"graph: format is text or json, not {format}")
        graph = add_fan_out(self._backend.graph())
        return json.dumps(graph) if format == "json" else graph_text(graph)

    @property
    def keep_edges(self) -> bool:
        """Whether forward passes from now on keep the moments of every node
        for inspect. Off by default: nodes share buffers. The buffers
        do not shrink when it is turned off."""
        return self._backend.keep_edges

    @keep_edges.setter
    def keep_edges(self, value: bool):
        self._backend.keep_edges = value

    def inspect(self, name: str) -> Moments:
        """Moments that the last forward pass gave the node that graph()
        lists under this name; backward and step do not change them. Set
        keep_edges before that forward pass."""
        return Moments(*self._backend.inspect(name))

    @property
    def debug_plan_builds(self) -> int:
        """Number of plans traced and built so far."""
        return self._backend.debug_plan_builds

    @property
    def debug_buffer_bytes(self) -> int:
        """Bytes of the buffers that hold the edges between layers and their
        deltas, shared by all plans."""
        return self._backend.debug_buffer_bytes

    @property
    def output_z_buffer(self) -> "Module":
        """The net itself: legacy scripts pass it to OutputUpdater."""
        return self

    @property
    def input_delta_z_buffer(self) -> "Module":
        """The net itself: legacy scripts pass it to OutputUpdater."""
        return self

    @property
    def input_state_update(self) -> bool:
        """Whether backward also computes input_delta. Off by default."""
        return self._backend.input_state_update

    @input_state_update.setter
    def input_state_update(self, value: bool):
        self._backend.input_state_update = value

    def observe(self, y, model: ObservationModel | None = None):
        """Sets the output deltas of the last forward pass from observations.

        net.observe(y, model): the net has one output, observed as y.
        net.observe({output: (y, model), ...}): each key is an output that
        the last forward pass returned; an output left out gets delta 0.
        """
        if model is not None:
            self._backend.observe(model._make(y))
            return
        outputs = vars(self).get("_outputs", ())
        observations = []
        for output, (y_output, output_model) in y.items():
            index = next(
                (i for i, o in enumerate(outputs) if o is output), None
            )
            if index is None:
                raise ValueError(
                    "observe: a key is not an output of the last forward pass"
                )
            observations.append((index, output_model._make(y_output)))
        self._backend.observe(observations)

    def set_delta_z(self, delta_mu: np.ndarray, delta_var: np.ndarray):
        """Sets the output delta of the last forward pass, in its shape. The
        net has one output."""
        self._backend.set_delta_z(delta_mu, delta_var)

    def backward(self):
        """Computes the parameter deltas from the output deltas."""
        self._backend.backward()

    def input_delta(self) -> MomentsDelta | tuple[MomentsDelta, ...]:
        """Delta of the net input from the last backward pass; a tuple of
        them for several inputs."""
        deltas = tuple(
            MomentsDelta(*delta) for delta in self._backend.input_delta()
        )
        return deltas[0] if len(deltas) == 1 else deltas

    def step(self):
        """Adds the parameter deltas of the last backward pass."""
        self._backend.step()

    def set_cap_factor(self, cap_factor: float):
        """Clips each parameter delta of step to sqrt(var) / cap_factor.

        By default cap_factor comes from the batch size: 0.1 for one sample,
        2 below 256, 3 from 256 on. 0 restores that default.
        """
        self._backend.set_cap_factor(cap_factor)

    def set_var_decay(self, tau: float, min_gain: float = 0.0):
        """Decays the weight variance of every layer but the readouts, the
        layers with parameters that feed no other one, as
        var_w(n) = var_w(0) / (1 + n / tau), n = number of steps.

        Args:
            tau: Decay timescale in steps. 0 disables the decay.
            min_gain: The decay stops once var_w(n) / var_w(0) reaches
                min_gain. 0 means no floor.
        """
        self._backend.set_var_decay(tau, min_gain)

    def state_dict(self) -> dict[str, np.ndarray]:
        """Parameters in layer order, named by layer path plus ".mu" or
        ".var", as torch names them: "0.weight.mu" of shape (out, in)."""
        return self._backend.state_dict()

    def load_state_dict(self, state_dict: dict[str, np.ndarray]):
        """Raises ValueError, and changes nothing, if a name is missing or
        unexpected or a shape differs."""
        self._backend.load_state_dict(state_dict)
