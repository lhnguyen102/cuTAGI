"""net.graph() and net.inspect(name) (design sec 5.6, 5.8)."""

import json
import unittest
from test.stealth.blocks.test_fanout import Residual, normal
from test.stealth.devices import requires_cuda
from test.stealth.ref64 import linear as ref64
from test.stealth.tolerance import (
    assert_bit_equal,
    assert_mu_close,
    assert_var_close,
    largest_product_per_row,
)

import numpy as np

from pytagi.stealth import Linear, Module, Moments, ReLU


def batch(*shape):
    """Input moments and output delta (dmu, dvar) of one shape."""
    rng = np.random.default_rng(0)
    x = Moments(normal(rng, *shape), normal(rng, *shape) ** 2)
    return x, (normal(rng, *shape), -(normal(rng, *shape) ** 2))


class Nested(Module):
    """Runs one ReLU at two nodes and returns the edge that both read."""

    def __init__(self):
        self.block = Residual(6)
        self.relu = ReLU()

    def forward(self, x):
        h = self.block(x)
        return h, self.relu(2.0 * self.relu(h))


class GraphInspectTests:
    device: str

    def ready(self, net):
        net.to_device(self.device)
        return net

    def test_graph_json_lists_every_node_once(self):
        net = self.ready(Residual(6))
        net(batch(4, 6)[0])

        graph = json.loads(net.graph("json"))

        kernels = [node.pop("kernel") for node in graph["nodes"]]
        shape = [4, 6]
        self.assertEqual(
            graph,
            {
                "nodes": [
                    {
                        "id": 0,
                        "name": "input#0",
                        "layer": "Input",
                        "reads": [],
                        "shape": shape,
                        "params": 0,
                    },
                    {
                        "id": 1,
                        "name": "linear",
                        "layer": "Linear(6, 6)",
                        "reads": [0],
                        "shape": shape,
                        "params": 42,
                    },
                    {
                        "id": 2,
                        "name": "relu",
                        "layer": "ReLU",
                        "reads": [1],
                        "shape": shape,
                        "params": 0,
                    },
                    {
                        "id": 3,
                        "name": "Add#3",
                        "layer": "Add",
                        "reads": [2, 0],
                        "shape": shape,
                        "params": 0,
                    },
                ],
                "outputs": [3],
                "fan_out": [{"id": 0, "readers": [1, 3]}],
            },
        )
        self.assertEqual([kernels[0], *kernels[2:]], ["", "act_fwd", "add"])
        # On cuda the tuner's pick follows: "moment_gemm_fwd 128x64x8".
        self.assertEqual(kernels[1].split()[0], "moment_gemm_fwd")
        self.assertEqual(len(kernels[1].split()), 1 + (self.device == "cuda"))

    def test_graph_names_are_unique(self):
        """A layer's path, plus "#<id>" if it runs at several nodes; a
        primitive has no path, so its kind takes the place."""
        net = self.ready(Nested())
        net(batch(4, 6)[0])
        nodes = json.loads(net.graph("json"))["nodes"]
        self.assertEqual(
            [node["name"] for node in nodes],
            [
                "input#0",
                "block.linear",
                "block.relu",
                "Add#3",
                "relu#4",
                "MulConst#5",
                "relu#6",
            ],
        )

    def test_graph_text_has_a_row_per_node_and_the_fan_out(self):
        net = self.ready(Nested())
        net(batch(4, 6)[0])
        header, *rows = net.graph().splitlines()
        self.assertEqual(
            header.split(),
            ["id", "name", "layer", "reads", "shape", "kernel", "params"],
        )
        self.assertEqual(
            [row.split()[0] for row in rows[:7]], [f"#{i}" for i in range(7)]
        )
        self.assertEqual(
            rows[7:], ["fan-out: #0 -> #1, #3", "fan-out: #3 -> #4, output"]
        )

    def test_graph_shows_a_view_as_such(self):
        class Views(Module):
            def forward(self, x):
                return x.reshape(6, 4).permute(1, 0)

        net = self.ready(Views())
        net(batch(4, 6)[0])
        nodes = json.loads(net.graph("json"))["nodes"]
        self.assertEqual(
            [(node["layer"], node["kernel"]) for node in nodes[1:]],
            [("Reshape(6, 4)", "view"), ("Permute(1, 0)", "copy")],
        )

    def test_graph_needs_a_forward_pass(self):
        with self.assertRaisesRegex(RuntimeError, "call forward first"):
            self.ready(Residual(6)).graph()

    def train_step(self, net, x, dout, keep_edges):
        net.keep_edges = keep_edges
        net(x)
        net.set_delta_z(*dout)
        net.backward()
        net.step()

    def test_inspect_reads_every_node_after_a_step(self):
        """Buffers are reused in backward unless keep_edges is set. The
        moments follow from the parameters before the step: Linear by ref64,
        ReLU and Add by hand from the nodes that they read."""
        net = self.ready(Residual(6))
        x, dout = batch(4, 6)
        weight, bias = net.linear.weight, net.linear.bias
        self.train_step(net, x, dout, keep_edges=True)

        at = {
            node["name"]: net.inspect(node["name"])
            for node in json.loads(net.graph("json"))["nodes"]
        }

        self.assertEqual(list(at), ["input#0", "linear", "relu", "Add#3"])
        assert_bit_equal(at["input#0"].mu, x.mu)
        assert_bit_equal(at["input#0"].var, x.var)
        linear = ref64.fwd(
            x.mu, x.var, weight.mu, weight.var, bias.mu, bias.var
        )
        assert_mu_close(
            at["linear"].mu,
            linear[0],
            6,
            largest_product_per_row(x.mu, weight.mu.T),
        )
        assert_var_close(at["linear"].var, linear[1])
        active = at["linear"].mu > 0
        assert_bit_equal(at["relu"].mu, np.where(active, at["linear"].mu, 0))
        assert_bit_equal(at["relu"].var, np.where(active, at["linear"].var, 0))
        assert_bit_equal(at["Add#3"].mu, at["relu"].mu + x.mu)
        assert_bit_equal(at["Add#3"].var, at["relu"].var + x.var)

    def test_inspect_reads_a_view_in_the_slot_of_its_input(self):
        class Parts(Module):
            def __init__(self):
                self.head = Linear(2, 2)

            def forward(self, x):
                left, right = x.reshape(1, 8).split([6, 2], dim=1)
                return left, self.head(right)

        net = self.ready(Parts())
        net.keep_edges = True
        x, _ = batch(2, 4)
        net(x)
        right = net.inspect("Slice#3")
        assert_bit_equal(right.mu, x.mu.reshape(1, 8)[:, 6:])
        assert_bit_equal(right.var, x.var.reshape(1, 8)[:, 6:])

    def test_inspect_works_in_eval_mode(self):
        net = self.ready(Residual(6))
        net.keep_edges = True
        net.eval()
        x, _ = batch(4, 6)
        out = net(x)
        assert_bit_equal(net.inspect("relu").mu + x.mu, out.mu)

    def test_keep_edges_changes_no_result(self):
        x, dout = batch(4, 6)
        kept, reused = self.ready(Residual(6)), self.ready(Residual(6))
        reused.load_state_dict(kept.state_dict())
        self.train_step(kept, x, dout, keep_edges=True)
        self.train_step(reused, x, dout, keep_edges=False)
        for key, value in reused.state_dict().items():
            assert_bit_equal(kept.state_dict()[key], value)

    def test_inspect_needs_a_forward_pass_with_keep_edges(self):
        net = self.ready(Residual(6))
        net.keep_edges = True
        with self.assertRaisesRegex(RuntimeError, "call forward first"):
            net.inspect("relu")
        net.keep_edges = False
        net(batch(4, 6)[0])
        net.keep_edges = True
        with self.assertRaisesRegex(RuntimeError, "keep_edges"):
            net.inspect("relu")
        net(batch(4, 6)[0])
        self.assertEqual(net.inspect("relu").mu.shape, (4, 6))

    def test_inspect_of_an_unknown_name_raises(self):
        net = self.ready(Residual(6))
        net.keep_edges = True
        net(batch(4, 6)[0])
        with self.assertRaisesRegex(ValueError, "no node block.relu"):
            net.inspect("block.relu")


class TestGraphInspectCpu(GraphInspectTests, unittest.TestCase):
    device = "cpu"


@requires_cuda
class TestGraphInspectCuda(GraphInspectTests, unittest.TestCase):
    device = "cuda"
