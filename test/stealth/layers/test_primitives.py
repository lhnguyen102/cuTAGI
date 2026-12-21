"""Primitives (design 5.4): forward and input deltas vs ref64, cpu and cuda."""

import unittest
from test.stealth.devices import requires_cuda
from test.stealth.ref64 import primitives as ref64
from test.stealth.tolerance import assert_pair_close

import numpy as np

from pytagi.stealth import Module, Moments, cat

SHAPE = (3, 5, 7)
FLOAT_BYTES = 4


class Forward(Module):
    """A net whose forward is fn."""

    def __init__(self, fn):
        self._fn = fn

    def forward(self, *inputs):
        return self._fn(*inputs)


def random_moments(rng, shape):
    return Moments(
        rng.normal(size=shape).astype(np.float32),
        rng.uniform(0.1, 2.0, size=shape).astype(np.float32),
    )


class PrimitiveTests:
    device: str

    def run_net(self, fn, inputs, seed=0):
        """Output, output delta and input deltas of forward fn on inputs."""
        net = Forward(fn)
        net.to_device(self.device)
        net.input_state_update = True
        out = net(*inputs)
        rng = np.random.default_rng(seed)
        dout = (
            rng.normal(size=out.mu.shape).astype(np.float32),
            -rng.uniform(0.0, 1.0, size=out.mu.shape).astype(np.float32),
        )
        net.set_delta_z(*dout)
        net.backward()
        din = net.input_delta()
        din = din if isinstance(din, tuple) else (din,)
        return (out.mu, out.var), dout, [(d.dmu, d.dvar) for d in din]

    def assert_matches_ref64(self, fn, inputs, ref_fwd, ref_bwd):
        out, dout, din = self.run_net(fn, inputs)
        assert_pair_close(out, ref_fwd([(x.mu, x.var) for x in inputs]))
        ref_din = ref_bwd(dout)
        self.assertEqual(len(din), len(ref_din))
        for new, ref in zip(din, ref_din):
            assert_pair_close(new, ref)

    def test_add(self):
        rng = np.random.default_rng(1)
        a, b = random_moments(rng, SHAPE), random_moments(rng, SHAPE)
        self.assert_matches_ref64(
            lambda a, b: a + b,
            [a, b],
            lambda x: ref64.add(*x),
            ref64.add_backward,
        )

    def test_add_of_an_input_to_itself_sums_both_deltas(self):
        x = random_moments(np.random.default_rng(2), SHAPE)

        def twice(dout):
            return [tuple(2.0 * np.asarray(d, np.float64) for d in dout)]

        self.assert_matches_ref64(
            lambda x: x + x, [x], lambda x: ref64.add(x[0], x[0]), twice
        )

    def test_mul_const(self):
        x = random_moments(np.random.default_rng(3), SHAPE)
        for name, fn in [
            ("x * c", lambda x: x * -2.5),
            ("c * x", lambda x: -2.5 * x),
        ]:
            with self.subTest(name):
                self.assert_matches_ref64(
                    fn,
                    [x],
                    lambda x: ref64.mul_const(x[0], -2.5),
                    lambda dout: ref64.mul_const_backward(dout, -2.5),
                )

    def test_reshape_and_flatten(self):
        x = random_moments(np.random.default_rng(4), SHAPE)
        cases = [
            ("reshape", lambda x: x.reshape(15, -1), (15, 7)),
            ("flatten", lambda x: x.flatten(1), (3, 35)),
            ("flatten all", lambda x: x.flatten(), (105,)),
        ]
        for name, fn, shape in cases:
            with self.subTest(name):
                self.assert_matches_ref64(
                    fn,
                    [x],
                    lambda x: ref64.reshape(x[0], shape),
                    lambda dout: ref64.reshape_backward(dout, SHAPE),
                )

    def test_permute(self):
        rng = np.random.default_rng(5)
        for dims, shape in [((2, 0, 1), SHAPE), ((0, 3, 1, 2), (2, 3, 4, 5))]:
            with self.subTest(dims=dims):
                self.assert_matches_ref64(
                    lambda x: x.permute(*dims),
                    [random_moments(rng, shape)],
                    lambda x: ref64.permute(x[0], dims),
                    lambda dout: ref64.permute_backward(dout, dims),
                )

    def test_split_gives_each_part_and_a_zero_delta_elsewhere(self):
        x = random_moments(np.random.default_rng(6), SHAPE)
        cases = [(0, 1, [0, 1, 2]), (1, 2, [0, 2, 4]), (-1, [3, 4], [0, 3])]
        for dim, sizes, starts in cases:
            for part, start in enumerate(starts):
                with self.subTest(dim=dim, part=part):
                    axis = dim % len(SHAPE)
                    size = sizes if isinstance(sizes, int) else sizes[part]
                    size = min(size, SHAPE[axis] - start)
                    self.assert_matches_ref64(
                        lambda x: x.split(sizes, dim)[part],
                        [x],
                        lambda x: ref64.slice_(x[0], axis, start, size),
                        lambda dout: ref64.slice_backward(
                            dout, SHAPE, axis, start
                        ),
                    )

    def test_cat(self):
        rng = np.random.default_rng(7)
        for dim in [0, 1, -1]:
            with self.subTest(dim=dim):
                axis = dim % len(SHAPE)
                shapes = [list(SHAPE), list(SHAPE)]
                shapes[1][axis] = 2
                inputs = [random_moments(rng, s) for s in shapes]
                sizes = [s[axis] for s in shapes]
                self.assert_matches_ref64(
                    lambda a, b: cat([a, b], dim),
                    inputs,
                    lambda x: ref64.cat(x, axis),
                    lambda dout: ref64.cat_backward(dout, sizes, axis),
                )

    def test_cat_of_a_split_is_the_identity(self):
        x = random_moments(np.random.default_rng(8), SHAPE)
        out, dout, din = self.run_net(lambda x: cat(x.split(3, -1), -1), [x])
        np.testing.assert_array_equal(out[0], x.mu)
        np.testing.assert_array_equal(out[1], x.var)
        np.testing.assert_array_equal(din[0][0], dout[0])
        np.testing.assert_array_equal(din[0][1], dout[1])

    def test_views_take_no_buffer_of_their_own(self):
        """In eval, a net whose output is a view of its input holds that
        input only; a copy needs a second buffer."""
        x = random_moments(np.random.default_rng(9), SHAPE)
        input_bytes = 2 * x.mu.size * FLOAT_BYTES
        cases = [
            ("reshape", lambda x: x.reshape(15, 7), True),
            ("flatten", lambda x: x.flatten(1), True),
            ("split of the first dimension", lambda x: x.split(1)[2], True),
            (
                "split of (1, 5, 7) along 1",
                lambda x: x.split(1)[2].split(2, 1)[1],
                True,
            ),
            ("split of the last dimension", lambda x: x.split(3, -1)[0], False),
            ("permute", lambda x: x.permute(1, 0, 2), False),
        ]
        for name, fn, is_view in cases:
            with self.subTest(name):
                net = Forward(fn)
                net.to_device(self.device)
                net.eval()
                net(x)
                self.assertEqual(net.debug_buffer_bytes == input_bytes, is_view)

    def test_shapes_that_do_not_fit_are_errors(self):
        x = random_moments(np.random.default_rng(10), SHAPE)
        cases = {
            "add": lambda x: x + x.reshape(7, 15),
            "reshape": lambda x: x.reshape(4, 7),
            "permute": lambda x: x.permute(0, 0, 1),
            "split": lambda x: x.split([1, 1], 0),
            "cat": lambda x: cat([x, x.reshape(5, 3, 7)], 0),
        }
        for name, fn in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                net = Forward(fn)
                net.to_device(self.device)
                net(x)


class TestPrimitivesCpu(PrimitiveTests, unittest.TestCase):
    device = "cpu"


@requires_cuda
class TestPrimitivesCuda(PrimitiveTests, unittest.TestCase):
    device = "cuda"
