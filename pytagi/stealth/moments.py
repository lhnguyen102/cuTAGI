import numbers
from dataclasses import dataclass

import cutagi_stealth
import numpy as np


@dataclass(eq=False)
class Moments:
    """Mean and variance of one tensor. Compared and hashed by identity, so
    the outputs of a net can key the dict of net.observe."""

    mu: np.ndarray | None
    var: np.ndarray | None


@dataclass
class MomentsDelta:
    """Corrections of the mean and variance of one tensor."""

    dmu: np.ndarray
    dvar: np.ndarray


class TracedMoments(Moments):
    """A tensor of a forward pass being traced: a shape, no numbers.

    Module.forward gets these as inputs and passes them to layers, which
    return new ones. c * a, reshape, flatten, permute, split and cat are
    exact on moments; a + b adds the variances, which is exact only if a and
    b are independent.
    """

    def __init__(self, tracer: cutagi_stealth.Tracer, edge: int):
        super().__init__(None, None)
        self._tracer = tracer
        self._edge = edge
        self.shape: tuple[int, ...] = tracer.shape(edge)

    def __add__(self, other):
        """mu = mu_a + mu_b, var = var_a + var_b: a and b independent."""
        if not isinstance(other, TracedMoments):
            return NotImplemented
        return record_call(cutagi_stealth.Add(), [self, other])

    def __mul__(self, c):
        """mu c, var c^2 for a constant c."""
        if not isinstance(c, numbers.Real):
            return NotImplemented
        return record_call(cutagi_stealth.MulConst(float(c)), [self])

    __rmul__ = __mul__

    def reshape(self, *shape) -> "TracedMoments":
        """As numpy.reshape; one dimension may be -1. Copies nothing."""
        shape = _sizes(shape)
        if -1 in shape:
            known = -int(np.prod(shape))
            shape = tuple(
                int(np.prod(self.shape)) // known if d == -1 else d
                for d in shape
            )
        return record_call(cutagi_stealth.Reshape(list(shape)), [self])

    def flatten(self, start_dim: int = 0, end_dim: int = -1) -> "TracedMoments":
        """Dimensions start_dim to end_dim joined into one, as
        torch.flatten."""
        start, end = _dim(start_dim, self.shape), _dim(end_dim, self.shape)
        joined = int(np.prod(self.shape[start : end + 1]))
        return self.reshape(*self.shape[:start], joined, *self.shape[end + 1 :])

    def permute(self, *dims) -> "TracedMoments":
        """Dimension d of the result is dimension dims[d] of this one."""
        dims = [_dim(d, self.shape) for d in _sizes(dims)]
        return record_call(cutagi_stealth.Permute(dims), [self])

    def split(self, split_size_or_sections, dim: int = 0):
        """As torch.split: parts of split_size entries along dim, the last
        one smaller if needed, or one part per entry of a list of sizes.
        A part copies nothing if every dimension before dim has size 1."""
        dim = _dim(dim, self.shape)
        length = self.shape[dim]
        if isinstance(split_size_or_sections, int):
            size = split_size_or_sections
            sizes = [
                min(size, length - start) for start in range(0, length, size)
            ]
        else:
            sizes = list(split_size_or_sections)
            if sum(sizes) != length:
                raise ValueError(
                    f"split: sizes {sizes} do not add up to {length}"
                )
        starts = np.cumsum([0] + sizes[:-1])
        return tuple(
            record_call(cutagi_stealth.Slice(dim, int(start), size), [self])
            for start, size in zip(starts, sizes)
        )


def cat(tensors, dim: int = 0) -> TracedMoments:
    """The tensors one after another along dim, as torch.cat."""
    tensors = list(tensors)
    return record_call(cutagi_stealth.Cat(_dim(dim, tensors[0].shape)), tensors)


def record_call(cpp_layer, inputs) -> TracedMoments:
    """Records cpp_layer reading inputs; returns its output."""
    if not all(isinstance(x, TracedMoments) for x in inputs):
        raise TypeError(
            "layers and primitives run inside Module.forward only: call the "
            "net itself to run it"
        )
    tracer = inputs[0]._tracer
    edge = tracer.call(cpp_layer, [x._edge for x in inputs])
    return TracedMoments(tracer, edge)


def _dim(dim: int, shape) -> int:
    return dim + len(shape) if dim < 0 else dim


def _sizes(args) -> tuple[int, ...]:
    """f(2, 3) and f((2, 3)) alike, as torch takes them."""
    if len(args) == 1 and not isinstance(args[0], int):
        return tuple(args[0])
    return tuple(args)
