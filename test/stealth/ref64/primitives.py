"""Float64 reference for the primitives (design 5.4).

A tensor is a pair (mu, var), a delta a pair (dmu, dvar). The primitives
are affine with constant coefficients or change only the layout, so their
moments are exact. backward(dout) gives the delta of each input.
"""

import numpy as np


def _f64(pair):
    return tuple(np.asarray(x, np.float64) for x in pair)


def add(a, b):
    a, b = _f64(a), _f64(b)
    return a[0] + b[0], a[1] + b[1]


def add_backward(dout):
    return _f64(dout), _f64(dout)


def mul_const(x, c):
    mu, var = _f64(x)
    return c * mu, c**2 * var


def mul_const_backward(dout, c):
    return (mul_const(dout, c),)


def reshape(x, shape):
    return tuple(np.reshape(m, shape) for m in _f64(x))


def reshape_backward(dout, in_shape):
    return (reshape(dout, in_shape),)


def permute(x, dims):
    return tuple(np.transpose(m, dims) for m in _f64(x))


def permute_backward(dout, dims):
    return (tuple(np.transpose(d, np.argsort(dims)) for d in _f64(dout)),)


def slice_(x, dim, start, size):
    return tuple(
        np.take(m, np.arange(start, start + size), axis=dim) for m in _f64(x)
    )


def slice_backward(dout, in_shape, dim, start):
    din = []
    for d in _f64(dout):
        whole = np.zeros(in_shape)
        index = [slice(None)] * len(in_shape)
        index[dim] = slice(start, start + d.shape[dim])
        whole[tuple(index)] = d
        din.append(whole)
    return (tuple(din),)


def cat(xs, dim):
    xs = [_f64(x) for x in xs]
    return tuple(np.concatenate([x[i] for x in xs], axis=dim) for i in (0, 1))


def cat_backward(dout, sizes, dim):
    ends = np.cumsum(sizes)[:-1]
    dmu, dvar = (np.split(d, ends, axis=dim) for d in _f64(dout))
    return tuple(zip(dmu, dvar))
