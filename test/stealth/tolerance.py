"""Gates for comparing stealth outputs with an oracle (design D2)."""

import numpy as np

RTOL = 1e-5
MU_ATOL_PER_SQRT_K = 1e-6


def _assert_within(new, ref, tol, name):
    new = np.asarray(new, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if new.shape != ref.shape:
        raise AssertionError(f"{name}: shape {new.shape} vs ref {ref.shape}")
    error = np.abs(new - ref)
    tol = np.broadcast_to(tol, ref.shape)
    within = error <= tol
    if not within.all():
        excess = np.nan_to_num(error - tol, nan=np.inf)
        i = np.unravel_index(np.argmax(excess), excess.shape)
        raise AssertionError(
            f"{name}: {np.count_nonzero(~within)} of {error.size}"
            f" out of tolerance; worst at {i}: new={new[i]!r}"
            f" ref={ref[i]!r} tol={tol[i]!r}"
        )


def largest_product_per_row(a, b):
    """max over k, n of |a[m, k] b[k, n]| for each row m, shape (M, 1)."""
    largest_b = np.abs(np.asarray(b, dtype=np.float64)).max(axis=1)
    products = np.abs(np.asarray(a, dtype=np.float64)) * largest_b
    return products.max(axis=1, keepdims=True)


def assert_mu_close(new, ref, K, abs_a_abs_b_row):
    """|new - ref| <= RTOL |ref| + MU_ATOL_PER_SQRT_K sqrt(K) abs_a_abs_b_row.

    abs_a_abs_b_row: largest_product_per_row(mu_a, mu_b). It keeps the gate
    meaningful where the sum over K cancels to ~0.
    """
    ref64 = np.asarray(ref, dtype=np.float64)
    atol = MU_ATOL_PER_SQRT_K * np.sqrt(K) * np.asarray(abs_a_abs_b_row)
    _assert_within(new, ref64, RTOL * np.abs(ref64) + atol, "mu")


def assert_var_close(new, ref, rtol=RTOL):
    ref64 = np.asarray(ref, dtype=np.float64)
    _assert_within(new, ref64, rtol * np.abs(ref64), "var")


def assert_bit_equal(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.dtype != b.dtype or a.shape != b.shape:
        raise AssertionError(
            f"bit-equal: {a.dtype}{a.shape} vs {b.dtype}{b.shape}"
        )
    if np.issubdtype(a.dtype, np.floating) and np.isnan(a).any():
        raise AssertionError("bit-equal: input contains NaN")
    bits = np.dtype(f"u{a.itemsize}")
    differs = np.ascontiguousarray(a).view(bits) != np.ascontiguousarray(
        b
    ).view(bits)
    if differs.any():
        i = np.unravel_index(np.argmax(differs), differs.shape)
        raise AssertionError(
            f"bit-equal: {np.count_nonzero(differs)} of {a.size} differ;"
            f" first at {i}: {a[i]!r} vs {b[i]!r}"
        )
