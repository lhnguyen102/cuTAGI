"""Gates for comparing stealth outputs with an oracle (design D2)."""

import numpy as np

RTOL = 1e-5
MU_ATOL_PER_SQRT_K = 1e-6
# Design sec 9: a block (V2) or a full net (V3) after one train step vs legacy.
V3_RTOL = 1e-4
# The jcb of tanh (1 - t^2) and sigmoid (s (1 - s)) subtracts from 1, and the
# mixture acts and EvenExp sum terms of size 1, so their float32 error is
# absolute: the D2 mu atol for terms of size 1.
ACT_ATOL = MU_ATOL_PER_SQRT_K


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
    atol = mu_atol(K, abs_a_abs_b_row)
    _assert_within(new, ref64, RTOL * np.abs(ref64) + atol, "mu")


def mu_atol(K, abs_a_abs_b_row):
    return MU_ATOL_PER_SQRT_K * np.sqrt(K) * np.asarray(abs_a_abs_b_row)


def assert_var_close(new, ref, rtol=RTOL):
    ref64 = np.asarray(ref, dtype=np.float64)
    _assert_within(new, ref64, rtol * np.abs(ref64), "var")


def assert_pair_close(new, ref, rtol=RTOL):
    """new, ref: (mu, var) or (dmu, dvar) computed with a few float32
    operations per element, as a primitive does; V2 passes V3_RTOL."""
    mu_ref = np.asarray(ref[0], dtype=np.float64)
    _assert_within(new[0], mu_ref, rtol * np.abs(mu_ref), "mu")
    assert_var_close(new[1], ref[1], rtol)


def assert_step_close(before, new, ref, delta_mu_atol, rtol=RTOL):
    """A parameter after a step: within the gate of the delta that was added.

    before, new, ref: (mu, var). delta_mu_atol: the D2 atol of the mean delta.
    The rtol applies to both terms of the sum, so a value that the step
    brings near zero is not compared to a relative gate of itself.
    """
    for name, i, atol in [("mu", 0, delta_mu_atol), ("var", 1, 0.0)]:
        before64 = np.asarray(before[i], dtype=np.float64)
        ref64 = np.asarray(ref[i], dtype=np.float64)
        added = np.abs(ref64 - before64)
        tol = rtol * (np.abs(before64) + added) + atol
        _assert_within(new[i], ref64, tol, name)


def assert_v3_param_close(before, new, legacy):
    """V2, V3: a parameter after one step vs legacy, (mu, var).

    The sum of a deep net's delta has no D2 atol, so V3_RTOL applies to both
    terms of before + delta.
    """
    assert_step_close(before, new, legacy, 0.0, rtol=V3_RTOL)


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


def assert_act_close(new, ref, var_atol, mu_atol=0.0):
    """new, ref: (mu, var, jcb) of an elementwise act.

    jcb: atol ACT_ATOL. var_atol: linearized_var_atol or closed_form_var_atol
    of each element. mu_atol: ACT_ATOL for the mixture acts and EvenExp.
    """
    mu, var, jcb = (np.asarray(r, dtype=np.float64) for r in ref)
    _assert_within(new[0], mu, RTOL * np.abs(mu) + mu_atol, "mu")
    _assert_within(new[2], jcb, RTOL * np.abs(jcb) + ACT_ATOL, "jcb")
    _assert_within(new[1], var, RTOL * np.abs(var) + var_atol, "var")


def linearized_var_atol(jcb, var_in):
    """var = jcb^2 var_in carries the jcb error: 2 |jcb| ACT_ATOL var_in."""
    jcb = np.asarray(jcb, dtype=np.float64)
    return 2.0 * np.abs(jcb) * ACT_ATOL * np.asarray(var_in, dtype=np.float64)


def row_rtol(cols):
    """A row act divides by a sum over the cols terms of its row: the D2
    sum term 1e-6 sqrt(cols) applies relative to the output."""
    return RTOL + MU_ATOL_PER_SQRT_K * np.sqrt(cols)


def assert_row_act_close(new, ref, cols, inherited_rtol=0.0):
    """new, ref: (mu, var) of a row act over rows of cols elements.

    inherited_rtol: the relative error each element takes from a computation
    before the row act, such as remax_inherited_rtol.
    """
    rtol = row_rtol(cols) + inherited_rtol
    for name, i in [("mu", 0), ("var", 1)]:
        ref64 = np.asarray(ref[i], dtype=np.float64)
        _assert_within(new[i], ref64, rtol * np.abs(ref64), name)


def remax_inherited_rtol(mixture_relu, ref):
    """Remax takes the log moments of M = MixtureReLU(z), so it carries the
    relative error of M's mu and var: at most 1.35 times their sum, measured
    on cpu and cuda (CHANGES C21); the gate allows 2 times.
    mixture_relu, ref: (mu, var) of M from the library and ref64."""
    errors = [
        np.abs(np.asarray(new, np.float64) - ref_moment) / np.abs(ref_moment)
        for new, ref_moment in zip(mixture_relu, ref)
    ]
    return 2.0 * (errors[0] + errors[1])


# float32 holds no smaller normal number: rho below it loses its precision.
FLOAT32_TINY = float(np.finfo(np.float32).tiny)


def assert_row_delta_close(new, ref, rho, dout, cols):
    """new, ref: (dmu, dvar) of the input of a row act; dout: of its output.

    dmu_in_j = rho_j (dmu_j - sum_i mu_i dmu_i) can cancel: the atol is
    row_rtol of rho_j times the row's largest |dmu|, rho_j^2 for dvar.
    """
    rtol = row_rtol(cols)
    rho = np.asarray(rho, dtype=np.float64)
    for name, i, scale in [("dmu", 0, rho), ("dvar", 1, rho**2)]:
        ref64 = np.asarray(ref[i], dtype=np.float64)
        largest = np.abs(np.asarray(dout[i], np.float64)).max(
            axis=-1, keepdims=True
        )
        tol = rtol * (np.abs(ref64) + (scale + FLOAT32_TINY) * largest)
        _assert_within(new[i], ref64, tol, name)


def closed_form_var_atol(var_in):
    """var = var_in g(mu / sqrt(var_in)) with g of size <= 1, so float32
    rounds it to ACT_ATOL var_in."""
    return ACT_ATOL * np.asarray(var_in, dtype=np.float64)


# Design sec 9, O1-O6: an output delta is a few float32 operations on the
# output moments and the observation.
OBS_RTOL = 1e-6


def assert_obs_delta_close(new, ref):
    """new, ref: (dmu, dvar) output deltas. A delta of 0 must be exact."""
    for name, i in [("dmu", 0), ("dvar", 1)]:
        ref64 = np.asarray(ref[i], dtype=np.float64)
        _assert_within(new[i], ref64, OBS_RTOL * np.abs(ref64), name)
