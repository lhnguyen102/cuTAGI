import unittest
from test.stealth.devices import requires_cuda
from test.stealth.layers.act_cases import (
    PairCase,
    legacy_act_fwd,
    random_moments,
    stealth_act_fwd,
)
from test.stealth.operands import assert_bwd_in_close
from test.stealth.ref64 import act as ref64_act
from test.stealth.tolerance import (
    FLOAT32_TINY,
    MU_ATOL_PER_SQRT_K,
    assert_row_act_close,
    assert_row_delta_close,
    remax_inherited_rtol,
    row_rtol,
)

import numpy as np

import pytagi.nn as legacy_nn
from pytagi.stealth import (
    ClosedFormSoftmax,
    MixtureReLU,
    Remax,
    Sequential,
    Softmax,
)

ACTS = {
    "softmax": (Softmax, legacy_nn.Softmax),
    "remax": (Remax, legacy_nn.Remax),
    "closed_form_softmax": (ClosedFormSoftmax, legacy_nn.ClosedFormSoftmax),
}
NORMALIZED = ["softmax", "remax"]
ROWS = 4
ROW_LENGTHS = [1, 10]
READOUT_WIDTH = 50267
BATCH_SIZES = [1, 16]


def row_case(rng, rows, cols):
    """Inputs of a row act and an output delta (dvar <= 0)."""
    mu, var = random_moments(rng, (rows, cols), scale=2.0)
    dmu = rng.normal(size=(rows, cols)).astype(np.float32)
    dvar = -rng.uniform(0.01, 0.5, size=(rows, cols)).astype(np.float32)
    return mu, var, dmu, dvar


def stealth_row_act(act, device, mu, var, dmu, dvar):
    """(mu, var) of the act and the input delta of the output delta."""
    net = Sequential(act())
    net.to_device(device)
    out = net(mu, var)
    net.input_state_update = True
    net.set_delta_z(dmu, dvar)
    net.backward()
    delta = net.input_delta()
    return (out.mu, out.var), (delta.dmu, delta.dvar)


def inherited_rtol(name, mixture_relu_fwd, mu, var):
    """What Remax takes from the MixtureReLU of the library that ran it."""
    if name != "remax":
        return np.zeros(mu.shape)
    ref = ref64_act.fwd("mixture_relu", mu, var)[:2]
    return remax_inherited_rtol(mixture_relu_fwd(mu, var)[:2], ref)


class ActRowwiseTests:
    device: str

    def stealth_mixture_relu(self, mu, var):
        return stealth_act_fwd(MixtureReLU, self.device, mu, var)

    def legacy_mixture_relu(self, mu, var):
        return legacy_act_fwd(legacy_nn.MixtureReLU, self.device, mu, var)

    def assert_matches_ref64(self, name, cols, rows):
        mu, var, dmu, dvar = row_case(np.random.default_rng(cols), rows, cols)
        out, delta = stealth_row_act(
            ACTS[name][0], self.device, mu, var, dmu, dvar
        )
        mu_out, var_out, rho = ref64_act.row_fwd(name, mu, var)
        inherited = inherited_rtol(name, self.stealth_mixture_relu, mu, var)
        assert_row_act_close(out, (mu_out, var_out), cols, inherited)
        ref_delta = ref64_act.row_input_delta(dmu, dvar, mu_out, rho)
        assert_row_delta_close(delta, ref_delta, rho, (dmu, dvar), cols)

    def test_fwd_and_input_delta_match_ref64(self):
        for name in ACTS:
            for cols in ROW_LENGTHS:
                with self.subTest(act=name, cols=cols):
                    self.assert_matches_ref64(name, cols, ROWS)

    def test_readout_width_matches_ref64(self):
        for name in ACTS:
            with self.subTest(act=name):
                self.assert_matches_ref64(name, READOUT_WIDTH, 2)

    def test_fwd_matches_legacy(self):
        """Legacy backward applies the diagonal of J only, so only the
        forward pass is compared (test/stealth/LEGACY_DIFFS.md). Legacy
        Linear has no 50267-wide identity to run the act behind."""
        for name, (act, legacy_act) in ACTS.items():
            for cols in ROW_LENGTHS:
                with self.subTest(act=name, cols=cols):
                    mu, var, dmu, dvar = row_case(
                        np.random.default_rng(0), ROWS, cols
                    )
                    out, _ = stealth_row_act(
                        act, self.device, mu, var, dmu, dvar
                    )
                    legacy = legacy_act_fwd(legacy_act, self.device, mu, var)
                    inherited = inherited_rtol(
                        name, self.stealth_mixture_relu, mu, var
                    ) + inherited_rtol(name, self.legacy_mixture_relu, mu, var)
                    compared = self.legacy_compared(name, out)
                    legacy_where_compared = [
                        np.where(mask, ref, new)
                        for mask, ref, new in zip(compared, legacy, out)
                    ]
                    assert_row_act_close(
                        out, legacy_where_compared, cols, inherited
                    )

    def legacy_compared(self, name, out):
        """Masks of the mu and var elements where legacy on this device runs
        the stealth math."""
        mu_compared = np.ones(out[0].shape, dtype=bool)
        var_compared = mu_compared.copy()
        if name == "softmax" and self.device == "cuda":
            # Legacy CUDA seeds the max of every row with element (0, 0):
            # only the var reads the element it picks.
            var_compared[1:] = False
        if name == "closed_form_softmax" and self.device == "cpu":
            # Legacy CPU has no floors.
            floor = ref64_act.CLOSED_FORM_SOFTMAX_FLOOR
            unfloored = (out[0] > floor) & (out[0] < 1.0) & (out[1] > floor)
            mu_compared = var_compared = unfloored
        if name == "remax":
            # Legacy var at mu 1 is min(expf(x) - 1, 0) of a float32 x
            # that cancels to ~1e-7: down to -2.4e-7.
            var_compared = out[0] < 1.0
        return mu_compared, var_compared

    def test_rows_of_mu_sum_to_1(self):
        for name in NORMALIZED:
            for cols in ROW_LENGTHS + [READOUT_WIDTH]:
                with self.subTest(act=name, cols=cols):
                    mu, var, dmu, dvar = row_case(
                        np.random.default_rng(0), 2, cols
                    )
                    (mu_out, _), _ = stealth_row_act(
                        ACTS[name][0], self.device, mu, var, dmu, dvar
                    )
                    sums = mu_out.astype(np.float64).sum(axis=-1)
                    np.testing.assert_allclose(
                        sums, 1.0, rtol=0, atol=MU_ATOL_PER_SQRT_K
                    )

    def test_constant_output_delta_moves_no_input_mean(self):
        """Outputs that sum to 1 do not move when all move by the same
        delta: 1^T J = 0, so the input mean delta is 0."""
        cols = 10
        for name in NORMALIZED:
            with self.subTest(act=name):
                mu, var, _, dvar = row_case(
                    np.random.default_rng(0), ROWS, cols
                )
                dmu = np.full_like(mu, 0.7)
                _, (dmu_in, _) = stealth_row_act(
                    ACTS[name][0], self.device, mu, var, dmu, dvar
                )
                rho = ref64_act.row_fwd(name, mu, var)[2]
                np.testing.assert_array_less(
                    np.abs(dmu_in),
                    row_rtol(cols) * (rho + FLOAT32_TINY) * 0.7,
                )

    def test_input_delta_of_linear_act_linear_matches_ref64(self):
        for name, acts in ACTS.items():
            for batch_size in BATCH_SIZES:
                with self.subTest(act=name, batch_size=batch_size):
                    case = PairCase(name, *acts, self.device, batch_size)
                    delta = case.input_delta()
                    ref, gate = case.ref64_input_delta()
                    assert_bwd_in_close(gate, delta, ref)


class TestRowJacobian(unittest.TestCase):
    def test_rank1_input_delta_is_the_dense_jacobian_product(self):
        """ref64 row_input_delta == J^T dmu, (J^2)^T dvar of the dense J."""
        mu, var, dmu, dvar = row_case(np.random.default_rng(0), ROWS, 10)
        for name in ACTS:
            with self.subTest(act=name):
                mu_out, _, rho = ref64_act.row_fwd(name, mu, var)
                jcb = ref64_act.row_jacobian(mu_out, rho)
                dense = (
                    np.einsum("rij,ri->rj", jcb, dmu),
                    np.einsum("rij,ri->rj", jcb**2, dvar),
                )
                rank1 = ref64_act.row_input_delta(dmu, dvar, mu_out, rho)
                for d, r in zip(dense, rank1):
                    np.testing.assert_allclose(r, d, rtol=1e-12, atol=1e-15)


class TestActRowwiseCpu(ActRowwiseTests, unittest.TestCase):
    device = "cpu"


@requires_cuda
class TestActRowwiseCuda(ActRowwiseTests, unittest.TestCase):
    device = "cuda"
