import unittest
from test.stealth.tolerance import (
    assert_bit_equal,
    assert_mu_close,
    assert_var_close,
)

import numpy as np

# One output row whose K = 3 product terms mu_a * mu_b sum to 1e-9.
PRODUCT_TERMS = np.array([[0.5, 0.25, -0.75 + 1e-9]])
ROW_SCALE = np.abs(PRODUCT_TERMS).max(axis=1, keepdims=True)


class TestTolerance(unittest.TestCase):
    def test_mu_cancelling_sum_passes_with_atol(self):
        ref = PRODUCT_TERMS.sum(axis=1, keepdims=True)
        assert_mu_close(ref + 1e-7, ref, K=3, abs_a_abs_b_row=ROW_SCALE)

    def test_mu_cancelling_sum_fails_without_atol(self):
        ref = PRODUCT_TERMS.sum(axis=1, keepdims=True)
        with self.assertRaises(AssertionError):
            assert_mu_close(
                ref + 1e-7, ref, K=3, abs_a_abs_b_row=0.0 * ROW_SCALE
            )

    def test_var_within_rtol_passes(self):
        ref = np.array([0.5, 2.0, 3e-8])
        assert_var_close(ref * (1 + 5e-6), ref)

    def test_var_relative_error_1e_4_fails(self):
        ref = np.array([0.5, 2.0, 3e-8])
        with self.assertRaises(AssertionError):
            assert_var_close(ref * (1 + 1e-4), ref)

    def test_bit_equal_rejects_one_ulp(self):
        a = np.array([1.0, -3.5, 0.0], dtype=np.float32)
        assert_bit_equal(a, a.copy())
        b = a.copy()
        b[1] = np.nextafter(b[1], np.float32(0))
        with self.assertRaises(AssertionError):
            assert_bit_equal(a, b)

    def test_nan_fails_every_check(self):
        a = np.array([1.0, np.nan], dtype=np.float32)
        row = np.array([1.0])
        checks = [
            ("mu", lambda: assert_mu_close(a, a, K=1, abs_a_abs_b_row=row)),
            ("var", lambda: assert_var_close(a, a)),
            ("bit", lambda: assert_bit_equal(a, a.copy())),
        ]
        for name, check in checks:
            with self.subTest(name), self.assertRaises(AssertionError):
                check()
