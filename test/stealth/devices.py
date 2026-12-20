import os
import unittest

CPU_ONLY = os.getenv("TEST_CPU_ONLY") == "1"
SLOW = os.getenv("TEST_SLOW") == "1"

requires_cuda = unittest.skipIf(CPU_ONLY, "CUDA test skipped by --cpu")

slow = unittest.skipUnless(SLOW, "slow test: run with --slow")
