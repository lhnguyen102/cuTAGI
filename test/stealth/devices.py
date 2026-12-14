import os
import unittest

CPU_ONLY = os.getenv("TEST_CPU_ONLY") == "1"

requires_cuda = unittest.skipIf(CPU_ONLY, "CUDA test skipped by --cpu")
