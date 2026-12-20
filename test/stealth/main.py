import os
import sys
import tempfile
import unittest

import fire

STEALTH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.normpath(os.path.join(STEALTH_DIR, "..", ".."))
sys.path.append(os.path.join(REPO_DIR, "build"))


def main(cpu: bool = False, slow: bool = False, k: str | tuple = ()):
    """Runs the stealth tests.

    Args:
        cpu: Skip tests marked requires_cuda.
        slow: Also run tests marked slow.
        k: Run only tests whose name matches; several as -k a,b.
    """
    # devices.py reads these when the test modules are imported by discover().
    os.environ["TEST_CPU_ONLY"] = "1" if cpu else "0"
    os.environ["TEST_SLOW"] = "1" if slow else "0"

    # The tuner caches its picks here instead of in the user's ~/.cache.
    cache_home = tempfile.TemporaryDirectory()
    os.environ["XDG_CACHE_HOME"] = cache_home.name

    patterns = [k] if isinstance(k, str) else list(k)
    loader = unittest.TestLoader()
    loader.testNamePatterns = [
        p if "*" in p else f"*{p}*" for p in patterns
    ] or None
    suite = loader.discover(
        start_dir=STEALTH_DIR, pattern="test_*.py", top_level_dir=REPO_DIR
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(not result.wasSuccessful())


if __name__ == "__main__":
    fire.Fire(main)
