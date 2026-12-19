import argparse
import os
import sys
import tempfile
import unittest

STEALTH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.normpath(os.path.join(STEALTH_DIR, "..", ".."))
sys.path.append(os.path.join(REPO_DIR, "build"))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cpu", action="store_true", help="skip tests marked requires_cuda"
    )
    parser.add_argument(
        "-k",
        dest="patterns",
        action="append",
        default=[],
        help="run only tests whose name matches; repeatable",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    # devices.py reads this when the test modules are imported by discover().
    os.environ["TEST_CPU_ONLY"] = "1" if args.cpu else "0"

    # The tuner caches its picks here instead of in the user's ~/.cache.
    cache_home = tempfile.TemporaryDirectory()
    os.environ["XDG_CACHE_HOME"] = cache_home.name

    loader = unittest.TestLoader()
    loader.testNamePatterns = [
        p if "*" in p else f"*{p}*" for p in args.patterns
    ] or None
    suite = loader.discover(
        start_dir=STEALTH_DIR, pattern="test_*.py", top_level_dir=REPO_DIR
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(not result.wasSuccessful())
