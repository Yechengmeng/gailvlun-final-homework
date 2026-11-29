"""Run deterministic microquiz and Shenzhen blueprint tests."""

import argparse
import json
from pathlib import Path
import sys
import unittest
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", help="Also check the read-only endpoints of the running workbench.")
    options = parser.parse_args()
    tests = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_phase4*.py")
    if not unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful():
        return 1

    if options.base_url:
        base = options.base_url.rstrip("/")
        with urlopen(base + "/api/practice/blueprint", timeout=5) as response:
            blueprint = json.load(response)
        assert [exam["year"] for exam in blueprint["exams"]] == [2017, 2019, 2021, 2023, 2024, 2025]
        with urlopen(base + "/api/practice/quizzes", timeout=5) as response:
            assert response.status == 200
        print("PASS: six-paper Shenzhen blueprint and microquiz history over HTTP.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
