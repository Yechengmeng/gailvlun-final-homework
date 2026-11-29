"""Run deterministic Phase 6 tests and optionally check the local HTTP app."""

import argparse
import json
from pathlib import Path
import sys
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from scripts.check_phase3 import post


def smoke(base):
    with urlopen(base + "/api/practice/exams", timeout=10) as response:
        assert isinstance(json.load(response)["exams"], list)

    conditions = {
        "goal": "test", "parameter": "mean", "design": "one",
        "normality": "yes", "sigma_known": "no", "alpha": .05,
    }
    decision = post(base, "/api/tools/compass", conditions)
    assert decision["status"] == "ready" and decision["method"]["id"] == "one_t"
    assert len(decision["steps"]) == 5 and all(item["verified"] for item in decision["references"])

    try:
        post(base, "/api/tools/csv-check", {**conditions, "csv": "x\nNaN", "header": True})
    except HTTPError as error:
        assert error.code == 422
    else:
        raise AssertionError("Invalid CSV numeric input was accepted.")
    print("PASS: mock-exam history, statistics compass, and invalid CSV over HTTP.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", help="Also probe live endpoints without adding an exam record.")
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_phase6*.py")
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        return 1
    if args.base_url:
        smoke(args.base_url.rstrip("/"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
