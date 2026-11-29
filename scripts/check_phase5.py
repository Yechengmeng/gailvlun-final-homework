"""Run Phase 5 deterministic tests and optionally check the running workbench."""

import argparse
import json
from math import isclose
from pathlib import Path
import sys
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from scripts.build_shenzhen_blueprint import validate_blueprint
from scripts.check_phase3 import post


def smoke(base):
    with urlopen(base + "/api/practice/blueprint", timeout=10) as response:
        blueprint = json.load(response)
    validate_blueprint(blueprint)
    assert blueprint["summary"]["assessed_points"] == blueprint["summary"]["declared_points"] == 310

    try:
        post(base, "/api/runtime/reset-demo", {})
    except HTTPError as error:
        assert error.code == 404
    else:
        raise AssertionError("The retired reset endpoint still accepts requests.")

    for group in ("sampling", "alarm", "interval", "test"):
        result = post(base, "/api/tools/flipper", {"group": group})
        assert len(result["variants"]) == 2 and all(variant["sources"] for variant in result["variants"])
    power = post(base, "/api/labs/power", {"n": 25, "alpha": .05, "effect": .4})
    assert isclose(power["metrics"]["alpha"], .05) and isclose(power["counterfactual"]["alpha"], .10)
    print("PASS: single workbench, Shenzhen blueprint 310/310, all four flippers and power over HTTP.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", help="Also probe read-only and deterministic compute endpoints.")
    options = parser.parse_args()
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_phase5*.py")
    suite.addTests(unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_phase4_blueprint.py"))
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        return 1
    if options.base_url:
        smoke(options.base_url.rstrip("/"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
