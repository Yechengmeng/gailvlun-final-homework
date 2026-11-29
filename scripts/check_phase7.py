"""Check the reproducible 36-case fixture and all four completed ablation arms."""

import argparse
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from scripts.hit_probbench import (
    SUMMARY_PATH, read_cases, read_json, validate_corpus, verified_summary, write_summary,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--inputs-only", action="store_true", help="Check corpus and deterministic tests before model runs.")
    options.add_argument("--write-summary", action="store_true", help="Regenerate summary from the complete run journal.")
    args = parser.parse_args()
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_hit_probbench.py"), "--check"],
                   check=True, cwd=ROOT)
    validate_corpus(read_cases())
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_phase7*.py")
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        return 1
    if args.inputs_only:
        print("PASS: 36 cases and deterministic Phase 7 checks.")
        return 0
    summary = write_summary() if args.write_summary else verified_summary()
    if not args.write_summary and read_json(SUMMARY_PATH) != summary:
        parser.error("Saved summary does not reconcile with the complete run journal.")
    print(f"PASS: {summary['case_count']} cases, {summary['record_count']} sealed records, reproducible aggregate.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
