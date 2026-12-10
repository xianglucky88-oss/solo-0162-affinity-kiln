"""Command-line entry point for a JSON calibration task.

Examples
--------
python3 -B -m affinitykiln.displaycal --input task.json --output result.json
cat task.json | python3 -B -m affinitykiln.displaycal
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .batch import run_calibration_task
from .errors import CalibrationError, UnestimableCalibrationError


def _load(path: str | None) -> dict[str, Any]:
    if path:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    return json.load(sys.stdin)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m affinitykiln.displaycal")
    parser.add_argument("--input", "-i", help="JSON task file; defaults to stdin")
    parser.add_argument("--output", "-o", help="JSON result file; defaults to stdout")
    parser.add_argument("--strict-unestimable", action="store_true",
                        help="exit non-zero when no candidate has finite likelihood")
    args = parser.parse_args(argv)

    try:
        task = _load(args.input)
        result = run_calibration_task(
            task,
            raise_on_unestimable=args.strict_unestimable,
        )
        text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=True, sort_keys=False)
    except UnestimableCalibrationError as exc:
        payload = {
            "status": "unestimable",
            "error_type": type(exc).__name__,
            "message": str(exc),
            "candidate_losses": [loss.to_dict() for loss in exc.candidate_losses],
        }
        text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=True)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as handle:
                handle.write(text + "\n")
        else:
            print(text)
        return 4
    except CalibrationError as exc:
        payload = {"status": "error", "error_type": type(exc).__name__, "message": str(exc)}
        text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=True)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as handle:
                handle.write(text + "\n")
        else:
            print(text, file=sys.stderr)
        return 2
    except (OSError, json.JSONDecodeError) as exc:
        print(f"failed to read task: {exc}", file=sys.stderr)
        return 3

    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
