"""Command line: ``python -m cakev verify REF.py:name CAND.py:name -D N=1024 [--check Out]``.

Prints the VerifyResult as JSON; the exit code is 0 only when the acceptance gate passes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .cakeir import load_schedule
from .verify import DEFAULT_TIMEOUT_S, Contract, verify


def _shape(text: str) -> tuple[str, int]:
    name, _, value = text.partition("=")
    if not name or not value.isdigit():
        raise argparse.ArgumentTypeError(f"expected NAME=INT, got {text!r}")
    return name, int(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cakev")
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("verify", help="check a candidate schedule against a reference")
    cmd.add_argument("reference", help="file.py:schedule_name")
    cmd.add_argument("candidate", help="file.py:schedule_name")
    cmd.add_argument("-D", dest="shapes", type=_shape, action="append", default=[], help="NAME=INT")
    cmd.add_argument("--check", action="append", default=[], help="output array to compare (repeatable)")
    cmd.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="seconds")
    cmd.add_argument("--work-dir", type=Path, help="keep generated CUDA/PTX here")
    cmd.add_argument("--no-numeric", action="store_true", help="skip Volta's f64 cross-check")
    cmd.add_argument("--plain-exp", action="store_true", help="keep nvcc's expf (no __symexpf rewrite)")
    args = parser.parse_args(argv)

    result = verify(
        load_schedule(args.reference),
        load_schedule(args.candidate),
        Contract(shapes=dict(args.shapes), check=args.check),
        timeout=args.timeout,
        work_dir=args.work_dir,
        verify_numeric=not args.no_numeric,
        symbolic_exp=not args.plain_exp,
    )
    print(result.to_json())
    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())
