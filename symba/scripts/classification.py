"""Classify the operation of every pair from its activation difference."""

import sys

from symba.core.cli import run_stage
from symba.representation import RepresentationConfig, classification


def main(argv=None) -> int:
    return run_stage("classification", classification, RepresentationConfig,
                     __doc__, argv)


if __name__ == "__main__":
    sys.exit(main())
