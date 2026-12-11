"""Holm correction of the relation tests of the transfer over models."""

import sys

from symba.causal import SteeringConfig, steering
from symba.core.cli import run_stage


def main(argv=None) -> int:
    return run_stage("steering", steering, SteeringConfig, __doc__, argv)


if __name__ == "__main__":
    sys.exit(main())
