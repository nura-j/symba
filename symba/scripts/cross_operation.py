"""Steer the pairs of each operation with the direction of every operation."""

import sys

from symba.causal import SteeringConfig, cross_operation
from symba.core.cli import run_stage


def main(argv=None) -> int:
    return run_stage("cross_operation", cross_operation, SteeringConfig,
                     __doc__, argv)


if __name__ == "__main__":
    sys.exit(main())
