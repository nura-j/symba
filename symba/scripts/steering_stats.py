"""Steer again at the best layers, with tests on the change of every pair."""

import sys

from symba.causal import SteeringConfig, steering_stats
from symba.core.cli import run_stage


def main(argv=None) -> int:
    return run_stage("steering_stats", steering_stats, SteeringConfig,
                     __doc__, argv)


if __name__ == "__main__":
    sys.exit(main())
