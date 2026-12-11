"""Steer the model with strengths relative to the activation size."""

import sys

from symba.causal import SteeringConfig, relative_steering
from symba.core.cli import run_stage


def main(argv=None) -> int:
    return run_stage("relative_steering", relative_steering, SteeringConfig,
                     __doc__, argv)


if __name__ == "__main__":
    sys.exit(main())
