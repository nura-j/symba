"""Statistics of the cross-operation steering of one model."""

import sys

from symba.causal import SteeringConfig, transfer_stats
from symba.core.cli import run_stage


def main(argv=None) -> int:
    return run_stage("transfer_stats", transfer_stats, SteeringConfig,
                     __doc__, argv)


if __name__ == "__main__":
    sys.exit(main())
