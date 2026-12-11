"""Bootstrap intervals of the faithfulness and completeness of the head sets."""

import sys

from symba.causal import PruningConfig, pruning_stats
from symba.core.cli import run_stage


def main(argv=None) -> int:
    return run_stage("pruning_stats", pruning_stats, PruningConfig, __doc__, argv)


if __name__ == "__main__":
    sys.exit(main())
