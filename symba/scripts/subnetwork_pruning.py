"""Train head gates for every operation and evaluate the head sets."""

import sys

from symba.causal import PruningConfig, subnetwork_pruning
from symba.core.cli import run_stage


def main(argv=None) -> int:
    return run_stage("subnetwork_pruning", subnetwork_pruning, PruningConfig, __doc__, argv)


if __name__ == "__main__":
    sys.exit(main())
