"""Classification and selectivity at several ranks of the subspaces."""

import sys

from symba.core.cli import run_stage
from symba.representation import RepresentationConfig, rank_sensitivity


def main(argv=None) -> int:
    return run_stage("rank_sensitivity", rank_sensitivity, RepresentationConfig, __doc__, argv)


if __name__ == "__main__":
    sys.exit(main())
