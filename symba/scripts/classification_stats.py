"""Bootstrap intervals and a label permutation test for the classification."""

import sys

from symba.core.cli import run_stage
from symba.representation import RepresentationConfig, classification_stats


def main(argv=None) -> int:
    return run_stage("classification_stats", classification_stats,
                     RepresentationConfig, __doc__, argv)


if __name__ == "__main__":
    sys.exit(main())
