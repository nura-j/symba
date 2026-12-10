"""Captured energy of the subspace of every operation at several ranks."""

import sys

from symba.core.cli import run_stage
from symba.representation import RepresentationConfig, explained_variance


def main(argv=None) -> int:
    return run_stage("explained_variance", explained_variance, RepresentationConfig, __doc__, argv)


if __name__ == "__main__":
    sys.exit(main())
