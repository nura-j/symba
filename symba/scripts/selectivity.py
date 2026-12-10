"""Selectivity of the subspace of every operation, with Holm-corrected tests."""

import sys

from symba.core.cli import run_stage
from symba.representation import RepresentationConfig, selectivity


def main(argv=None) -> int:
    return run_stage("selectivity", selectivity, RepresentationConfig,
                     __doc__, argv)


if __name__ == "__main__":
    sys.exit(main())
