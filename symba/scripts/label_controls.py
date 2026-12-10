"""Relation controls of the operation classification."""

import sys

from symba.core.cli import run_stage
from symba.representation import RepresentationConfig, label_controls


def main(argv=None) -> int:
    return run_stage("label_controls", label_controls, RepresentationConfig, __doc__, argv)


if __name__ == "__main__":
    sys.exit(main())
