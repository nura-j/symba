"""Classify the operations from the text of the prompts alone."""

import sys

from symba.core.cli import run_stage
from symba.representation import RepresentationConfig, surface_controls


def main(argv=None) -> int:
    return run_stage("surface_controls", surface_controls, RepresentationConfig, __doc__, argv)


if __name__ == "__main__":
    sys.exit(main())
