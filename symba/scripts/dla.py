"""Logit lens and direct logit attribution for the first pairs."""

import sys

from symba.causal import AttributionConfig, dla
from symba.core.cli import run_stage


def main(argv=None) -> int:
    return run_stage("dla", dla, AttributionConfig, __doc__, argv)


if __name__ == "__main__":
    sys.exit(main())
