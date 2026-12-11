"""Draw the figures of the paper and the thesis as PDF files from the results
of all models."""

import sys

from symba.core.cli import run_stage
from symba.visualisation.figures import paper_figures
from symba.visualisation.tables import PaperConfig


def main(argv=None) -> int:
    return run_stage("paper_figures", paper_figures, PaperConfig, __doc__,
                     argv, needs_model=False)


if __name__ == "__main__":
    sys.exit(main())
