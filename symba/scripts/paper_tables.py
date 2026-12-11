"""Write the tables of the paper and the thesis as LaTeX and CSV from the
results of all models."""

import sys

from symba.core.cli import run_stage
from symba.visualisation.tables import PaperConfig, paper_tables


def main(argv=None) -> int:
    return run_stage("paper_tables", paper_tables, PaperConfig, __doc__,
                     argv, needs_model=False)


if __name__ == "__main__":
    sys.exit(main())
