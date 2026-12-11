"""Tables, figures and the coverage report."""

from symba.visualisation.coverage import coverage_report, coverage_table
from symba.visualisation.figures import paper_figures
from symba.visualisation.tables import (PaperConfig, Results, paper_tables,
                                        rq1_table)

__all__ = ["PaperConfig", "Results", "coverage_report", "coverage_table",
           "paper_figures", "paper_tables", "rq1_table"]
