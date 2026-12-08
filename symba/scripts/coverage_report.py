"""Report the pairs and domains each finished analysis was evaluated on.
"""

import argparse
import sys

from symba.core.cli import (add_config_arguments, add_run_arguments,
                            config_from_args)
from symba.core.config import BaseConfig
from symba.core.run import MissingInputError, Run
from symba.visualisation.coverage import coverage_report, coverage_table


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser, BaseConfig)
    add_run_arguments(parser)
    args = parser.parse_args(argv)
    config = config_from_args(args, BaseConfig)
    if not config.model:
        parser.error("--model is needed")
    try:
        report = coverage_report(config)
    except MissingInputError as error:
        parser.error(str(error))

    table = coverage_table(report)
    with Run("coverage", config, resume=args.resume, force=args.force) as run:
        run.save_json("coverage.json", report)
        run.path("coverage.md").write_text(table, encoding="utf-8")
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
