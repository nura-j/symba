import argparse
import json
import sys
from pathlib import Path

from symba.core.config import BaseConfig
from symba.core.constants import MODELS, OPERATIONS
from symba.core.run import MissingInputError
from symba.data.pairs import DataError
from symba.data.preprocessing import check_dataset


def main(argv=None) -> int:
    defaults = BaseConfig()
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(MODELS),
                        choices=list(MODELS), metavar="MODEL",
                        help="short model names (default: all)")
    parser.add_argument("--operations", nargs="+", default=OPERATIONS,
                        choices=OPERATIONS, metavar="OPERATION",
                        help="operations to check (default: all)")
    parser.add_argument("--data-dir", default=defaults.data_dir,
                        help="folder with the pairs")
    parser.add_argument("--min-pairs", type=int, default=300,
                        help="warn when an operation has fewer pairs")
    parser.add_argument("--output", default="results/preprocessing.json",
                        help="file for the results")
    args = parser.parse_args(argv)

    try:
        report = check_dataset(args.data_dir, args.models, args.operations,
                               args.min_pairs)
    except (DataError, MissingInputError) as error:
        parser.error(str(error))
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    for model, checks in report["models"].items():
        total = sum(check["n_pairs"] for check in checks.values())
        print(f"{model:22s}{total:6d} pairs")
        for operation, check in checks.items():
            for kind in ("errors", "warnings"):
                for message in check[kind]:
                    print(f"  {kind[:-1]}: {operation}: {message}")
    in_all = sum(entry["in_all"] for entry in report["shared_pairs"].values())
    in_any = sum(entry["in_any"] for entry in report["shared_pairs"].values())
    print(f"{in_all} of {in_any} pairs are in all {len(args.models)} models")
    print(f"{report['n_errors']} errors, {report['n_warnings']} warnings; "
          f"details in {path}")
    return 1 if report["n_errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
