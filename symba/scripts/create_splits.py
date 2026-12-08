"""Divide the pairs of each model and operation into cross-validation folds.

The folds are saved in ``<splits-dir>/<model>_seed<seed>_folds<n>.json``.
"""

import argparse
import sys

from symba.core.config import BaseConfig
from symba.core.constants import MODELS
from symba.data.splits import create_splits, save_splits, splits_path


def main(argv=None) -> int:
    defaults = BaseConfig()
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(MODELS),
                        choices=list(MODELS), metavar="MODEL",
                        help="short model names (default: all)")
    parser.add_argument("--data-dir", default=defaults.data_dir,
                        help="folder with the pairs")
    parser.add_argument("--splits-dir", default=defaults.splits_dir,
                        help="folder for the fold files")
    parser.add_argument("--split-seed", type=int, default=defaults.split_seed,
                        help="seed of the fold assignment")
    parser.add_argument("--cv-folds", type=int, default=defaults.cv_folds,
                        help="number of folds")
    parser.add_argument("--force", action="store_true",
                        help="overwrite existing fold files")
    args = parser.parse_args(argv)

    configs = [BaseConfig(model=model, data_dir=args.data_dir,
                          splits_dir=args.splits_dir,
                          split_seed=args.split_seed, cv_folds=args.cv_folds)
               for model in args.models]
    existing = [str(splits_path(config)) for config in configs
                if splits_path(config).exists()]
    if existing and not args.force:
        parser.error(f"{', '.join(existing)} exists; use --force to overwrite")
    for config in configs:
        splits = create_splits(config)
        path = save_splits(config, splits, args.force)
        total = sum(entry["n_pairs"]
                    for entry in splits["operations"].values())
        print(f"{total:5d} pairs in {args.cv_folds} folds in {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
