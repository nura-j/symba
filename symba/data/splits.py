"""Cross-validation folds of the pairs.

The folds are made once and saved, and every analysis reads the same file. A
pair is never divided: its clean and corrupted prompts are in the same fold.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from symba.core.config import BaseConfig
from symba.core.run import require_file
from symba.data.pairs import DataError, load_dataset


def make_folds(pair_ids: List[str], n_folds: int, seed: int) -> List[List[str]]:
    """Divide the ids at random into folds whose sizes differ by at most one.

    The result does not depend on the order of ``pair_ids``.
    """
    ids = sorted(pair_ids)
    order = np.random.default_rng(seed).permutation(len(ids))
    return [sorted(ids[i] for i in order[fold::n_folds])
            for fold in range(n_folds)]


def splits_path(config: BaseConfig) -> Path:
    """Fold file of the configured model, seed and number of folds."""
    return Path(config.splits_dir) / (
        f"{config.model}_seed{config.split_seed}_folds{config.cv_folds}.json")


def create_splits(config: BaseConfig) -> Dict[str, Any]:
    """Make the folds of every operation of the configured model."""
    operations = {}
    for operation, pairs in load_dataset(config).items():
        if len(pairs) < config.cv_folds:
            raise DataError(f"{operation} has fewer pairs than folds")
        operations[operation] = {
            "n_pairs": len(pairs),
            "folds": make_folds(pairs["pair_id"].tolist(), config.cv_folds,
                                config.split_seed)}
    return {"model": config.model, "split_seed": config.split_seed,
            "cv_folds": config.cv_folds, "operations": operations}


def save_splits(config: BaseConfig, splits: Dict[str, Any],
                force: bool = False) -> Path:
    """Write the fold file; an existing file is replaced only with ``force``."""
    path = splits_path(config)
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists; results that used these folds "
                              f"no longer fit if it is overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(splits, file, indent=2)
        file.write("\n")
    return path


def load_splits(config: BaseConfig) -> Dict[str, Any]:
    """Read the fold file of the configured model."""
    path = require_file(
        splits_path(config),
        f"python -m symba.scripts.create_splits --models {config.model}")
    with open(path, encoding="utf-8") as file:
        splits = json.load(file)
    for name in ("split_seed", "cv_folds"):
        if splits[name] != getattr(config, name):
            raise DataError(f"{path} has {name} {splits[name]}; the config "
                            f"has {getattr(config, name)}")
    return splits


def train_test_indices(pairs: pd.DataFrame, splits: Dict[str, Any],
                       operation: str, test_fold: int
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """Row numbers of the training and test pairs, in the order of ``pairs``.

    ``pairs`` can be a part of the pairs the folds were made from.
    """
    fold_of = {pair_id: number for number, fold
               in enumerate(splits["operations"][operation]["folds"])
               for pair_id in fold}
    if not 0 <= test_fold < splits["cv_folds"]:
        raise ValueError(f"no fold {test_fold}")
    # train_idx = [i for i, pid in enumerate(ids) if pid in train_set]
    # left out pairs that are in no fold without a message.
    unknown = [pair_id for pair_id in pairs["pair_id"]
               if pair_id not in fold_of]
    if unknown:
        raise DataError(f"{len(unknown)} pairs of {operation} are in no fold, "
                        f"such as {unknown[0]}; the folds were made from "
                        f"other pairs")
    is_test = np.array([fold_of[pair_id] == test_fold
                        for pair_id in pairs["pair_id"]], dtype=bool)
    return np.flatnonzero(~is_test), np.flatnonzero(is_test)
