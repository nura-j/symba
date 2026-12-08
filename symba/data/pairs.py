"""Loading of the prompt pairs."""

from pathlib import Path
from typing import Dict

import pandas as pd

from symba.core.config import BaseConfig
from symba.core.constants import OPERATION_TO_LABEL
from symba.core.run import require_file

REQUIRED_COLUMNS = ["base_id", "clean", "corrupted", "target_token_id",
                    "incorrect_idx", "foil_token_ids", "baseline_label",
                    "modified_label", "original_span", "modified_span"]


class DataError(Exception):
    """The pairs or the folds do not have the expected content."""


def load_pairs(data_dir: str, model: str, operation: str) -> pd.DataFrame:
    """Pairs of one model and operation, in the order of the file.

    Adds the columns ``operation`` and ``pair_id``, and turns
    ``foil_token_ids`` into lists of integers.
    """
    path = require_file(
        Path(data_dir) / model / operation / "pairs.csv",
        f"python -m symba.scripts.export_pairs --models {model}")
    # pairs = pd.read_csv(path)
    # read the quantifier "None" in the span columns as a missing value.
    pairs = pd.read_csv(path, keep_default_na=False)
    missing = [name for name in REQUIRED_COLUMNS if name not in pairs]
    if missing:
        raise DataError(f"{path} has no columns {missing}")
    pairs["foil_token_ids"] = [
        [int(token) for token in str(tokens).split(",")]
        for tokens in pairs["foil_token_ids"]]
    pairs["operation"] = operation
    pairs["pair_id"] = pairs["base_id"].astype(str)
    _check(pairs, operation, path)
    return pairs


def load_dataset(config: BaseConfig) -> Dict[str, pd.DataFrame]:
    """Pairs of the configured model, per operation."""
    if not config.model:
        raise ValueError("no model given")
    return {operation: load_pairs(config.data_dir, config.model, operation)
            for operation in config.operations}


def _check(pairs: pd.DataFrame, operation: str, path: Path) -> None:
    if pairs.empty:
        raise DataError(f"{path} has no pairs")
    if pairs["pair_id"].duplicated().any():
        raise DataError(f"{path} has repeated ids")
    if (pairs["clean"] == pairs["corrupted"]).any():
        raise DataError(f"{path} has pairs with two equal prompts")
    for column, label in (("baseline_label", "ENTAILMENT"),
                          ("modified_label", OPERATION_TO_LABEL[operation])):
        if (pairs[column] != label).any():
            raise DataError(f"{path} has a {column} that is not {label}")
