"""Loading of the prompt pairs."""

from pathlib import Path
from typing import Dict, List

import pandas as pd

from symba.core.config import BaseConfig
from symba.core.constants import DOMAINS, OPERATION_TO_LABEL
from symba.core.run import require_file

REQUIRED_COLUMNS = ["base_id", "clean", "corrupted", "target_token_id",
                    "incorrect_idx", "foil_token_ids", "baseline_label",
                    "modified_label", "original_span", "modified_span"]


class DataError(Exception):
    """The pairs or the folds do not have the expected content."""


def read_pairs(data_dir: str, model: str, operation: str) -> pd.DataFrame:
    """Pairs of one model and operation without a check of the content.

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
        [int(token) for token in str(tokens).split(",") if token.strip()]
        for tokens in pairs["foil_token_ids"]]
    pairs["operation"] = operation
    pairs["pair_id"] = pairs["base_id"].astype(str)
    return pairs


def find_errors(pairs: pd.DataFrame, operation: str) -> List[str]:
    """Faults that make the pairs of an operation unusable."""
    if pairs.empty:
        return ["no pairs"]
    errors = []
    repeated = int(pairs["pair_id"].duplicated().sum())
    if repeated:
        errors.append(f"{repeated} repeated ids")
    equal = int((pairs["clean"] == pairs["corrupted"]).sum())
    if equal:
        errors.append(f"{equal} pairs with two equal prompts")
    for column, label in (("baseline_label", "ENTAILMENT"),
                          ("modified_label", OPERATION_TO_LABEL[operation])):
        wrong = int((pairs[column] != label).sum())
        if wrong:
            errors.append(f"{wrong} pairs with a {column} that is not {label}")
    return errors


def load_pairs(data_dir: str, model: str, operation: str) -> pd.DataFrame:
    """Pairs of one model and operation, in the order of the file."""
    pairs = read_pairs(data_dir, model, operation)
    errors = find_errors(pairs, operation)
    if errors:
        raise DataError(f"{model}, {operation}: {'; '.join(errors)}")
    return pairs


def load_dataset(config: BaseConfig) -> Dict[str, pd.DataFrame]:
    """Pairs of the configured model, per operation."""
    if not config.model:
        raise ValueError("no model given")
    return {operation: load_pairs(config.data_dir, config.model, operation)
            for operation in config.operations}


def domain_of(pair_id: str) -> str:
    """Domain in a pair id such as ``negation_law_0012_clean``."""
    for part in pair_id.split("_"):
        if part in DOMAINS:
            return part
    return "unknown"
