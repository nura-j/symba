from typing import Any, Dict, List

from symba.data.pairs import find_errors, read_pairs


def check_pairs(data_dir: str, model: str, operation: str,
                min_pairs: int = 300) -> Dict[str, Any]:
    """Counts, errors and warnings for one model and operation.

    Errors make the pairs unusable. Warnings are given for fewer than
    ``min_pairs`` pairs and for pairs without other label tokens.
    """
    pairs = read_pairs(data_dir, model, operation)
    warnings = []
    if len(pairs) < min_pairs:
        warnings.append(f"only {len(pairs)} pairs")
    without = sum(not tokens for tokens in pairs["foil_token_ids"])
    if without:
        warnings.append(f"{without} pairs without other label tokens")
    return {
        "n_pairs": len(pairs),
        "baseline_labels": _counts(pairs["baseline_label"]),
        "modified_labels": _counts(pairs["modified_label"]),
        "n_repeated_ids": int(pairs["pair_id"].duplicated().sum()),
        "n_repeated_clean_prompts": int(pairs["clean"].duplicated().sum()),
        "n_equal_prompts": int((pairs["clean"] == pairs["corrupted"]).sum()),
        "errors": find_errors(pairs, operation),
        "warnings": warnings,
    }


def shared_pairs(data_dir: str, models: List[str],
                 operation: str) -> Dict[str, Any]:
    """Number of pair ids per model, in all models and in any model."""
    ids = {model: set(read_pairs(data_dir, model, operation)["pair_id"])
           for model in models}
    return {"per_model": {model: len(values) for model, values in ids.items()},
            "in_all": len(set.intersection(*ids.values())),
            "in_any": len(set.union(*ids.values()))}


def check_dataset(data_dir: str, models: List[str], operations: List[str],
                  min_pairs: int = 300) -> Dict[str, Any]:
    """Checks of every model and operation, and the pairs models share."""
    checks = {model: {operation: check_pairs(data_dir, model, operation,
                                             min_pairs)
                      for operation in operations} for model in models}
    results = [result for per_operation in checks.values()
               for result in per_operation.values()]
    return {
        "models": checks,
        "shared_pairs": {operation: shared_pairs(data_dir, models, operation)
                         for operation in operations},
        "n_errors": sum(len(result["errors"]) for result in results),
        "n_warnings": sum(len(result["warnings"]) for result in results),
    }


def _counts(values) -> Dict[str, int]:
    return {str(value): int(count)
            for value, count in values.value_counts().items()}
