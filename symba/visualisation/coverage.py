import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional

from symba.core.config import PRESETS, BaseConfig
from symba.core.constants import DOMAINS
from symba.core.run import RECORD, MissingInputError
from symba.data.pairs import domain_of, load_pairs
from symba.data.splits import load_splits, train_test_indices

TEST_FOLD = 0

# Name in the report, stage, part of the fold, and the setting with the limit.
FOLD_ANALYSES = [
    ("relative_steering", "relative_steering", "test", "max_eval_pairs"),
    ("cross_operation", "cross_operation", "test", "max_eval_pairs"),
    ("subnetwork_pruning, train", "subnetwork_pruning", "train",
     "max_train_pairs"),
    ("subnetwork_pruning, test", "subnetwork_pruning", "test",
     "max_eval_pairs"),
]


def summarise(pair_ids: List[str],
              correct: Optional[Dict[str, bool]]) -> Dict[str, Any]:
    """Number of pairs, their domains, and how many the model gets right."""
    domains = Counter(domain_of(pair_id) for pair_id in pair_ids)
    summary: Dict[str, Any] = {
        "n": len(pair_ids),
        "domain_counts": dict(sorted(domains.items())),
        "domains_covered": sum(domain in domains for domain in DOMAINS)}
    if correct is not None:
        known = [correct[pair_id] for pair_id in pair_ids
                 if pair_id in correct]
        summary["n_baseline_correct"] = sum(known)
        summary["baseline_correct_share"] = (
            round(sum(known) / len(known), 4) if known else None)
    return summary


def coverage_report(config: BaseConfig) -> Dict[str, Any]:
    """Coverage of every finished analysis of one model and preset."""
    correct = _baseline_correct(config)
    analyses: Dict[str, Dict[str, Any]] = {}

    results = _finished(config, "dla", "dla_results.json")
    if results:
        analyses["dla"] = {
            operation: summarise(result["pair_ids"], correct)
            for operation, result in results.items()
            if isinstance(result, dict) and "pair_ids" in result}
    results = _finished(config, "steering_stats", "steering_stats.json")
    if results:
        analyses["steering_stats"] = {
            cell: summarise(pair_ids, correct)
            for cell, pair_ids in results["pair_ids_per_cell"].items()}
    for name, stage, side, setting in FOLD_ANALYSES:
        record = _finished(config, stage, RECORD)
        if record:
            used = record["config"]
            fold_ids = _fold_ids(
                replace(config, operations=used["operations"],
                        split_seed=used["split_seed"],
                        cv_folds=used["cv_folds"]), side, used[setting])
            analyses[name] = {operation: summarise(pair_ids, correct)
                              for operation, pair_ids in fold_ids.items()}
    if not analyses:
        raise MissingInputError(
            f"no finished analysis in {config.stage_dir('')}; the report "
            f"covers dla, steering_stats, relative_steering, cross_operation "
            f"and subnetwork_pruning")
    return {"model": config.model, "preset": config.preset,
            "baseline_predictions": correct is not None, "analyses": analyses}


def coverage_table(report: Dict[str, Any]) -> str:
    """The report as a Markdown table."""
    lines = [f"# Evaluation coverage: {report['model']}, {report['preset']}",
             "",
             f"| Analysis | Operation | Pairs | Domains (of {len(DOMAINS)}) "
             f"| Correct at baseline |",
             "| --- | --- | --- | --- | --- |"]
    for name, rows in report["analyses"].items():
        for key, row in rows.items():
            lines.append(f"| {name} | {key} | {row['n']} "
                         f"| {row['domains_covered']} "
                         f"| {row.get('n_baseline_correct', '-')} |")
    return "\n".join(lines) + "\n"


def _finished(config: BaseConfig, stage: str, name: str) -> Any:
    """Content of a result file if the stage has finished, otherwise None."""
    folder = config.stage_dir(stage)
    record = folder / RECORD
    if not record.exists() or _read(record)["status"] != "completed":
        return None
    return _read(folder / name)


def _baseline_correct(config: BaseConfig) -> Optional[Dict[str, bool]]:
    """Whether the model is right on each corrupted prompt.

    The baseline does not depend on the preset, and the file of the other
    preset is used when this one has none.
    """
    for preset in (config.preset, *PRESETS):
        results = _finished(replace(config, preset=preset),
                            "baseline_predictions",
                            "baseline_predictions.json")
        if results:
            return {record["pair_id"]: bool(record["correct"])
                    for result in results["operations"].values()
                    for record in result["records_corrupted"]}
    return None


def _fold_ids(config: BaseConfig, side: str,
              limit: int) -> Dict[str, List[str]]:
    """First ``limit`` pairs of one part of the fold; all pairs for 0."""
    splits = load_splits(config)
    ids = {}
    for operation in config.operations:
        pairs = load_pairs(config.data_dir, config.model, operation)
        train, test = train_test_indices(pairs, splits, operation, TEST_FOLD)
        rows = train if side == "train" else test
        chosen = pairs["pair_id"].iloc[rows].tolist()
        ids[operation] = chosen[:limit] if limit else chosen
    return ids


def _read(path: Path) -> Any:
    with open(path, encoding="utf-8") as file:
        return json.load(file)
