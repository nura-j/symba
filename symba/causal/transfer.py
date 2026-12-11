"""Statistics of the cross-operation steering.

Each cell of the matrix steers the pairs of a target operation with the
direction of a source operation. Diagonal cells measure steering within an
operation and off-diagonal cells transfer between operations; they are kept
apart. The relation test asks whether transfer is larger between operations
that lead to the same relation; its interval resamples the pairs of each
target operation, and a second test compares the relation grouping with all
other groupings of the operations.
"""

import json
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from symba.core.config import BaseConfig, option
from symba.core.constants import MODELS, OPERATION_TO_LABEL
from symba.core.run import require_file
from symba.core.stats import bootstrap_mean_ci, holm_bonferroni, summary_stats


def _values(group: pd.DataFrame, column: str) -> np.ndarray:
    """The values of the JSON lists in one column, without NaNs."""
    values: List[float] = []
    for encoded in group[column].dropna():
        values.extend(float(value) for value in json.loads(encoded))
    array = np.asarray(values, dtype=float)
    return array[np.isfinite(array)]


def cell_statistics(results: pd.DataFrame, samples: int = 10000,
                    seed: int = 42) -> pd.DataFrame:
    """Mean margin change and flip rate per cell, with bootstrap intervals
    and the means of the random directions."""
    rows = []
    for (source, target), group in results.groupby(["source_op",
                                                     "target_op"]):
        # A fallback to the aggregate columns for files without the lists
        # was dropped; cross_operation always writes the lists.
        margins = _values(group, "delta_margins")
        random_margins = _values(group, "random_delta_margins_all_seeds")
        flips = _values(group, "flip_indicators_baseline_correct")
        random_flips = _values(group, "random_flips_all_seeds")
        margin = bootstrap_mean_ci(margins, n_boot=samples, seed=seed)
        flip = bootstrap_mean_ci(flips, n_boot=samples, seed=seed)
        random_margin = float(np.nanmean(random_margins)) \
            if len(random_margins) else np.nan
        random_flip = float(np.nanmean(random_flips)) \
            if len(random_flips) else np.nan
        rows.append({
            "source_op": source,
            "target_op": target,
            "is_diagonal": source == target,
            "same_label": OPERATION_TO_LABEL.get(source)
            == OPERATION_TO_LABEL.get(target),
            "n": len(margins),
            "n_result_rows": len(group),
            "n_random_seeds": len(random_margins),
            "margin_mean": margin["mean"],
            "margin_ci_lo": margin["lo"],
            "margin_ci_hi": margin["hi"],
            "random_margin_mean": random_margin,
            "random_margin_std": float(np.nanstd(random_margins, ddof=1))
            if len(random_margins) > 1 else np.nan,
            "margin_excess_over_random": margin["mean"] - random_margin,
            "flip_mean": flip["mean"],
            "flip_ci_lo": flip["lo"],
            "flip_ci_hi": flip["hi"],
            "random_flip_mean": random_flip,
            "random_flip_std": float(np.nanstd(random_flips, ddof=1))
            if len(random_flips) > 1 else np.nan,
            "flip_excess_over_random": flip["mean"] - random_flip,
        })
    return pd.DataFrame(rows)


def relation_contrast(cells: pd.DataFrame, permutations: int = 10000,
                      seed: int = 42) -> Dict[str, Any]:
    """One-sided permutation test: is transfer larger between operations of
    the same relation than between operations of different relations?

    Off-diagonal cells only; the statistic is the margin change in excess
    of the random directions.
    """
    off = cells[~cells["is_diagonal"]]
    same = off[off["same_label"]]["margin_excess_over_random"] \
        .dropna().to_numpy()
    other = off[~off["same_label"]]["margin_excess_over_random"] \
        .dropna().to_numpy()
    if len(same) == 0 or len(other) == 0:
        return {"error": "insufficient off-diagonal cells"}
    rng = np.random.default_rng(seed)
    observed = same.mean() - other.mean()
    pooled = np.concatenate([same, other])
    null = np.empty(permutations)
    for draw in range(permutations):
        shuffled = rng.permutation(pooled)
        null[draw] = shuffled[:len(same)].mean() - shuffled[len(same):].mean()
    return {
        "same_label": summary_stats(same),
        "cross_label": summary_stats(other),
        "observed_difference": float(observed),
        "p_value_one_sided": float((np.sum(null >= observed) + 1)
                                   / (permutations + 1)),
        "n_perm": int(permutations),
    }


def contrast_interval(results: pd.DataFrame, samples: int = 10000,
                      seed: int = 42) -> Dict[str, Any]:
    """Bootstrap interval of the same- minus different-relation contrast.

    The pairs of each target operation are resampled, and a resampled pair
    keeps the responses to every source direction. The random baseline of a
    target is the same for all sources and cancels from the contrast.
    """
    off = results[results["source_op"] != results["target_op"]]
    groups = []
    for target, rows in off.groupby("target_op"):
        responses, same = [], []
        for source, cell in rows.groupby("source_op"):
            values: List[float] = []
            for encoded in cell["delta_margins"]:
                values.extend(float(value) for value in json.loads(encoded))
            responses.append(values)
            same.append(OPERATION_TO_LABEL.get(source)
                        == OPERATION_TO_LABEL.get(target))
        if len({len(values) for values in responses}) != 1:
            raise ValueError(f"{target}: the sources were not applied to "
                             "the same pairs")
        groups.append((np.asarray(responses, dtype=float),
                       np.asarray(same)))
    if not any(same.any() for _, same in groups) or not any(
            (~same).any() for _, same in groups):
        return {"error": "insufficient off-diagonal cells"}

    def contrast(means: List[np.ndarray]) -> np.ndarray:
        same = np.concatenate([value[mask] for value, (_, mask)
                               in zip(means, groups)])
        other = np.concatenate([value[~mask] for value, (_, mask)
                                in zip(means, groups)])
        return same.mean(axis=0) - other.mean(axis=0)

    rng = np.random.default_rng(seed)
    resampled = []
    for responses, _ in groups:
        rows = rng.integers(0, responses.shape[1],
                            (samples, responses.shape[1]))
        resampled.append(np.nanmean(responses[:, rows], axis=2))
    values = contrast(resampled)
    return {"estimate": float(contrast(
                [np.nanmean(responses, axis=1) for responses, _ in groups])),
            "ci_lo": float(np.percentile(values, 2.5)),
            "ci_hi": float(np.percentile(values, 97.5)),
            "n_boot": int(samples),
            "n_pairs_per_target": int(groups[0][0].shape[1])}


def grouping_test(cells: pd.DataFrame) -> Dict[str, Any]:
    """The relation grouping against every split of the operations into two
    equal groups.

    The statistic is the mean off-diagonal margin excess within groups minus
    between groups, and the p value is the share of the splits whose
    statistic is at least that of the relation grouping. Each split is
    counted with both group orders, so the smallest p value is two over the
    number of splits.
    """
    off = cells[~cells["is_diagonal"]]
    operations = sorted(set(off["source_op"]) | set(off["target_op"]))
    relations = [OPERATION_TO_LABEL.get(name) for name in operations]
    if len(operations) % 2 or relations.count(relations[0]) * 2 != len(
            operations):
        return {"error": "the relations do not split the operations in two "
                         "equal groups"}
    values = {(row.source_op, row.target_op): row.margin_excess_over_random
              for row in off.itertuples()}

    def statistic(group: Dict[str, int]) -> float:
        within = [value for (source, target), value in values.items()
                  if group[source] == group[target]]
        between = [value for (source, target), value in values.items()
                   if group[source] != group[target]]
        return float(np.mean(within) - np.mean(between))

    observed = statistic({name: OPERATION_TO_LABEL.get(name)
                          for name in operations})
    splits = [statistic({name: name in chosen for name in operations})
              for chosen in combinations(operations, len(operations) // 2)]
    return {"observed": observed, "n_assignments": len(splits),
            "p_value": float(np.mean([value >= observed - 1e-12
                                      for value in splits]))}


def transfer_report(results: pd.DataFrame, samples: int = 10000,
                    permutations: int = 10000, seed: int = 42,
                    threshold: float = 0.07) -> Dict[str, Any]:
    """Cell statistics, summaries of the diagonal and the off-diagonal
    cells, the strongest transfers and the relation test."""
    cells = cell_statistics(results, samples, seed)
    off = cells[~cells["is_diagonal"]]
    diagonal = cells[cells["is_diagonal"]]
    top = off.sort_values("margin_excess_over_random",
                          ascending=False).head(5)
    return {
        "primary_metric": "delta_margin",
        "secondary_metric": "flip_to_target_on_baseline_correct",
        "cells": cells.to_dict(orient="records"),
        "diagonal_summary": summary_stats(diagonal["margin_mean"]),
        "off_diagonal_summary": summary_stats(
            off["margin_excess_over_random"]),
        "n_off_diagonal_below_threshold": int(
            (off["flip_excess_over_random"] < threshold).sum()),
        "contamination_threshold": threshold,
        "contamination_threshold_metric": "flip_excess_over_random",
        "top_interference_pairs": top[
            ["source_op", "target_op", "margin_excess_over_random",
             "margin_ci_lo", "margin_ci_hi", "same_label"]].to_dict("records"),
        "same_vs_cross_label": relation_contrast(cells, permutations, seed),
        "same_vs_cross_label_bootstrap": contrast_interval(results, samples,
                                                           seed),
        "grouping_test": grouping_test(cells),
    }


def transfer_stats(config: BaseConfig, run) -> Dict[str, Any]:
    """Statistics of the cross-operation results of one model."""
    path = require_file(
        config.stage_dir("cross_operation") / "cross_operation_results.csv",
        f"python -m symba.scripts.cross_operation --model {config.model}")
    report = transfer_report(pd.read_csv(path), config.bootstrap_samples,
                             config.permutations, config.seed)
    run.save_json("transfer_stats.json", report)
    return report


@dataclass
class TransferHolmConfig(BaseConfig):
    """Shared settings, and the models of the Holm correction."""

    models: List[str] = option(list(MODELS), "models whose relation tests "
                                             "are corrected together")


def transfer_holm(config: TransferHolmConfig, run) -> Dict[str, Any]:
    """Holm correction of the relation tests of several models, and of the
    grouping tests when the transfer statistics hold them."""
    p_values, inputs, grouping = {}, {}, {}
    for model in config.models:
        path = require_file(
            TransferHolmConfig(results_dir=config.results_dir,
                               preset=config.preset, model=model)
            .stage_dir("transfer_stats") / "transfer_stats.json",
            f"python -m symba.scripts.transfer_stats --model {model}")
        with open(path, encoding="utf-8") as file:
            report = json.load(file)
        contrast = report["same_vs_cross_label"]
        if "error" in contrast:
            raise ValueError(f"{model}: {contrast['error']}")
        p_values[model] = contrast["p_value_one_sided"]
        inputs[model] = {"observed_difference":
                         contrast["observed_difference"],
                         "n_perm": contrast["n_perm"]}
        grouping[model] = report.get("grouping_test", {}).get("p_value")
    report = {"family": "cross_operation_transfer_same_vs_different_relation",
              "test": "one-sided permutation contrast per model",
              "holm": holm_bonferroni(p_values), "inputs": inputs}
    if all(value is not None for value in grouping.values()):
        report["grouping_holm"] = holm_bonferroni(grouping)
    run.save_json("transfer_holm.json", report)
    return report
