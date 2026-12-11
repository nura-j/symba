"""Steering: adding a direction of an operation to the activations.

A direction is fitted on the training pairs of fold 0 and added at the last
token of held-out prompts. Forward steering adds it to the clean prompt and
should move the model toward the relation of the corrupted one; inverse
steering subtracts it from the corrupted prompt and should move the model
back. The outcome is the change of the margin between the two answers.
"""

import json
import logging
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from symba.core.config import BaseConfig, option
from symba.core.constants import COMPONENTS, OPERATION_TO_LABEL
from symba.core.run import MissingInputError, require_file
from symba.data.pairs import load_dataset
from symba.models.activations import (cached_layers, last_token_activations,
                                      load_deltas)
from symba.models.scoring import correct_token, predict_labels
from symba.representation.controls import relation_subspace, remove_subspace
from symba.representation.subspaces import fit_subspace, operation_folds

METHODS = ("svd", "caa")
CONTROL_METHODS = ("relation_caa", "caa_label_residualised")
REGIMES = ("forward", "inverse")
log = logging.getLogger("symba")


@dataclass
class SteeringConfig(BaseConfig):
    """Shared settings, and the settings of the steering stages."""

    component: str = option("resid_post", "activation that is steered")
    layers: List[int] = option([], "layers to steer (default: all in the "
                                   "cache)")
    methods: List[str] = option(
        list(METHODS) + list(CONTROL_METHODS),
        "directions: svd, caa, and the controls relation_caa and "
        "caa_label_residualised")
    alphas: List[float] = option([5.0, 10.0, 20.0],
                                 "strengths of the fixed steering")
    relative_alphas: List[float] = option(
        [0.25, 0.5, 1.0, 2.0], "strengths of the relative steering, in "
                               "units of the activation size")
    random_directions: int = option(
        10, "random directions each steering result is compared with")
    max_eval_pairs: int = option(
        50, "held-out pairs per operation that are steered (0: all)")
    bootstrap_samples: int = option(10000, "samples of each bootstrap")
    permutations: int = option(10000, "draws of each permutation test")

    def __post_init__(self):
        super().__post_init__()
        if self.component not in COMPONENTS:
            raise ValueError(f"unknown component {self.component!r}")
        unknown = [name for name in self.methods
                   if name not in METHODS + CONTROL_METHODS]
        if unknown or len(set(self.methods)) != len(self.methods):
            raise ValueError(f"methods must be distinct names from "
                             f"{METHODS + CONTROL_METHODS}")

    @classmethod
    def full(cls, **settings) -> "SteeringConfig":
        """Steer all held-out pairs."""
        settings.setdefault("max_eval_pairs", 0)
        return cls(preset="full", **settings)

    def steered_layers(self) -> List[int]:
        """Layers in the cache, or the configured ones."""
        found = cached_layers(self, self.component, self.operations[0])
        missing = [layer for layer in self.layers if layer not in found]
        if missing:
            raise MissingInputError(
                f"layers {missing} are not in the cache, which has {found}")
        return [layer for layer in found if layer in self.layers] \
            if self.layers else found


def unit(vector: np.ndarray) -> np.ndarray:
    """The vector divided by its length."""
    length = np.linalg.norm(vector)
    if length == 0:
        raise ValueError("the direction is the zero vector")
    return vector / length


def build_direction(method: str, operation: str,
                    train_deltas: Dict[str, np.ndarray]) -> np.ndarray:
    """Unit steering direction of an operation from training deltas.

    ``svd``: first right singular vector, with the sign of the mean delta.
    ``caa``: mean delta. ``relation_caa``: mean delta of all operations with
    the same relation. ``caa_label_residualised``: mean delta after the
    relation subspace is removed. ``train_deltas`` holds every operation.
    """
    own = np.asarray(train_deltas[operation], dtype=np.float64)
    if method == "caa":
        return unit(own.mean(axis=0))
    if method == "svd":
        direction = fit_subspace(own, 1).basis[0].copy()
        if float(direction @ own.mean(axis=0)) < 0:
            direction = -direction
        return unit(direction)
    if method == "relation_caa":
        relation = OPERATION_TO_LABEL[operation]
        return unit(np.vstack([rows for name, rows in train_deltas.items()
                               if OPERATION_TO_LABEL[name] == relation])
                    .mean(axis=0))
    if method == "caa_label_residualised":
        rest = remove_subspace(own, relation_subspace(train_deltas))
        return unit(rest.mean(axis=0))
    raise ValueError(f"unknown method {method!r}")


def random_unit_direction(width: int, rng: np.random.Generator) -> np.ndarray:
    """A direction drawn uniformly from the sphere."""
    vector = rng.standard_normal(width)
    return vector / np.linalg.norm(vector)


def activation_rms(model, prompts: List[str], layer: int, component: str,
                   batch_size: int = 16, n: int = 32) -> float:
    """Root mean square of the last-token activations of the first prompts.

    This is the unit of the relative steering strengths.
    """
    values = last_token_activations(model, prompts[:n], [component], [layer],
                                    batch_size)[component]
    return float(np.sqrt((values[:, 0, :] ** 2).mean()))


@contextmanager
def steering_hook(model, layer: int, direction: np.ndarray, alpha: float,
                  component: str = "resid_post"):
    """Add ``alpha * direction`` to the activation at the last token."""
    import torch
    device = next(model.parameters()).device
    shift = torch.tensor(alpha * direction, dtype=torch.float32,
                         device=device)

    def add(value, hook):
        value = value.clone()
        value[:, -1, :] = value[:, -1, :] + shift.to(value.dtype)
        return value

    model.add_hook(f"blocks.{layer}.hook_{component}", add)
    try:
        yield
    finally:
        model.reset_hooks()


def _margin(record: Dict, operation_token: int, entailment_token: int,
            regime: str) -> float:
    """Logit of the corrupted answer minus the clean one; inverse: reversed."""
    logits = dict(zip(record["candidate_token_ids"],
                      record["candidate_logits"]))
    margin = float(logits[operation_token] - logits[entailment_token])
    return margin if regime == "forward" else -margin


def evaluate_steering(model, pairs: pd.DataFrame, direction: np.ndarray,
                      alpha: float, layer: int, regime: str,
                      component: str = "resid_post", batch_size: int = 16,
                      baseline: Optional[Dict] = None) -> Dict[str, Any]:
    """Change of the margin, and flips to the target answer.

    Forward: the clean prompts are steered with ``+alpha`` toward the answer
    of the corrupted prompt. Inverse: the corrupted prompts are steered with
    ``-alpha`` toward the answer of the clean prompt. The flip rate counts
    only pairs whose prediction without steering is correct.
    """
    if regime == "forward":
        variant, signed, target_variant = "clean", alpha, "corrupted"
    elif regime == "inverse":
        variant, signed, target_variant = "corrupted", -alpha, "clean"
    else:
        raise ValueError(f"unknown regime {regime!r}")
    rows = [pair for _, pair in pairs.iterrows()]
    baseline = baseline or predict_labels(model, pairs, variant, batch_size)
    if [str(record["pair_id"]) for record in baseline["records"]] != \
            pairs["pair_id"].astype(str).tolist():
        raise ValueError("the baseline predictions are for other pairs")
    with steering_hook(model, layer, direction, signed, component):
        steered = predict_labels(model, pairs, variant, batch_size)

    records = []
    for pair, before, after in zip(rows, baseline["records"],
                                   steered["records"]):
        target = correct_token(pair, target_variant)
        corrupted = correct_token(pair, "corrupted")
        clean = correct_token(pair, "clean")
        margin_before = _margin(before, corrupted, clean, regime)
        margin_after = _margin(after, corrupted, clean, regime)
        records.append({
            "pair_id": before["pair_id"],
            "steer_target_token_id": int(target),
            "baseline_correct": bool(before["correct"]),
            "flipped_to_target": bool(after["pred_token_id"] == target
                                      and before["pred_token_id"] != target),
            "already_target": bool(before["pred_token_id"] == target),
            "margin_base": margin_before,
            "margin_steered": margin_after,
            "delta_margin": margin_after - margin_before,
        })
    changes = np.asarray([record["delta_margin"] for record in records])
    eligible = [record for record in records if record["baseline_correct"]]
    return {
        "regime": regime,
        "alpha": float(alpha),
        "layer": int(layer),
        "delta_margin_mean": float(changes.mean())
        if len(changes) else float("nan"),
        "delta_margin_std": float(changes.std(ddof=1))
        if len(changes) > 1 else 0.0,
        "delta_margin_median": float(np.median(changes))
        if len(changes) else float("nan"),
        "flip_to_target": float(np.mean([record["flipped_to_target"]
                                         for record in eligible]))
        if eligible else float("nan"),
        "n_eligible": len(eligible),
        "n_total": len(records),
        "records": records,
    }


def random_direction_controls(model, pairs: pd.DataFrame, width: int,
                              alpha: float, layer: int, regime: str,
                              draws: int, seed: int,
                              component: str = "resid_post",
                              batch_size: int = 16,
                              baseline: Optional[Dict] = None) -> List[Dict]:
    """The same evaluation with random directions, one result per draw."""
    results = []
    for draw in range(draws):
        draw_seed = seed + 7919 * draw
        result = evaluate_steering(
            model, pairs, random_unit_direction(
                width, np.random.default_rng(draw_seed)),
            alpha, layer, regime, component, batch_size, baseline)
        result.pop("records")
        result["control_seed"] = draw_seed
        results.append(result)
    return results


class SteeringData:
    """Pairs, folds and training deltas of the steered component."""

    def __init__(self, config: SteeringConfig):
        self.config = config
        self.pairs = load_dataset(config)
        self.folds = operation_folds(config, self.pairs)

    def train_deltas(self, layer: int) -> Dict[str, np.ndarray]:
        """Training deltas of fold 0 of every operation at one layer."""
        return {name: load_deltas(self.config, self.config.component, name,
                                  layer, pairs["pair_id"].tolist())
                [self.folds[name][0][0]]
                for name, pairs in self.pairs.items()}

    def eval_pairs(self, operation: str) -> pd.DataFrame:
        """Held-out pairs of fold 0 that are steered."""
        test = self.pairs[operation].iloc[self.folds[operation][0][1]]
        limit = self.config.max_eval_pairs
        return test.head(limit) if limit else test


def _save(run, name: str, content: Any) -> None:
    with open(run.path(name), "w", encoding="utf-8") as file:
        json.dump(content, file, indent=2)


def steering(config: SteeringConfig, run, model=None,
             relative: bool = False) -> Dict[str, Any]:
    """Steering with every method, layer, strength and regime.

    With ``relative``, a strength is multiplied by the activation size of
    the operation's clean prompts at the layer. The results are saved after
    every cell; when a run stops, ``--resume`` skips the cells in the file.
    """
    from symba.models import load_model
    model = model or load_model(config)
    data = SteeringData(config)
    alphas = config.relative_alphas if relative else config.alphas
    path = run.path("steering_results.json")
    results: List[Dict] = []
    if run.resume and path.exists():
        with open(path, encoding="utf-8") as file:
            results = json.load(file)["records"]
    done = {(record["operation"], record["method"], record["layer"],
             record["alpha_spec"], record["regime"]) for record in results}
    layers = config.steered_layers()
    for operation in config.operations:
        pairs = data.eval_pairs(operation)
        for layer in layers:
            scale = activation_rms(
                model, data.pairs[operation]["clean"].tolist(), layer,
                config.component, config.batch_size) if relative else 1.0
            train = data.train_deltas(layer)
            directions = {method: build_direction(method, operation, train)
                          for method in config.methods}
            baselines, controls = {}, {}
            for method, direction in directions.items():
                for alpha_spec in alphas:
                    alpha = alpha_spec * scale if relative else alpha_spec
                    for regime in REGIMES:
                        if (operation, method, layer, alpha_spec,
                                regime) in done:
                            continue
                        if regime not in baselines:
                            baselines[regime] = predict_labels(
                                model, pairs,
                                "clean" if regime == "forward"
                                else "corrupted", config.batch_size)
                        if (alpha_spec, regime) not in controls:
                            controls[alpha_spec, regime] = \
                                random_direction_controls(
                                    model, pairs, len(direction), alpha,
                                    layer, regime, config.random_directions,
                                    config.seed, config.component,
                                    config.batch_size, baselines[regime])
                        result = evaluate_steering(
                            model, pairs, direction, alpha, layer, regime,
                            config.component, config.batch_size,
                            baselines[regime])
                        result.update({
                            "operation": operation, "method": method,
                            "direction_class": "control"
                            if method in CONTROL_METHODS else "operation",
                            "alpha_spec": alpha_spec,
                            "alpha_absolute": float(alpha),
                            "activation_rms": float(scale),
                            "relative": relative,
                            "random_controls": controls[alpha_spec, regime],
                        })
                        result["records_summary"] = {
                            "n": len(result.pop("records"))}
                        results.append(result)
                        _save(run, "steering_results.json",
                              {"records": results})
            log.info("%s, layer %d done", operation, layer)
    _save(run, "steering_results.json", {"records": results})
    return {"records": results}


def relative_steering(config: SteeringConfig, run,
                      model=None) -> Dict[str, Any]:
    """Steering with strengths relative to the activation size."""
    return steering(config, run, model, relative=True)


def cross_operation(config: SteeringConfig, run,
                    model=None) -> Dict[str, Any]:
    """Steering of each operation's pairs with every operation's direction.

    The SVD directions are used at the middle steered layer, forward, with
    the largest relative strength scaled by the activation size of the
    target operation.
    """
    from symba.models import load_model
    model = model or load_model(config)
    data = SteeringData(config)
    layers = config.steered_layers()
    layer = layers[len(layers) // 2]
    alpha_spec = max(config.relative_alphas)
    train = data.train_deltas(layer)
    directions = {name: build_direction("svd", name, train)
                  for name in config.operations}
    rows, scales = [], {}
    for target in config.operations:
        pairs = data.eval_pairs(target)
        scales[target] = activation_rms(
            model, data.pairs[target]["clean"].tolist(), layer,
            config.component, config.batch_size)
        alpha = alpha_spec * scales[target]
        baseline = predict_labels(model, pairs, "clean", config.batch_size)
        controls = random_direction_controls(
            model, pairs, model.cfg.d_model, alpha, layer, "forward",
            config.random_directions, config.seed, config.component,
            config.batch_size, baseline)
        for source in config.operations:
            result = evaluate_steering(
                model, pairs, directions[source], alpha, layer, "forward",
                config.component, config.batch_size, baseline)
            rows.append({
                "source_op": source, "target_op": target,
                "layer": layer, "alpha": float(alpha),
                "alpha_spec": alpha_spec,
                "activation_rms": scales[target],
                "relative": True,
                "delta_margin_mean": result["delta_margin_mean"],
                "delta_margin_std": result["delta_margin_std"],
                "delta_margin_median": result["delta_margin_median"],
                "delta_margins": json.dumps(
                    [record["delta_margin"] for record in result["records"]]),
                "random_delta_margin_mean": float(np.nanmean(
                    [control["delta_margin_mean"] for control in controls])),
                "random_delta_margins_all_seeds": json.dumps(
                    [control["delta_margin_mean"] for control in controls]),
                "flip_to_target": result["flip_to_target"],
                "flip_indicators_baseline_correct": json.dumps(
                    [float(record["flipped_to_target"])
                     for record in result["records"]
                     if record["baseline_correct"]]),
                "random_flip_to_target": float(np.nanmean(
                    [control["flip_to_target"] for control in controls])),
                "random_flips_all_seeds": json.dumps(
                    [control["flip_to_target"] for control in controls]),
                "n_eligible": result["n_eligible"],
            })
        log.info("%s done", target)
    pd.DataFrame(rows).to_csv(run.path("cross_operation_results.csv"),
                              index=False)
    meta = {"layer": layer, "relative": True, "alpha_spec": alpha_spec,
            "activation_rms_by_target": scales, "n_cells": len(rows)}
    run.save_json("cross_operation_meta.json", meta)
    return meta


def sign_flip_p(values: np.ndarray, draws: int,
                rng: np.random.Generator) -> float:
    """Two-sided sign-flip permutation p-value of the mean against zero."""
    values = np.asarray(values, dtype=np.float64)
    signs = rng.choice([-1.0, 1.0], size=(draws, len(values)))
    null = np.abs((signs * values).mean(axis=1))
    return float((1 + (null >= abs(values.mean())).sum()) / (1 + draws))


def bootstrap_mean(values: np.ndarray, samples: int,
                   rng: np.random.Generator) -> Dict[str, float]:
    """Mean with a 95% bootstrap interval."""
    values = np.asarray(values, dtype=np.float64)
    means = values[rng.integers(0, len(values),
                                (samples, len(values)))].mean(axis=1)
    return {"mean": float(values.mean()),
            "ci_lo": float(np.percentile(means, 2.5)),
            "ci_hi": float(np.percentile(means, 97.5))}


def best_steering_cells(records: List[Dict]):
    """Best layer per regime and operation, and the strengths used there.

    The best layer has the largest absolute mean margin change of the SVD
    direction at the largest strength.
    """
    strongest = max(record["alpha_spec"] for record in records)
    best: Dict[tuple, Dict] = {}
    for record in records:
        if record["method"] != "svd" or record["alpha_spec"] != strongest:
            continue
        key = (record["regime"], record["operation"])
        if key not in best or abs(record["delta_margin_mean"]) > abs(
                best[key]["delta_margin_mean"]):
            best[key] = record
    alphas = {}
    for record in records:
        key = (record["regime"], record["operation"])
        if key in best and record["layer"] == best[key]["layer"]:
            alphas[key + (record["alpha_spec"],)] = record["alpha_absolute"]
    return best, alphas


def steering_stats(config: SteeringConfig, run, model=None) -> Dict[str, Any]:
    """Margin changes per pair at the best layers, with tests.

    For every regime and operation, the best layer of the relative steering
    is steered again with the four directions and all strengths, keeping
    the change of every pair. Each cell gets a bootstrap interval and a
    sign-flip test against zero, and the mean direction is compared with the
    SVD direction pair by pair.
    """
    from symba.models import load_model
    path = require_file(
        config.stage_dir("relative_steering") / "steering_results.json",
        f"python -m symba.scripts.relative_steering --model {config.model}")
    with open(path, encoding="utf-8") as file:
        best, alphas = best_steering_cells(json.load(file)["records"])
    methods = list(METHODS + CONTROL_METHODS)
    strengths = sorted({key[2] for key in alphas})
    model = model or load_model(config)
    data = SteeringData(config)
    rng = np.random.default_rng(config.seed)
    margins, pair_ids, cells = {}, {}, []
    for (regime, operation), record in sorted(best.items()):
        layer = record["layer"]
        pairs = data.eval_pairs(operation)
        train = data.train_deltas(layer)
        baseline = predict_labels(
            model, pairs, "clean" if regime == "forward" else "corrupted",
            config.batch_size)
        pair_ids[f"{regime}__{operation}"] = pairs["pair_id"].tolist()
        for method in methods:
            direction = build_direction(method, operation, train)
            for strength in strengths:
                alpha = alphas[(regime, operation, strength)]
                result = evaluate_steering(
                    model, pairs, direction, alpha, layer, regime,
                    config.component, config.batch_size, baseline)
                changes = np.array([pair["delta_margin"]
                                    for pair in result["records"]],
                                   dtype=np.float64)
                margins[(regime, operation, method, strength)] = changes
                cells.append({
                    "regime": regime, "operation": operation,
                    "layer": int(layer), "method": method,
                    "alpha_spec": strength, "alpha_absolute": float(alpha),
                    "n": int(len(changes)),
                    "flip_to_target": result["flip_to_target"],
                    "bootstrap": bootstrap_mean(
                        changes, config.bootstrap_samples, rng),
                    "sign_flip_p_two_sided": sign_flip_p(
                        changes, config.permutations, rng),
                })
        log.info("%s %s, layer %d done", regime, operation, layer)
    paired = []
    for (regime, operation), record in sorted(best.items()):
        for strength in strengths:
            difference = (margins[(regime, operation, "caa", strength)]
                          - margins[(regime, operation, "svd", strength)])
            paired.append({
                "regime": regime, "operation": operation,
                "layer": int(record["layer"]), "alpha_spec": strength,
                "comparison": "caa_minus_svd",
                "bootstrap": bootstrap_mean(difference,
                                            config.bootstrap_samples, rng),
                "sign_flip_p_two_sided": sign_flip_p(
                    difference, config.permutations, rng),
            })
    np.savez_compressed(run.path("per_example_margins.npz"), **{
        f"{regime}__{operation}__{method}__{strength}": values
        for (regime, operation, method, strength), values in margins.items()})
    results = {
        "methods": methods, "strengths": strengths,
        "n_boot": config.bootstrap_samples, "n_perm": config.permutations,
        "best_layer_per_cell": {f"{regime}__{operation}": int(record["layer"])
                                for (regime, operation), record
                                in best.items()},
        "pair_ids_per_cell": pair_ids,
        "cells": cells, "paired_caa_vs_svd": paired,
    }
    run.save_json("steering_stats.json", results)
    return results
