"""Head pruning: the smallest set of attention heads that keeps the effect.

For each operation, a gate in [0, 1] on every attention head is trained so
that the gated model keeps the full model's change of the margin between the
clean and the corrupted prompt, while a Lagrangian penalty drives the share
of open gates toward a target. The weights of the model stay fixed. The
resulting head set is evaluated on held-out pairs:

- faithfulness: the share of the effect kept when only the set is active;
- completeness: the share of the effect lost when the set is removed;
- specificity: the share kept on the other operations, against random head
  sets of the same size.

The gates are hard-concrete variables with the limits, temperature and
evaluation rule of the reference implementation of structured pruning.
"""

import json
import logging
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd

from symba.core.config import BaseConfig, option
from symba.core.run import require_file
from symba.data.pairs import load_dataset
from symba.models.model import tokenise
from symba.models.scoring import correct_token
from symba.representation.subspaces import operation_folds

LIMIT_LEFT, LIMIT_RIGHT = -0.1, 1.1
TEMPERATURE = 2.0 / 3.0
FACTOR = 0.8
EPS = 1e-6
Head = Tuple[int, int]
log = logging.getLogger("symba")


@dataclass
class PruningConfig(BaseConfig):
    """Shared settings, and the settings of the head pruning."""

    steps: int = option(1500, "training steps per operation")
    batch_pairs: int = option(8, "training pairs per step")
    micro_batch_pairs: int = option(4, "pairs per backward pass within a "
                                       "step (memory only)")
    split_backward: bool = option(
        False, "run the backward pass of the corrupted and of the clean "
               "prompts one after the other (memory only)")
    lr: float = option(0.05, "learning rate of the gates")
    reg_lr: float = option(0.05, "learning rate of the Lagrange "
                                 "multipliers")
    target_sparsity: float = option(0.9, "share of heads to close")
    warmup_steps: int = option(200, "steps over which the target is "
                                    "reached")
    init_log_alpha: float = option(2.0, "starting value of the gate "
                                        "parameters")
    random_masks: int = option(10, "random head sets of the same size for "
                                   "the specificity")
    max_train_pairs: int = option(256, "training pairs per operation "
                                       "(0: all)")
    max_eval_pairs: int = option(128, "held-out pairs per operation (0: all)")
    bootstrap_samples: int = option(10000, "samples of the bootstrap of "
                                           "pruning_stats")

    def __post_init__(self):
        super().__post_init__()
        if self.steps < 1:
            raise ValueError("steps must be at least 1")
        if not 0.0 < self.target_sparsity < 1.0:
            raise ValueError("target_sparsity must be between 0 and 1")
        if self.lr <= 0 or self.reg_lr <= 0:
            raise ValueError("learning rates must be positive")

    @classmethod
    def full(cls, **settings) -> "PruningConfig":
        """Train and evaluate on all pairs."""
        settings.setdefault("max_train_pairs", 0)
        settings.setdefault("max_eval_pairs", 0)
        return cls(preset="full", **settings)


# Hard-concrete gates.

def sample_gates(log_alpha):
    """Random gate values in [0, 1]; differentiable."""
    import torch
    uniform = torch.empty_like(log_alpha).uniform_(EPS, 1.0 - EPS)
    stretched = torch.sigmoid((torch.log(uniform) - torch.log(1.0 - uniform)
                               + log_alpha) / TEMPERATURE)
    return torch.clamp((LIMIT_RIGHT - LIMIT_LEFT) * stretched + LIMIT_LEFT,
                       0.0, 1.0)


def expected_open(log_alpha):
    """Expected number of open gates; differentiable."""
    import torch
    x = (0.0 - LIMIT_LEFT) / (LIMIT_RIGHT - LIMIT_LEFT)
    logits = torch.log(torch.tensor(x)) - torch.log(torch.tensor(1.0 - x))
    closed = torch.clamp(torch.sigmoid(logits * TEMPERATURE - log_alpha),
                         EPS, 1.0 - EPS)
    return (1.0 - closed).sum()


def final_gates(log_alpha):
    """Gates for evaluation.

    Soft scores, with the lowest ones set to zero so that the number of
    zeros is the rounded expected number of closed gates.
    """
    import torch
    with torch.no_grad():
        size = log_alpha.numel()
        zeros = int(round(max(0.0, min(float(size), size - float(
            expected_open(log_alpha))))))
        gates = torch.sigmoid(log_alpha / TEMPERATURE * FACTOR).clone()
        if zeros > 0:
            flat = gates.flatten()
            flat[torch.sort(flat)[1][:zeros]] = 0.0
            gates = flat.view_as(log_alpha)
        return gates


class SparsityLagrangian:
    """Penalty that pushes the share of open gates to the target.

    The target falls linearly from 1 to ``1 - target_sparsity`` over the
    warm-up steps. The two multipliers are updated by gradient ascent on the
    same gap.
    """

    def __init__(self, target_sparsity: float, warmup_steps: int,
                 reg_lr: float):
        self.target_open = 1.0 - target_sparsity
        self.warmup_steps = max(1, int(warmup_steps))
        self.reg_lr = float(reg_lr)
        self.lambda1 = 0.0
        self.lambda2 = 0.0

    def target_at(self, step: int) -> float:
        share = min(1.0, step / self.warmup_steps)
        return 1.0 + share * (self.target_open - 1.0)

    def penalty(self, open_share, step: int):
        gap = open_share - self.target_at(step)
        return self.lambda1 * gap + self.lambda2 * gap * gap

    def ascent(self, open_share: float, step: int) -> None:
        gap = open_share - self.target_at(step)
        self.lambda1 += self.reg_lr * gap
        self.lambda2 = max(0.0, self.lambda2 + self.reg_lr * gap * gap)


# Gated forward passes.

def _hook_name(layer: int) -> str:
    return f"blocks.{layer}.attn.hook_z"


@contextmanager
def fixed_gates(model, gates):
    """Multiply the output of every head by its gate."""
    gates = gates.to(next(model.parameters()).device)

    def hook_for(layer: int):
        def scale(value, hook):
            return value * gates[layer].view(1, 1, -1, 1).to(value.dtype)
        return scale

    for layer in range(gates.shape[0]):
        model.add_hook(_hook_name(layer), hook_for(layer))
    try:
        yield
    finally:
        model.reset_hooks()


class _LiveGates:
    """Hooks that read the gates of the current training step."""

    def __init__(self, layers: int):
        self.gates = None
        self.layers = layers

    def install(self, model) -> None:
        def hook_for(layer: int):
            def scale(value, hook):
                return value * self.gates[layer].view(1, 1, -1, 1).to(
                    value.dtype)
            return scale

        for layer in range(self.layers):
            model.add_hook(_hook_name(layer), hook_for(layer))


def batch_margins(model, prompts: List[str], operation_tokens: List[int],
                  clean_tokens: List[int], batch_size: int,
                  grad: bool = False):
    """Logit of the corrupted answer minus the clean answer, per prompt."""
    import torch
    device = next(model.parameters()).device
    margins = []
    with (torch.enable_grad() if grad else torch.no_grad()):
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start:start + batch_size]
            tokens, mask = tokenise(model, batch)
            # The attention mask is not passed, as in the original runs;
            # TransformerLens builds it from the left padding.
            logits = model(tokens.to(device))
            last = torch.tensor([int(np.nonzero(row)[0][-1])
                                 for row in mask.cpu().numpy()],
                                device=device)
            final = logits[torch.arange(len(batch), device=device), last, :]
            corrupted = torch.tensor(
                operation_tokens[start:start + batch_size], device=device)
            clean = torch.tensor(clean_tokens[start:start + batch_size],
                                 device=device)
            margins.append(final.gather(1, corrupted.view(-1, 1)).squeeze(1)
                           - final.gather(1, clean.view(-1, 1)).squeeze(1))
    return torch.cat(margins)


def answer_tokens(pairs: pd.DataFrame) -> Dict[str, List[int]]:
    """Answer token of the corrupted and of the clean prompt per pair."""
    rows = [pair for _, pair in pairs.iterrows()]
    return {"op": [correct_token(pair, "corrupted") for pair in rows],
            "ent": [correct_token(pair, "clean") for pair in rows]}


def margin_changes(model, pairs: pd.DataFrame, batch_size: int,
                   gates=None) -> np.ndarray:
    """Margin of the corrupted prompt minus margin of the clean prompt."""
    tokens = answer_tokens(pairs)

    def both():
        clean = batch_margins(model, pairs["clean"].tolist(), tokens["op"],
                              tokens["ent"], batch_size)
        corrupted = batch_margins(model, pairs["corrupted"].tolist(),
                                  tokens["op"], tokens["ent"], batch_size)
        return corrupted - clean

    if gates is None:
        changes = both()
    else:
        with fixed_gates(model, gates):
            changes = both()
    return changes.float().cpu().numpy()


def train_head_gates(model, pairs: pd.DataFrame, config: PruningConfig
                     ) -> Dict[str, Any]:
    """Train the gates of one operation on its training pairs.

    The loss is the squared difference between the gated and the full
    model's margin changes, divided by the variance of the full model's
    changes, plus the sparsity penalty. Each step uses a random subset of
    the pairs; the backward pass runs in parts of ``micro_batch_pairs``
    pairs with the same gate sample, which gives the same gradient as one
    pass. With ``split_backward`` the margins are first computed without
    gradients, and the corrupted and the clean prompts then get a backward
    pass each, weighted by the derivative of the loss: the same gradient,
    with one forward pass held in memory instead of two.
    """
    import torch
    device = next(model.parameters()).device
    layers, heads = model.cfg.n_layers, model.cfg.n_heads
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    tokens = answer_tokens(pairs)
    clean, corrupted = pairs["clean"].tolist(), pairs["corrupted"].tolist()
    reference = torch.tensor(
        margin_changes(model, pairs, config.batch_size), device=device)
    # Dividing by the spread keeps the loss of order 1 for every operation.
    scale = max(float(reference.var(unbiased=False)), 1e-4)

    torch.manual_seed(config.seed)
    log_alpha = torch.full((layers, heads), float(config.init_log_alpha),
                           device=device, requires_grad=True)
    optimiser = torch.optim.Adam([log_alpha], lr=config.lr)
    lagrangian = SparsityLagrangian(config.target_sparsity,
                                    config.warmup_steps, config.reg_lr)
    live = _LiveGates(layers)
    live.install(model)
    rng = np.random.default_rng(config.seed)
    size = float(log_alpha.numel())
    history = []
    try:
        for step in range(config.steps):
            chosen = rng.choice(len(clean), size=min(config.batch_pairs,
                                                     len(clean)),
                                replace=False)
            sample = sample_gates(log_alpha)
            leaf = sample.detach().requires_grad_(True)
            live.gates = leaf
            optimiser.zero_grad()
            task_loss = 0.0
            for start in range(0, len(chosen), config.micro_batch_pairs):
                part = chosen[start:start + config.micro_batch_pairs]
                args = ([tokens["op"][i] for i in part],
                        [tokens["ent"][i] for i in part], config.batch_size)
                prompts = ([corrupted[i] for i in part],
                           [clean[i] for i in part])
                if config.split_backward:
                    with torch.no_grad():
                        change = (batch_margins(model, prompts[0], *args)
                                  - batch_margins(model, prompts[1],
                                                  *args)).float()
                        gap = change - reference[part]
                        loss = (gap ** 2).sum() / (len(chosen) * scale)
                        weight = 2 * gap / (len(chosen) * scale)
                    for sign, texts in ((1.0, prompts[0]), (-1.0, prompts[1])):
                        margins = batch_margins(model, texts, *args,
                                                grad=True).float()
                        (sign * weight * margins).sum().backward()
                else:
                    change = (batch_margins(model, prompts[0], *args,
                                            grad=True)
                              - batch_margins(model, prompts[1], *args,
                                              grad=True)).float()
                    loss = ((change - reference[part]) ** 2).sum() / (
                        len(chosen) * scale)
                    loss.backward()
                task_loss += float(loss)
            if leaf.grad is not None:
                sample.backward(leaf.grad)
            open_share = expected_open(log_alpha) / size
            lagrangian.penalty(open_share, step).backward()
            optimiser.step()
            lagrangian.ascent(float(open_share), step)
            history.append({"step": step, "task_loss": task_loss,
                            "retained_fraction": float(open_share),
                            "lambda1": lagrangian.lambda1,
                            "lambda2": lagrangian.lambda2})
    finally:
        model.reset_hooks()
    return {"log_alpha": log_alpha.detach().cpu(),
            "z": final_gates(log_alpha.detach()).cpu(),
            "history": history, "ref_scale": scale,
            "n_layers": layers, "n_heads": heads}


# Head sets and their evaluation.

def head_set(gates, threshold: float = 0.0) -> Set[Head]:
    """Heads with a gate above the threshold."""
    return {(int(layer), int(head))
            for layer, head in (gates > threshold).nonzero(as_tuple=False)}


def removal_gates(gates):
    """Gates that close the selected heads and keep all others."""
    import torch
    return torch.where(gates > 0, torch.zeros_like(gates),
                       torch.ones_like(gates))


def random_head_sets(layers: int, heads: int, size: int, draws: int,
                     seed: int) -> list:
    """Random 0/1 gates with ``size`` open heads."""
    import torch
    rng = np.random.default_rng(seed)
    total = layers * heads
    size = max(0, min(size, total))
    sets = []
    for _ in range(draws):
        flat = torch.zeros(total)
        flat[rng.choice(total, size=size, replace=False)] = 1.0
        sets.append(flat.view(layers, heads))
    return sets


def overlap(first: Set[Head], second: Set[Head],
            total: int) -> Dict[str, Any]:
    """Jaccard overlap of two head sets, and its value for random sets.

    The random value is for sets of the same sizes.
    """
    shared, union = len(first & second), len(first | second)
    observed = shared / union if union else 0.0
    expected_shared = len(first) * len(second) / total if total else 0.0
    expected_union = len(first) + len(second) - expected_shared
    expected = expected_shared / expected_union if expected_union else 0.0
    return {"observed": observed, "expected_random": expected,
            "excess": observed - expected, "intersection": shared,
            "size_a": len(first), "size_b": len(second)}


def retention(model, pairs: pd.DataFrame, gates, batch_size: int,
              full_mean: float) -> Dict[str, float]:
    """Mean margin change with the gates, as a share of the full model's."""
    masked = float(margin_changes(model, pairs, batch_size,
                                  gates=gates).mean())
    return {"masked_mean": masked, "full_mean": float(full_mean),
            "retention": masked / full_mean if abs(full_mean) > 1e-8
            else float("nan")}


def completeness(model, pairs: pd.DataFrame, gates, batch_size: int,
                 full_mean: float) -> Dict[str, float]:
    """Share of the effect lost when the selected heads are removed."""
    result = retention(model, pairs, removal_gates(gates), batch_size,
                       full_mean)
    result["completeness"] = 1.0 - result["retention"] \
        if result["retention"] == result["retention"] else float("nan")
    return result


def specificity(model, other_pairs: Dict[str, pd.DataFrame], gates,
                batch_size: int, full_means: Dict[str, float],
                random_sets: list) -> Dict[str, Any]:
    """Share of the effect kept on the other operations.

    It is compared with random head sets of the same size.
    """
    results = {}
    for name, pairs in other_pairs.items():
        kept = retention(model, pairs, gates, batch_size,
                         full_means[name])["retention"]
        random = [retention(model, pairs, gates_, batch_size,
                            full_means[name])["retention"]
                  for gates_ in random_sets]
        mean = float(np.nanmean(np.asarray(random, dtype=float))) \
            if random else float("nan")
        results[name] = {"retention": kept, "random_retentions": random,
                         "random_mean": mean,
                         "excess_over_random": kept - mean
                         if random else float("nan")}
    return results


def _split(config: PruningConfig) -> Dict[str, Dict[str, pd.DataFrame]]:
    """Training and held-out pairs of fold 0 of every operation."""
    data = load_dataset(config)
    folds = operation_folds(config, data)
    split = {}
    for name, pairs in data.items():
        train = pairs.iloc[folds[name][0][0]]
        test = pairs.iloc[folds[name][0][1]]
        split[name] = {
            "train": train.head(config.max_train_pairs)
            if config.max_train_pairs else train,
            "test": test.head(config.max_eval_pairs)
            if config.max_eval_pairs else test}
    return split


def subnetwork_pruning(config: PruningConfig, run,
                       model=None) -> Dict[str, Any]:
    """Train and evaluate the head gates of every operation.

    The gates are saved as ``gates_<operation>.pt``; the evaluation and the
    size-controlled overlaps between operations in
    ``subnetwork_pruning.json``.
    """
    import torch

    from symba.models import load_model
    model = model or load_model(config)
    split = _split(config)
    full_means = {name: float(margin_changes(model, parts["test"],
                                             config.batch_size).mean())
                  for name, parts in split.items()}
    results: Dict[str, Any] = {"operations": {},
                               "full_test_margin_change": full_means}
    masks = {}
    for name in config.operations:
        log.info("training head gates for %s (%d steps)", name,
                 config.steps)
        fit = train_head_gates(model, split[name]["train"], config)
        gates = fit["z"]
        heads = head_set(gates)
        masks[name] = gates
        random_sets = random_head_sets(fit["n_layers"], fit["n_heads"],
                                       len(heads), config.random_masks,
                                       config.seed)
        test = split[name]["test"]
        results["operations"][name] = {
            "n_heads_retained": len(heads),
            "task_loss_scale": fit["ref_scale"],
            "retained_fraction": len(heads) / (fit["n_layers"]
                                               * fit["n_heads"]),
            "heads": sorted(heads),
            "final_training_state": fit["history"][-1]
            if fit["history"] else None,
            "faithfulness": retention(model, test, gates, config.batch_size,
                                      full_means[name]),
            "completeness": completeness(model, test, gates,
                                         config.batch_size,
                                         full_means[name]),
            "specificity": specificity(
                model, {other: split[other]["test"]
                        for other in config.operations if other != name},
                gates, config.batch_size, full_means, random_sets),
        }
        torch.save({"log_alpha": fit["log_alpha"], "z": gates},
                   run.path(f"gates_{name}.pt"))
        run.save_json("subnetwork_pruning.json", results)
    results["pairwise_overlap"] = {
        f"{first}__{second}": overlap(head_set(masks[first]),
                                      head_set(masks[second]),
                                      masks[first].numel())
        for first in config.operations for second in config.operations
        if first < second}
    run.save_json("subnetwork_pruning.json", results)
    return results


def _interval(samples: np.ndarray, point: float) -> Dict[str, float]:
    return {"point": float(point),
            "ci_lo": float(np.percentile(samples, 2.5)),
            "ci_hi": float(np.percentile(samples, 97.5))}


def bootstrap_retentions(full: np.ndarray, masked: np.ndarray,
                         removed: np.ndarray, samples: int,
                         rng: np.random.Generator, effects=None):
    """Paired bootstrap of faithfulness and completeness over pairs.

    When ``effects`` is a dictionary, the intervals of the mean margin
    changes of the full model, the head set and its removal, from the same
    resamples, are added to it.
    """
    faithfulness, completeness_ = np.empty(samples), np.empty(samples)
    means = np.empty((3, samples))
    for sample in range(samples):
        rows = rng.integers(0, len(full), len(full))
        full_mean = full[rows].mean()
        means[:, sample] = full_mean, masked[rows].mean(), removed[rows].mean()
        faithfulness[sample] = masked[rows].mean() / full_mean
        completeness_[sample] = 1.0 - removed[rows].mean() / full_mean
    if effects is not None:
        for row, (key, values) in enumerate((("full", full),
                                             ("masked", masked),
                                             ("complement", removed))):
            effects[key] = _interval(means[row], values.mean())
        effects["zero_denominator"] = bool(np.any(np.abs(means[0]) < 1e-12))
    return (_interval(faithfulness, masked.mean() / full.mean()),
            _interval(completeness_, 1.0 - removed.mean() / full.mean()))


def expected_jaccard(first: int, second: int, total: int) -> float:
    """Exact expected Jaccard similarity of two independent, uniformly drawn
    sets of the given sizes."""
    from math import comb
    expected = 0.0
    for shared in range(max(0, first + second - total),
                        min(first, second) + 1):
        union = first + second - shared
        if union:
            expected += (comb(second, shared)
                         * comb(total - second, first - shared)
                         / comb(total, first) * shared / union)
    return expected


def _overlap_summary(stored: Dict, sizes: Dict[str, int],
                     heads: Dict[str, int]) -> Dict[str, Any]:
    """Jaccard overlap of every two head sets against its exact expected
    value for random sets of the same sizes."""
    pairs = {}
    names = sorted(sizes)
    for index, first in enumerate(names):
        for second in names[index + 1:]:
            a = set(map(tuple, stored[first]["heads"]))
            b = set(map(tuple, stored[second]["heads"]))
            observed = len(a & b) / len(a | b) if a | b else 0.0
            expected = expected_jaccard(len(a), len(b), heads[first])
            pairs[f"{first}__{second}"] = {
                "observed": observed, "expected_exact": expected,
                "excess": observed - expected}
    excess = [pair["excess"] for pair in pairs.values()]
    return {"pairs": pairs,
            "mean_excess": float(np.mean(excess)) if excess else None,
            "all_above_expected": bool(all(value > 0 for value in excess))}


def _cross_retention(stored: Dict, tested: Dict) -> Dict[str, Any]:
    """Mean retention of the other operations' effects by each head set,
    over target operations with a stable full-model effect, and the same for
    the random head sets of subnetwork_pruning."""
    kept, random = [], []
    for name in tested:
        for target, result in stored.get(name, {}).get("specificity",
                                                       {}).items():
            if target in tested and tested[target]["effects"]["stable"]:
                kept.append(result["retention"])
                random.extend(result["random_retentions"])
    return {"mean_retention": float(np.mean(kept)) if kept else None,
            "mean_random_retention": float(np.mean(random))
            if random else None,
            "n_pairs": len(kept),
            "unstable_targets": sorted(name for name in tested
                                       if not tested[name]["effects"]
                                       ["stable"])}


def pruning_stats(config: PruningConfig, run, model=None) -> Dict[str, Any]:
    """Bootstrap intervals of faithfulness and completeness.

    The saved gates are applied again to the held-out pairs, and the margin
    changes of the full model, the head set and its removal are kept per
    pair, with intervals of their means. A ratio is marked unstable when the
    interval of the full-model effect includes zero or a resampled
    full-model effect is zero. The exact expected overlap of random head
    sets and the mean retention of the other operations' effects are added.
    """
    import torch

    from symba.models import load_model
    folder = config.stage_dir("subnetwork_pruning")
    path = require_file(
        folder / "subnetwork_pruning.json",
        f"python -m symba.scripts.subnetwork_pruning --model {config.model}")
    with open(path, encoding="utf-8") as file:
        stored = json.load(file)["operations"]
    sizes: Dict[str, int] = {}
    heads: Dict[str, int] = {}
    model = model or load_model(config)
    split = _split(config)
    rng = np.random.default_rng(config.seed)
    results: Dict[str, Any] = {"n_boot": config.bootstrap_samples,
                               "operations": {}}
    vectors = {}
    for name in config.operations:
        # test = data[op].iloc[te].head(cfg.pruning_max_eval_pairs)
        # kept no pairs when the limit was 0 (all pairs).
        test = split[name]["test"]
        gates = torch.load(folder / f"gates_{name}.pt",
                           map_location="cpu")["z"]
        full = margin_changes(model, test, config.batch_size)
        masked = margin_changes(model, test, config.batch_size, gates=gates)
        removed = margin_changes(model, test, config.batch_size,
                                 gates=removal_gates(gates))
        vectors.update({f"{name}__full": full, f"{name}__masked": masked,
                        f"{name}__complement": removed})
        effects: Dict[str, Any] = {}
        faithfulness, completeness_ = bootstrap_retentions(
            full, masked, removed, config.bootstrap_samples, rng, effects)
        # Ratios are unstable when the full-model effect may be zero.
        effects["stable"] = bool(not effects.pop("zero_denominator") and (
            effects["full"]["ci_lo"] > 0 or effects["full"]["ci_hi"] < 0))
        sizes[name] = len(stored[name]["heads"])
        heads[name] = gates.numel()
        results["operations"][name] = {
            "n_examples": int(len(full)),
            "full_mean": float(full.mean()),
            "masked_mean": float(masked.mean()),
            "complement_mean": float(removed.mean()),
            "faithfulness_retention": faithfulness,
            "completeness": completeness_,
            "stored_faithfulness_retention":
                stored[name]["faithfulness"]["retention"],
            "stored_completeness":
                stored[name]["completeness"]["completeness"],
            "effects": effects,
        }
        drift = abs(faithfulness["point"]
                    - stored[name]["faithfulness"]["retention"])
        if drift > 0.02:
            log.warning("%s: faithfulness differs by %.3f from "
                        "subnetwork_pruning", name, drift)
    results["overlap"] = _overlap_summary(stored, sizes, heads)
    results["cross_operation_retention"] = _cross_retention(
        stored, results["operations"])
    np.savez_compressed(run.path("per_example_margin_changes.npz"),
                        **vectors)
    run.save_json("pruning_stats.json", results)
    return results

