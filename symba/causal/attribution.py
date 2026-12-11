"""Logit lens and direct logit attribution.

Both read the margin between the answer of the corrupted prompt and the answer
of the clean prompt at the last token of the corrupted prompt. The logit lens
decodes the residual stream after every layer; the attribution splits the
final margin into the direct contributions of the attention and the MLP of
every layer. Both are descriptive.
"""

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np

from symba.core.config import BaseConfig, option
from symba.data.pairs import load_dataset


@dataclass
class AttributionConfig(BaseConfig):
    """Shared settings, and the number of pairs of the attribution."""

    max_pairs: int = option(20, "first pairs of each operation that are "
                                "read (0: all)")

    @classmethod
    def full(cls, **settings) -> "AttributionConfig":
        """Read all pairs."""
        settings.setdefault("max_pairs", 0)
        return cls(preset="full", **settings)


def _tokens(model, text: str):
    # Unlike the scoring, a start token is always added; for the Qwen models
    # the input then differs from the scored prompt.
    device = next(model.parameters()).device
    return model.to_tokens(text, prepend_bos=True).to(device)


def logit_lens_curve(model, text: str, target_id: int,
                     other_ids: List[int],
                     apply_ln: bool = True) -> np.ndarray:
    """Per layer, the logit of the target minus the mean logit of the other
    answers.

    The residual stream after each layer is decoded at the last token, with
    the final normalisation unless ``apply_ln`` is false.
    """
    import torch
    layers = model.cfg.n_layers
    hooks = [f"blocks.{layer}.hook_resid_post" for layer in range(layers)]
    margins = np.empty(layers)
    with torch.no_grad():
        _, cache = model.run_with_cache(_tokens(model, text),
                                        names_filter=hooks)
        bias = getattr(model, "b_U", None)
        for layer in range(layers):
            state = cache[hooks[layer]][0, -1, :]
            if apply_ln:
                state = model.ln_final(state)
            logits = state @ model.W_U
            if bias is not None:
                logits = logits + bias
            margins[layer] = float(logits[target_id]) - float(np.mean(
                [float(logits[other]) for other in other_ids]))
    return margins


def _frozen_norm(component, final, normalization: str):
    """Scale a component with the statistics of the final residual stream."""
    import torch
    eps = 1e-5
    if normalization.startswith("LN"):
        mean = final.mean()
        variance = ((final - mean) ** 2).mean()
        return (component - component.mean()) / torch.sqrt(variance + eps)
    return component / torch.sqrt((final ** 2).mean() + eps)


def direct_logit_attribution(model, text: str, target_id: int,
                             other_ids: List[int],
                             frozen_norm: bool = True) -> Dict[str, Any]:
    """Direct contribution of each attention and MLP output to the margin.

    With ``frozen_norm``, each output is scaled by the normalisation
    statistics of the last layer's residual stream, held fixed, so that the
    contributions approximately add up to the margin after normalisation.
    """
    import torch
    layers = model.cfg.n_layers
    hooks = [f"blocks.{layer}.hook_{name}" for layer in range(layers)
             for name in ("attn_out", "mlp_out")]
    hooks.append(f"blocks.{layers - 1}.hook_resid_post")
    normalization = str(getattr(model.cfg, "normalization_type", "") or "")
    contributions: Dict[str, List[float]] = {"attn": [], "mlp": []}
    with torch.no_grad():
        _, cache = model.run_with_cache(_tokens(model, text),
                                        names_filter=hooks)
        final = cache[f"blocks.{layers - 1}.hook_resid_post"][0, -1, :]
        for layer in range(layers):
            for name, key in (("attn_out", "attn"), ("mlp_out", "mlp")):
                state = cache[f"blocks.{layer}.hook_{name}"][0, -1, :]
                if frozen_norm:
                    state = _frozen_norm(state, final, normalization)
                logits = state @ model.W_U
                contributions[key].append(float(logits[target_id]) - float(
                    np.mean([float(logits[other]) for other in other_ids])))
    return {**contributions, "n_layers": layers,
            "frozen_norm": bool(frozen_norm),
            "normalization_type": normalization}


def dla(config: AttributionConfig, run, model=None) -> Dict[str, Any]:
    """Logit lens and attribution for the first pairs of every operation.

    The pairs are the first rows of each operation's file, not held-out
    pairs. The margin is the logit of the corrupted prompt's answer minus
    the logit of the clean prompt's answer.
    """
    from symba.models import load_model
    model = model or load_model(config)
    results: Dict[str, Any] = {}
    for operation, pairs in load_dataset(config).items():
        chosen = pairs.head(config.max_pairs) if config.max_pairs else pairs
        curves, parts = [], []
        for _, pair in chosen.iterrows():
            target = int(pair["incorrect_idx"])
            clean = [int(pair["target_token_id"])]
            curves.append(logit_lens_curve(model, pair["corrupted"], target,
                                           clean).tolist())
            parts.append(direct_logit_attribution(model, pair["corrupted"],
                                                  target, clean))
        results[operation] = {
            "logit_lens_mean": np.mean(np.array(curves), axis=0).tolist(),
            "logit_lens_per_example": curves,
            "dla_attn_mean": np.mean([part["attn"] for part in parts],
                                     axis=0).tolist(),
            "dla_mlp_mean": np.mean([part["mlp"] for part in parts],
                                    axis=0).tolist(),
            "pair_ids": chosen["pair_id"].tolist(),
            "dla_attn_per_example": [np.asarray(part["attn"]).tolist()
                                     for part in parts],
            "dla_mlp_per_example": [np.asarray(part["mlp"]).tolist()
                                    for part in parts],
            "logit_lens_apply_ln": True,
            "dla_frozen_norm": bool(parts[0]["frozen_norm"])
            if parts else True,
            "dla_normalization_type": parts[0]["normalization_type"]
            if parts else "",
            "n_examples": len(curves),
        }
    run.save_json("dla_results.json", results)
    return {"operations": list(results)}
