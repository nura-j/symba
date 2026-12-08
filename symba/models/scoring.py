"""Label predictions from the logits of the label tokens.

A prompt is answered with the label whose token has the highest logit at the
last position. The correct token is ``target_token_id`` for a clean prompt and
``incorrect_idx`` for a corrupted one.
"""

import logging
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

from symba.core.config import BaseConfig
from symba.core.constants import MODELS
from symba.data.pairs import load_dataset
from symba.generation.export import check_label_tokens, load_prompt_spec
from symba.models.model import tokenise

log = logging.getLogger("symba")


def label_tokens(pair: pd.Series) -> List[int]:
    """Tokens of the three labels, entailment first."""
    tokens = [pair["target_token_id"], *pair["foil_token_ids"]]
    return list(dict.fromkeys(int(token) for token in tokens))


def correct_token(pair: pd.Series, variant: str) -> int:
    """Token of the right answer to the clean or the corrupted prompt."""
    column = {"clean": "target_token_id", "corrupted": "incorrect_idx"}[variant]
    return int(pair[column])


def label_logits(model, prompts: List[str], tokens: List[List[int]],
                 batch_size: int = 16) -> List[List[float]]:
    """Logits of the given tokens after each prompt."""
    logits = []
    for start in range(0, len(prompts), batch_size):
        batch, mask = tokenise(model, prompts[start:start + batch_size])
        with torch.no_grad():
            last = model(batch, attention_mask=mask)[:, -1].float().cpu()
        logits += [row[wanted].tolist() for row, wanted
                   in zip(last, tokens[start:start + batch_size])]
    return logits


def predict_labels(model, pairs: pd.DataFrame, variant: str,
                   batch_size: int = 16) -> Dict[str, Any]:
    """Predicted labels for the clean or the corrupted prompts.

    Returns one record per pair, the accuracy and the number of pairs.
    """
    rows = [pair for _, pair in pairs.iterrows()]
    tokens = [label_tokens(pair) for pair in rows]
    logits = label_logits(model, pairs[variant].tolist(), tokens, batch_size)
    records = []
    for pair, labels, values in zip(rows, tokens, logits):
        predicted = labels[int(np.argmax(values))]
        correct = correct_token(pair, variant)
        position = labels.index(correct)
        others = values[:position] + values[position + 1:]
        records.append({
            "pair_id": pair["pair_id"],
            "variant": variant,
            "candidate_token_ids": labels,
            "candidate_logits": values,
            "pred_token_id": predicted,
            "gold_token_id": correct,
            "correct": predicted == correct,
            "logit_diff_gold_minus_best_other":
                values[position] - max(others),
        })
    return {"records": records,
            "accuracy": float(np.mean([r["correct"] for r in records])),
            "n": len(records)}


def baseline_predictions(config: BaseConfig, model) -> Dict[str, Any]:
    """Predictions and accuracies for every operation of the config."""
    results: Dict[str, Any] = {"model_key": config.model, "operations": {}}
    for operation, pairs in load_dataset(config).items():
        if config.model in MODELS:
            check_label_tokens(model.tokenizer,
                               load_prompt_spec(config.model, operation))
        tokens = label_tokens(pairs.iloc[0])
        clean = predict_labels(model, pairs, "clean", config.batch_size)
        corrupted = predict_labels(model, pairs, "corrupted",
                                   config.batch_size)
        results["operations"][operation] = {
            "label_tokens": {"decoded_label_tokens": {
                model.tokenizer.decode([token]): token for token in tokens}},
            "clean_accuracy": clean["accuracy"],
            "corrupted_accuracy": corrupted["accuracy"],
            "n": clean["n"],
            "records_clean": clean["records"],
            "records_corrupted": corrupted["records"],
        }
        log.info("%s: accuracy %.3f on clean and %.3f on corrupted prompts",
                 operation, clean["accuracy"], corrupted["accuracy"])
    return results
