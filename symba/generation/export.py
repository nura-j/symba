"""Prompt pairs of one model from the examples."""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

from symba.core.constants import NLI_LABELS

PROMPTS_FILE = Path(__file__).parent / "nli_prompts.json"
PAIR_COLUMNS = ["base_id", "clean", "corrupted", "correct_idx",
                "incorrect_idx", "target_token_id", "foil_token_ids",
                "target_role", "target_word", "baseline_label",
                "modified_label", "original_span", "modified_span"]


def load_prompt_spec(model: str, operation: str) -> Dict[str, Any]:
    """Template, answer words and label token ids of a model and operation."""
    content = json.loads(PROMPTS_FILE.read_text(encoding="utf-8"))
    if model not in content["models"]:
        raise ValueError(f"no prompts for model {model!r}; "
                         f"choose from {sorted(content['models'])}")
    entry = content["models"][model][operation]
    return {**content["templates"][entry["template"]],
            "label_token_ids": entry["label_token_ids"]}


def check_label_tokens(tokenizer: Any, spec: Dict[str, Any]) -> None:
    """Raise when a label token id is not the answer word of its label."""
    for label, token_id in spec["label_token_ids"].items():
        found = tokenizer.decode([token_id]).strip().lower()
        expected = spec["answers"][label].lower()
        if found != expected:
            raise ValueError(f"token {token_id} is {found!r}; the answer for "
                             f"{label} is {expected!r}")


def make_pair(row: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, Any]:
    """Clean and corrupted prompt of one example with their label tokens."""
    token_ids = spec["label_token_ids"]
    label = row["modified_label"].upper()
    others = [str(token_ids[name]) for name in NLI_LABELS[1:]]
    return {
        "base_id": row["id"] + "_clean",
        "clean": spec["prompt"].format(premise=row["premise"],
                                       hypothesis=row["clean"]),
        "corrupted": spec["prompt"].format(premise=row["premise"],
                                           hypothesis=row["corrupted"]),
        "correct_idx": token_ids["ENTAILMENT"],
        "incorrect_idx": token_ids[label],
        "target_token_id": token_ids["ENTAILMENT"],
        "foil_token_ids": ",".join(others),
        "target_role": row["operation"].upper(),
        "target_word": row["modified_span"],
        "baseline_label": "ENTAILMENT",
        "modified_label": label,
        "original_span": row["original_span"],
        "modified_span": row["modified_span"],
    }


def write_pairs(path: Path, pairs: List[Dict[str, Any]]) -> None:
    """Write ``pairs.csv``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, PAIR_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(pairs)
