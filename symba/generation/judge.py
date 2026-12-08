"""Judging of filtered examples, one criterion at a time."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

from symba.core.constants import OPERATIONS
from symba.core.files import append_jsonl, read_jsonl
from symba.generation.client import Client, json_request
from symba.generation.config import CRITERIA, PROMPT_DIR, GenerationConfig
from symba.generation.filters import EXAMPLE_FIELDS

log = logging.getLogger("symba")

VERDICTS = ["pass", "fail", "uncertain"]
TEXTS = ["premise", "clean", "corrupted"]
SYSTEM = ("You are an NLI dataset quality judge. Evaluate every item "
          "independently against exactly one criterion. Never rewrite "
          "candidate items.")
BATCH_RULES = ("\n\nBATCH RULES:\n"
               "- Return exactly one verdict for every supplied item_id.\n"
               "- Preserve item_id, operation, and criterion_id exactly.\n"
               "- Do not let one item influence another item's verdict.\n\n")


def verdict_schema(criterion: str, size: int) -> Dict[str, Any]:
    """JSON schema of a reply with ``size`` verdicts on one criterion."""
    properties = {
        "item_id": {"type": "string", "minLength": 1},
        "operation": {"type": "string", "enum": list(OPERATIONS)},
        "criterion_id": {"type": "string", "const": criterion},
        "verdict": {"type": "string", "enum": list(VERDICTS)},
        "confidence": {"type": "integer", "minimum": 1, "maximum": 5},
        "rationale": {"type": "string", "minLength": 1, "maxLength": 300},
    }
    verdict = {"type": "object", "properties": properties,
               "required": list(properties), "additionalProperties": False}
    return {
        "type": "object",
        "properties": {
            "schema_version": {"type": "string",
                               "const": "judge_criterion_batch_v1"},
            "criterion_id": {"type": "string", "const": criterion},
            "verdicts": {"type": "array", "minItems": size, "maxItems": size,
                         "items": verdict},
        },
        "required": ["schema_version", "criterion_id", "verdicts"],
        "additionalProperties": False,
    }


def judge_request(config: GenerationConfig, prompt: str, criterion: str,
                  rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Request for one verdict per row on one criterion."""
    items = [{field: row[field] for field in EXAMPLE_FIELDS} for row in rows]
    content = json.dumps({"criterion_id": criterion, "items": items},
                         ensure_ascii=False)
    request = json_request(config.judge_model, "none", SYSTEM,
                           prompt + BATCH_RULES + content,
                           "symba_judge_criterion_batch",
                           verdict_schema(criterion, len(rows)))
    request["text"]["verbosity"] = "low"
    return request


def load_criterion(operation: str, criterion: str) -> str:
    """Prompt of a criterion, in the version for abstraction if there is one."""
    name = f"criterion_{criterion}.txt"
    path = PROMPT_DIR / "judge_abstraction" / name
    if operation != "abstraction" or not path.exists():
        path = PROMPT_DIR / "judge" / name
    return path.read_text(encoding="utf-8")


def judge(config: GenerationConfig, client: Client, rows: List[Dict[str, Any]],
          path: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split the rows into accepted rows and rejected ids with criteria.

    A row is accepted when it passes every criterion that ``config`` selects
    for its operation. Verdicts are added to the file ``path``; a row is judged
    again only if its text has changed or if a verdict is missing.
    """
    if any(row["operation"] not in config.operations for row in rows):
        raise ValueError("some examples have an operation that is not in the "
                         "config")
    if any(row.get("generator_model") == config.judge_model for row in rows):
        raise ValueError("the judge model has written some of the examples")
    texts = {row["id"]: _texts(row) for row in rows}
    verdicts = {(verdict["id"], verdict["criterion"]): verdict["verdict"]
                for verdict in read_jsonl(path)
                if verdict["judge_model"] == config.judge_model
                and _texts(verdict) == texts.get(verdict["id"])}
    for criterion, prompt, group in _groups(config, rows):
        for start in range(0, len(group), config.judge_batch_size):
            batch = [row for row in group[start:start + config.judge_batch_size]
                     if (row["id"], criterion) not in verdicts]
            # A missing or malformed verdict is asked for once more.
            # response = read_cached(cache_dir / "_batches", batch_key)
            # read the same malformed reply again when all verdicts were bad.
            for _ in range(2):
                if not batch:
                    break
                request = judge_request(config, prompt, criterion, batch)
                found = _read_verdicts(client.ask(request), criterion, batch)
                append_jsonl(path, [
                    {"id": row["id"], "criterion": criterion,
                     **found[row["id"]], "judge_model": config.judge_model,
                     **{field: row[field] for field in TEXTS}}
                    for row in batch if row["id"] in found])
                for item, verdict in found.items():
                    verdicts[item, criterion] = verdict["verdict"]
                batch = [row for row in batch if row["id"] not in found]
            if batch:
                log.warning("%s: no valid verdict for %d examples", criterion,
                            len(batch))
        log.info("judged %s", criterion)

    accepted, rejected = [], []
    for row in rows:
        failed = [criterion for criterion in config.criteria(row["operation"])
                  if verdicts.get((row["id"], criterion)) != "pass"]
        if failed:
            rejected.append({"id": row["id"], "operation": row["operation"],
                             "failed": failed})
        else:
            accepted.append({**row, "judge_model": config.judge_model})
    return accepted, rejected


def _groups(config: GenerationConfig, rows: List[Dict[str, Any]]
            ) -> List[Tuple[str, str, List[Dict[str, Any]]]]:
    """Every criterion and prompt with the rows it is used for."""
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for criterion in CRITERIA:
        prompts = {operation: load_criterion(operation, criterion)
                   for operation in config.operations
                   if criterion in config.criteria(operation)}
        for row in rows:
            if row["operation"] in prompts:
                key = criterion, prompts[row["operation"]]
                groups.setdefault(key, []).append(row)
    return [(*key, group) for key, group in groups.items()]


def _texts(row: Dict[str, Any]) -> List[str]:
    return [row[field] for field in TEXTS]


def _read_verdicts(reply: Dict[str, Any], criterion: str,
                   batch: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """First valid verdict of each requested row."""
    operations = {row["id"]: row["operation"] for row in batch}
    found: Dict[str, Dict[str, Any]] = {}
    verdicts = reply["content"].get("verdicts")
    for verdict in verdicts if isinstance(verdicts, list) else []:
        item = verdict.get("item_id") if isinstance(verdict, dict) else None
        if not isinstance(item, str) or item in found:
            continue
        if item in operations and _is_valid(verdict, criterion,
                                            operations[item]):
            found[item] = {field: verdict[field] for field in
                           ("verdict", "confidence", "rationale")}
    return found


def _is_valid(verdict: Dict[str, Any], criterion: str,
              operation: str) -> bool:
    confidence = verdict.get("confidence")
    rationale = verdict.get("rationale")
    return (verdict.get("criterion_id", criterion) == criterion
            and verdict.get("operation", operation) == operation
            and verdict.get("verdict") in VERDICTS
            and isinstance(confidence, int) and 1 <= confidence <= 5
            and isinstance(rationale, str) and bool(rationale.strip()))
