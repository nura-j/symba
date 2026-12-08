"""Generation of candidates and the loop that filters and judges them."""

import logging
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from symba.core.constants import DOMAINS, OPERATIONS
from symba.core.files import read_jsonl, write_jsonl
from symba.generation.client import Client, json_request
from symba.generation.config import PROMPT_DIR, Cell, GenerationConfig
from symba.generation.filters import (EXAMPLE_FIELDS, check_schema,
                                      failed_checks)
from symba.generation.judge import judge
from symba.generation.text import NoveltyCheck, frame

log = logging.getLogger("symba")

SYSTEM = ("Generate independent contrastive NLI research data. "
          "Return only data conforming to the supplied schema.")


def load_prompt(operation: str) -> str:
    """Join the prompt files of an operation, each under its file name."""
    # A broader term gives a neutral pair only in universal and negative
    # claims, which the prompt for abstraction asks for.
    folder = ("generator_abstraction" if operation == "abstraction"
              else "generator")
    paths = sorted((PROMPT_DIR / folder).glob("*.txt"))
    return "\n\n".join(
        f"## {path.stem}\n\n{path.read_text(encoding='utf-8').strip()}"
        for path in paths)


def batch_schema(size: int) -> Dict[str, Any]:
    """JSON schema of a reply with up to ``size`` candidates."""
    properties: Dict[str, Any] = {
        field: {"type": "string", "minLength": 1} for field in EXAMPLE_FIELDS}
    properties["baseline_label"] = {"type": "string", "const": "entailment"}
    properties["modified_label"] = {"type": "string",
                                    "enum": ["contradiction", "neutral"]}
    properties["operation"] = {"type": "string", "enum": list(OPERATIONS)}
    properties["domain"] = {"type": "string", "enum": list(DOMAINS)}
    item = {"type": "object", "properties": properties,
            "required": list(EXAMPLE_FIELDS), "additionalProperties": False}
    return {
        "type": "object",
        "properties": {"items": {"type": "array", "minItems": 1,
                                 "maxItems": size, "items": item}},
        "required": ["items"],
        "additionalProperties": False,
    }


def generation_request(config: GenerationConfig, prompt: str, cell: Cell,
                       size: int, avoid: List[str]) -> Dict[str, Any]:
    """Request for ``size`` candidates of one operation and domain."""
    lines = ["## Runtime request",
             f"Operation: {cell[0]}",
             f"Domain: {cell[1]}",
             f"Return exactly {size} candidate items.",
             f"Deterministic run seed recorded by the pipeline: {config.seed}"]
    if avoid:
        lines += ["", "Avoid these premise patterns because they caused "
                      "duplicate or template-cap rejections:"]
        lines += [f"- {pattern}" for pattern in avoid]
    return json_request(config.generator_model, config.generator_effort,
                        SYSTEM, prompt + "\n\n" + "\n".join(lines),
                        "symba_candidate_batch", batch_schema(size))


def generate_candidates(config: GenerationConfig, client: Client,
                        targets: Dict[Cell, int], rows: List[Dict[str, Any]]
                        ) -> Tuple[List[Dict[str, Any]], Counter]:
    """Add candidates to ``rows`` until each cell has its target number.

    Returns all rows and the number of refused candidates per reason. A cell
    stays below its target when its requests are used up.
    """
    novelty = NoveltyCheck(config.near_duplicate, config.max_same_frame,
                           config.max_same_content)
    if config.exclude:
        for row in read_jsonl(config.exclude):
            novelty.add_texts(row)
    rows = list(rows)
    counts: Counter = Counter()
    for row in rows:
        novelty.add(row)
        counts[row["operation"], row["domain"]] += 1

    refused: Counter = Counter()
    for cell in config.cells:
        prompt = load_prompt(cell[0])
        target = targets[cell]
        start = counts[cell]
        limit = (math.ceil(max(target - start, 0) / config.batch_size)
                 + config.extra_requests)
        avoid: List[str] = []
        patterns: List[str] = []
        attempt = 0
        while counts[cell] < target and attempt < limit:
            attempt += 1
            size = min(config.batch_size, target - counts[cell])
            reply = client.ask(
                generation_request(config, prompt, cell, size, avoid),
                cache_tag=f"start {start}, attempt {attempt}")
            items = reply["content"].get("items", [])
            if not isinstance(items, list):
                refused["malformed_batch"] += size
                continue
            refused_here = 0
            for item in items:
                problem = _problem(item, cell, novelty)
                if problem:
                    refused[problem] += 1
                    refused_here += 1
                    if problem.startswith(("duplicate_", "diversity_")):
                        patterns.append(frame(item["premise"]))
                    continue
                counts[cell] += 1
                row = {field: item[field] for field in EXAMPLE_FIELDS}
                row["id"] = f"{cell[0]}_{cell[1]}_{counts[cell]:04d}"
                row["generator_model"] = reply["model"]
                row["created"] = _timestamp(reply["created"])
                rows.append(row)
                novelty.add(row)
                if counts[cell] >= target:
                    break
            if patterns and refused_here / max(len(items), 1) > 0.5:
                avoid = list(dict.fromkeys(patterns[-10:]))
        log.info("%s, %s: %d of %d candidates, %d requests", *cell,
                 counts[cell], target, attempt)
    return rows, refused


def filter_candidates(config: GenerationConfig, rows: List[Dict[str, Any]]
                      ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split the candidates into kept rows and rejected ids with reasons."""
    kept, rejected = [], []
    for row in rows:
        problems = failed_checks(row, config)
        if problems:
            rejected.append({"id": row["id"], "operation": row["operation"],
                             "failed": problems})
        else:
            kept.append(row)
    return kept, rejected


def next_targets(config: GenerationConfig, candidates: List[Dict[str, Any]],
                 accepted: List[Dict[str, Any]]) -> Dict[Cell, int]:
    """Candidates each cell needs next; empty when all targets are reached."""
    generated = Counter((row["operation"], row["domain"])
                        for row in candidates)
    done = Counter((row["operation"], row["domain"]) for row in accepted)
    missing = {cell: max(0, target - done[cell])
               for cell, target in config.targets.items()}
    if not any(missing.values()):
        return {}
    return {cell: generated[cell]
            + math.ceil(missing[cell] * config.candidates_per_missing)
            for cell in config.cells}


def generate_examples(config: GenerationConfig,
                      client: Client) -> List[Dict[str, Any]]:
    """Run a preset and return the accepted examples.

    Writes ``candidates.jsonl``, ``rejected.jsonl``, ``accepted.jsonl`` and,
    with a judge, ``verdicts.jsonl``. A run that stopped continues from these
    files and from the stored replies.
    """
    path = config.folder / "candidates.jsonl"
    rows = read_jsonl(path)
    accepted = _accept(config, client, rows)
    rounds = config.rounds if config.judge_model else 1
    for number in range(1, rounds + 1):
        if config.judge_model:
            targets = next_targets(config, rows, accepted)
        else:
            targets = {cell: config.candidates_per_cell
                       for cell in config.cells}
        if not targets:
            break
        log.info("round %d of %d", number, rounds)
        rows, refused = generate_candidates(config, client, targets, rows)
        write_jsonl(path, rows)
        log.info("refused during generation: %s", dict(refused))
        accepted = _accept(config, client, rows)
    return accepted


def save_results(config: GenerationConfig, folder: Path,
                 accepted: List[Dict[str, Any]],
                 rejected: List[Dict[str, Any]]) -> None:
    """Write ``accepted.jsonl`` and ``rejected.jsonl``.

    Rows of operations that are not in the config stay as they are.
    """
    for name, rows in (("accepted", accepted), ("rejected", rejected)):
        path = folder / f"{name}.jsonl"
        others = [row for row in read_jsonl(path)
                  if row["operation"] not in config.operations]
        write_jsonl(path, others + rows)


def _accept(config: GenerationConfig, client: Client,
            rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = [row for row in rows if row["operation"] in config.operations]
    if not rows:
        return []
    kept, rejected = filter_candidates(config, rows)
    log.info("%d of %d candidates pass the filter", len(kept), len(rows))
    if config.judge_model:
        kept, failed = judge(config, client, kept,
                             config.folder / "verdicts.jsonl")
        rejected += failed
        log.info("%d pass the judge", len(kept))
    save_results(config, config.folder, kept, rejected)
    return kept


def _problem(item: Any, cell: Cell, novelty: NoveltyCheck):
    if not isinstance(item, dict):
        return "malformed_item_not_object"
    problem = check_schema(item)
    if problem:
        return problem
    if (item["operation"], item["domain"]) != cell:
        return "generation_wrong_cell"
    return novelty.problem(item)


def _timestamp(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()
