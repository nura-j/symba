"""Examples of all operations in one list."""

import hashlib
from collections import defaultdict
from typing import Any, Dict, List

from symba.generation.filters import EXAMPLE_FIELDS


def renumber(rows: List[Dict[str, Any]], seed: int) -> List[Dict[str, Any]]:
    """Provide the judged examples new ids in a seeded order.

    The candidate number has gaps after filtering and judging. The new ids are
    the ones the fold assignment uses; ``source_id`` keeps the candidate id.
    """
    def rank(row: Dict[str, Any]) -> str:
        key = f"{seed}\0{row['domain']}\0{row['id']}"
        return hashlib.sha256(key.encode("utf-8")).hexdigest()

    by_cell = defaultdict(list)
    for row in rows:
        by_cell[row["operation"], row["domain"]].append(row)
    return [{**row, "id": f"{operation}_repair_{domain}_{number:04d}",
             "source_id": row["id"]}
            for (operation, domain), group in sorted(by_cell.items())
            for number, row in enumerate(sorted(group, key=rank), start=1)]


def build_examples(main: List[Dict[str, Any]], judged: List[Dict[str, Any]],
                   seed: int) -> List[Dict[str, Any]]:
    """Join both sets, sorted by operation, domain and id.

    An operation that has judged examples is taken from ``judged`` only.
    ``judge_model`` is empty for examples that were not judged.
    """
    for row in judged:
        if not row.get("judge_model"):
            raise ValueError(f"{row['id']} has not been judged")
    replaced = {row["operation"] for row in judged}
    main = [row for row in main if row["operation"] not in replaced]
    rows = [{**{field: row[field] for field in EXAMPLE_FIELDS},
             "source_id": row.get("source_id", row["id"]),
             "generator_model": row["generator_model"],
             "judge_model": row.get("judge_model", ""),
             "created": row["created"]}
            for row in main + renumber(judged, seed)]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("two examples have the same id")
    return sorted(rows, key=lambda row: (row["operation"], row["domain"],
                                         row["id"]))
