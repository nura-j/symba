"""Join the accepted examples of both generation presets in one file.

An operation that has judged examples is taken from the judged set only.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

from symba.core.constants import OPERATIONS
from symba.core.files import read_jsonl, write_jsonl
from symba.core.run import require_file
from symba.generation.build import build_examples
from symba.generation.config import GenerationConfig

COMMAND = "python -m symba.scripts.generate_examples --preset "


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--main", default="data/generation/main/accepted.jsonl",
                        help="examples of the main preset")
    parser.add_argument("--judged",
                        default="data/generation/judged/accepted.jsonl",
                        help="examples of the judged preset")
    parser.add_argument("--output", default="data/examples.jsonl",
                        help="file to write")
    parser.add_argument("--seed", type=int, default=GenerationConfig().seed,
                        help="seed of the order of the judged ids")
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing file")
    args = parser.parse_args(argv)
    if Path(args.output).exists() and not args.force:
        parser.error(f"{args.output} exists; use --force to overwrite it")

    main_rows = read_jsonl(require_file(args.main, COMMAND + "main"))
    judged = read_jsonl(require_file(args.judged, COMMAND + "judged"))
    rows = build_examples(main_rows, judged, args.seed)
    write_jsonl(args.output, rows)
    counts = Counter(row["operation"] for row in rows)
    for operation in OPERATIONS:
        print(f"{operation:16s}{counts[operation]:5d}")
    print(f"{len(rows)} examples in {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
