"""Judge the examples of a file on the criteria you choose.

Writes verdicts.jsonl, accepted.jsonl and rejected.jsonl. Needs an OpenAI key
in the environment variable OPENAI_API_KEY. A run that stopped is continued by
the same command, and verdicts that exist are not asked for again.
"""

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

from symba.core.constants import OPERATIONS
from symba.core.files import read_jsonl
from symba.core.run import require_file
from symba.generation.client import Client
from symba.generation.config import CRITERIA, GenerationConfig
from symba.generation.generate import save_results
from symba.generation.judge import judge


def main(argv=None, api=None) -> int:
    defaults = GenerationConfig.judged()
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="criteria:\n" + "\n".join(
            f"  {name:5s}{text}" for name, text in CRITERIA.items()),
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--examples", default="data/examples.jsonl",
                        help="file with the examples")
    parser.add_argument("--output-dir", default="data/judged",
                        help="folder for the verdicts and the two lists")
    parser.add_argument("--operations", nargs="+", default=OPERATIONS,
                        choices=OPERATIONS, metavar="OPERATION",
                        help="operations to judge (default: all)")
    parser.add_argument("--criteria", nargs="+", default=[],
                        choices=list(CRITERIA), metavar="CRITERION",
                        help="criteria an example must pass (default: the "
                             "criteria of each operation)")
    parser.add_argument("--judge-model", default=defaults.judge_model,
                        help="OpenAI model that judges")
    parser.add_argument("--batch-size", type=int,
                        default=defaults.judge_batch_size,
                        help="examples per request")
    parser.add_argument("--max-api-calls", type=int, default=5000,
                        help="requests sent before the run stops")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)s %(message)s")
    logging.getLogger("symba").setLevel(logging.INFO)

    config = GenerationConfig.judged(
        operations=args.operations, judge_criteria=args.criteria,
        judge_model=args.judge_model, judge_batch_size=args.batch_size,
        max_api_calls=args.max_api_calls)
    rows = [row for row in read_jsonl(require_file(
                args.examples, "python -m symba.scripts.build_examples"))
            if row["operation"] in args.operations]
    folder = Path(args.output_dir)
    accepted, rejected = judge(config, Client(config, api), rows,
                               folder / "verdicts.jsonl")
    save_results(config, folder, accepted, rejected)
    total = Counter(row["operation"] for row in rows)
    passed = Counter(row["operation"] for row in accepted)
    for operation in args.operations:
        print(f"{operation:16s}{passed[operation]:5d} of "
              f"{total[operation]:5d} accepted on "
              f"{' '.join(config.criteria(operation))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
