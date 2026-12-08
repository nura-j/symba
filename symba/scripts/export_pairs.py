"""Write the prompt pairs of each model and operation.

The pairs are saved in to ``<data-dir>/<model>/<operation>/pairs.csv``.
"""

import argparse
import sys
from pathlib import Path

from symba.core.config import BaseConfig
from symba.core.constants import MODELS, OPERATIONS
from symba.core.files import read_jsonl
from symba.core.run import require_file
from symba.generation.export import (check_label_tokens, load_prompt_spec,
                                     make_pair, write_pairs)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--examples", default="data/examples.jsonl",
                        help="file with the examples")
    parser.add_argument("--data-dir", default=BaseConfig().data_dir,
                        help="folder for the pairs")
    parser.add_argument("--models", nargs="+", default=list(MODELS),
                        choices=list(MODELS), help="short model names")
    parser.add_argument("--operations", nargs="+", default=OPERATIONS,
                        choices=OPERATIONS, help="operations to export")
    parser.add_argument("--check-tokens", action="store_true",
                        help="load each tokenizer and compare the label "
                             "tokens with the answer words")
    args = parser.parse_args(argv)

    rows = read_jsonl(require_file(
        args.examples, "python -m symba.scripts.build_examples"))
    for model in args.models:
        tokenizer = None
        if args.check_tokens:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(MODELS[model])
        for operation in args.operations:
            spec = load_prompt_spec(model, operation)
            if tokenizer is not None:
                check_label_tokens(tokenizer, spec)
            pairs = [make_pair(row, spec) for row in rows
                     if row["operation"] == operation]
            path = Path(args.data_dir) / model / operation / "pairs.csv"
            write_pairs(path, pairs)
            print(f"{len(pairs):5d} pairs in {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
