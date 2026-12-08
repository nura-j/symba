"""Generate NLI examples, filter them and, with --preset judged, judge them.

Both presets work with any operation, for example:
    --preset judged --operations negation antonymy --accepted-targets 200

Needs an OpenAI key in the environment variable OPENAI_API_KEY. A run that
stopped is continued by the same command.
"""

import argparse
import json
import logging
import sys
from collections import Counter

from symba.core.cli import add_config_arguments, config_from_args
from symba.generation.client import Client
from symba.generation.config import CRITERIA, GenerationConfig
from symba.generation.generate import generate_examples


def main(argv=None, api=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="criteria:\n" + "\n".join(
            f"  {name:5s}{text}" for name, text in CRITERIA.items()),
        formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser, GenerationConfig)
    config = config_from_args(parser.parse_args(argv), GenerationConfig)
    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)s %(message)s")
    logging.getLogger("symba").setLevel(logging.INFO)

    client = Client(config, api)
    config.folder.mkdir(parents=True, exist_ok=True)
    with open(config.folder / "config.json", "w", encoding="utf-8") as file:
        json.dump(vars(config), file, indent=2)
    accepted = generate_examples(config, client)
    counts = Counter((row["operation"], row["domain"]) for row in accepted)
    for cell in config.cells:
        print(f"{cell[0]:16s}{cell[1]:12s}{counts[cell]:5d}")
    print(f"{len(accepted)} examples in {config.folder / 'accepted.jsonl'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
