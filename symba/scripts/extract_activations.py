"""Save the activations of a model at the last token of every prompt."""

import sys

from symba.core.cli import run_stage
from symba.models import (ActivationConfig, extract_activations,
                          load_model)


def compute(config, run) -> None:
    model = load_model(config)
    run.save_json("extraction_summary.json",
                  extract_activations(config, model, force=run.force))


def main(argv=None) -> int:
    return run_stage("extract_activations", compute, ActivationConfig, __doc__,
                     argv)


if __name__ == "__main__":
    sys.exit(main())
