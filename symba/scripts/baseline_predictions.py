"""Predict the label of every clean and corrupted prompt with a model."""

import sys

from symba.core.cli import run_stage
from symba.core.config import BaseConfig


def compute(config, run) -> None:
    from symba.models import baseline_predictions, load_model

    model = load_model(config)
    run.save_json("baseline_predictions.json",
                  baseline_predictions(config, model))


def main(argv=None) -> int:
    return run_stage("baseline_predictions", compute, BaseConfig, __doc__,
                     argv)


if __name__ == "__main__":
    sys.exit(main())
