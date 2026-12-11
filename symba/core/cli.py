"""Command-line options built from a config class."""

import argparse
from dataclasses import fields
from typing import Callable, List, Type, get_args, get_origin, get_type_hints

from symba.core.config import BaseConfig
from symba.core.run import (MissingInputError, OutputExistsError, Run,
                            RunCompletedError)


def add_config_arguments(parser: argparse.ArgumentParser,
                         config_class: Type[BaseConfig]) -> None:
    """Add ``--preset`` and one option per setting of ``config_class``.

    Options that are not given keep the value of the preset.
    """
    default = config_class.PRESETS[0]
    parser.add_argument("--preset", choices=config_class.PRESETS,
                        default=default,
                        help=f"settings to start from (default: {default})")
    hints = get_type_hints(config_class)
    for setting in fields(config_class):
        if setting.name == "preset":
            continue
        options = {"default": argparse.SUPPRESS,
                   "help": setting.metadata.get("help")}
        kind = hints[setting.name]
        if kind is bool:
            options["action"] = argparse.BooleanOptionalAction
        elif get_origin(kind) in (list, List):
            options.update(nargs="+", type=get_args(kind)[0],
                           metavar=setting.name.upper())
        else:
            options.update(type=kind, metavar=setting.name.upper())
        parser.add_argument("--" + setting.name.replace("_", "-"), **options)


def add_run_arguments(parser: argparse.ArgumentParser) -> None:
    """Add ``--resume`` and ``--force``."""
    parser.add_argument("--resume", action="store_true",
                        help="continue in a folder that already has files")
    parser.add_argument("--force", action="store_true",
                        help="run again and overwrite existing results")


def config_from_args(args: argparse.Namespace,
                     config_class: Type[BaseConfig]) -> BaseConfig:
    """Build the config from the preset and the options that were given."""
    given = {setting.name: getattr(args, setting.name)
             for setting in fields(config_class)
             if setting.name != "preset" and hasattr(args, setting.name)}
    return getattr(config_class, args.preset)(**given)


def run_stage(stage: str, compute: Callable, config_class: Type[BaseConfig],
              description: str, argv=None, needs_model: bool = True) -> int:
    """Command line of a stage: build the config and call ``compute``.

    ``compute(config, run)`` writes its results through ``run``. A stage
    that combines several models has ``needs_model`` false; its results are
    in ``results/<preset>/<stage>``.
    """
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser, config_class)
    add_run_arguments(parser)
    args = parser.parse_args(argv)
    config = config_from_args(args, config_class)
    if needs_model and not config.model:
        parser.error("--model is needed")
    try:
        with Run(stage, config, resume=args.resume, force=args.force) as run:
            compute(config, run)
    except (MissingInputError, OutputExistsError, RunCompletedError) as error:
        parser.error(str(error))
    return 0
