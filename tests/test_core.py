"""Tests of symba.core."""

import argparse
import json
from dataclasses import dataclass

import numpy as np
import pytest

from symba.core import MODELS, OPERATION_TO_LABEL, OPERATIONS, BaseConfig, Run
from symba.core.cli import (add_config_arguments, add_run_arguments,
                            config_from_args)
from symba.core.config import option
from symba.core.run import (MissingInputError, OutputExistsError,
                            RunCompletedError, require_file, set_seeds)
from symba.core.stats import (bootstrap_mean_ci, cohens_d_from_groups,
                              empirical_p_from_null, holm_bonferroni,
                              paired_permutation_test, summary_stats)
from symba.scripts import check_environment


@dataclass
class ExampleConfig(BaseConfig):
    max_pairs: int = option(50, "pairs per operation; 0 uses all")
    strengths: list[float] = option([0.5, 1.0], "steering strengths")
    relative: bool = option(True, "scale the strengths")

    @classmethod
    def full(cls, **settings):
        return cls(**{"preset": "full", "max_pairs": 0, **settings})


def make_config(tmp_path, **settings):
    return BaseConfig(model="phi_3", results_dir=str(tmp_path), **settings)


def record_of(config, stage="demo"):
    return json.loads(
        (config.stage_dir(stage) / "run_manifest.json").read_text())


# constants and config

def test_three_operations_per_relation():
    assert set(OPERATION_TO_LABEL) == set(OPERATIONS)
    labels = list(OPERATION_TO_LABEL.values())
    assert labels.count("CONTRADICTION") == labels.count("NEUTRAL") == 3


def test_presets_and_folders(tmp_path):
    config = ExampleConfig.partial(model="phi_3", results_dir=str(tmp_path))
    assert config.max_pairs == 50
    assert config.stage_dir("demo") == tmp_path / "partial" / "phi_3" / "demo"
    full = ExampleConfig.full(model="phi_3", results_dir=str(tmp_path))
    assert full.max_pairs == 0
    assert full.stage_dir("demo") == tmp_path / "full" / "phi_3" / "demo"


def test_model_name():
    assert BaseConfig(model="phi_3").hf_name == MODELS["phi_3"]
    assert BaseConfig(model="small", model_id="a/b").hf_name == "a/b"
    with pytest.raises(ValueError):
        BaseConfig().hf_name


@pytest.mark.parametrize("settings", [
    {"model": "unknown"}, {"operations": ["unknown"]}, {"cv_folds": 1},
    {"device": "tpu"}, {"dtype": "int8"}, {"preset": "unknown"}])
def test_wrong_settings_are_refused(settings):
    with pytest.raises(ValueError):
        BaseConfig(**settings)


def test_configs_do_not_share_lists():
    first, second = BaseConfig(), BaseConfig()
    first.operations.pop()
    assert second.operations == OPERATIONS


# command line

def parse(*argv):
    parser = argparse.ArgumentParser()
    add_config_arguments(parser, ExampleConfig)
    add_run_arguments(parser)
    return config_from_args(parser.parse_args(argv), ExampleConfig)


def test_options_override_the_preset():
    config = parse("--preset", "full", "--model", "phi_3", "--strengths", "2",
                   "4", "--no-relative", "--operations", "negation")
    assert config == ExampleConfig.full(
        model="phi_3", strengths=[2.0, 4.0], relative=False,
        operations=["negation"])
    assert parse("--preset", "full", "--max-pairs", "7").max_pairs == 7
    assert parse() == ExampleConfig.partial()


def test_check_environment():
    assert check_environment.main([]) == 0


# runs

def test_run_writes_results_and_record(tmp_path):
    config = make_config(tmp_path)
    with Run("demo", config) as run:
        assert record_of(config)["status"] == "started"
        run.save_json("results.json", {"a": np.float32(0.5), "b": np.arange(2)})
    folder = config.stage_dir("demo")
    assert json.loads((folder / "results.json").read_text()) == {
        "a": 0.5, "b": [0, 1]}
    record = record_of(config)
    assert record["status"] == "completed"
    assert record["outputs"] == ["results.json"]
    assert record["config"] == config.to_dict()


def test_existing_results_are_not_overwritten(tmp_path):
    config = make_config(tmp_path)
    with Run("demo", config) as run:
        run.save_json("results.json", 1)
    with pytest.raises(OutputExistsError):
        with Run("demo", config):
            pass
    with pytest.raises(RunCompletedError):
        with Run("demo", config, resume=True):
            pass
    with Run("demo", config, force=True) as run:
        run.save_json("results.json", 2)
    assert record_of(config)["status"] == "completed"


def test_failed_run_can_be_resumed(tmp_path):
    config = make_config(tmp_path)
    with pytest.raises(RuntimeError):
        with Run("demo", config):
            raise RuntimeError("out of memory")
    assert record_of(config)["status"] == "failed"
    assert record_of(config)["error"] == "RuntimeError: out of memory"
    with Run("demo", config, resume=True):
        pass
    assert record_of(config)["status"] == "completed"


def test_crashed_relaunch_keeps_the_finished_record(tmp_path):
    config = make_config(tmp_path)
    with Run("demo", config) as run:
        run.save_json("results.json", 1)
    before = record_of(config)
    with pytest.raises(RuntimeError):
        with Run("demo", config, force=True):
            raise RuntimeError("out of memory")
    assert record_of(config) == before
    # Once the relaunch has written a file, the old record no longer applies.
    with pytest.raises(RuntimeError):
        with Run("demo", config, force=True) as run:
            run.save_json("results.json", 2)
            raise RuntimeError("out of memory")
    assert record_of(config)["status"] == "failed"


def test_missing_input_names_the_command(tmp_path):
    with pytest.raises(MissingInputError, match="python -m symba.scripts.x"):
        require_file(tmp_path / "missing.json", "python -m symba.scripts.x")


def test_seeds_repeat_the_draws():
    import torch
    set_seeds(3)
    first = np.random.rand(), torch.rand(1).item()
    set_seeds(3)
    assert first == (np.random.rand(), torch.rand(1).item())


# statistics

def test_bootstrap_interval():
    x = np.random.default_rng(0).normal(1.0, 2.0, 400)
    result = bootstrap_mean_ci([*x, np.nan], n_boot=4000)
    half_width = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    assert result["n"] == 400 and result["mean"] == pytest.approx(x.mean())
    assert result["hi"] - x.mean() == pytest.approx(half_width, rel=0.1)
    assert x.mean() - result["lo"] == pytest.approx(half_width, rel=0.1)


def test_permutation_test_against_all_sign_flips():
    d = np.array([1.0, 2.0, 0.5, 3.0, -0.2])
    signs = np.array(np.meshgrid(*[[-1, 1]] * 5)).reshape(5, -1).T
    exact = np.mean((signs * d).mean(axis=1) >= d.mean() - 1e-12)
    result = paired_permutation_test(d, np.zeros(5), n_perm=40000)
    assert result["p_value"] == pytest.approx(exact, abs=0.005)
    with pytest.raises(ValueError):
        paired_permutation_test(d, np.zeros(5), alternative="larger")


def test_empirical_p_value():
    null = np.arange(99)
    assert empirical_p_from_null(1000, null)["p_value"] == 0.01
    assert empirical_p_from_null(-1, null)["p_value"] == 1.0
    assert empirical_p_from_null(-1, null, "less")["p_value"] == 0.01


def test_holm_by_hand():
    result = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03, "d": np.nan})
    assert result["a"]["p_holm"] == pytest.approx(0.03)
    assert result["c"]["p_holm"] == pytest.approx(0.06)
    assert result["b"]["p_holm"] == pytest.approx(0.06)
    assert [result[k]["significant"] for k in "abcd"] == [
        True, False, False, False]


def test_effect_size_and_summary():
    assert cohens_d_from_groups([1, 2, 3], [0, 1, 2]) == pytest.approx(1.0)
    assert summary_stats([1, 2, 6, np.nan])["median"] == 2.0
    assert summary_stats([]) == {"n": 0}
