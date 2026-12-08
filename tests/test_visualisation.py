"""Tests of symba.visualisation."""

import json

import pytest

from symba.core import DOMAINS, BaseConfig
from symba.data import create_splits, save_splits
from symba.generation import load_prompt_spec, make_pair, write_pairs
from symba.scripts import coverage_report as script
from symba.visualisation import coverage_report, coverage_table


@pytest.fixture
def config(tmp_path):
    """Config with 60 pairs, sorted by domain, and their folds."""
    rows = [{"id": f"negation_{domain}_{number:04d}", "premise": "It rained.",
             "clean": "It rained.", "corrupted": "It did not rain.",
             "original_span": "rained", "modified_span": "did not rain",
             "operation": "negation", "modified_label": "contradiction"}
            for domain in sorted(DOMAINS) for number in range(10)]
    spec = load_prompt_spec("phi_3", "negation")
    write_pairs(tmp_path / "pairs" / "phi_3" / "negation" / "pairs.csv",
                [make_pair(row, spec) for row in rows])
    config = BaseConfig(model="phi_3", operations=["negation"],
                        data_dir=str(tmp_path / "pairs"),
                        splits_dir=str(tmp_path / "splits"),
                        results_dir=str(tmp_path / "results"))
    save_splits(config, create_splits(config))
    return config


def add_run(config, stage, status="completed", name=None, content=None,
            **settings):
    folder = config.stage_dir(stage)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run_manifest.json").write_text(json.dumps(
        {"status": status, "config": {**config.to_dict(), **settings}}))
    if name:
        (folder / name).write_text(json.dumps(content))


def test_limits_come_from_the_runs(config):
    add_run(config, "relative_steering", max_eval_pairs=5)
    add_run(config, "cross_operation", max_eval_pairs=0)
    add_run(config, "subnetwork_pruning", max_train_pairs=20, max_eval_pairs=0)
    analyses = coverage_report(config)["analyses"]
    assert {name: rows["negation"]["n"] for name, rows in analyses.items()} == {
        "relative_steering": 5, "cross_operation": 12,
        "subnetwork_pruning, train": 20, "subnetwork_pruning, test": 12}
    # The first pairs of the file come from the first domains.
    assert analyses["relative_steering"]["negation"]["domains_covered"] < 6
    assert "n_baseline_correct" not in analyses["cross_operation"]["negation"]


def test_stored_ids_and_baseline(config):
    ids = [f"negation_{domain}_0001_clean" for domain in ("law", "science")]
    add_run(config, "dla", name="dla_results.json",
            content={"negation": {"pair_ids": ids}})
    add_run(config, "steering_stats", name="steering_stats.json",
            content={"pair_ids_per_cell": {"forward__negation": ids[:1]}})
    full = BaseConfig.full(model="phi_3", results_dir=config.results_dir)
    add_run(full, "baseline_predictions", name="baseline_predictions.json",
            content={"operations": {"negation": {"records_corrupted": [
                {"pair_id": ids[0], "correct": True},
                {"pair_id": ids[1], "correct": False}]}}})
    report = coverage_report(config)
    assert report["analyses"]["dla"]["negation"] == {
        "n": 2, "domain_counts": {"law": 1, "science": 1},
        "domains_covered": 2, "n_baseline_correct": 1,
        "baseline_correct_share": 0.5}
    table = coverage_table(report)
    assert "| dla | negation | 2 | 2 | 1 |" in table
    assert "| steering_stats | forward__negation | 1 | 1 | 1 |" in table


def test_script(config, capsys):
    command = ["--model", "phi_3", "--operations", "negation",
               "--data-dir", config.data_dir, "--splits-dir",
               config.splits_dir, "--results-dir", config.results_dir]
    with pytest.raises(SystemExit):  # nothing has been run
        script.main(command)
    add_run(config, "relative_steering", status="failed", max_eval_pairs=5)
    with pytest.raises(SystemExit):  # nothing has finished
        script.main(command)
    assert not config.stage_dir("coverage").exists()
    add_run(config, "relative_steering", max_eval_pairs=5)
    assert script.main(command) == 0
    assert "| relative_steering | negation | 5 |" in capsys.readouterr().out
    assert (config.stage_dir("coverage") / "coverage.md").exists()
    assert json.loads((config.stage_dir("coverage") / "coverage.json")
                      .read_text())["model"] == "phi_3"
    with pytest.raises(SystemExit):
        script.main(command[2:])
