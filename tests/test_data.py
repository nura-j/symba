"""Tests of symba.data."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from symba.core import OPERATION_TO_LABEL, BaseConfig
from symba.core.files import read_jsonl
from symba.core.run import MissingInputError
from symba.data import (check_dataset, create_splits, domain_of, load_dataset,
                        load_pairs, load_splits, make_folds, save_splits,
                        train_test_indices)
from symba.data.pairs import DataError
from symba.generation import load_prompt_spec, make_pair, write_pairs
from symba.scripts import create_splits as splits_script
from symba.scripts import preprocessing

EXAMPLES = Path(__file__).parents[1] / "data" / "examples.jsonl"


def make_rows(operation="quantification", n=12):
    rows = [{"id": f"{operation}_{number}", "premise": f"All {number} came.",
             "clean": f"All {number} came.",
             "corrupted": f"None {number} came.",
             "original_span": "All", "modified_span": "None",
             "operation": operation,
             "modified_label": OPERATION_TO_LABEL[operation].lower()}
            for number in range(n)]
    spec = load_prompt_spec("phi_3", operation)
    return [make_pair(row, spec) for row in rows]


def make_data(tmp_path, change=None, operations=("quantification",)):
    for operation in operations:
        rows = make_rows(operation)
        if change:
            change(rows)
        write_pairs(tmp_path / "pairs" / "phi_3" / operation / "pairs.csv",
                    rows)
    return BaseConfig(model="phi_3", operations=list(operations),
                      data_dir=str(tmp_path / "pairs"),
                      splits_dir=str(tmp_path / "splits"))


# pairs

def test_load_pairs(tmp_path):
    config = make_data(tmp_path, operations=["quantification", "abstraction"])
    data = load_dataset(config)
    assert list(data) == ["quantification", "abstraction"]
    pairs = data["quantification"]
    assert pairs["pair_id"].tolist() == [
        f"quantification_{number}_clean" for number in range(12)]
    assert set(pairs["operation"]) == {"quantification"}
    assert all(len(tokens) == 2 and isinstance(tokens[0], int)
               for tokens in pairs["foil_token_ids"])


def test_the_word_none_is_kept(tmp_path):
    config = make_data(tmp_path)
    pairs = load_dataset(config)["quantification"]
    assert set(pairs["modified_span"]) == {"None"}
    path = tmp_path / "pairs" / "phi_3" / "quantification" / "pairs.csv"
    assert pd.read_csv(path)["modified_span"].isna().all()  # the old reading


@pytest.mark.parametrize("change", [
    lambda rows: rows[1].update(base_id=rows[0]["base_id"]),
    lambda rows: rows[1].update(corrupted=rows[1]["clean"]),
    lambda rows: rows[1].update(modified_label="NEUTRAL"),
    lambda rows: rows[1].update(baseline_label="NEUTRAL"),
    lambda rows: rows.clear()])
def test_wrong_pairs_are_refused(tmp_path, change):
    with pytest.raises(DataError):
        load_dataset(make_data(tmp_path, change))


def test_missing_files_and_columns(tmp_path):
    config = make_data(tmp_path)
    with pytest.raises(MissingInputError, match="export_pairs"):
        load_pairs(config.data_dir, "phi_3", "negation")
    with pytest.raises(MissingInputError, match="create_splits"):
        load_splits(config)
    with pytest.raises(ValueError):
        load_dataset(BaseConfig())
    path = tmp_path / "pairs" / "phi_3" / "quantification" / "pairs.csv"
    pd.read_csv(path).drop(columns="clean").to_csv(path, index=False)
    with pytest.raises(DataError, match="clean"):
        load_dataset(config)


def test_domain_of():
    assert domain_of("negation_law_0012_clean") == "law"
    assert domain_of("abstraction_repair_science_0001_clean") == "science"
    assert domain_of("co_hyponyms_1") == "unknown"


# preprocessing

def test_check_dataset(tmp_path):
    def damage(rows):
        rows[1].update(base_id=rows[0]["base_id"], clean=rows[0]["clean"])
        rows[2].update(corrupted=rows[2]["clean"], foil_token_ids="")
        rows[3].update(modified_label="NEUTRAL")

    config = make_data(tmp_path, damage)
    report = check_dataset(config.data_dir, ["phi_3"], ["quantification"],
                           min_pairs=13)
    check = report["models"]["phi_3"]["quantification"]
    assert check["errors"] == [
        "1 repeated ids", "1 pairs with two equal prompts",
        "1 pairs with a modified_label that is not CONTRADICTION"]
    assert check["warnings"] == ["only 12 pairs",
                                 "1 pairs without other label tokens"]
    assert check["n_repeated_clean_prompts"] == 1
    assert check["modified_labels"] == {"CONTRADICTION": 11, "NEUTRAL": 1}
    assert (report["n_errors"], report["n_warnings"]) == (3, 2)
    assert report["shared_pairs"]["quantification"] == {
        "per_model": {"phi_3": 11}, "in_all": 11, "in_any": 11}


def test_preprocessing_script(tmp_path, capsys):
    config = make_data(tmp_path)
    command = ["--models", "phi_3", "--operations", "quantification",
               "--data-dir", config.data_dir,
               "--output", str(tmp_path / "results" / "preprocessing.json")]
    assert preprocessing.main(command) == 0
    assert "0 errors, 1 warnings" in capsys.readouterr().out
    report = json.loads(
        (tmp_path / "results" / "preprocessing.json").read_text())
    assert report["models"]["phi_3"]["quantification"]["n_pairs"] == 12
    make_data(tmp_path, lambda rows: rows[0].update(baseline_label="NEUTRAL"))
    assert preprocessing.main(command) == 1
    with pytest.raises(SystemExit):
        preprocessing.main(command + ["--operations", "negation"])


# folds

def test_folds():
    ids = [f"p{number:03d}" for number in range(53)]
    folds = make_folds(ids, 5, seed=7)
    assert folds == make_folds(ids[::-1], 5, seed=7)
    assert folds != make_folds(ids, 5, seed=8)
    assert sorted(pair_id for fold in folds for pair_id in fold) == ids
    assert sorted(map(len, folds)) == [10, 10, 11, 11, 11]


def test_every_pair_is_tested_once(tmp_path):
    config = make_data(tmp_path)
    save_splits(config, create_splits(config))
    splits = load_splits(config)
    pairs = load_dataset(config)["quantification"]
    tested = []
    for fold in range(config.cv_folds):
        train, test = train_test_indices(pairs, splits, "quantification", fold)
        assert not set(train) & set(test)
        assert sorted([*train, *test]) == list(range(12))
        assert (np.diff(train) > 0).all() and (np.diff(test) > 0).all()
        tested += list(test)
    assert sorted(tested) == list(range(12))
    with pytest.raises(ValueError):
        train_test_indices(pairs, splits, "quantification", 5)


def test_a_part_of_the_pairs(tmp_path):
    config = make_data(tmp_path)
    splits = create_splits(config)
    pairs = load_dataset(config)["quantification"]
    train, test = train_test_indices(pairs, splits, "quantification", 0)
    few_train, few_test = train_test_indices(pairs.head(6), splits,
                                             "quantification", 0)
    assert few_train.tolist() == [row for row in train if row < 6]
    assert few_test.tolist() == [row for row in test if row < 6]


def test_pairs_without_a_fold_are_refused(tmp_path):
    config = make_data(tmp_path)
    splits = create_splits(config)
    pairs = load_dataset(config)["quantification"]
    pairs.loc[3, "pair_id"] = "new"
    with pytest.raises(DataError, match="new"):
        train_test_indices(pairs, splits, "quantification", 0)


def test_fold_file_of_other_settings(tmp_path):
    config = make_data(tmp_path)
    path = save_splits(config, create_splits(config))
    with pytest.raises(FileExistsError):
        save_splits(config, create_splits(config))
    other = BaseConfig(model="phi_3", split_seed=1,
                       splits_dir=config.splits_dir)
    path.rename(tmp_path / "splits" / "phi_3_seed1_folds5.json")
    with pytest.raises(DataError):
        load_splits(other)


def test_script(tmp_path, capsys):
    config = make_data(tmp_path, operations=list(OPERATION_TO_LABEL))
    command = ["--models", "phi_3", "--data-dir", config.data_dir,
               "--splits-dir", config.splits_dir]
    assert splits_script.main(command) == 0
    assert "72 pairs in 5 folds" in capsys.readouterr().out
    first = load_splits(config)
    with pytest.raises(SystemExit):
        splits_script.main(command)
    assert splits_script.main(command + ["--force"]) == 0
    assert load_splits(config) == first


def test_folds_of_the_shipped_examples():
    """The first test fold of two operations, as used in the stored runs."""
    ids = {}
    for row in read_jsonl(EXAMPLES):
        ids.setdefault(row["operation"], []).append(row["id"] + "_clean")
    fold = make_folds(ids["negation"], 5, 42)[0]
    assert len(fold) == 432 and fold[:2] == ["negation_education_0024_clean",
                                             "negation_education_0030_clean"]
    assert len(make_folds(ids["quantification"], 5, 42)[0]) == 150
