"""The notebooks' names for the Fog of War runs."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks" / "fow"))

import fow_models  # noqa: E402

BASE = {
    "encoding": {"history": 1},
    "network": {"arch": "xlstm", "token": "square", "square_dim": 64, "mixer_layers": 2},
    "rnad": {"eta": 0.5, "lr": 1e-4},
    "train": {"seed": 0},
}


@pytest.fixture
def name_of(tmp_path, monkeypatch):
    monkeypatch.setattr(fow_models, "ROOT", tmp_path)

    def name_of(**changes):
        cfg = json.loads(json.dumps(BASE))
        for key, value in changes.items():
            section, field = key.split("__")
            cfg[section][field] = value
        path = tmp_path / "checkpoints" / "v0" / "config.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cfg))
        return fow_models.describe("v0")

    return name_of


@pytest.mark.parametrize("change", [
    {"network__aligned_moves": True}, {"network__own_view": True},
    {"network__enc_blocks": 8}, {"network__channels": 176}, {"network__square_dim": 128}, {"network__token": "flatten",
                                                               "network__mixer_dim": 256},
    {"rnad__lr": 2e-5}, {"rnad__eta": 0.2}, {"rnad__lr_schedule": "wsd", "rnad__lr_min": 1e-5},
    {"rnad__c_clip": 0.3}, {"rnad__neurd_clip": 5.0},
    {"rnad__value_coef": 0.25}, {"rnad__q_critic": True}, {"train__batch_trajectories": 128},
    {"train__fork_source": "v0.92.0@120000"}, {"rnad__critic_truth": True},
    {"rnad__material": [0.1, 0.3, 0.3, 0.5, 0.9]},
])
def test_a_run_with_another_setting_has_another_name(name_of, change):
    assert name_of(**change).name != name_of().name


def test_only_the_seed_is_left_out_of_the_name(name_of):
    assert name_of(train__seed=1).name == name_of().name


def test_the_played_result_sets_critic_runs_apart(name_of):
    plain = name_of(network__aligned_moves=True, rnad__q_critic=True)
    played = name_of(network__aligned_moves=True, rnad__q_critic=True, rnad__q_correction=1.0)
    assert plain.name == "xLSTM [s64ac]"
    assert played.name == "xLSTM [s64acp]"
    assert plain.group == played.group == "xLSTM square"


def test_the_fix_shows_in_a_field_and_not_in_the_group(name_of):
    before, after = name_of(), name_of(network__aligned_moves=True)
    assert (before.fixed, after.fixed) == (False, True)
    assert before.group == after.group == "xLSTM square"


def test_settled_parts_are_letters_and_what_is_tested_is_written_out(name_of):
    assert name_of(network__aligned_moves=True, network__own_view=True, network__enc_blocks=8,
                   rnad__q_critic=True, rnad__q_correction=1.0, train__fow_opening_share=0.5,
                   ).name == "xLSTM enc8 [s64acpo] +random openings"
    assert name_of().name == "xLSTM [s64]"


def test_the_width_of_the_memory_stands_behind_square_and_flatten(name_of):
    assert name_of(network__token="flatten", network__mixer_dim=128).name == "xLSTM [f128]"
    assert name_of(network__token="flatten", network__mixer_dim=256,
                   network__mixer_layers=4).name == "xLSTM [f256x4]"
    assert name_of(network__square_dim=128).name == "xLSTM [s128]"


def test_every_letter_is_in_the_docs():
    docs = (Path(__file__).resolve().parents[1] / "docs" / "evaluation.md").read_text()
    assert [c for c in fow_models.CODES if f"| `{c}` |" not in docs] == []


RECIPE = {"network__aligned_moves": True, "network__own_view": True, "rnad__q_critic": True,
          "rnad__q_correction": 1.0, "rnad__c_clip": 0.3, "rnad__material": [0.1, 0.2, 0.2, 0.3, 0.4]}


def test_the_final_recipe_has_the_name_the_notebooks_look_for(name_of):
    assert name_of(**RECIPE).name == fow_models.FINAL == list(fow_models.STEPS)[-1]
    assert name_of(**RECIPE, network__channels=88, network__square_dim=44).name in fow_models.SIZES
    assert name_of(**RECIPE, network__channels=176, network__square_dim=88).name in fow_models.SIZES
    # only c_clip 0.3 belongs to material
    assert "c_clip1" in name_of(**RECIPE | {"rnad__c_clip": 1.0}).name


def test_seeds_continued_from_the_same_step_are_one_model(name_of):
    names = {name_of(train__fork_source=f"{run}@150000", rnad__eta=0.2).name
             for run in ("v0.139.0", "v0.141.0")}
    assert names == {"xLSTM η0.2 [s64] from 150k"}
