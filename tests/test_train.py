import json

import pytest
import torch

from potato.data import Dataset, build
from potato.models import ARMS
from potato.train import evaluate, train


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    build("test", "S0", 64, d / "train.npz")
    build("test-valid", "S0", 32, d / "valid.npz")
    return str(d / "train.npz"), str(d / "valid.npz")


def config(paths, out, **kw):
    return {"arm": "Transformer", "seed": 0, "train": paths[0], "valid": paths[1], "out": str(out), "steps": 6,
            "batch": 16, "lr": 1e-3, "wd": 0.01, "warmup": 2, "every": 3, "keep_every": 0, "keep_at": [], "compile": False, "device": "cpu", **kw}


def test_resuming_gives_the_same_weights(paths, tmp_path, monkeypatch):
    whole = train(config(paths, tmp_path / "a")).state_dict()
    saves, real = [], torch.save
    def stop_after_first(obj, path):
        real(obj, path)
        saves.append(path)
        if len(saves) == 1:
            path.replace(path.with_suffix(".pt"))
            raise KeyboardInterrupt
    with monkeypatch.context() as m:
        m.setattr(torch, "save", stop_after_first)
        with pytest.raises(KeyboardInterrupt):
            train(config(paths, tmp_path / "b"))
    resumed = train(config(paths, tmp_path / "b")).state_dict()
    assert all(torch.equal(whole[k], resumed[k]) for k in whole)
    assert [json.loads(l)["step"] for l in open(tmp_path / "b" / "log.jsonl")] == [3, 6]


def test_resume_refuses_another_configuration(paths, tmp_path):
    train(config(paths, tmp_path, steps=3))
    with pytest.raises(AssertionError):
        train(config(paths, tmp_path, steps=3, lr=2e-3))


def test_evaluation_is_repeatable_and_leaves_the_random_state_alone(paths):
    model, data = ARMS["Transformer"](), Dataset(paths[1])
    before = torch.get_rng_state()
    a, b = evaluate(model, data)[0], evaluate(model, data)[0]
    assert a == b and torch.equal(before, torch.get_rng_state())


def test_kept_weights_follow_the_settings_and_do_not_change_training(paths, tmp_path):
    plain = train(config(paths, tmp_path / "a")).state_dict()
    kept = train(config(paths, tmp_path / "b", keep_every=2, keep_at=[5])).state_dict()
    assert all(torch.equal(plain[k], kept[k]) for k in plain)
    assert not (tmp_path / "a" / "checkpoints").exists()
    files = sorted((tmp_path / "b" / "checkpoints").iterdir())
    assert [f.name for f in files] == [f"step-{n:06d}.pt" for n in (2, 4, 5, 6)]
    final = torch.load(files[-1], weights_only=False)
    assert final["step"] == 6 and all(torch.equal(final["model"][k], kept[k]) for k in kept)


def test_losses_by_query_add_up_to_the_training_loss(paths, tmp_path):
    train(config(paths, tmp_path))
    for row in map(json.loads, open(tmp_path / "log.jsonl")):
        # S0 has one query of each type per trajectory, so the total is the plain mean
        parts = [row[f"train_ce_{n}"] for n in ("location", "container", "holder")]
        assert row["train_loss"] == pytest.approx(sum(parts) / 3, abs=1e-5)
        assert row["valid_loss"] == pytest.approx(sum(row[f"ce_{n}"] for n in ("location", "container", "holder")) / 3, abs=1e-5)
