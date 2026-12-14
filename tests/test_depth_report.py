import torch

from potato import depth_report
from potato.data import Dataset, build
from potato.models import ARMS


def test_report_on_an_untrained_model(tmp_path):
    build("test-depth", "S5-4", 40, tmp_path / "d4.npz")
    data = Dataset(tmp_path / "d4.npz")
    torch.manual_seed(0)
    r = depth_report.report(ARMS["POTATO-A"]().eval(), data)
    assert r["cases"] == r["location"]["n"] == 40
    assert r["item_moved"]["n"] + r["item_never_moved"]["n"] == 40
    assert sum(v["n"] for v in r["by_actions"].values()) == 40
    assert (data.data["query"][:, 0, 3] == 4).all()


def test_the_split_is_not_an_official_one():
    assert depth_report.SPLIT.startswith("exploratory")
