import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from infographics.metrics.scaling import DIMENSIONS, compare_images, icon_metrics, relevance, svg_metrics


def test_changed_svg():
    target = '<svg><defs><symbol id="pill"><rect/></symbol></defs><use href="#pill"/><path d="M0 0"/></svg>'
    copy = svg_metrics(target, target)
    assert copy == {"symbol_id_f1": 1, "svg_tree_edits": 0, "svg_path_similarity": 1}
    changed = svg_metrics('<svg><use href="#calendar"/></svg>', target)
    assert changed == {"symbol_id_f1": 0, "svg_tree_edits": 1, "svg_path_similarity": 0}


def test_visual_change_and_missing_icon():
    a = Image.new("RGB", (64, 64), "white")
    b = a.copy()
    ImageDraw.Draw(a).rectangle((5, 5, 59, 59), fill="black")
    ImageDraw.Draw(b).ellipse((22, 22, 42, 42), fill="black")
    boxes = [(0, 0, 64, 64)]
    assert compare_images(a, a) == 1 and compare_images(a, b) < 1
    assert icon_metrics(a, boxes, a, boxes)["icon_match_fraction"] == 1
    assert icon_metrics(a, boxes, b, boxes)["icon_chamfer_px"] > 2
    assert icon_metrics(a, [], b, boxes)["icon_match_fraction"] == 0
    assert icon_metrics(a, [], b, [])["icon_match_fraction"] is None


@pytest.mark.parametrize("flags", [[1, 0], [1], [1, 2]])
def test_component_counts(flags):
    class Judge:
        def generate(self, messages, temperature, seed):
            assert messages[1]["content"][1]["path"] == "page.png"
            return SimpleNamespace(text=json.dumps(dict.fromkeys(DIMENSIONS, 4) | {"components": flags}))

    row = relevance(Judge(), "page.png", "prompt", [{"label": "pill"}, {"label": "test"}])
    if flags == [1, 0]:
        assert row["component_relevance"] == .5
        assert row["components"][1]["correct"] == 0
    else:
        assert "judge_error" in row and "component_relevance" not in row


def test_failed_variant_and_family_weighting(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from score_scaling import load_seeds, score_sample, summarize

    seeds = {"seed_" + seed["id"]: seed for seed in load_seeds()}
    def failed(pid):
        prompt = dict(id=pid, type="list", text="test", required_text=["title"])
        (tmp_path / "record.json").write_text(json.dumps({"prompt": prompt}), encoding="utf-8")
        return score_sample(tmp_path, seeds, None, tmp_path, {}, None, {}, None,
                            SimpleNamespace(allow_test=False))

    failure = failed("seed_04_v001")
    assert failure["family"] == "04" and failure["reward"] == 0
    with pytest.raises(ValueError, match="allow-test"):
        failed("seed_20_v001")
    rows = [failure, dict(failure, prompt_id="seed_04", reward=1),
            dict(failure, prompt_id="seed_09", family="09", reward=1)]
    assert summarize(rows)["reward"] == {"mean": .75, "families": 2, "samples": 3}
