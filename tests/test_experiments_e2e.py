from __future__ import annotations

import json
from pathlib import Path

import pytest

from interp_scratch import experiments as ex
from interp_scratch import report


def test_all_experiments_run_end_to_end_at_tiny_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ex, "RESULTS", tmp_path)
    monkeypatch.setattr(ex, "SEEDS", (0,))
    monkeypatch.setattr(ex, "INDUCTION_STEPS", 20)
    monkeypatch.setattr(ex, "TOPIC_STEPS", 20)
    monkeypatch.setattr(ex, "SAE_STEPS", 30)
    monkeypatch.setattr(ex, "N_TRAIN_SEQ", 60)
    monkeypatch.setattr(ex, "N_TEST_SEQ", 40)
    monkeypatch.setattr("interp_scratch.sae.L1_CANDIDATES", (1e-2, 1e-1))
    ex.run_handbuilt()
    ex.run_trained_induction()
    ex.run_topics()
    topics = json.loads((tmp_path / "topics.json").read_text())
    assert set(topics["seed0"]["recovery"]) == {*ex.METHODS, "supervised_probe"}
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    text = report.build_markdown()
    assert "Not yet run." not in text
