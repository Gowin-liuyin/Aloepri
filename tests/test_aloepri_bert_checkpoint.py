from __future__ import annotations

import importlib


def test_bert_checkpoint_api_is_exported() -> None:
    checkpoints = importlib.import_module("src.aloepri.checkpoints")
    aloepri = importlib.import_module("src.aloepri")

    assert hasattr(checkpoints, "export_bert_paper_checkpoint")
    assert hasattr(aloepri, "export_bert_paper_checkpoint")


def test_build_stage_j_bert_paper_consistent_target_metadata(tmp_path) -> None:
    module = importlib.import_module("src.aloepri.checkpoints.bert")
    payload = module.build_stage_j_bert_paper_consistent_target(tmp_path)

    assert payload["stage"] == "J"
    assert payload["model_line"] == "bert_base_uncased"
    assert payload["goal"] == "paper_consistent_standard_deployable_obfuscated_checkpoint"
    assert payload["standard_graph_required"] is True
    assert payload["standard_visible_keys_required"] is True
    assert payload["canonical_candidate_dir"] == str(tmp_path)
