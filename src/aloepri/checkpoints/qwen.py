from __future__ import annotations

from pathlib import Path

from src.aloepri._implementation.qwen.qwen_paper_checkpoint import export_stage_j_paper_consistent_candidate


def export_qwen_paper_checkpoint(
    export_dir: str | Path,
    *,
    source_dir: str | Path = "artifacts/stage_j_qwen_redesign",
    materialize: bool = False,
    norm_strategy: str = "kappa_fused",
) -> dict:
    return export_stage_j_paper_consistent_candidate(
        export_dir,
        source_dir=source_dir,
        materialize=materialize,
        norm_strategy=norm_strategy,
    )
