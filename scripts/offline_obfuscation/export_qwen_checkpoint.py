from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.aloepri.checkpoints import export_qwen_paper_checkpoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export a paper-consistent Qwen checkpoint.")
    parser.add_argument("--export-dir", default="artifacts/qwen/paper_consistent_checkpoint")
    parser.add_argument("--source-dir", default="artifacts/stage_j_qwen_redesign")
    parser.add_argument("--materialize", action="store_true")
    parser.add_argument("--norm-strategy", default="kappa_fused", choices=["kappa_fused", "metric_diag_sqrt"])
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = export_qwen_paper_checkpoint(
        args.export_dir,
        source_dir=args.source_dir,
        materialize=args.materialize,
        norm_strategy=args.norm_strategy,
    )
    print(f"Exported Qwen paper-consistent checkpoint to {Path(args.export_dir)}")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
