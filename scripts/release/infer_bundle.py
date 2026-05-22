from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.aloepri.private_inference import generate_private_text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run private inference from a release bundle profile.")
    parser.add_argument("--bundle-dir", default="artifacts/qwen/release_bundle")
    parser.add_argument("--profile", default="default")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--dtype", default="float32")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    print(
        generate_private_text(
            bundle_dir=Path(args.bundle_dir),
            profile=args.profile,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            dtype=args.dtype,
        )
    )


if __name__ == "__main__":
    main()
