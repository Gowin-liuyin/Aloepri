from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from src.aloepri._implementation.export.checkpoint_io import load_stage_i_hf_bundle
from src.llama_local_dev import tokenize_llama_prompt
from src.transforms import map_input_ids, restore_logits


def load_release_profile(bundle_dir: str | Path, profile: str, *, dtype: str = "float32") -> dict[str, Any]:
    bundle_dir = Path(bundle_dir)
    catalog = json.loads((bundle_dir / "catalog.json").read_text(encoding="utf-8"))
    profile_map = {item["name"]: item for item in catalog["profiles"]}
    if profile not in profile_map:
        raise ValueError(f"Unknown release profile: {profile}")

    selected = profile_map[profile]
    return load_stage_i_hf_bundle(
        bundle_dir / selected["server_dir"],
        client_secret_path=bundle_dir / selected["client_secret"],
        device="cpu",
        dtype=dtype,
    )


@torch.inference_mode()
def generate_private_text(
    *,
    bundle_dir: str | Path,
    profile: str,
    prompt: str,
    max_new_tokens: int,
    dtype: str = "float32",
) -> str:
    bundle = load_release_profile(bundle_dir, profile, dtype=dtype)
    tokenizer = bundle["tokenizer"]
    model = bundle["model"]
    perm_vocab = bundle["perm_vocab"]

    encoded = tokenize_llama_prompt(tokenizer, prompt, device="cpu")
    current_ids = encoded["input_ids"].clone()
    generated_ids: list[int] = []

    for _ in range(max_new_tokens):
        mapped_ids = map_input_ids(current_ids, perm_vocab)
        logits_perm = model(input_ids=mapped_ids, attention_mask=torch.ones_like(mapped_ids)).logits.detach().cpu().to(torch.float32)
        restored_logits = restore_logits(logits_perm[0, -1], perm_vocab)
        next_token = int(torch.argmax(restored_logits).item())
        generated_ids.append(next_token)
        current_ids = torch.cat([current_ids, torch.tensor([[next_token]], dtype=current_ids.dtype)], dim=1)

    return tokenizer.decode(torch.tensor(generated_ids), skip_special_tokens=True)

