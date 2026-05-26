from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def _require_attr(obj: Any, path: str):
    current = obj
    for part in path.split("."):
        if not hasattr(current, part):
            raise ValueError(f"Missing required BERT-architecture attribute: {path}")
        current = getattr(current, part)
    return current


@dataclass(frozen=True)
class BertArchitectureAdapter:
    """
    Structural adapter for BERT-style encoder-only models.

    This adapter validates by module layout and accepts models whose
    `model_type` contains `bert`, as long as they expose the expected encoder
    architecture contract.
    """

    model: Any

    @classmethod
    def from_model(cls, model: Any) -> "BertArchitectureAdapter":
        config = _require_attr(model, "config")
        model_type = str(getattr(config, "model_type", "")).lower()
        if "bert" not in model_type:
            raise ValueError(f"Expected a BERT-family model_type, got {model_type!r}")

        _require_attr(model, "config.hidden_size")
        _require_attr(model, "config.num_hidden_layers")
        _require_attr(model, "config.num_attention_heads")
        _require_attr(model, "config.intermediate_size")
        _require_attr(model, "config.vocab_size")
        _require_attr(model, "config.max_position_embeddings")
        _require_attr(model, "config.type_vocab_size")
        _require_attr(model, "embeddings.word_embeddings")
        _require_attr(model, "encoder.layer")
        pooler = getattr(model, "pooler", None)
        if pooler is not None:
            _require_attr(model, "pooler.dense")
        layers = _require_attr(model, "encoder.layer")
        if len(layers) == 0:
            raise ValueError("BERT-architecture model must have at least one encoder layer.")
        layer0 = layers[0]
        _require_attr(layer0, "attention.self.query")
        _require_attr(layer0, "attention.self.key")
        _require_attr(layer0, "attention.self.value")
        _require_attr(layer0, "attention.output.dense")
        _require_attr(layer0, "attention.output.LayerNorm")
        _require_attr(layer0, "intermediate.dense")
        _require_attr(layer0, "output.dense")
        _require_attr(layer0, "output.LayerNorm")
        return cls(model=model)

    @property
    def config(self):
        return self.model.config

    @property
    def layers(self):
        return self.model.encoder.layer

    @property
    def hidden_size(self) -> int:
        return int(self.config.hidden_size)

    @property
    def num_hidden_layers(self) -> int:
        return int(self.config.num_hidden_layers)

    @property
    def num_attention_heads(self) -> int:
        return int(self.config.num_attention_heads)

    @property
    def num_key_value_heads(self) -> int:
        return self.num_attention_heads

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def intermediate_size(self) -> int:
        return int(self.config.intermediate_size)

    @property
    def vocab_size(self) -> int:
        return int(self.config.vocab_size)

    @property
    def model_type(self) -> str:
        return str(getattr(self.config, "model_type", "bert"))

    @property
    def max_position_embeddings(self) -> int:
        return int(self.config.max_position_embeddings)

    @property
    def type_vocab_size(self) -> int:
        return int(self.config.type_vocab_size)

    @property
    def rope_theta(self) -> float | None:
        return None

    def describe(self) -> dict[str, Any]:
        return {
            "model_type": self.model_type,
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "intermediate_size": self.intermediate_size,
            "vocab_size": self.vocab_size,
            "max_position_embeddings": self.max_position_embeddings,
            "type_vocab_size": self.type_vocab_size,
            "rope_theta": self.rope_theta,
            "has_pooler": getattr(self.model, "pooler", None) is not None,
            "has_token_type_embeddings": getattr(
                getattr(self.model, "embeddings", object()), "token_type_embeddings", None
            )
            is not None,
            "has_position_embeddings": getattr(
                getattr(self.model, "embeddings", object()), "position_embeddings", None
            )
            is not None,
            "norm_type": "layernorm",
            "ffn_activation": "gelu",
            "attention_type": "standard_mha",
        }


def is_bert_compatible_model(model: Any) -> bool:
    try:
        BertArchitectureAdapter.from_model(model)
        return True
    except Exception:
        return False


def build_bert_config(
    model: Any,
    *,
    expansion_size: int = 128,
    lam: float = 0.3,
    alpha_e: float = 1.0,
    alpha_h: float = 0.2,
    attention_profile: str = "rqk_hqk_block_taukv_taugroup",
    qk_scale_range: tuple[float, float] = (0.95, 1.05),
    beta: int = 8,
    gamma: float = 1e3,
    ffn_scale_range: tuple[float, float] = (0.9, 1.1),
    seed: int = 20260323,
    device: str = "cpu",
    dtype: str = "float32",
    adapted_layers: list[int] | None = None,
):
    from src.aloepri.config import AloePriConfig

    adapter = BertArchitectureAdapter.from_model(model)
    return AloePriConfig(
        hidden_size=adapter.hidden_size,
        num_hidden_layers=adapter.num_hidden_layers,
        num_attention_heads=adapter.num_attention_heads,
        num_key_value_heads=adapter.num_key_value_heads,
        head_dim=adapter.head_dim,
        rope_theta=adapter.rope_theta,
        expansion_size=expansion_size,
        lam=lam,
        alpha_e=alpha_e,
        alpha_h=alpha_h,
        attention_profile=attention_profile,
        qk_scale_range=qk_scale_range,
        beta=beta,
        gamma=gamma,
        ffn_scale_range=ffn_scale_range,
        seed=seed,
        device=device,
        dtype=dtype,
        adapted_layers=list(range(adapter.num_hidden_layers)) if adapted_layers is None else adapted_layers,
        architecture_family="bert_encoder",
        model_type=adapter.model_type,
    )
