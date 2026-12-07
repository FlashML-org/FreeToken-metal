"""Inkling 2 Mini (inkling2_loop): a looped MoE decoder without rotary embeddings."""

from ftmetal.models.inkling2.config import parse_config
from ftmetal.models.inkling2.layout import mlx_layout, quantization
from ftmetal.models.inkling2.model import Inkling2LoopForCausalLM
from ftmetal.models.inkling2.weight import weight_rules

__all__ = [
    "Inkling2LoopForCausalLM",
    "mlx_layout",
    "parse_config",
    "quantization",
    "weight_rules",
]
