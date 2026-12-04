"""Qwen3.8-Flash-Next (qwen4_exp) and Qwen4 MoE (qwen4_moe) family: the registry reads
parse_config, weight_rules, mlx_layout and the model class."""

from ftmetal.models.qwen4_exp.config import parse_config
from ftmetal.models.qwen4_exp.model import Qwen4ExpForCausalLM
from ftmetal.models.qwen4_exp.weight import mlx_layout, weight_rules

__all__ = ["Qwen4ExpForCausalLM", "mlx_layout", "parse_config", "weight_rules"]
