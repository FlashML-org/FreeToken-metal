"""Engine: the model, its pools and one forward step.

Port of FreeToken engine/engine.py. Divergences: CommandGraph replays instead of CUDA
graphs (engine/graph.py), no streams or TP; the page table is a host numpy array the
scheduler owns through the CacheManager; one pool and one attention backend per
attention type, created from the model's group specs, in the global Context (FreeToken
builds one KV family and special-cases the GDN state pool); the forward returns lazy
sampled tokens and the caller issues the step's async_eval; the encoder cache holds
mx.arrays in unified memory. MoE offload: the offload cache reads its experts from the
checkpoint (no host banks, so no --expert-load or CPU and hybrid strategies); auto keeps
the experts resident when they fit (resolve_moe_strategy); the strategy and the cache size
are settled before the model is built, and the size from the measured weights after it;
the cache's health is checked once per forward by the caller, after the forward's tokens
land (check_healthy), not right after its launch; its victim cache lies outside the memory
budget, in the host memory beyond Metal's working set.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from pathlib import Path
from typing import NamedTuple

import mlx.core as mx
import numpy as np

from ftmetal.attention import (
    METADATA_ONLY_TYPES,
    attention_backend_info,
    check_attention_backend,
    create_attention_backend,
)
from ftmetal.attention.base import AttnType, BaseAttnBackend
from ftmetal.command_graph import _C as graph_C
from ftmetal.context import Context, set_global_ctx
from ftmetal.core import Batch, Req, SamplingParams
from ftmetal.engine.cache_budget import (
    GIB,
    IN_FLIGHT_STEPS,
    OFFLOAD_IN_FLIGHT_STEPS,
    BudgetReport,
    activation_reserve_bytes,
    choose_moe_strategy,
    encoder_reserve_bytes,
    graph_reserve_bytes,
    kv_reserve_pages,
    memory_budget_bytes,
    plan_budget,
    resolve_moe_cache_size,
    solve_num_pages,
    victim_cache_bytes,
)
from ftmetal.engine.config import EngineConfig
from ftmetal.engine.graph import GraphRunner, determine_graph_bs
from ftmetal.engine.sample import BatchSamplingArgs, Sampler
from ftmetal.kvcache import create_pools, pool_arrays, pool_costs
from ftmetal.kvcache.base import PoolCost
from ftmetal.layers.moe import OffloadMoELayer
from ftmetal.layers.quantization.config import BankSpec
from ftmetal.layers.shared_expert_moe import offload_routers
from ftmetal.mm.config import ENCODER_SECTIONS
from ftmetal.mm.encoder_cache import EncoderCache
from ftmetal.mm.processor import MMProcessor, get_mm_processor
from ftmetal.models.blocks import (
    BaseLLMModel,
    FinishesLoading,
    ServesStepLookups,
    SupportsMultimodal,
)
from ftmetal.models.config import MoeStrategy
from ftmetal.models.loader import WeightRules, checkpoint_bytes, load_weights
from ftmetal.models.register import (
    MODEL_REGISTRY,
    create_model,
    get_model_spec,
    model_weight_rules,
    read_checkpoint,
)
from ftmetal.moe.elastic import DECODE_RESERVE_TOKENS, ElasticBanks, elastic_settings
from ftmetal.moe.offload_cache import STAGING_BYTES, OffloadMoeCache
from ftmetal.moe.pack import ExpertPack, StalePack, use_pack
from ftmetal.moe.pair_codes import coded_layout
from ftmetal.moe.slot_pools import (
    HOT_EXPERTS_FILE,
    SlotLayout,
    bank_layouts,
    find_expert_counts,
    plan_slot_layout,
    read_expert_counts,
)
from ftmetal.moe.source import ExpertSource

logger = logging.getLogger(__name__)

# Page-table rows are padded to this many tokens.
PAGE_TABLE_ALIGN = 128


def page_table_width(max_seq_len: int, page_size: int) -> int:
    """Columns of the page table (FreeToken's _page_table_width): allocate_paged writes whole
    trailing pages, so the row must reach align_ceil(max_seq_len, page_size), then pad."""
    tokens = -(-max_seq_len // page_size) * page_size
    return -(-tokens // PAGE_TABLE_ALIGN) * PAGE_TABLE_ALIGN


class ForwardOutput(NamedTuple):
    next_tokens: mx.array


def resolve_moe_strategy(
    config: EngineConfig,
    rules: WeightRules,
    state: dict[str, mx.array],
    *,
    budget: int,
    graphs: int,
    costs: dict[AttnType, PoolCost],
    encoder: int,
) -> MoeStrategy:
    """FreeToken's MoE strategy resolution: an explicit strategy stands; auto offloads when a
    cache size flag is given, else keeps the experts resident when the checkpoint's weights
    leave the paged pools the reserved context (choose_moe_strategy) or, when they leave them any
    pages, the model family has no offload cache; when they leave none, raises before any
    weight is read. state: the lazily mapped checkpoint the model loads from."""
    model_config = config.model_config
    has_cache_flag = (
        config.moe_cache_size_flag(model_config.num_moe_layers * model_config.num_experts) > 0
    )
    if not model_config.is_moe and config.moe_strategy == "offload":
        raise ValueError(f"--moe-strategy offload: {config.model_path} routes no experts")
    elif not model_config.is_moe:
        return "fused"
    elif config.moe_strategy == "fused":
        if has_cache_flag:
            logger.warning(
                "--moe-strategy fused keeps the experts resident: the MoE cache size flags are "
                "ignored (--moe-strategy offload serves the experts from a slot cache)"
            )
        return "fused"
    elif config.moe_strategy == "offload" or has_cache_flag:
        if not get_model_spec(config.architecture).has_offload:
            raise ValueError(
                f"{config.architecture} has no MoE offload: --moe-strategy offload and the MoE "
                "cache size flags do not apply (its experts stay resident)"
            )
        return "offload"
    else:
        weights = checkpoint_bytes(state, rules)
        resident = BudgetReport(
            budget=budget,
            weights=weights.non_expert + weights.experts,
            activations=activation_reserve_bytes(
                config.max_extend_tokens,
                model_config.num_qo_heads,
                IN_FLIGHT_STEPS,
                model_config.prefill_activation_bytes,
            ),
            graphs=graphs,
            costs=costs,
            encoder=encoder,
        )
        strategy = choose_moe_strategy(
            resident, kv_reserve_pages(config.reserved_context_tokens, config.page_size)
        )
        if strategy == "offload" and not get_model_spec(config.architecture).has_offload:
            # Refused here, before any weight is read, when they leave the paged pools nothing.
            plan_budget(budget, resident.weights, resident.activations, graphs, costs, encoder)
            logger.warning(
                f"{config.architecture} has no MoE offload: its experts stay resident, beside "
                "less KV than the reserved context"
            )
            strategy = "fused"
        logger.info(
            f"Auto-selected MoE strategy: {strategy} ({weights.experts / GIB:.2f} GiB of "
            f"experts beside {config.reserved_context_tokens} tokens of KV; "
            f"{resident.paged_bytes / GIB:.2f} GiB left for the KV pools if resident)"
        )
        return strategy


def offload_layers(model: BaseLLMModel) -> list[OffloadMoELayer]:
    """The model's offload MoE layers in MoE layer order."""
    layers = sorted(
        (module for module in model.modules() if isinstance(module, OffloadMoELayer)),
        key=lambda layer: layer.moe_layer_id,
    )
    assert [layer.moe_layer_id for layer in layers] == list(range(len(layers))), (
        "the MoE layer indices run from 0"
    )
    return layers


class Engine:
    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self.dtype = config.dtype
        # Fail on an attention type or page size the backend's kernels reject before any pool
        # is allocated.
        paged_types = frozenset(
            spec.attn_type
            for spec in config.model_config.kv_cache_group_specs()
            if spec.attn_type not in METADATA_ONLY_TYPES
        )
        check_attention_backend(config.attention_backend, config.page_size, paged_types)

        # The image processor of a served vision tower: the warm-up's dummy image and the
        # largest image the encoder's reserve covers.
        self.mm_processor: MMProcessor | None = None
        self.encoder_cache: EncoderCache | None = None
        encoder_reserve = 0
        vision_config = config.model_config.vision_config
        if vision_config is not None:
            self.mm_processor = get_mm_processor(config.model_path, config.mm)
            assert self.mm_processor is not None, "a built vision tower has a processor"
            self.encoder_cache = EncoderCache()
            feature = self.mm_processor.dummy_items()[0].feature
            assert feature is not None
            vision_encoder = next(
                encoder
                for encoder in MODEL_REGISTRY[config.architecture].encoders
                if encoder.kind == "vision"
            )
            encoder_reserve = encoder_reserve_bytes(
                vision_encoder,
                vision_config,
                config.dtype,
                self.mm_processor.max_patches,
                feature[0].nbytes,
            )
        elif any(config.raw_config.get(key) is not None for key in ENCODER_SECTIONS):
            configured = [
                encoder
                for encoder in MODEL_REGISTRY[config.architecture].encoders
                if config.raw_config.get(encoder.config_key) is not None
            ]
            unloaded = [
                encoder for encoder in configured if encoder.kind not in config.mm.disabled_encoders
            ]
            if not configured:
                logger.info("Multimodal disabled: no encoder registered for this architecture")
            elif not unloaded:
                reason = "--text-model-only" if config.mm.text_model_only else "--mm-disable"
                logger.info(f"Multimodal disabled: {reason}")
            else:
                for encoder in unloaded:
                    prefixes = ", ".join(encoder.weight_prefixes)
                    logger.warning(
                        f"Multimodal disabled: config.json has {encoder.config_key} but the "
                        f"checkpoint has no {encoder.kind} encoder weights under {prefixes}; "
                        f"serving text only"
                    )

        can_capture = attention_backend_info(config.attention_backend).can_capture
        if config.command_graph and not can_capture:
            logger.warning(
                f"CommandGraph needs a capturable attention backend, not "
                f"{config.attention_backend!r}: decode runs eagerly"
            )
        use_graphs = config.command_graph and can_capture
        graph_bs_list = determine_graph_bs(config.max_running_req) if use_graphs else []
        graph_reserve = (
            graph_reserve_bytes(max(graph_bs_list), config.model_config) if graph_bs_list else 0
        )

        working_set = mx.device_info()["max_recommended_working_set_size"]
        assert isinstance(working_set, int)
        budget = memory_budget_bytes(working_set, config.memory_ratio)
        specs = config.model_config.kv_cache_group_specs()
        costs = pool_costs(specs, config)
        rules = model_weight_rules(config.architecture, config.model_config)
        checkpoint = read_checkpoint(config.architecture, config.model_path)
        moe_strategy = resolve_moe_strategy(
            config,
            rules,
            checkpoint.state,
            budget=budget,
            graphs=graph_reserve,
            costs=costs,
            encoder=encoder_reserve,
        )
        is_offload = moe_strategy == "offload"
        # The offload cache's layers share one set of banks.
        is_expert_gate_up_apart = is_offload and any(
            rules.is_expert(module) for module in rules.unfused
        )
        model_config = dataclasses.replace(
            config.model_config,
            moe_strategy=moe_strategy,
            is_expert_gate_up_apart=is_expert_gate_up_apart,
        )
        self.model_config = model_config
        # Prefill overlap reads layer L + 1 into one prefill buffer while layer L reads the other.
        prefill_overlap = (
            is_offload and config.moe_prefill_overlap and model_config.num_moe_layers >= 2
        )
        in_flight_steps = OFFLOAD_IN_FLIGHT_STEPS if prefill_overlap else IN_FLIGHT_STEPS
        activations = activation_reserve_bytes(
            config.max_extend_tokens,
            model_config.num_qo_heads,
            in_flight_steps,
            model_config.prefill_activation_bytes,
        )

        # Delta, not the total: an earlier engine's pools may still be alive in the process.
        resident_before = mx.get_active_memory()
        self.model = create_model(config.architecture, model_config, config.dtype)
        # A step-lookup model's graphs stop at one step's lookup rows; the strategy above
        # was resolved with the whole ladder's reserve, an upper bound.
        self.lookup_model = self.model if isinstance(self.model, ServesStepLookups) else None
        if self.lookup_model is not None:
            limit = self.lookup_model.max_lookup_rows
            graph_bs_list = [bs for bs in graph_bs_list if bs <= limit]
            graph_reserve = (
                graph_reserve_bytes(max(graph_bs_list), config.model_config) if graph_bs_list else 0
            )
        moe_layers: list[OffloadMoELayer] = []
        layouts: list[dict[str, BankSpec]] = []
        expert_source: ExpertSource | None = None
        expert_pack: ExpertPack | None = None
        # The expert pack the offload cache reads, if any.
        self.expert_pack: ExpertPack | None = None
        if is_offload:
            moe_layers = offload_layers(self.model)
            layouts, resident_arrays = bank_layouts(
                [layer.quant_method.layout() for layer in moe_layers]
            )
            for layer_id, layout in enumerate(layouts):
                if list(layout) != list(layouts[0]):
                    raise ValueError(
                        f"MoE offload holds every layer's experts in one set of banks, but MoE "
                        f"layer {layer_id} stores {sorted(layout)} and layer 0 "
                        f"{sorted(layouts[0])} (--moe-strategy fused keeps them resident)"
                    )
            if is_expert_gate_up_apart:
                # Every offload layer holds gate and up apart, its resident arrays too.
                apart = {
                    f"{name}.gate_up_proj"
                    for name, module in self.model.named_modules()
                    if isinstance(module, OffloadMoELayer)
                }
                rules = dataclasses.replace(rules, unfused=rules.unfused | apart)
            # Before the weights load, which empties the state.
            expert_source = ExpertSource(
                config.model_path,
                rules,
                checkpoint.state,
                checkpoint.expert_bytes,
                resident_arrays,
            )
            try:
                expert_pack = (
                    use_pack(config.model_path, expert_source) if config.moe_pack else None
                )
            except StalePack as error:
                logger.warning(f"MoE offload: {error}; reading the experts from the checkpoint")
                expert_pack = None
            self.expert_pack = expert_pack
            code_bits = None if expert_pack is None else expert_pack.code_bits
            layouts = (
                layouts
                if code_bits is None
                else [coded_layout(layout, code_bits) for layout in layouts]
            )
            if expert_pack is not None:
                codes = "" if code_bits is None else f", {code_bits}-bit pair codes"
                logger.info(f"MoE offload: reading the experts from {expert_pack.path}{codes}")
        load_weights(self.model, checkpoint.state, rules, skip_experts=is_offload)
        # Host memory is the GPU's too on unified memory: a host row cache counts as weights.
        host_bytes = 0
        if isinstance(self.model, FinishesLoading):
            host_bytes = self.model.finish_loading(config.model_path)
        logger.info(f"loaded weights from {config.model_path}")
        # Under offload the experts are the cache's, not weights.
        self.weights_bytes = mx.get_active_memory() - resident_before + host_bytes
        logger.info(f"weights resident: {self.weights_bytes / 2**30:.2f} GiB")

        expert_counts: np.ndarray | None = None
        slot_layout: SlotLayout | None = None
        elastic: ElasticBanks | None = None
        decode_activations = 0
        cache_size = 0
        experts_bytes = 0
        victim_bytes = 0
        if is_offload:
            if config.moe_pool_slots == "profile":
                if config.moe_pool_profile is not None:
                    table_path = Path(config.moe_pool_profile)
                else:
                    table_path = find_expert_counts(
                        config.model_path,
                        model_config.model_type,
                        len(moe_layers),
                        model_config.num_experts,
                        model_config.hidden_size,
                    )
                if table_path is None:
                    raise ValueError(
                        f"--moe-pool-slots profile: no hot-expert table for this model (no "
                        f"{HOT_EXPERTS_FILE} in its directory, none shipped); pass "
                        f"profile:<path> or equal"
                    )
                expert_counts = read_expert_counts(
                    table_path, len(moe_layers), model_config.num_experts
                )
                logger.info(f"MoE offload: pool slots from the hot-expert table {table_path}")
            total_experts = len(moe_layers) * model_config.num_experts

            def plan_slots(cache_size: int) -> SlotLayout:
                return plan_slot_layout(
                    cache_size,
                    layouts,
                    model_config.num_experts,
                    model_config.num_experts_per_tok,
                    grouping=config.moe_pool,
                    counts=expert_counts,
                    prefill_overlap=prefill_overlap,
                    buffer_placement=config.moe_prefill_buffer,
                    layer_order=model_config.moe_layer_order,
                )

            cache_size = resolve_moe_cache_size(
                config.moe_cache_size_flag(total_experts),
                report=BudgetReport(
                    budget=budget,
                    weights=self.weights_bytes,
                    activations=activations,
                    graphs=graph_reserve,
                    costs=costs,
                    encoder=encoder_reserve,
                ),
                reserve_pages=kv_reserve_pages(config.reserved_context_tokens, config.page_size),
                bank_bytes=lambda num_slots: sum(plan_slots(num_slots).bank_bytes.values()),
                staging_bytes=STAGING_BYTES,
                num_layers=len(moe_layers),
                num_experts=model_config.num_experts,
                top_k=model_config.num_experts_per_tok,
                total_experts=total_experts,
                prefill_overlap=prefill_overlap,
                buffer_placement=config.moe_prefill_buffer,
                layer_order=model_config.moe_layer_order,
            )
            slot_layout = plan_slots(cache_size)
            settings = elastic_settings()
            if settings is not None:
                # The slots the planner fits beside a DECODE_RESERVE_TOKENS chunk's activations:
                # what decode may take back from a wider chunk's.
                decode_activations = activation_reserve_bytes(
                    min(DECODE_RESERVE_TOKENS, config.max_extend_tokens),
                    model_config.num_qo_heads,
                    in_flight_steps,
                    model_config.prefill_activation_bytes,
                )
                most = resolve_moe_cache_size(
                    0,
                    report=BudgetReport(
                        budget=budget,
                        weights=self.weights_bytes,
                        activations=decode_activations,
                        graphs=graph_reserve,
                        costs=costs,
                        encoder=encoder_reserve,
                    ),
                    reserve_pages=kv_reserve_pages(
                        config.reserved_context_tokens, config.page_size
                    ),
                    bank_bytes=lambda num_slots: sum(plan_slots(num_slots).bank_bytes.values()),
                    staging_bytes=STAGING_BYTES,
                    num_layers=len(moe_layers),
                    num_experts=model_config.num_experts,
                    top_k=model_config.num_experts_per_tok,
                    total_experts=total_experts,
                    prefill_overlap=prefill_overlap,
                    buffer_placement=config.moe_prefill_buffer,
                    layer_order=model_config.moe_layer_order,
                )
                decode_slots = most if settings.slots is None else settings.slots
                if decode_slots > most:
                    raise ValueError(
                        f"FTMETAL_DECODE_SLOTS={decode_slots} exceeds the {most} slots the "
                        f"budget holds beside a {DECODE_RESERVE_TOKENS}-token chunk"
                    )
                if not prefill_overlap or config.moe_victim_cache_gib != 0:
                    raise ValueError(
                        "FTMETAL_DECODE_SLOTS needs prefill overlap and no victim cache"
                    )
                if settings.split and not config.moe_split_lookup:
                    raise ValueError(
                        "FTMETAL_DECODE_SPLIT needs the split-lookup decode kernels "
                        "(FTMETAL_MOE_SPLIT_LOOKUP=1)"
                    )
                if decode_slots <= cache_size:
                    logger.info(
                        f"MoE offload: FTMETAL_DECODE_SLOTS={decode_slots} is not above the "
                        f"{cache_size} prefill slots; one pool"
                    )
                else:
                    elastic = ElasticBanks(slot_layout, plan_slots(decode_slots), settings)
                    extra = sum(elastic.decode.bank_bytes.values()) - sum(
                        slot_layout.bank_bytes.values()
                    )
                    logger.info(
                        f"MoE offload: elastic pool, {cache_size} slots in prefill, "
                        f"{decode_slots} in decode (budget max {most}, +{extra / GIB:.2f} GiB "
                        f"after prefill), warm fill {'on' if settings.warm else 'off'}, grow after "
                        f"{settings.grow_after} decode tokens"
                        + (", split banks" if settings.split else "")
                    )
            experts_bytes = sum(slot_layout.bank_bytes.values()) + STAGING_BYTES
            overlap_note = (
                f"prefills of {config.moe_prefill_overlap_min_tokens} tokens or more read "
                f"each layer ahead"
                if prefill_overlap
                else "no prefill overlap"
            )
            logger.info(
                f"MoE offload: {cache_size} expert slots of {total_experts} "
                f"({cache_size / total_experts:.2f}), {config.moe_cache_policy}; {overlap_note}"
            )
            memory_size = mx.device_info()["memory_size"]
            assert isinstance(memory_size, int)
            victim_bytes = victim_cache_bytes(config.moe_victim_cache_gib, memory_size, working_set)
        elif config.moe_victim_cache_gib != 0:
            logger.info("--moe-victim-cache-gib is ignored: the routed experts are not offloaded")
        report = plan_budget(
            budget,
            self.weights_bytes,
            activations,
            graph_reserve,
            costs,
            encoder_reserve,
            experts_bytes,
        )
        for line in report.lines():
            logger.info(line)
        self.num_pages = solve_num_pages(
            report,
            config.page_size,
            config.num_page_override,
            num_token_override=config.num_token_override,
            context_tokens=config.reserved_context_tokens,
            is_context_requested=(
                config.num_token_override is not None or config.max_seq_len_override is not None
            ),
        )
        if elastic is not None:
            # Decode holds the KV pages beside its slots once the wide chunk's activations go.
            decode_report = dataclasses.replace(
                report,
                activations=decode_activations,
                experts=sum(elastic.decode.bank_bytes.values()) + STAGING_BYTES,
            )
            if not decode_report.holds_pages(self.num_pages):
                raise ValueError(
                    f"FTMETAL_DECODE_SLOTS={elastic.decode.num_slots} and {self.num_pages} KV "
                    f"pages exceed the memory budget; set --num-token or fewer decode slots"
                )
        self.pools = create_pools(specs, config, self.num_pages)

        num_tokens = self.num_pages * config.page_size
        self.max_seq_len = min(config.max_seq_len, num_tokens)
        self.aligned_max_seq_len = page_table_width(self.max_seq_len, config.page_size)
        # + 1: the dummy request's row, every entry on the dummy page.
        self.page_table = np.zeros(
            (config.max_running_req + 1, self.aligned_max_seq_len), dtype=np.int32
        )
        self.dummy_req = Req(
            input_ids=np.zeros(1, dtype=np.int32),
            table_idx=config.max_running_req,
            cached_len=0,
            output_len=1,
            uid=-1,
            sampling_params=SamplingParams(),
        )
        self.page_table[self.dummy_req.table_idx] = num_tokens

        self.attn_backends: dict[AttnType, BaseAttnBackend] = {
            spec.attn_type: create_attention_backend(
                config.attention_backend,
                model_config,
                spec,
                self.pools[spec.attn_type],
                self.page_table,
                config.page_size,
            )
            for spec in specs
        }
        self.sampler = Sampler(model_config.vocab_size)
        self.moe_offload_cache: OffloadMoeCache | None = None
        if expert_source is not None and slot_layout is not None:
            started = time.perf_counter()
            self.moe_offload_cache = OffloadMoeCache(
                slot_layout=slot_layout,
                source=expert_source,
                prefill_overlap=prefill_overlap,
                prefill_overlap_min_tokens=config.moe_prefill_overlap_min_tokens,
                expert_counts=expert_counts,
                victim_cache_bytes=victim_bytes,
                pairs=None if expert_pack is None else expert_pack.pairs,
                split_lookup=config.moe_split_lookup,
                victim_memory=config.moe_victim_memory,
                cache_policy=config.moe_cache_policy,
                ssd_keepalive_us=config.moe_ssd_keepalive_us,
                elastic=elastic,
            )
            self.moe_offload_cache.set_routers(offload_routers(self.model))
            pool_slots = [pool.num_slots for pool in slot_layout.pools]
            logger.info(
                f"MoE offload: {config.moe_pool} pools x{len(pool_slots)} of {min(pool_slots)}-"
                f"{max(pool_slots)} slots ({config.moe_pool_slots}), prefill buffers of "
                f"{slot_layout.buffer_size} ({config.moe_prefill_buffer}), decode rows <= "
                f"{slot_layout.max_decode_rows}, looked-up prefill tokens <= "
                f"{slot_layout.max_lookup_tokens}"
            )
            if victim_bytes > 0:
                stats = self.moe_offload_cache.stats()
                locked = (
                    f", {stats.victim_locked_bytes / GIB:.2f} GiB of it wired"
                    if config.moe_victim_memory == "reserved"
                    else ""
                )
                logger.info(
                    f"MoE offload: victim cache {stats.victim_bytes / GIB:.2f} GiB "
                    f"({stats.victim_entries} entries, {config.moe_victim_memory}{locked}), "
                    f"outside the budget"
                )
            self.moe_offload_cache.fill_initial()
            self.moe_offload_cache.probe()
            logger.info(
                f"MoE offload cache filled in {time.perf_counter() - started:.1f} s; the "
                f"coordinator answers"
            )
        self.ctx = Context(
            page_size=config.page_size,
            pools=self.pools,
            attn_backends=self.attn_backends,
            moe_offload_cache=self.moe_offload_cache,
        )
        set_global_ctx(self.ctx)
        mx.set_wired_limit(budget)
        logger.info(f"memory after init: {mx.get_active_memory() / GIB:.2f} GiB")

        # Padded decode rows run on the dummy page and the GDN padding slot.
        linear_state_pool = self.ctx.linear_state_pool
        if linear_state_pool is not None:
            self.dummy_req.linear_slot_idx = linear_state_pool.padding_slot
        self.graph_runner = GraphRunner(
            self.model,
            self.attn_backends,
            self.pools,
            self.dummy_req,
            graph_bs_list,
            self.aligned_max_seq_len,
            graph_reserve,
            model_config.is_mrope,
            self.moe_offload_cache,
        )
        logger.info(
            f"memory after graphs: {mx.get_active_memory() / GIB:.2f} GiB, "
            f"peak {mx.get_peak_memory() / GIB:.2f} GiB"
        )
        if self.mm_processor is not None:
            self.warmup_encoder(self.mm_processor)
        # The graphs were captured on the banks' decode mapping; each pool change rebinds them.
        self.graph_bank_buffers: list[int] = []
        if elastic is not None:
            cache = self.moe_offload_cache
            assert cache is not None
            self.graph_bank_buffers = [graph_C.buffer_address(bank) for bank in cache.bound_banks()]
            self.set_expert_phase(decode=False)

    def set_expert_phase(self, decode: bool) -> None:
        """Elastic offload cache: its decode slots before a decode batch, its prefill slots
        before a prefill batch."""
        cache = self.moe_offload_cache
        if cache is None or cache.elastic is None or cache.is_decode_pool == decode:
            return
        started = time.perf_counter()
        # Nothing may still read the old mapping, nor a prefill buffer a shrink drops.
        mx.synchronize()
        if decode:
            mx.clear_cache()
        synced = time.perf_counter()
        freed, advised, created, attached = cache.set_decode_pool(decode)
        mapped = time.perf_counter()
        # A decode replays its graphs on either mapping: its lookups only take slots below the
        # pool's end, which the prefill mapping holds.
        banks = cache.bound_banks()
        moved = 0
        for graph in self.graph_runner.graphs.values():
            moved += graph_C.rebind_external(graph, self.graph_bank_buffers, banks)
        if self.graph_runner.graphs and moved == 0:
            raise RuntimeError("elastic pool: the decode graphs bind no expert bank")
        self.graph_bank_buffers = [graph_C.buffer_address(bank) for bank in banks]
        rebound = time.perf_counter()
        warm = cache.start_warm_fill() if decode else 0
        elapsed = time.perf_counter() - started
        logger.info(
            f"MoE offload: elastic pool -> {cache.cache_size} slots in {elapsed * 1e3:.1f} ms "
            f"(sync {(synced - started) * 1e3:.1f}, map {(mapped - synced) * 1e3:.1f}, rebind "
            f"{(rebound - mapped) * 1e3:.1f} ms; map: free {freed * 1e3:.1f}, advise "
            f"{advised * 1e3:.1f}, create {created * 1e3:.1f}, attach {attached * 1e3:.1f} ms; "
            f"{moved} graph bindings moved, {warm} experts to warm"
            f"{' by the refill' if cache.warm_tail else ''})"
        )

    def warmup_encoder(self, mm_processor: MMProcessor) -> None:
        """Encode the processor's dummy items once, so the first image pays no kernel
        compilation."""
        assert isinstance(self.model, SupportsMultimodal)
        mx.eval(*[self.model.encode(item) for item in mm_processor.dummy_items()])

    def prepare_metadata(self, batch: Batch) -> None:
        for backend in self.attn_backends.values():
            backend.prepare_metadata(batch)
        if self.moe_offload_cache is not None:
            self.moe_offload_cache.prepare(batch)

    def run_mm_encoder(self, batch: Batch) -> None:
        """Encode the chunk's cache-miss images and gather its embedding rows into
        batch.mm_embeds, right before the LM forward."""
        cache = self.encoder_cache
        assert cache is not None and isinstance(self.model, SupportsMultimodal)
        # A job whose rows are not gathered this chunk would be encoded and freed unread.
        planned = {row.item_hash for row in batch.mm_gather_plan}
        orphans = [item.hash for item in batch.mm_encoder_jobs if item.hash not in planned]
        assert not orphans, f"encoder jobs without gather rows: {orphans}"
        for item in batch.mm_encoder_jobs:
            if not cache.has(item.hash):
                cache.put(item.hash, self.model.encode(item))
            # Cached now: the feature buffer is read no more.
            item.feature = None
        parts: list[mx.array] = []
        for row in batch.mm_gather_plan:
            parts.append(cache.get_slice(row.item_hash, row.row_lo, row.row_hi))
            cache.consume(row.item_hash, row.uid, row.row_hi - row.row_lo)
        batch.mm_embeds = mx.concatenate([part.astype(self.dtype) for part in parts])

    def forward_batch(self, batch: Batch, args: BatchSamplingArgs) -> ForwardOutput:
        if batch.mm_gather_plan:
            self.run_mm_encoder(batch)
        cache = self.moe_offload_cache
        if cache is not None and cache.mode != "overlap":
            cache.arm()
        if batch.is_decode and self.lookup_model is not None:
            self.lookup_model.arm_lookups()
        if self.graph_runner.can_replay(batch):
            logits = self.graph_runner.replay(batch)
        else:
            logits = self.model.forward(batch)[: batch.size]
        for req in batch.reqs:
            req.complete_one()
        return ForwardOutput(self.sampler.sample(logits, args))

    def check_healthy(self) -> None:
        """Raise the offload cache's or the model's lookup service's first failure (FreeToken
        raise_if_unhealthy): a forward whose lookups failed computed with stand-in experts or
        rows, so its tokens must not be used."""
        if self.moe_offload_cache is not None:
            self.moe_offload_cache.check_healthy()
        if self.lookup_model is not None:
            self.lookup_model.check_lookups()

    def pool_arrays(self) -> list[mx.array]:
        """The arrays a step updates in place: the pools and the offload cache's tables."""
        tables = [] if self.moe_offload_cache is None else self.moe_offload_cache.table_arrays()
        return [*pool_arrays(self.pools), *tables]


__all__ = [
    "PAGE_TABLE_ALIGN",
    "Engine",
    "ForwardOutput",
    "offload_layers",
    "page_table_width",
    "resolve_moe_strategy",
]
