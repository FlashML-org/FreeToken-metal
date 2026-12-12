"""Serial Hy4 text scheduling with request-local latent, index and Engram state."""

from __future__ import annotations

import time
from collections.abc import Iterator
from queue import Queue

import mlx.core as mx

from ftmetal.core import Batch, Req
from ftmetal.engine.config import EngineConfig
from ftmetal.engine.sample import Sampler
from ftmetal.message.backend import (
    AbortBackendMsg,
    BaseBackendMsg,
    BatchBackendMsg,
    ExitMsg,
    FlushCacheBackendMsg,
    UserMsg,
)
from ftmetal.message.tokenizer import (
    BaseTokenizerMsg,
    BatchTokenizerMsg,
    DetokenizeMsg,
    ErrorReplyMsg,
    FlushCacheResultMsg,
    PromptAdmittedMsg,
)
from ftmetal.models.hy_v4_flash.runtime import load_model


class Hy4Scheduler:
    pending_flush = None

    def __init__(self, config: EngineConfig, eos_token_ids: set[int], stack):
        if (
            config.max_running_req != 1
            or config.moe_strategy not in ("auto", "offload")
            or config.moe_cache_rate is not None
        ):
            raise ValueError("Hy4 needs one running request and expert offload with a slot count")
        self.max_seq_len = config.max_seq_len_override or 4096
        if not 1 <= self.max_seq_len <= config.raw_config["text_config"]["max_position_embeddings"]:
            raise ValueError("Hy4 context length outside the checkpoint range")
        self.chunk = min(config.max_extend_tokens_override or 16, 16)
        self.eos = eos_token_ids
        self.live_uids = set()
        previous = mx.set_cache_limit(256 << 20)
        stack.callback(mx.set_cache_limit, previous)
        self.model, self.moe_offload_cache = stack.enter_context(
            load_model(config.model_path, config.moe_cache_size, config.moe_cache_policy)
        )
        self.sampler = Sampler(self.model.text_args.vocab_size)

    def generate(self, msg: UserMsg, queued: float) -> Iterator[BaseTokenizerMsg | None]:
        n = len(msg.input_ids)
        params = msg.sampling_params
        limit = min(params.max_tokens, self.max_seq_len - n)
        if n == 0 or limit <= 0:
            yield ErrorReplyMsg(
                uid=msg.uid,
                error="Invalid prompt or context length",
                code="context_length_exceeded",
            )
            return
        if (
            msg.mm_items
            or msg.input_ids.min() < 0
            or msg.input_ids.max() >= self.model.text_args.vocab_size
        ):
            yield ErrorReplyMsg(uid=msg.uid, error="Hy4 requires valid text token IDs")
            return
        req = Req(
            input_ids=msg.input_ids,
            table_idx=0,
            cached_len=0,
            output_len=limit,
            uid=msg.uid,
            sampling_params=params,
        )
        req.stats.enqueued_at = queued
        req.stats.first_chunk_at = time.perf_counter()
        req.stats.prompt_n = n
        yield PromptAdmittedMsg(uid=msg.uid, prompt_tokens=n)
        sampling = self.sampler.prepare(Batch(reqs=[req], phase="prefill"))
        cache = self.model.make_cache()
        for start in range(0, n, self.chunk):
            logits = self.model(
                mx.array(msg.input_ids[None, start : start + self.chunk]), cache=cache
            )
            if start + self.chunk < n:
                mx.eval(logits)
                yield None
        for count in range(1, limit + 1):
            token = self.sampler.sample(logits[:, -1, :], sampling).item()
            req.stats.stamp_token(time.perf_counter())
            stop = token in self.eos and not params.ignore_eos
            done = stop or count == limit
            yield DetokenizeMsg(
                uid=msg.uid,
                next_token=token,
                finished=done,
                finish_reason="stop" if stop else "length" if done else None,
                timings=req.stats.finish(count)
                if done or params.timings_per_token or params.stop_strs
                else None,
            )
            if done:
                return
            logits = self.model(mx.array([[token]]), cache=cache)

    def run_forever(
        self, recv_backend: Queue[BaseBackendMsg], send_tokenizer: Queue[BaseTokenizerMsg | None]
    ) -> None:
        requests = {}
        while True:
            incoming = [] if requests else [recv_backend.get()]
            while not recv_backend.empty():
                incoming.append(recv_backend.get_nowait())
            replies = []
            for envelope in incoming:
                for msg in envelope.data if isinstance(envelope, BatchBackendMsg) else [envelope]:
                    if isinstance(msg, ExitMsg):
                        return
                    if isinstance(msg, UserMsg):
                        self.live_uids.add(msg.uid)
                        requests[msg.uid] = self.generate(msg, time.perf_counter())
                    elif isinstance(msg, AbortBackendMsg):
                        requests.pop(msg.uid, None)
                        self.live_uids.discard(msg.uid)
                        replies.append(ErrorReplyMsg(uid=msg.uid, error="request aborted"))
                    elif isinstance(msg, FlushCacheBackendMsg):
                        replies.append(FlushCacheResultMsg(request_id=msg.request_id, status="ok"))
            if requests:
                uid = next(iter(requests))
                event = next(requests[uid])
                if event is not None:
                    replies.append(event)
                if (
                    isinstance(event, ErrorReplyMsg)
                    or isinstance(event, DetokenizeMsg)
                    and event.finished
                ):
                    del requests[uid]
                    self.live_uids.remove(uid)
            if replies:
                send_tokenizer.put(BatchTokenizerMsg(data=replies))
