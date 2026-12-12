"""Hy4 scheduler admission, isolation and cancellation."""

from __future__ import annotations

from contextlib import ExitStack, nullcontext
from queue import Queue
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from ftmetal.core import SamplingParams
from ftmetal.engine.config import EngineConfig
from ftmetal.message.backend import AbortBackendMsg, BatchBackendMsg, ExitMsg, UserMsg
from ftmetal.message.tokenizer import DetokenizeMsg, ErrorReplyMsg
from ftmetal.scheduler import hy4


class TinyModel:
    text_args = SimpleNamespace(vocab_size=8)

    def make_cache(self):
        return []

    def __call__(self, ids, cache):
        cache.extend(ids.tolist()[0])
        return (mx.arange(8) == len(cache)).astype(mx.float32)[None, None, :]


def test_serial_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hy4, "load_model", lambda *args: nullcontext((TinyModel(), None)))
    config = EngineConfig(model_path="unused", max_seq_len_override=6, max_extend_tokens_override=2)
    config.__dict__["raw_config"] = {"text_config": {"max_position_embeddings": 8}}

    def request(uid, n):
        return UserMsg(
            uid=uid,
            input_ids=np.arange(n),
            reuse_len=0,
            sampling_params=SamplingParams(max_tokens=3),
        )

    incoming = Queue()
    incoming.put(
        BatchBackendMsg(
            data=[
                request(1, 3),
                request(2, 3),
                request(3, 6),
                request(4, 3),
                AbortBackendMsg(uid=4),
            ]
        )
    )
    replies = []

    class Sink:
        def put(self, batch):
            replies.extend(batch.data)
            if any(isinstance(msg, ErrorReplyMsg) and msg.uid == 3 for msg in batch.data):
                incoming.put(ExitMsg())

    with ExitStack() as stack:
        scheduler = hy4.Hy4Scheduler(config, {4}, stack)
        scheduler.run_forever(incoming, Sink())
        assert not scheduler.live_uids
    assert [
        (r.uid, r.next_token, r.finish_reason) for r in replies if isinstance(r, DetokenizeMsg)
    ] == [(1, 3, None), (1, 4, "stop"), (2, 3, None), (2, 4, "stop")]
    assert [r.uid for r in replies if isinstance(r, ErrorReplyMsg)] == [4, 3]
