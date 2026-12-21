# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy SimpleCPUOffload must stop copying once the engine is idle."""

from collections import deque

import pytest

from tests.v1.kv_connector.unit.utils import create_scheduler
from tests.v1.simple_kv_offload.test_scheduler import (
    _make_kv_cache_config,
    _make_vllm_config,
    make_request,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadWorkerMetadata


@pytest.mark.parametrize("num_cpu_blocks", [17, 65], ids=["cpu<gpu", "cpu>gpu"])
def test_lazy_offload_settles_when_idle(num_cpu_blocks, latency=2):
    config = _make_vllm_config()
    config.kv_transfer_config.kv_connector_extra_config = {
        "num_cpu_blocks": num_cpu_blocks,
        "lazy_offload": True,
    }
    scheduler = create_scheduler(config, 33, _make_kv_cache_config(33))

    in_flight = deque()

    def step() -> int:
        """Run one step; its copies are reported `latency` steps later."""
        output = scheduler.schedule()
        meta = output.kv_connector_metadata
        req_ids = list(output.num_scheduled_tokens)
        in_flight.append(meta.store_event if meta.store_gpu_blocks else None)
        event = in_flight.popleft() if len(in_flight) > latency else None
        done = {} if event is None else {event: 1}
        kv_output = KVConnectorOutput(
            kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata(done)
        )
        model_output = ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[[0]] * len(req_ids),
            kv_connector_output=kv_output,
        )
        scheduler.update_from_output(output, model_output)
        return len(meta.store_gpu_blocks)

    # Fill the 32 usable GPU blocks with cached prefixes, then go idle.
    for _ in range(8):
        scheduler.add_request(make_request(num_blocks=4, extra_tokens=0))
        while scheduler.requests:
            step()

    copied = [step() for _ in range(200)]
    assert not any(copied[-10:])  # nothing left to copy
    assert not scheduler.has_requests()  # so the engine may sleep
