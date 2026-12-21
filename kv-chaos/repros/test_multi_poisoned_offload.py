# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""R14 computes from token 3, but position 0 (group 0, block 2) holds failed KV

Found by kv-chaos (seed 0x16); CPU only, no model weights.
"""

from collections import deque

from tests.v1.kv_connector.unit.utils import (
    MockKVConnector,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_config,
)
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import SupportsHMA
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiKVConnectorWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingWorkerMetadata,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request


class ScriptedConnector(MockKVConnector, SupportsHMA):
    """Replays one connector's lookup answers and asynchronous sends."""

    lookups = {"r4": [(4, False)], "r14": [(0, False)]}
    sends = set()

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return self.lookups[request.request_id].pop(0)

    def request_finished_all_groups(self, request, block_ids):
        return request.request_id in self.sends, None


def test_multi_poisoned_offload():
    config = create_vllm_config(
        block_size=4,
        max_num_batched_tokens=16,
        max_num_seqs=6,
        max_model_len=512,
        disable_hybrid_kv_cache_manager=False,
    )
    config.kv_transfer_config = KVTransferConfig(
        **{
            "kv_connector": "MultiConnector",
            "kv_connector_extra_config": {
                "connectors": [
                    {
                        "kv_connector": "OffloadingConnector",
                        "kv_connector_extra_config": {
                            "spec_name": "CPUOffloadingSpec",
                            "cpu_bytes_to_use": 49152,
                            "offload_prompt_only": False,
                        },
                        "kv_role": "kv_both",
                    },
                    {
                        "kv_connector": "ScriptedConnector",
                        "kv_connector_module_path": __name__,
                        "kv_connector_extra_config": {
                            "matched_tokens": 0,
                            "is_async": False,
                        },
                        "kv_role": "kv_both",
                    },
                ]
            },
            "kv_role": "kv_both",
        },
        kv_load_failure_policy="fail",
    )
    kv_config = make_kv_cache_config(4, num_blocks=4)
    scheduler = create_scheduler(config, 4, kv_config)
    init_none_hash(sha256)
    steps = deque()

    def add(rid, prompt, max_tokens, salt, kv_transfer_params=None):
        params = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
        hasher = get_request_block_hasher(4, sha256)
        request = Request(
            rid, prompt, params, None, cache_salt=salt, block_hasher=hasher
        )
        request.kv_transfer_params = kv_transfer_params
        scheduler.add_request(request)

    def update(tokens, **kv_connector_output):
        """Return the oldest unprocessed step's output to the scheduler."""
        output = ModelRunnerOutput(
            req_ids=list(tokens),
            sampled_token_ids=list(tokens.values()),
            kv_connector_output=KVConnectorOutput(**kv_connector_output),
        )
        scheduler.update_from_output(steps.popleft(), output)

    add("r4", [20, 21, 22, 23, 24], 1, "tenant0")
    steps.append(scheduler.schedule())
    update({"r4": [1]}, failed_sync_recving={"r4"})
    add("r14", [20, 21, 22, 23], 1, "tenant0")
    steps.append(scheduler.schedule())
    update({})
    steps.append(scheduler.schedule())
    update(
        {},
        kv_connector_worker_meta=MultiKVConnectorWorkerMetadata(
            (OffloadingWorkerMetadata({0: 1}), None)
        ),
    )
    steps.append(scheduler.schedule())
    update({})
    steps.append(scheduler.schedule())
    update(
        {},
        finished_recving={"r14"},
        kv_connector_worker_meta=MultiKVConnectorWorkerMetadata(
            (OffloadingWorkerMetadata({1: 1}), None)
        ),
    )
    steps.append(scheduler.schedule())
    # No valid KV was ever written for r14 at token 0 (block 2),
    # so this step must not start past it.
    scheduled = steps[-1].num_scheduled_tokens["r14"]
    start = scheduler.requests["r14"].num_computed_tokens - scheduled
    assert start <= 0
