# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""R10 computes from token 10, but position 3 (group 1, block 0) holds no block

Found by kv-chaos (seed 0x3); CPU only, no model weights.
"""

from collections import deque

from tests.v1.kv_connector.unit.utils import (
    create_scheduler,
    create_vllm_config,
    make_kv_cache_config,
)
from vllm.config import KVTransferConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request


def test_nixl_swa_window():
    config = create_vllm_config(
        block_size=4,
        max_num_batched_tokens=16,
        max_num_seqs=6,
        max_model_len=512,
        disable_hybrid_kv_cache_manager=False,
    )
    config.kv_transfer_config = KVTransferConfig(
        **{"kv_connector": "NixlConnector", "kv_role": "kv_both"},
        kv_load_failure_policy="fail",
    )
    kv_config = make_kv_cache_config(4, swa_enabled=True, sw_size=8, num_blocks=8)
    scheduler = create_scheduler(config, 8, kv_config)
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

    add(
        "r10",
        [20, 21, 22, 23, 24, 25, 26, 20, 21, 22, 23],
        1,
        "tenant0",
        {
            "do_remote_prefill": True,
            "do_remote_decode": False,
            "remote_host": "peer",
            "remote_port": 1,
            "remote_engine_id": "peer",
            "remote_block_ids": [[1]],
            "remote_request_id": "peer-r10",
            "tp_size": 1,
        },
    )
    steps.append(scheduler.schedule())
    update({})
    steps.append(scheduler.schedule())
    update({}, finished_recving={"r10"})
    steps.append(scheduler.schedule())
    # r10 computes from token 10, whose attention window starts at or before
    # token 3: that block must still be allocated.
    table = scheduler.kv_cache_manager.get_block_ids("r10")[1]
    assert table[3 // 4] != 0
