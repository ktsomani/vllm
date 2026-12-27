# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV computed over another request's failed synchronous load must leave the
prefix cache, even if the request that computed it was aborted meanwhile."""

import pytest

from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
)
from vllm.v1.request import Request, RequestStatus


@pytest.mark.parametrize("report", ["failed_sync_recving", "invalid_block_ids"])
@pytest.mark.parametrize("policy", ["fail", "recompute"])
@pytest.mark.parametrize("abort", [False, True])
def test_aborted_sharer_leaves_no_bad_kv(abort, policy, report):
    scheduler = create_scheduler(
        create_vllm_config(
            kv_connector="MockKVConnector",
            kv_connector_extra_config={"matched_tokens": 0, "is_async": False},
            kv_load_failure_policy=policy,
        ),
        num_blocks=100,
    )
    # Two requests share a 32-token prefix. The first loads it synchronously,
    # the second hits it in the same step and computes 3 more blocks over it.
    loader = create_request(1, num_tokens=48, common_prefix_len=32)
    sharer = create_request(2, num_tokens=96, common_prefix_len=32)
    scheduler.connector.get_num_new_matched_tokens = lambda request, num_local: (
        32 if request is loader and num_local == 0 else 0,
        False,
    )
    scheduler.add_request(loader)
    scheduler.add_request(sharer)
    output = scheduler.schedule()
    get_block_ids = scheduler.kv_cache_manager.get_block_ids
    prefix = get_block_ids(loader.request_id)[0][:2]
    sharer_blocks = get_block_ids(sharer.request_id)[0]
    assert sharer_blocks[:2] == prefix

    # EngineCore processes aborts between the forward and update_from_output().
    if abort:
        scheduler.finish_requests(sharer.request_id, RequestStatus.FINISHED_ABORTED)
    failure = {loader.request_id} if report == "failed_sync_recving" else set(prefix)
    scheduler.update_from_output(
        output, create_model_runner_output([loader, sharer], **{report: failure})
    )
    scheduler.finish_requests(list(scheduler.requests), RequestStatus.FINISHED_ABORTED)
    blocks = scheduler.kv_cache_manager.block_pool.blocks
    bad = {b for b in sharer_blocks if blocks[b].block_hash is not None}

    # Another request recomputes the prefix, then the sharer's prompt returns.
    clean = create_request(3, num_tokens=40, common_prefix_len=32, max_tokens=1)
    scheduler.add_request(clean)
    scheduler.update_from_output(
        scheduler.schedule(), create_model_runner_output([clean])
    )
    retry = Request(
        request_id="retry",
        prompt_token_ids=list(sharer.prompt_token_ids),
        sampling_params=clean.sampling_params,
        pooling_params=None,
        block_hasher=clean._block_hasher,
    )
    scheduler.add_request(retry)
    (scheduled,) = scheduler.schedule().scheduled_new_reqs
    reused = bad.intersection(get_block_ids("retry")[0])
    assert (scheduled.num_computed_tokens, reused) == (32, set())
