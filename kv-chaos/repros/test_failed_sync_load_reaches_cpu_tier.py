# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV computed from a sibling's failed synchronous load must not be offloaded."""

import pytest

from tests.v1.kv_connector.unit.utils import (
    MockKVConnector,
    create_request,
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
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput


class SyncLoadConnector(MockKVConnector, SupportsHMA):
    """Loads 32 tokens synchronously for request 1 only."""

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return (32 if request.request_id == "id-1" else 0), False

    def request_finished_all_groups(self, request, block_ids):
        return False, None


OFFLOADING = {
    "kv_connector": "OffloadingConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {"cpu_bytes_to_use": 1 << 24},
}
SIBLING = {
    "kv_connector": "SyncLoadConnector",
    "kv_connector_module_path": __name__,
    "kv_role": "kv_both",
    "kv_connector_extra_config": {"matched_tokens": 0, "is_async": False},
}


@pytest.mark.parametrize("report", ["failed_sync_recving", "invalid_block_ids"])
def test_failed_sync_load_is_not_offloaded(report):
    config = create_vllm_config(
        max_num_batched_tokens=1000, disable_hybrid_kv_cache_manager=False
    )
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"connectors": [OFFLOADING, SIBLING]},
        kv_load_failure_policy="fail",
    )
    scheduler = create_scheduler(config, 100, make_kv_cache_config(16, num_blocks=100))

    def step(**kv_output):
        output = scheduler.schedule()
        req_ids = list(output.num_scheduled_tokens)
        stores = {job: 1 for job in output.kv_connector_metadata.metadata[0].store_jobs}
        if "report" in kv_output:
            table = scheduler.kv_cache_manager.get_block_ids("id-1")[0]
            failed = {
                "failed_sync_recving": {"id-1"},
                "invalid_block_ids": {*table[:2]},
            }
            kv_output = {report: failed[report]}
        kv_connector_output = KVConnectorOutput(**kv_output)
        scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=req_ids,
                sampled_token_ids=[[0]] * len(req_ids),
                kv_connector_output=kv_connector_output,
            ),
        )
        return output, stores

    # Request 1's load fails in the step that ran it, so the request errors out.
    scheduler.add_request(create_request(1, num_tokens=50, common_prefix_len=50))
    _, stores = step(report=True)
    assert not scheduler.requests
    # The worker then finishes whatever stores that step issued.
    done = MultiKVConnectorWorkerMetadata((OffloadingWorkerMetadata(stores), None))
    step(kv_connector_worker_meta=done)

    # No valid KV for this prompt exists anywhere, so request 2 must compute it.
    scheduler.add_request(create_request(2, num_tokens=50, common_prefix_len=50))
    output, _ = step()
    assert not output.kv_connector_metadata.metadata[0].load_jobs
