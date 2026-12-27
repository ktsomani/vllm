# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Once a decoder's fetch has ended, nothing can consume the prefiller's later
stores for it, so they must not keep CPU chunks pinned until the store timeout.

Found by kv-chaos (vllm-p2p, seeds 121 and 149); CPU only, no model weights.
"""

import threading

import pytest

from tests.v1.kv_offload.conftest import positions_for
from tests.v1.kv_offload.tiering.p2p.test_manager import (
    _attach_fake_transports,
    _make_manager,
    _remote_decoder_kv_params,
)
from tests.v1.kv_offload.tiering.p2p.test_sessions import (
    FakeConnection,
    FakeDataTransport,
    _activate,
)
from tests.v1.kv_offload.tiering.test_tiering_offloading import _mock_mmap_region
from vllm.v1.kv_offload.base import OffloadKey, ReqContext, StoreTrigger
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)
from vllm.v1.kv_offload.tiering.p2p.session import P2PSession
from vllm.v1.kv_offload.tiering.p2p.session.protocol import (
    TYPE_KEY,
    AbortFetchMsg,
    FetchMsg,
)

PEER, KID = "10.0.0.1:8000", "pd-1"
KEYS = [OffloadKey(b"chunk-%d" % i) for i in range(4)]
ON_COMPUTE = StoreTrigger.ON_COMPUTE


def make_engine():
    lock = threading.Lock()
    p2p = _make_manager(lock)
    _attach_fake_transports(p2p)
    transport, conn = FakeDataTransport(), FakeConnection(peer_id=PEER)
    session = P2PSession(PEER, p2p._local_id, transport, 4096, "0", conn=conn)
    _activate(session, conn, peer_id=PEER)
    p2p._sessions[PEER] = session
    primary = CPUPrimaryTierOffloadingManager(4, _mock_mmap_region(4))
    manager = TieringOffloadingManager(lock, primary, [p2p], tier_poll_interval_s=0)
    return manager, primary, session, transport, conn


def fetch_msg(keys):
    return {
        TYPE_KEY: FetchMsg.TYPE,
        FetchMsg.KV_REQUEST_ID: KID,
        FetchMsg.KEYS: keys,
        FetchMsg.BLOCK_INDEXES: list(range(len(keys))),
        FetchMsg.ROUND_SEQ: 0,
    }


def store(manager, ctx, index):
    """One step of a chunked prefill stores one more chunk."""
    key, position = KEYS[index : index + 1], positions_for(KEYS)[index : index + 1]
    assert manager.prepare_store(key, position, ctx, trigger=ON_COMPUTE)
    manager.complete_store(key, position, ctx, trigger=ON_COMPUTE)
    manager.poll_tiers()


def land(manager, transport):
    transport._poll_done.extend(transport._transfers)
    transport._transfers.clear()
    manager.poll_tiers()


@pytest.mark.parametrize("ending", ["aborted", "complete"])
def test_store_after_the_fetch_ended_is_not_pinned(ending):
    manager, primary, session, transport, conn = make_engine()
    ctx = ReqContext("prefill", _remote_decoder_kv_params(KID))
    manager.on_new_request(ctx)
    conn.enqueue(fetch_msg(KEYS if ending == "aborted" else KEYS[:1]))
    manager.poll_tiers()
    store(manager, ctx, 0)
    land(manager, transport)
    if ending == "aborted":  # the decoder's client disconnected
        conn.enqueue(
            {
                TYPE_KEY: AbortFetchMsg.TYPE,
                AbortFetchMsg.KV_REQUEST_ID: KID,
                AbortFetchMsg.ROUND_SEQ: 0,
            }
        )
        manager.poll_tiers()
    assert primary.get_num_available_chunks() == 4

    for index in (1, 2, 3):  # the prefill goes on
        store(manager, ctx, index)
    manager.poll_tiers()
    assert primary.get_num_available_chunks() == 4
    manager.on_request_finished(ctx)
    manager.poll_tiers()
    assert not manager._jobs
    assert not session._server._requests


@pytest.mark.parametrize("order", ["prefill first", "decode first"])
def test_a_finished_kv_request_id_can_be_reused(order):
    manager, _, _, transport, conn = make_engine()
    for index in (0, 1):
        ctx = ReqContext(f"prefill-{index}", _remote_decoder_kv_params(KID))
        manager.on_new_request(ctx)
        if order == "prefill first":
            store(manager, ctx, index)
            manager.on_request_finished(ctx)
        conn.enqueue(fetch_msg(KEYS[index : index + 1]))
        manager.poll_tiers()
        if order == "decode first":
            store(manager, ctx, index)
        assert len(transport._transfers) == 1, f"use {index + 1} was not served"
        land(manager, transport)
        if order == "decode first":
            manager.on_request_finished(ctx)
