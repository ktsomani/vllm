# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A lookup answer that arrives after a fetch closed its round must not count as
an answer in the next round: the peer has not looked the key up there yet, so it
takes the next fetch for a prefill/decode one and never serves it.

Two live requests share a kv_request_id, as in a batched prompt, and the peer
answers their lookups in two parts. CPU only, no model weights.
"""

from tests.v1.kv_offload.tiering.p2p.test_sessions import (
    FakeConnection,
    FakeDataTransport,
    FakeParent,
    _activate,
)
from vllm.v1.kv_offload.base import OffloadKey
from vllm.v1.kv_offload.tiering.p2p.session import P2PSession

KID = "shared"
A, B = OffloadKey(b"chunk-a"), OffloadKey(b"chunk-b")


def make_session(peer: str) -> tuple[P2PSession, FakeConnection, FakeDataTransport]:
    conn, transport = FakeConnection(peer), FakeDataTransport()
    session = P2PSession(peer, "me", transport, 4096, "0", conn=conn)
    _activate(session, conn, peer_id=peer)
    conn._sent.clear()
    return session, conn, transport


def test_late_lookup_answer_does_not_leak_into_the_next_round():
    client, client_conn, _ = make_session("server:1")
    server, server_conn, transport = make_session("client:1")
    parent = FakeParent(stored={A: 0, B: 1})

    def deliver(source, target, count=None):
        """Move the first `count` messages, in order, over the wire."""
        for message in source._sent[:count]:
            target.enqueue(message)
        del source._sent[:count]

    def serve():
        server.poll()
        server.serve_external_requests(parent)

    # Request 1 probes A, then request 2 probes B, one step apart.
    assert client.register_lookup(KID, A) is None
    client.flush_pending_lookups()
    assert client.register_lookup(KID, B) is None
    client.flush_pending_lookups()
    deliver(client_conn, server_conn)
    serve()

    # The answer for A arrives first, and request 1 fetches it.
    deliver(server_conn, client_conn, 1)
    client.poll()
    assert client.register_lookup(KID, A) is True
    client.request_blocks(1, KID, [A], [0])

    # Request 2 probes B again, now in round 1, and gets round 0's answer.
    assert client.register_lookup(KID, B) is None
    client.flush_pending_lookups()
    deliver(server_conn, client_conn)
    client.poll()
    if client.register_lookup(KID, B):
        client.request_blocks(2, KID, [B], [1])

    # The peer reads everything sent so far in one poll, then serves it.
    deliver(client_conn, server_conn)
    serve()
    if client.register_lookup(KID, B) is None:
        deliver(server_conn, client_conn)
        client.poll()
        if client.register_lookup(KID, B):
            client.request_blocks(2, KID, [B], [1])
            deliver(client_conn, server_conn)
    serve()
    written = [remote for _, _, remote in transport._transfers.values()]
    assert written == [[0], [1]]
