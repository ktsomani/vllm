# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Targets for vLLM's multi-tier and peer-to-peer KV offload managers.

* `vllm-tiering`: the real TieringOffloadingManager and CPU primary tier over two
  fault-injecting secondary tiers.
* `vllm-p2p`: two such engines joined by real P2PSecondaryTierManagers. Only the
  ZMQ sockets and the NIXL agent are replaced, by in-memory queues.

`Node` calls each manager in the order OffloadingConnectorScheduler does. Plans,
shrinking and the command line are kv-chaos's own (see chaos_driver.py). Time is
virtual: one tick is TICK_S seconds of every clock the managers read.
"""

from __future__ import annotations

import collections
import dataclasses
import hashlib
import os
import random
import threading
import traceback
import types

import fault_connector as fc
import numpy as np
from canary_pool import Violation

from vllm.v1.kv_offload.base import (
    CompletedTransfer,
    LookupResult,
    Medium,
    ReqContext,
    ScheduleEndContext,
    StepEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu import manager as cpu_module
from vllm.v1.kv_offload.cpu import retention
from vllm.v1.kv_offload.tiering import base as tier_base
from vllm.v1.kv_offload.tiering import manager as tm
from vllm.v1.kv_offload.tiering import metrics as tier_metrics
from vllm.v1.kv_offload.tiering.base import (
    JobResult,
    ParentContext,
    SecondaryTierManager,
)
from vllm.v1.kv_offload.tiering.p2p import manager as pm
from vllm.v1.kv_offload.tiering.p2p.control import zmq as zmq_control
from vllm.v1.kv_offload.tiering.p2p.data.base import DataTransport, PollResult
from vllm.v1.kv_offload.tiering.p2p.session import client, server, session

TARGETS = ("vllm-tiering", "vllm-p2p")
TICK_S = 0.5
# Tags of open reports: they are found on purpose, but are not new.
KNOWN = {"late-write": "#61532", "reset-before-handshake": "#74231"}
ROW = 16  # bytes per chunk: the key's canary
GARBAGE = b"\xee" * ROW
ON_COMPUTE = StoreTrigger.ON_COMPUTE
HOOKS = (
    "lookup",
    "submit_store",
    "submit_load",
    "on_new_request",
    "on_request_finished",
)


@dataclasses.dataclass
class TierSpec(fc.ReqSpec):
    """A request and its faults. Inherited `remote`: leading chunks a secondary
    tier already holds; `load_fail`: promoted chunks from this index on fail."""

    node: int = 0
    tier: int = 0  # which secondary tier holds the `remote` chunks
    late_alloc: bool = False  # materialize on landing, as the fs tier does
    hold: int = 0  # ticks a failed promotion may still write to its chunks
    preempt: int | None = None
    unscheduled: int = 0  # ticks a ready request waits for GPU blocks
    raises: str = ""  # the tier hook that raises for this request
    kv: int = 0  # kv_request_id; few values, so requests share them


class ChaosError(OSError):
    """An injected tier failure that escaped to the caller."""


class Clock:
    """Virtual time for every offload module. Sleeping runs the outside world."""

    def __init__(self):
        self.now, self.on_sleep, self.slept = 1000.0, None, 0

    def monotonic(self):
        return self.now

    time = perf_counter = monotonic

    def time_ns(self):
        return int(self.now * 1e9)

    def sleep(self, seconds):
        self.now += max(seconds, 0.1)
        self.slept += 1
        if self.slept > 4000:
            raise Violation(5, "drain-never-ends", "a blocking drain made no progress")
        if self.on_sleep:
            self.on_sleep()


CLOCK = Clock()
_StoreBatch = getattr(pm._UnboundStoreBatch, "real", pm._UnboundStoreBatch)


def _store_batch(**fields):
    """Its default timestamp is bound to the real clock at class creation."""
    return _StoreBatch(submitted_at=CLOCK.now, **fields)


_store_batch.real = _StoreBatch


def install_clock() -> Clock:
    CLOCK.__init__()
    for module in (
        tm, tier_base, tier_metrics, retention, pm, client, server, session, zmq_control
    ):  # fmt: skip
        module.time = CLOCK
    cpu_module.monotonic = CLOCK.monotonic
    pm._UnboundStoreBatch = _store_batch
    return CLOCK


def chunk_keys(tenant: int, prompt: list[int]) -> list[bytes]:
    """One chunk per prompt entry, each key hashing its whole prefix."""
    keys, digest = [], hashlib.sha256(b"%d" % tenant)
    for token in prompt:
        digest.update(b"%d," % token)
        keys.append(make_offload_key(digest.digest(), 0))
    return keys


def canary(key: bytes) -> bytes:
    return hashlib.md5(key).digest()


# -- secondary storage tier --------------------------------------------------


class ChaosTier(SecondaryTierManager):
    """An in-memory storage tier that obeys the SecondaryTierManager contract
    while delaying, reordering, partially failing and late-writing its jobs."""

    medium = Medium.STORAGE

    def __init__(self, node, index, ctx):
        spec = types.SimpleNamespace()
        super().__init__(spec, ctx, f"chaos{index}")
        self.node, self.index = node, index
        self.data: dict[bytes, bytes] = {}
        self.jobs: list[list] = []  # [due tick, job, is_load]
        self.releases: list[tuple[int, threading.Event, list[int]]] = []
        self.finished: list[JobResult] = []
        self.retries: collections.Counter = collections.Counter()
        self.open: set[str] = set()
        self.sticky = False

    def config_info(self):
        return {}

    def fault(self, hook, ctx):
        if self.node.spec(ctx.req_id).raises == hook:
            self.node.run.stats["raised"] += 1
            raise ChaosError(f"injected into {hook}")

    def on_new_request(self, ctx):
        self.fault("on_new_request", ctx)
        self.open.add(ctx.req_id)
        return super().on_new_request(ctx)

    def on_request_finished(self, ctx):
        self.fault("on_request_finished", ctx)
        if ctx.req_id not in self.open:
            msg = f"{ctx.req_id} finished twice, or without on_new_request"
            raise Violation(1, "tier-request-unbalanced", msg, rid=ctx.req_id)
        self.open.discard(ctx.req_id)

    def lookup(self, keys, ctx):
        self.fault("lookup", ctx)
        asked = (ctx.req_id, self.node.run.now)
        if self.retries[ctx.req_id] < self.node.spec(ctx.req_id).defers:
            if self.retries.get(asked) is None:
                self.retries[asked] = 1
                self.retries[ctx.req_id] += 1
            return [LookupResult.RETRY] * len(keys)
        return [LookupResult.HIT if k in self.data else LookupResult.MISS for k in keys]

    def submit_store(self, job):
        self.fault("submit_store", job.req_context)
        spec = self.node.spec(job.req_context.req_id)
        self.jobs.append([self.node.run.now + spec.store_delay, job, False])

    def submit_load(self, job):
        spec = self.node.spec(job.req_context.req_id)
        if not spec.late_alloc:
            if not job.materialize():
                self.finished.append(JobResult(job.job_id, True))
                return
            self.fault("submit_load", job.req_context)
        self.jobs.append([self.node.run.now + spec.load_delay, job, True])

    def land(self, entry) -> None:
        _, job, is_load = entry
        self.jobs.remove(entry)
        spec, view = self.node.spec(job.req_context.req_id), self.node.view
        if not is_load:
            for key, chunk in zip(job.keys, job.chunk_ids.tolist()):
                if bytes(view[chunk]) != canary(key):
                    msg = f"store job {job.job_id} read chunk {chunk} after its reuse"
                    raise Violation(4, "store-source-overwritten", msg)
                if not spec.store_fail:
                    self.data[key] = canary(key)
            self.finished.append(JobResult(job.job_id, not spec.store_fail))
            return
        if spec.late_alloc and not job.materialize():
            self.finished.append(JobResult(job.job_id, True))
            return
        keys, chunks = list(job.keys), job.chunk_ids.tolist()
        bad = len(keys) if spec.load_fail is None else min(spec.load_fail, len(keys))
        for i, (key, chunk) in enumerate(zip(keys, chunks)):
            view[chunk] = np.frombuffer(canary(key) if i < bad else GARBAGE, np.uint8)
        if bad == len(keys):
            self.finished.append(JobResult(job.job_id, True))
            return
        self.node.run.stats["failed promotions"] += 1
        for key in (
            keys[bad:] if not self.sticky else ()
        ):  # as fs and obj do, or the request retries forever
            self.data.pop(key, None)
        release = None
        if spec.hold:
            release = threading.Event()
            due = self.node.run.now + spec.hold
            self.releases.append((due, release, chunks[bad:]))
        self.finished.append(
            JobResult(job.job_id, False, keys[:bad], deferred_release=release)
        )

    def advance(self, everything=False) -> None:
        now = self.node.run.now
        for entry in sorted(self.jobs, key=lambda e: (e[0], -e[1].job_id)):
            if everything or entry[0] <= now:
                self.land(entry)
        for item in list(self.releases):
            if everything or item[0] <= now:
                self.releases.remove(item)
                for chunk in item[2]:  # the last write the tier may still do
                    self.node.view[chunk] = np.frombuffer(GARBAGE, np.uint8)
                item[1].set()

    def get_finished_jobs(self):
        done, self.finished = self.finished, []
        return done

    def has_pending_work(self):
        return bool(self.jobs or self.finished or self.releases)

    def drain_jobs(self):
        self.advance(everything=True)


# -- in-memory peer transport ----------------------------------------------


class _Socket:
    """What ZmqConnection needs of a DEALER and its monitor."""

    def __init__(self, transport=None, peer_id=None, identity=None):
        self.transport, self.peer_id, self.identity = transport, peer_id, identity

    def send(self, data, flags=0):
        net = self.transport.net
        if net.down("send"):
            raise zmq_control.zmq.Again()
        due = net.run.now + net.run.plan.cfg.latency
        net.wire.append((self.peer_id, self.identity, data, due))

    def disable_monitor(self):
        pass

    close = disable_monitor


class MemControl(zmq_control.ZmqTransport):
    """The real routing, reconnect and connection code over a FIFO wire."""

    net = None

    def __init__(self, local_id, host, port):
        self._local_id, self._closed = local_id, False
        self._connections, self._pending_inbound = {}, {}
        self._newest_dealers, self._incarnation = {}, CLOCK.time_ns()
        self._connection_seq, self.arrived = 0, []
        self.net = Network.current
        self.net.controls[local_id] = self

    def _open_connection(self, peer_id, direction="outbound", replies_to=None):
        seq, self._connection_seq = self._connection_seq, self._connection_seq + 1
        identity = zmq_control._RoutingId(
            self._local_id, self._incarnation, seq, replies_to
        )
        sockets = zmq_control._Sockets(_Socket(self, peer_id, identity), _Socket())
        conn = zmq_control.ZmqConnection(peer_id, sockets)
        conn._own_dealer = (self._incarnation, seq)
        self._connections[peer_id] = conn
        return conn

    def _recv_router(self):
        arrived, self.arrived = self.arrived, []
        for identity, data in arrived:
            self._route(identity, zmq_control.msgspec.msgpack.decode(data))

    def _check_monitors(self):
        pass

    def close(self):
        for conn in self._connections.values():
            conn.close()


class MemData(DataTransport):
    """One-sided writes between the engines' chunk arrays, with NIXL's rules: a
    running write cannot be stopped, only waited for, and outlives its peer."""

    def __init__(self, name, view, config_fields=None, **kwargs):
        super().__init__(view, config_fields)
        self.net, self.name = Network.current, name
        self.peers: dict[str, int] = {}
        # id -> [peer, due, local, remote, spec, state, retired]
        self.inflight: dict[int, list] = {}
        self.seq = 0
        self.net.datas.append(self)

    def get_agent_metadata(self):
        return self.name.encode()

    def add_remote_peer(
        self, peer_id, agent_metadata, base_addr, num_blocks, block_len
    ):
        self.peers[peer_id] = base_addr

    def remove_remote_peer(self, peer_id):
        self.peers.pop(peer_id, None)
        for entry in self.inflight.values():
            if entry[0] == peer_id:
                entry[6] = True

    def write_blocks(self, peer_id, local_idxs, remote_idxs):
        if peer_id not in self.peers:
            return None
        spec = self.net.nodes[peer_id].spec_for_chunk(remote_idxs[0])
        self.seq += 1
        due = self.net.run.now + spec.load_delay
        self.inflight[self.seq] = [
            peer_id, due, list(local_idxs), list(remote_idxs), spec, "PROC", False
        ]  # fmt: skip
        return self.seq

    def advance(self, everything=False):
        for entry in self.inflight.values():
            if entry[5] != "PROC" or (entry[1] > self.net.run.now and not everything):
                continue
            peer, _, local, remote, spec = entry[:5]
            view = self.net.nodes[peer].view
            bad = len(local) if spec.load_fail is None else spec.load_fail
            self.net.nodes[peer].check_late_write(remote)
            for i, (src, dst) in enumerate(zip(local, remote)):
                if self.net.run.plan.cfg.plant != "lie":
                    row = np.asarray(self._view)[src] if i < bad else None
                    view[dst] = 0xEE if row is None else row
            entry[5] = "DONE" if bad >= len(local) else "ERR"
            self.net.run.stats["writes"] += 1

    def _take(self, wanted):
        ended = [t for t, e in self.inflight.items() if e[5] != "PROC" and wanted(e)]
        return [(t, self.inflight.pop(t)[5]) for t in ended]

    def poll(self, peer_id=None):
        ended = self._take(lambda e: not e[6] and peer_id in (None, e[0]))
        done = [t for t, state in ended if state == "DONE"]
        return PollResult(done, [t for t, state in ended if state == "ERR"])

    def poll_retired(self):
        return [t for t, _ in self._take(lambda e: e[6])]

    def cancel(self, transfer_ids, mode="immediate"):
        still = []
        for tid in transfer_ids:
            entry = self.inflight.get(tid)
            if entry is None:
                continue
            if mode == "wait" and entry[5] == "PROC":
                still.append(tid)
            else:
                del self.inflight[tid]
        return still

    def close(self):
        self.inflight.clear()


class Network:
    """The wire between two engines. `plan.backpressure` windows stall it; a
    window of odd length also breaks every connection when it opens, and one
    whose length divides by 4 stalls a single direction."""

    current: Network | None = None

    def __init__(self, run):
        self.run, self.wire = run, collections.deque()
        self.controls, self.datas, self.nodes = {}, [], {}
        Network.current = self

    def window(self):
        now = self.run.now
        return next((w for w in self.run.plan.backpressure if w[0] <= now < w[1]), None)

    def down(self, what) -> bool:
        window = self.window()
        return (
            bool(window)
            and what == "send"
            and (window[1] - window[0]) % 4 == 2
            and window[1] - window[0] > 2
        )

    def advance(self, everything=False):
        window = self.window()
        if window and window[0] == self.run.now and (window[1] - window[0]) % 2:
            self.run.stats["disconnects"] += 1
            self.wire.clear()
            for control in self.controls.values():
                for conn in control._connections.values():
                    conn.mark_dead()
        for data in self.datas:
            data.advance(everything)
        held = set(self.controls) if window and not everything else set()
        if held and (window[1] - window[0]) % 4 == 0:  # one direction only
            held = {sorted(held)[window[0] % 2]}
        now = self.run.now
        for message in [m for m in self.wire if m[0] not in held]:
            if message[3] <= now or everything:
                self.wire.remove(message)
                self.controls[message[0]].arrived.append(message[1:3])


# -- one engine ---------------------------------------------------------------


@dataclasses.dataclass(eq=False)
class Live:
    """OffloadingConnectorScheduler's per-request state, as far as it matters."""

    spec: TierSpec
    keys: list[bytes]
    params: dict | None
    state: str = "waiting"  # waiting, loading, running, finished
    plan: list[bytes] = dataclasses.field(default_factory=list)
    jobs: set[int] = dataclasses.field(default_factory=set)
    offered: int = 0
    ran: int = 0
    waited: int = 0
    signaled: bool = False
    load_failed: bool = False


@dataclasses.dataclass(eq=False)
class GpuJob:
    job_id: int
    live: Live
    due: int
    keys: list[bytes]
    positions: list[int]
    chunks: list[int]
    is_load: bool
    ok: bool = True


class Node:
    def __init__(self, run, index):
        self.run, self.index, cfg = run, index, run.plan.cfg
        self.view = np.zeros((cfg.num_blocks, ROW), dtype=np.uint8)
        region = types.SimpleNamespace(
            create_kv_memoryview=lambda: memoryview(self.view), cleanup=lambda: None
        )
        self.lock = threading.Lock()
        self.primary = tm.CPUPrimaryTierOffloadingManager(
            num_chunks=cfg.num_blocks,
            mmap_region=region,
            cache_policy="arc" if cfg.swa else "lru",
        )
        ctx = ParentContext(self.lock, self.primary.get_kv_memoryview())
        self.storage, self.p2p = [], None
        if cfg.target == "vllm-tiering":
            self.storage = [ChaosTier(self, i, ctx) for i in range(2)]
        else:
            self.p2p = self._build_p2p(ctx)
            if cfg.zeroing:  # a storage tier behind the peers' claims
                self.storage = [ChaosTier(self, 0, ctx)]
        tiers = [*([self.p2p] if self.p2p else []), *self.storage]
        self.m = tm.TieringOffloadingManager(
            self.lock,
            self.primary,
            tiers,
            tier_poll_interval_s=0,  # polled by tick(), never by a thread
            offloading_parent=types.SimpleNamespace(refresh_request=self.refresh),
        )
        self.live: dict[str, Live] = {}
        self.jobs: list[GpuJob] = []
        self.stale: list[GpuJob] = []
        self.job_seq = 0
        self.preempted: list[str] = []
        self.fence = False

    def _build_p2p(self, ctx):
        spec = types.SimpleNamespace(
            config=types.SimpleNamespace(
                parallel=types.SimpleNamespace(data_parallel_index=0)
            ),
            async_init=False,
            blocks_per_chunk=1,
            store_triggers=(ON_COMPUTE,),
        )
        pm.ZmqTransport, pm.NixlTransport = MemControl, MemData
        pm.FileMapper.from_offloading_spec = lambda **kwargs: types.SimpleNamespace(
            get_run_config=dict
        )
        pm.get_none_hash_seed = lambda: "0"
        tier = pm.P2PSecondaryTierManager(spec, ctx, host="node", port=1 + self.index)
        self.run.net.nodes[tier._local_id] = self
        return tier

    # -- what the injected parts ask --

    def spec(self, req_id: str) -> TierSpec:
        live = self.live.get(req_id) or self.run.gone.get(req_id)
        return live.spec if live else self.run.plain

    def spec_for_chunk(self, chunk: int) -> TierSpec:
        """The consumer request whose promotion owns `chunk`."""
        for meta in self.m._jobs.values():
            job = meta.transfer_job
            if job.is_promotion and job.is_materialized() and chunk in job.chunk_ids:
                return self.spec(job.req_context.req_id)
        return self.run.plain

    def check_late_write(self, chunks) -> None:
        """A peer's write lands now: its load must still own the chunks."""
        primary, waiting = self.primary, set()
        for meta in self.m._jobs.values():
            job = meta.transfer_job
            if job.is_promotion and job.is_materialized():
                waiting.update(job.chunk_ids.tolist())
        lost = set(chunks) - waiting - primary._deferred_release_chunk_ids
        if lost:
            msg = f"a peer still writes to chunks {sorted(lost)}, already released"
            raise Violation(4, "late-write", msg)

    # -- the connector's half --

    def ctx(self, live, **kwargs) -> ReqContext:
        return ReqContext(live.spec.rid, live.params, **kwargs)

    def add(self, spec: TierSpec) -> None:
        params, peer = None, dict(remote_host="node", remote_port=2 - self.index)
        # Requests share ids only with others of their kind and direction.
        kid = f"pd{spec.kv}" if spec.role in "PD" else f"peer{self.index}-{spec.kv}"
        if self.p2p and spec.role == "P":
            params = {"remote_decoder": {"kv_request_id": kid}}
        elif self.p2p and spec.role in ("D", "S"):
            name = "remote_prefiller" if spec.role == "D" else "remote_kv_source"
            params = {name: {"kv_request_id": kid, **peer}}
        live = Live(spec, chunk_keys(spec.tenant, spec.prompt), params)
        if self.storage:
            tier = self.storage[spec.tier % len(self.storage)]
            tier.data.update((k, canary(k)) for k in live.keys[: spec.remote])
        self.live[spec.rid] = live
        self.m.on_new_request(self.ctx(live))
        self.m.on_request_keys(live.keys, positions(live.keys), self.ctx(live))

    def commit(self, live, keys):
        if len(keys) and live.params and "remote_kv_source" in live.params:
            self.run.stats["p2p commits"] += 1
        got = self.m.commit_hits(keys, positions(keys), self.ctx(live))
        live.plan = list(keys) if got is not None else []
        return got

    def prefix(self, live, **kwargs):
        """(chunks that hit, whether all are readable), or None to ask later."""
        hits, ready = 0, True
        for result in self.m.lookup(live.keys, self.ctx(live, **kwargs)):
            if result is LookupResult.RETRY:
                return None
            if result is LookupResult.MISS:
                break
            hits, ready = hits + 1, ready and result is LookupResult.HIT
        return hits, ready

    def plan_load(self, live) -> int | None:
        """OffloadingConnectorScheduler._plan_load, for one attention group."""
        if live.load_failed:
            return 0
        if live.plan:
            got = self.commit(live, live.plan)
            if got is not None and not got.readable:
                return None
        found = self.prefix(live)
        if found is None:
            return None
        hits, ready = found
        if not hits:
            self.commit(live, [])
            return 0
        got = self.commit(live, live.keys[:hits])
        low, high = 0, hits
        while got is None and high - low > 1:  # largest prefix that commits
            middle = (low + high) // 2
            got = self.commit(live, live.keys[:middle])
            if got is None:
                high = middle
            else:
                low, got = middle, None
        if low:
            hits, got = low, self.commit(live, live.keys[:low])
            ready = got is not None and got.readable
        if got is None:
            return 0
        return hits if ready and got.readable else None

    def refresh(self, req_id: str) -> None:
        live = self.live.get(req_id)
        if live and live.state == "waiting" and live.waited and not live.jobs:
            self.plan_load(live)

    def gpu_job(self, live, keys, chunks, is_load) -> None:
        self.job_seq += 1
        delay = 1 if is_load else live.spec.store_delay
        order = {k: i for i, k in enumerate(live.keys)}
        self.jobs.append(
            GpuJob(
                self.job_seq,
                live,
                self.run.now + delay,
                list(keys),
                [16 * (order[k] + 1) for k in keys],
                list(chunks),
                is_load,
                is_load or not (live.spec.store_fail and live.spec.kv % 2),
            )
        )
        live.jobs.add(self.job_seq)

    def schedule(self) -> None:
        """One scheduler step, in the connector's order of manager calls."""
        scheduled, running = set(), 0
        for live in list(self.live.values()):
            if live.state != "waiting" or live.jobs or live.signaled:
                continue
            hits = self.plan_load(live)
            if hits is None:
                live.waited += 1
                continue
            if live.ran == 0 and live.waited < live.spec.unscheduled:
                live.waited += 1
                continue
            scheduled.add(live.spec.rid)
            live.offered, live.state = hits, "running"
            if hits:
                keys = live.keys[:hits]
                spec = self.m.prepare_load(keys, positions(keys), self.ctx(live))
                live.plan, live.state = [], "loading"
                self.gpu_job(live, keys, spec.chunk_ids.tolist(), True)
                self.run.stats["loads"] += 1
        for live in list(self.live.values()):
            if live.state == "running":
                running += 1
                scheduled.add(live.spec.rid)
                live.ran += 1
            if live.state in ("running", "finished") and not live.signaled:
                self.store(live)
        for live in list(self.live.values()):
            if live.state == "finished" and not live.signaled:
                live.signaled = True
                self.m.on_request_finished(self.ctx(live))
                self.drop(live)
        preempted, self.preempted = self.preempted, []
        self.m.on_schedule_end(ScheduleEndContext(scheduled, preempted, scheduled))

    def store(self, live) -> None:
        keys = live.keys[live.offered :]
        if not keys:
            return
        spots = [16 * (live.offered + i + 1) for i in range(len(keys))]
        out = self.m.prepare_store(keys, spots, self.ctx(live), trigger=ON_COMPUTE)
        if out is None:
            return
        if out.keys_to_store:
            chunks = out.store_spec.chunk_ids.tolist()
            self.gpu_job(live, out.keys_to_store, chunks, False)
            self.run.stats["stores"] += 1
        retry = set(out.keys_to_retry)
        first = next((i for i, k in enumerate(keys) if k in retry), len(keys))
        live.offered += first

    def drop(self, live) -> None:
        if live.signaled and not live.jobs:
            self.run.gone[live.spec.rid] = self.live.pop(live.spec.rid)

    def land(self, job: GpuJob) -> None:
        """Copy the bytes of one GPU job."""
        for key, chunk in zip(job.keys, job.chunks):
            if not job.is_load:
                row = canary(key) if job.ok else GARBAGE
                self.view[chunk] = np.frombuffer(row, np.uint8)
            elif job not in self.stale and bytes(self.view[chunk]) != canary(key):
                msg = f"{job.live.spec.rid} loaded wrong bytes from chunk {chunk}"
                raise Violation(4, "bad-kv-loaded", msg, rid=job.live.spec.rid)

    def complete(self) -> None:
        """Workers report the jobs that ended."""
        for job in self.stale:
            self.land(job)
        flushed, self.stale = bool(self.stale), []
        if self.fence and not self.stale:
            self.fence = False
            self.m.on_reset_flushed()
            self.run.stats["fenced resets"] += flushed
        transfers = []
        for job in [j for j in self.jobs if j.due <= self.run.now]:
            self.land(job)
            self.jobs.remove(job)
            live = job.live
            live.jobs.discard(job.job_id)
            transfers.append(
                CompletedTransfer(
                    job.keys,
                    job.positions,
                    self.ctx(live),
                    None if job.is_load else ON_COMPUTE,
                    job.ok,
                )
            )
            if job.is_load and live.state == "loading":
                live.state = "running"
        self.m.on_step_end(StepEndContext(transfers))
        for transfer in transfers:
            if live := self.live.get(transfer.req_context.req_id):
                self.drop(live)

    def events(self) -> None:
        """Aborts, completions and preemptions between two steps."""
        for live in list(self.live.values()):
            spec, age = live.spec, self.run.now - live.spec.t
            if live.state == "finished":
                continue
            aborted = spec.abort is not None and age >= spec.abort
            if aborted or (live.state == "running" and live.ran >= spec.max_tokens):
                live.state = "finished"
                self.run.stats["aborts" if aborted else "finished"] += 1
            elif spec.preempt == age and live.state == "running":
                for job in self.jobs:  # its stores are flushed first
                    if job.live is live:
                        job.due = self.run.now
                live.state, live.offered = "waiting", 0
                self.preempted.append(spec.rid)
                self.run.stats["preemptions"] += 1

    def reset(self) -> None:
        """OffloadingConnectorScheduler._reset_cache."""
        for peer in self.p2p._sessions.values() if self.p2p else ():
            for request in peer._client._requests.values():
                if any(x.pending_fetch for x in request.loads.values()):
                    msg = "a cache reset aborts a fetch that was never sent"
                    raise Violation(3, "reset-before-handshake", msg)
        for live in list(self.live.values()):
            if live.state == "finished":
                if not live.signaled:
                    self.m.on_request_finished(self.ctx(live))
                self.run.gone[live.spec.rid] = self.live.pop(live.spec.rid)
        self.m.reset_cache()
        self.stale, self.jobs, self.fence = [*self.stale, *self.jobs], [], True
        for live in self.live.values():
            live.jobs.clear()
            live.plan, live.offered, live.state = [], 0, "waiting"
        self.m.on_step_end(StepEndContext())
        self.run.stats["resets"] += 1

    def poll(self) -> None:
        """A tier-poll round between steps."""
        self.m.poll_tiers()


def positions(keys) -> range:
    return range(16, 16 * len(keys) + 1, 16)


# -- invariants ----------------------------------------------------------------


class TierOracle:
    def __init__(self, run):
        self.run = run

    def check(self, node: Node) -> None:
        """Invariants 1, 2 and 4 against the manager's real state."""
        m, primary = node.m, node.primary
        pins: collections.Counter = collections.Counter()
        for job in node.jobs:
            if job.is_load:
                pins.update(job.keys)
        for state in m._req_state.values():
            pins.update(state.commit_pins)
        flying = set()
        for meta in m._jobs.values():
            job = meta.transfer_job
            if not job.is_promotion:
                pins.update(job.keys)
            elif not job.is_cancelled:
                flying.update(job.requested_keys)
        for by_request in m._pending_load_submissions.values():
            for entry in by_request.values():
                flying.update(entry.keys)
        if flying != m._inflight_promotion_keys:
            extra = len(m._inflight_promotion_keys - flying)
            msg = f"{extra} keys count as being promoted, but no job promotes them"
            raise Violation(5 if extra else 1, "promotion-keys-drift", msg)

        for peer in node.p2p._sessions.values() if node.p2p else ():
            for kid, request in peer._server._requests.items():
                for number, rnd in request.outbound.items():
                    if kid.startswith("peer") and rnd.demanded:
                        msg = f"{kid} round {number} waits for a store, but it was "
                        msg += "looked up: only the fetch timeout can end it"
                        raise Violation(5, "fetch-never-served", msg)

        chunks, evictable, writing = {}, 0, 0
        for key in self.run.universe:
            chunk = primary._policy.get(key)
            if chunk is None:
                continue
            cid, refs = chunk.chunk_id, chunk.ref_cnt
            if cid in chunks:
                msg = f"chunk {cid} holds two keys"
                raise Violation(2, "chunk-shared", msg, block=cid)
            chunks[cid] = key
            if not chunk.is_ready:
                writing += 1
                continue
            evictable += refs == 0
            if refs != pins[key]:
                tag = "pin-leak" if refs > pins[key] else "double-free"
                msg = f"chunk {cid} has ref_cnt {refs}, but {pins[key]} known readers"
                raise Violation(1 if refs > pins[key] else 2, tag, msg, block=cid)
            if bytes(node.view[cid]) != canary(key):
                msg = f"chunk {cid} is ready, but does not hold its key's KV"
                raise Violation(4, "phantom-hit", msg, block=cid)
        missing = [k for k in pins if primary._policy.get(k) is None]
        if missing:
            raise Violation(2, "pinned-key-gone", f"{len(missing)} pinned keys left")
        free, held = primary._free_list, primary._deferred_release_chunk_ids
        owned = [*free, *chunks, *held]
        if sorted(owned) != list(range(primary._num_allocated_chunks)):
            msg = f"free {free}, cached {sorted(chunks)}, held {sorted(held)}"
            raise Violation(2, "partition", msg)
        counted = (primary._num_evictable_cache_chunks,
                   primary._num_write_pending_chunks)  # fmt: skip
        if counted != (evictable, writing + len(held)):
            msg = f"counters {counted}, real {(evictable, writing + len(held))}"
            raise Violation(1, "counter-drift", msg)

    def check_drained(self, node: Node) -> None:
        """Invariants 1 and 5 once every request ended and faults stopped."""
        if node.live:
            live = next(iter(node.live.values()))
            msg = f"{live.spec.rid} is still {live.state} after {self.run.now} ticks"
            raise Violation(5, "stuck-request", msg, rid=live.spec.rid)
        m = node.m
        left = {
            name: len(getattr(m, name))
            for name in (
                "_jobs", "_req_state", "_deferred_releases", "_ready_lookups",
                "_pending_load_submissions", "_issued_lookups",
                "_inflight_promotion_keys", "_unallocated_promotion_keys",
                "_promotion_failed_requests",
            )
        }  # fmt: skip
        left["primary requests"] = len(node.primary._request_accesses)
        left["pinned chunks"] = (
            node.primary._num_chunks - node.primary.get_num_available_chunks()
        )
        for tier in node.storage:
            left[f"{tier.tier_type} requests"] = len(tier.open)
        if node.p2p:
            for name in (
                "_fetching", "_kv_to_req_ids", "_unbound_stores", "_retained",
                "_load_job_to_req_id", "_failed_req_ids", "_failed_serve_ctxs",
                "_finished_jobs",
            ):  # fmt: skip
                left[name] = len(getattr(node.p2p, name))
            for peer_id, s in node.p2p._sessions.items():
                if node.p2p._local_id not in self.run.net.nodes[peer_id].p2p._sessions:
                    continue  # the wire lost its goodbye; the next connect clears it
                left["client requests"] = len(s._client._requests)
                left["server requests"] = len(s._server._requests)
                left["server jobs"] = len(s._server._store_jobs)
        left = {name: n for name, n in left.items() if n}
        if left:
            msg = f"left behind once idle: {left}"
            raise Violation(1, f"leak {'+'.join(sorted(left))}", msg)


# -- a run ----------------------------------------------------------------------


class TierRun:
    """The counterpart of chaos_driver.Engine for these targets."""

    def __init__(self, plan):
        self.plan, self.now = plan, 0
        self.mem = self  # chaos_driver reads engine.mem.now
        self.clock = install_clock()
        self.plain = TierSpec("", 0, 0, [], 1)
        self.gone: dict[str, Live] = {}
        self.stats: collections.Counter = collections.Counter()
        self.trace: list[tuple] = []
        self.universe = sorted(
            {k for r in plan.reqs for k in chunk_keys(r.tenant, r.prompt)}
        )
        self.net = Network(self)
        p2p = plan.cfg.target == "vllm-p2p"
        self.nodes = [Node(self, i) for i in range(2 if p2p else 1)]
        self.oracle = TierOracle(self)
        plant(self)

    def world(self, everything=False) -> None:
        self.net.advance(everything)
        for node in self.nodes:
            for tier in node.storage:
                tier.advance(everything)

    def each(self, step, name, nodes=None) -> None:
        for node in nodes or self.nodes:
            self.trace.append((self.now, node.index, name))
            with node.lock:
                step(node)
                self.oracle.check(node)

    def tick(self) -> None:
        self.stats["ticks x nodes"] += len(self.nodes)
        for spec in self.plan.reqs:
            if spec.t == self.now:
                node = self.nodes[spec.node % len(self.nodes)]
                self.each(lambda n, s=spec: n.add(s), f"add {spec.rid}", [node])
        self.world()
        if self.net.controls:
            self.each(Node.poll, "poll")
            self.world()
        self.each(Node.schedule, "schedule")
        if self.net.controls:
            self.world()
            self.each(Node.poll, "poll")
        self.each(Node.complete, "complete")
        self.each(Node.events, "events")
        if self.now in self.plan.resets:
            self.reset(self.nodes[self.now % len(self.nodes)])
        self.now += 1
        self.clock.now += TICK_S

    def reset(self, node) -> None:
        """A cache reset blocks its engine; its peer and transfers go on."""
        others = [n for n in self.nodes if n is not node]
        self.clock.slept = 0

        def meanwhile():
            self.world(everything=self.clock.slept > 20)
            for other in others:
                with other.lock:
                    other.poll()

        self.clock.on_sleep = meanwhile
        try:
            self.each(Node.reset, "reset", [node])
        finally:
            self.clock.on_sleep = None

    def run(self) -> None:
        reqs = self.plan.reqs
        last = max(
            [r.t + (r.abort or 0) for r in reqs]
            + self.plan.resets
            + [w[1] for w in self.plan.backpressure]
        )
        # Past every P2P timeout, one after the other.
        idle = 0
        limit = last + (500 if self.net.controls else 60 + 20 * len(reqs))
        settle = 150 if self.net.controls else 40
        try:
            while self.now <= limit and idle < settle:
                self.tick()
                quiet = self.now > last and not any(
                    n.live or n.jobs for n in self.nodes
                )
                idle = idle + 1 if quiet else 0
            for node in self.nodes:
                self.oracle.check_drained(node)
            for node in self.nodes:
                self.reset(node)
                self.oracle.check_drained(node)
            for node in self.nodes:
                node.m.shutdown()
        except ChaosError as e:
            # The tier contract forbids these raises, so the manager may pass
            # them on. Only `--plant contract` counts them as findings.
            self.stats["escaped"] += 1
            if self.plan.cfg.plant == "contract":
                raise Violation(3, f"escape {e}", str(e)) from e
        except Violation:
            raise
        except Exception as e:
            frames = traceback.extract_tb(e.__traceback__)
            where = [f for f in frames if "kv_offload" in f.filename] or frames
            path = where[-1].filename.replace(os.sep, "/").partition("vllm/v1/")[2]
            tag = f"{type(e).__name__} in {path}:{where[-1].name}"
            msg = f"{type(e).__name__}: {e} ({path}:{where[-1].lineno})"
            raise Violation(3, tag, msg) from e


def plant(run) -> None:
    """Break one step of the real managers, to show that the oracle notices."""
    name = run.plan.cfg.plant
    for node in run.nodes:
        m, primary = node.m, node.primary
        if name == "keep-pins":  # a finished store never unpins its chunks
            primary.complete_read = lambda keys, ctx: None
        elif name == "publish-failed":  # a failed promotion becomes a hit
            real = primary.complete_write
            primary.complete_write = lambda k, p, c, ok=True, real=real: real(k, p, c)
        elif name == "forget-nothing":  # its keys count as in flight forever
            m._forget_promotions = lambda keys: None
        elif name == "free-early":  # ignore that the tier may still write
            real_defer = primary.defer_write_release

            def defer(keys, real=real_defer, p=primary):
                ids = real(keys)
                p.release_deferred_write(ids)
                return []

            primary.defer_write_release = defer
        elif name == "sticky-hit":  # a tier still claims chunks it cannot load
            for tier in node.storage:
                tier.sticky = True


def make_plan(plan_type, seed: int, cfg, steps: int):
    if "on_request_keys" not in vars(tm.TieringOffloadingManager):
        raise SystemExit("These targets need vLLM main at a2bf3a188 or later.")
    rng = random.Random(seed)
    p2p = cfg.target == "vllm-p2p"
    reqs, t = [], 0
    for i in range(max(2, steps // 4)):
        t += rng.choice((0, 0, 1, 1, 2, 3, 6))
        family, shared = rng.randrange(3), rng.randrange(cfg.num_blocks)
        tail = rng.randrange(0, 4)
        prompt = [family * 100 + k for k in range(max(1, shared))]
        prompt += [1000 + 10 * rng.randrange(4) + k for k in range(tail)]
        spec = TierSpec(f"r{i}", t, rng.randrange(2), prompt, rng.randrange(1, 6))
        if rng.random() < 0.3:
            spec.abort = rng.randrange(12)
        if rng.random() < 0.6:
            spec.remote = rng.randrange(1, len(prompt) + 1)
        spec.load_delay = rng.choice((0, 1, 1, 2, 4, 9))
        if p2p and rng.random() < 0.02:
            spec.load_delay = 25  # outlives the load and abort-ack timeouts
        spec.store_delay = rng.choice((1, 1, 2, 4, 9))
        spec.load_fail = rng.randrange(4) if rng.random() < 0.25 else None
        spec.store_fail = rng.random() < 0.15
        spec.hold = rng.choice((0, 1, 5))
        spec.late_alloc = rng.random() < 0.4
        spec.defers = rng.choice((0, 0, 0, 1, 3))
        spec.tier = rng.randrange(2)
        spec.preempt = rng.randrange(10) if rng.random() < 0.2 else None
        spec.unscheduled = rng.choice((0, 0, 0, 2, 5))
        spec.kv = rng.randrange(4)
        if p2p:
            spec.node = rng.randrange(2)
            spec.role = rng.choice(("", "P", "D", "S", "S", "S"))
        if cfg.async_scheduling and rng.random() < 0.03:
            spec.raises = rng.choice(HOOKS)
        if p2p and reqs and rng.random() < 0.6:
            twin = rng.choice(reqs[-4:])  # the peer has, or is computing, its KV
            spec.tenant, spec.node = twin.tenant, 1 - twin.node
            spec.prompt = [*twin.prompt[: rng.randrange(1, 14)], *spec.prompt[-tail:]]
            spec.prompt = list(dict.fromkeys(spec.prompt))
            spec.role, spec.abort = "S", spec.abort if rng.random() < 0.5 else None
            if twin.role == "P":
                spec.role, spec.kv, spec.prompt = "D", twin.kv, list(twin.prompt)
        elif p2p and reqs and rng.random() < 0.4:
            twin = rng.choice(reqs[-3:])  # n > 1 or a batched prompt: a shared id
            spec.node, spec.role, spec.kv = twin.node, twin.role, twin.kv
            spec.tenant = twin.tenant
            spec.prompt = [*twin.prompt[: rng.randrange(1, 14)], *spec.prompt[-tail:]]
            spec.prompt = list(dict.fromkeys(spec.prompt))
        reqs.append(spec)
    plan = plan_type(cfg, reqs, seed=seed)
    if rng.random() < 0.5:
        plan.resets = sorted(rng.sample(range(t + 4), k=min(t + 4, 3)))
    if p2p and rng.random() < 0.5:
        start = rng.randrange(t + 1)
        plan.backpressure = [[start, start + rng.randrange(1, 30)]]
    elif p2p:
        starts = sorted(rng.sample(range(t + 1), k=min(t + 1, 6)))
        plan.backpressure = [[a, a + rng.choice((2, 4))] for a in starts]
    return plan


def vary(cfg, seed: int):
    """Tight CPU tiers; `async_scheduling` stands for injected hook exceptions,
    `swa` for the ARC policy and `zeroing` for a storage tier behind P2P."""
    rng = random.Random(seed ^ 0x71E5)
    return dataclasses.replace(
        cfg,
        num_blocks=rng.randrange(4, 13),
        async_scheduling=rng.random() < 0.25,
        swa=rng.random() < 0.3,
        zeroing=cfg.target == "vllm-p2p" and rng.random() < 0.4,
        latency=rng.choice((0, 0, 1, 2, 3)) if cfg.target == "vllm-p2p" else 0,
    )


def run_plan(plan):
    run = TierRun(plan)
    try:
        return run.run(), run
    except Violation as v:
        return v, run


def report(v: Violation, plan, run: TierRun) -> str:
    lines = [f"VIOLATION inv={v.inv} [{v.tag}]\n  {v.msg}"]
    lines += [f"  seed={plan.seed} tick={run.now} {plan.cfg}"]
    lines += [f"  resets={plan.resets} windows={plan.backpressure}"]
    defaults = vars(run.plain)
    for r in plan.reqs[:12]:
        shown = {k: x for k, x in vars(r).items() if x != defaults[k] or k == "t"}
        lines.append(f"    {shown}")
    return "\n".join([*lines, f"  last calls: {run.trace[-6:]}"])
