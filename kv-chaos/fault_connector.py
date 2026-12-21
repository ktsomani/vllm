# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fault injection at vLLM's own connector boundaries.

* ChaosOffloadWorker sits under the real OffloadingConnector (scheduler, manager
  and worker halves), replacing only the device copy engine.
* FaultConnector is a complete KVConnectorBase_V1: remote loads (sync or async),
  asynchronous sends, deferred lookups, block- and request-level load failures.
* NixlWorkerSim stands in for the NIXL transport under the real NIXL scheduler.

Fault timing comes from the request's ReqSpec, never from a shared PRNG draw, so
dropping one request while shrinking leaves the others' faults unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from canary_pool import CanaryPool, TokenStream, Transfer

from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorTransferResults,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading import worker as _ow
from vllm.v1.kv_offload.base import OffloadingWorker, TransferResult
from vllm.v1.request import RequestStatus

COMPLETED = (RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED)


@dataclass
class ReqSpec:
    rid: str
    t: int  # arrival tick
    tenant: int
    prompt: list[int]
    max_tokens: int
    abort: int | None = None  # ticks after arrival
    abort_late: bool = False  # between a step's execution and its update
    remote: int = 0  # prompt tokens a remote store holds (FaultConnector)
    sync: bool = False  # that load runs inside the step
    defers: int = 0  # lookups answered "ask again later"
    load_delay: int = 1
    load_fail: int | None = None  # corrupt loaded blocks from this index on
    store_delay: int = 1
    store_fail: bool = False
    send_delay: int | None = None  # hold blocks for a send after finishing
    role: str = ""  # NIXL: "P" prefills for a peer, "D" pulls from one


@dataclass
class World:
    """What the injected components share with the driver for one run."""

    mem: CanaryPool
    specs: dict[str, ReqSpec]
    streams: dict[str, TokenStream]
    plant: str = ""  # a deliberately planted bug, for calibration
    scheduler: object = None
    offload_scheduler: object = None
    lookups: dict[str, list] = field(default_factory=dict)  # recorded for replay
    holds: dict[str, bool] = field(default_factory=dict)

    def table(self, rid):
        return self.scheduler.kv_cache_manager.get_block_ids(rid)

    def load(self, rid, per_group, end, unordered=True) -> Transfer:
        """Submit a load of `rid`'s true KV into {group: [(index, block id)]}."""
        spec, bs = self.specs[rid], self.mem.block_size
        blocks, payload = [], []
        for group, items in per_group.items():
            for idx, bid in items:
                blocks.append(bid)
                payload.append(
                    [
                        self.streams[rid].canary(group, p) if p < end else -1
                        for p in range(idx * bs, (idx + 1) * bs)
                    ]
                )
        bad = spec.load_fail
        bad = None if bad is None else min(bad, max(len(blocks) - 1, 0))
        due = self.mem.now + spec.load_delay
        transfer = Transfer("load", rid, due, blocks, payload, rid, bad)
        self.mem.submit(transfer, unordered)
        return transfer


WORLD: World | None = None  # connectors are built by vLLM, so pass it globally


def _noop(self, *args, **kwargs) -> None:
    """A connector hook with nothing to do."""


# -- real OffloadingConnector, fake copy engine -----------------------------

# The worker resolves GPU block ids to raw pointers. The canary pool is addressed
# by block id, so hand the spec through unchanged.
_ow.resolve_device_pointers = lambda spec, kv_caches: spec


class ChaosOffloadWorker(OffloadingWorker):
    def __init__(self, world: World):
        self.w = world

    def _submit(self, kind, job_id, gpu, cpu, delay, bad) -> bool:
        gpu, cpu = gpu.block_ids.tolist(), cpu.block_ids.tolist()
        assert len(gpu) == len(cpu)
        bad = None if bad is None else min(bad, len(gpu) - 1)
        rid, due = self._spec(job_id).rid, self.w.mem.now + delay
        self.w.mem.submit(Transfer(kind, rid, due, gpu, cpu, job_id, bad))
        return True

    def _spec(self, job_id) -> ReqSpec:
        return self.w.specs[self.w.offload_scheduler._job_statuses[job_id].req_id]

    def submit_store(self, job_id, device_ptrs, dst_spec) -> bool:
        spec = self._spec(job_id)
        bad = 0 if spec.store_fail else None
        return self._submit(
            "store", job_id, device_ptrs, dst_spec, spec.store_delay, bad
        )

    def submit_load(self, job_id, src_spec, device_ptrs, expedited=False) -> bool:
        spec = self._spec(job_id)
        # A failed expedited load is fatal to the engine by design: never inject.
        bad = None if expedited else spec.load_fail
        return self._submit("load", job_id, device_ptrs, src_spec, spec.load_delay, bad)

    def get_finished(self) -> list[TransferResult]:
        silent = self.w.plant == "silent-fail"
        return [
            TransferResult(t.key, t.bad_from is None or silent)
            for t in self.w.mem.take_landed(int)
        ]

    def wait(self, job_ids) -> None:
        for transfer in [t for t in self.w.mem.inflight if t.key in job_ids]:
            self.w.mem.land(transfer)

    # Compute is ordered after these transfers, so none can outlive this call.
    make_compute_wait = wait


# -- a full connector with every fault --------------------------------------


class TransferReporter:
    """Turns landed transfers into the completions and failures workers report."""

    by_block = False  # block ids are ambiguous across cache groups

    def get_transfer_results(self, finished_req_ids):
        results, self._bad_blocks = KVConnectorTransferResults(), set()
        for tr in self.w.mem.take_landed(str):
            failed = tr.bad_from is not None and self.w.plant != "silent-fail"
            if tr.kind == "send":
                if self.w.plant != "lost-send":
                    results.finished_sending.add(tr.rid)
            elif self.w.specs[tr.rid].sync:
                if failed:
                    results.failed_sync_recving.add(tr.rid)
            else:
                results.finished_recving.add(tr.rid)
                if failed and self.by_block:
                    self._bad_blocks.update(tr.blocks[tr.bad_from :])
                elif failed:
                    results.failed_recving.add(tr.rid)
        return results

    def get_block_ids_with_load_errors(self):
        return self._bad_blocks


@dataclass
class FaultMetadata(KVConnectorMetadata):
    loads: list = field(default_factory=list)  # (rid, {group: items}, end, sync)
    sends: list = field(default_factory=list)  # (rid, block ids)


class FaultConnector(TransferReporter, KVConnectorBase_V1, SupportsHMA):
    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self.w = WORLD
        self._pending = FaultMetadata()
        self._computed: dict[str, int] = {}
        self._defers: dict[str, int] = {}
        self._loaded: set[str] = set()  # one remote load per request, as NIXL does
        self.by_block = len(kv_cache_config.kv_cache_groups) == 1

    # scheduler side

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        rid, spec = request.request_id, self.w.specs[request.request_id]
        self._computed[rid] = num_computed_tokens
        result = (0, False)
        if self._defers.setdefault(rid, spec.defers) > 0:
            self._defers[rid] -= 1
            result = (None, False)
        elif rid not in self._loaded:
            end, bs = spec.remote, self.w.mem.block_size
            if spec.sync:  # a synchronous hit must leave a token to compute
                end = min(end, request.num_tokens - 1) // bs * bs
            if end > num_computed_tokens:
                result = (end - num_computed_tokens, not spec.sync)
        self.w.lookups.setdefault(rid, []).append(result)
        return result

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if not num_external_tokens:
            return
        rid, bs = request.request_id, self.w.mem.block_size
        start = self._computed[rid]
        end = start + num_external_tokens
        per_group = {
            group: [
                (i, table[i].block_id)
                for i in range(start // bs, -(-end // bs))
                if not table[i].is_null
            ]
            for group, table in enumerate(blocks.blocks)
        }
        self._loaded.add(rid)
        self._pending.loads.append((rid, per_group, end, self.w.specs[rid].sync))

    def build_connector_meta(self, scheduler_output):
        meta, self._pending = self._pending, FaultMetadata()
        return meta

    def request_finished_all_groups(self, request, block_ids):
        rid = request.request_id
        hold = (
            self.w.specs[rid].send_delay is not None
            and request.status in COMPLETED
            and any(any(group) for group in block_ids)
        )
        if hold:
            self._pending.sends.append((rid, [b for g in block_ids for b in g if b]))
        self.w.holds[rid] = hold
        return hold, None

    # worker side

    def start_load_kv(self, forward_context, **kwargs):
        meta, mem = self._get_connector_metadata(), self.w.mem
        for rid, per_group, end, sync in meta.loads:
            transfer = self.w.load(rid, per_group, end, unordered=not sync)
            if sync:
                mem.land(transfer)
        for rid, blocks in meta.sends:
            due = mem.now + self.w.specs[rid].send_delay
            mem.submit(Transfer("send", rid, due, blocks, [], rid))

    wait_for_layer_load = save_kv_layer = wait_for_save = _noop


KVConnectorFactory.register_connector("FaultConnector", __name__, "FaultConnector")


# -- the NIXL transport, under the real NIXL scheduler ------------------------


class NixlWorkerSim(TransferReporter):
    """Follows nixl/pull_worker.py: reads, notifications, and send leases."""

    def __init__(self, world: World):
        self.w = world
        self.process: set[str] = set()
        self.meta = None

    handle_preemptions = wait_for_save = build_connector_worker_meta = _noop

    def bind_connector_metadata(self, meta):
        self.meta = meta

    clear_connector_metadata = _noop

    def start_load_kv(self, forward_context, **kwargs):
        w, meta = self.w, self.meta
        for rid, req in meta.reqs_to_recv.items():
            if not (req.awaiting_kvs or any(req.local_block_ids)):
                continue  # only tells the peer to free its blocks
            where = [{b: i for i, b in enumerate(g) if b} for g in w.table(rid)]
            per_group = {
                g: [(where[g][b], b) for b in ids if b]
                for g, ids in enumerate(req.local_block_ids)
            }
            w.load(rid, per_group, len(w.specs[rid].prompt))
        self.process |= meta.reqs_in_batch
        for rid in meta.reqs_not_processed:
            self.process.discard(rid)
            # The real worker asserts this too.
            assert not any(t.rid == rid and t.kind == "send" for t in w.mem.inflight)
        for rid, expiry in meta.reqs_to_send.items():
            if rid in self.process:
                self.process.discard(rid)
                delay, lease = w.specs[rid].send_delay, expiry - meta.scheduler_clock
                due = w.mem.now + int(lease if delay is None else min(delay, lease))
                blocks = [b for g in w.table(rid) for b in g if b]
                w.mem.submit(Transfer("send", rid, due, blocks, [], rid))
