# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# ruff: noqa: E402
"""Seeded workloads against vLLM's real scheduler, KV cache manager and connectors.

python kv-chaos/chaos_driver.py --target-connector offloading --runs 200
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import logging
import os
import random
import subprocess
import sys
import time
import traceback
import types

HERE = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0":
    # Set order decides some scheduler iteration, so pin it before anything loads.
    env = {**os.environ, "PYTHONHASHSEED": "0"}
    sys.exit(subprocess.call([sys.executable, *sys.argv], env=env))
sys.path[:0] = [p for p in (HERE, os.path.dirname(HERE)) if p not in sys.path]
os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
if sys.platform == "win32":
    import vllm_win_cpu  # noqa: F401  (see windows/setup.ps1)

import fault_connector as fc
import tier_chaos
from canary_pool import BAD_TOKEN, DIRTY, ZERO, CanaryPool, TokenStream, Violation
from oracle import Oracle

from tests.v1.kv_connector.unit import utils as vu
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
    base_scheduler,
    pull_scheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

logging.disable(logging.CRITICAL)
CONNECTORS = ("offloading", "fault", "multi", "nixl")
TARGETS = (*CONNECTORS, *tier_chaos.TARGETS)
BLOCK_SIZE = 4
SWA_WINDOW = 8


@dataclasses.dataclass
class Config:
    target: str = "offloading"
    num_blocks: int = 24
    async_scheduling: bool = False
    swa: bool = False
    policy: str = "recompute"
    zeroing: bool = False
    max_batch: int = 16  # tokens per step; small enough to chunk prefills
    max_seqs: int = 6
    cpu_chunks: int = 12
    preempt_store: bool = False
    plant: str = ""
    latency: int = 0  # ticks a message between P2P engines takes


@dataclasses.dataclass
class Plan:
    cfg: Config
    reqs: list[fc.ReqSpec]
    resets: list[int] = dataclasses.field(default_factory=list)
    backpressure: list[list[int]] = dataclasses.field(default_factory=list)
    seed: int = 0


def fits(plan: Plan) -> bool:
    """Every request can run alone: a stuck one is then never just too large."""
    if plan.cfg.target in tier_chaos.TARGETS:
        return plan.cfg.num_blocks > 0
    groups = 2 if plan.cfg.swa else 1
    longest = max(len(r.prompt) + r.max_tokens for r in plan.reqs)
    return groups * -(-longest // BLOCK_SIZE) <= plan.cfg.num_blocks - 2


def make_plan(seed: int, cfg: Config, steps: int) -> Plan:
    if cfg.target in tier_chaos.TARGETS:
        return tier_chaos.make_plan(Plan, seed, cfg, steps)
    rng = random.Random(seed)
    # Any single request must fit an otherwise empty pool.
    max_len = (cfg.num_blocks - 2) // (2 if cfg.swa else 1) * BLOCK_SIZE
    reqs: list[fc.ReqSpec] = []
    t = 0
    for i in range(max(2, steps // 4)):
        t += rng.choice((0, 0, 1, 1, 2, 4, 9))
        if t >= steps:
            break
        # Few prefix families and few tails: overlapping and identical prompts.
        family, shared, tail = rng.randrange(3), rng.randrange(25), rng.randrange(1, 14)
        first = 50 * (1 + rng.randrange(5)) if rng.random() < 0.7 else 1000 + 50 * i
        prompt = [10 * (family + 1) + k % 7 for k in range(shared)]
        prompt = (prompt + [first + k for k in range(tail)])[: max_len - 12]
        spec = fc.ReqSpec(f"r{i}", t, rng.randrange(2), prompt, rng.randrange(1, 12))
        if rng.random() < 0.3:
            spec.abort, spec.abort_late = rng.randrange(14), rng.random() < 0.5
        spec.load_delay = rng.choice((1, 1, 2, 4, 8, 15))
        spec.store_delay = rng.choice((1, 2, 4, 8, 15))
        spec.load_fail = rng.randrange(5) if rng.random() < 0.2 else None
        spec.store_fail = rng.random() < 0.1
        if cfg.target in ("fault", "multi"):
            if rng.random() < 0.6:
                whole = len(prompt) // BLOCK_SIZE * BLOCK_SIZE
                spec.remote = min(rng.choice((len(prompt), whole, 4, 8)), len(prompt))
            spec.sync = rng.random() < 0.3
            spec.defers = rng.choice((0, 0, 0, 1, 3))
            spec.send_delay = rng.randrange(1, 16) if rng.random() < 0.4 else None
        elif cfg.target == "nixl":
            spec.role = rng.choice(("", "P", "D", "D"))
            if spec.role == "P":
                spec.max_tokens = 1
                spec.send_delay = rng.choice((None, 1, 3, 8, 15))  # None: lease out
        reqs.append(spec)
    plan = Plan(cfg, reqs, seed=seed)
    if rng.random() < 0.4:
        plan.resets = sorted(rng.sample(range(steps), k=min(steps, 3)))
    if cfg.target in ("offloading", "multi") and rng.random() < 0.5:
        start = rng.randrange(steps)
        plan.backpressure = [[start, start + rng.randrange(1, 12)]]
    return plan


def connector_config(cfg: Config) -> dict:
    """KVTransferConfig arguments of the target connector."""
    extra = {
        "spec_name": "CPUOffloadingSpec",
        "cpu_bytes_to_use": cfg.cpu_chunks * 4096,
    }
    if cfg.preempt_store:
        extra["store_trigger"] = "on_preemption"
    else:
        extra["offload_prompt_only"] = False
    both = {"kv_role": "kv_both"}
    offload = {
        "kv_connector": "OffloadingConnector",
        "kv_connector_extra_config": extra,
    }
    fault = {
        "kv_connector": "FaultConnector",
        "kv_connector_module_path": "fault_connector",
    }
    children = {"connectors": [offload | both, fault | both]}
    multi = {"kv_connector": "MultiConnector", "kv_connector_extra_config": children}
    nixl = {"kv_connector": "NixlConnector"}
    return dict(zip(CONNECTORS, (offload, fault, multi, nixl)))[cfg.target] | both


_configs: dict[str, object] = {}


def build_scheduler(cfg: Config):
    """Build the real scheduler, with its real connector, on a starved pool."""
    key = repr(cfg)
    if key not in _configs:
        vllm_config = vu.create_vllm_config(
            block_size=BLOCK_SIZE,
            max_num_batched_tokens=cfg.max_batch,
            max_num_seqs=cfg.max_seqs,
            max_model_len=512,
            disable_hybrid_kv_cache_manager=False,
        )
        # The CPU platform forces this off while the config is built.
        vllm_config.scheduler_config.async_scheduling = cfg.async_scheduling
        vllm_config.kv_transfer_config = KVTransferConfig(
            **connector_config(cfg),
            engine_id="chaos",
            kv_load_failure_policy=cfg.policy,
        )
        _configs[key] = vllm_config
    kv_cache_config = vu.make_kv_cache_config(
        BLOCK_SIZE, swa_enabled=cfg.swa, sw_size=SWA_WINDOW, num_blocks=cfg.num_blocks
    )
    kv_cache_config.needs_kv_cache_zeroing = cfg.zeroing
    scheduler = vu.create_scheduler(_configs[key], cfg.num_blocks, kv_cache_config)
    return scheduler, _configs[key], kv_cache_config


class Engine:
    """EngineCore's stepping (step / step_with_batch_queue) over a canary worker."""

    def __init__(self, plan: Plan):
        self.plan, self.cfg = plan, plan.cfg
        self.mem = CanaryPool(self.cfg.num_blocks, BLOCK_SIZE)
        self.streams = {r.rid: TokenStream(r.tenant, r.prompt) for r in plan.reqs}
        specs = {r.rid: r for r in plan.reqs}
        self.world = fc.World(self.mem, specs, self.streams, self.cfg.plant)
        fc.WORLD = self.world
        # NIXL leases count in ticks, not wall time.
        clock = types.SimpleNamespace(perf_counter=lambda: float(self.mem.now))
        base_scheduler.time = pull_scheduler.time = clock
        init_none_hash(sha256)
        self.hasher = get_request_block_hasher(BLOCK_SIZE, sha256)
        self.s, vllm_config, kv_cache_config = build_scheduler(self.cfg)
        self.world.scheduler = self.s
        self.backpressured = False
        self.worker = self._build_worker(vllm_config, kv_cache_config)
        self.oracle = Oracle(self.s, self.mem, self.streams)
        self.queue: collections.deque = collections.deque()  # unprocessed steps
        self.depth = vllm_config.max_concurrent_batches
        self.trace: list[tuple] = []  # every scheduler-side call, for replay
        self.stats: collections.Counter = collections.Counter()

    def _build_worker(self, vllm_config, kv_cache_config):
        if self.cfg.target == "nixl":
            return fc.NixlWorkerSim(self.world)
        cls = KVConnectorFactory.get_connector_class(vllm_config.kv_transfer_config)
        worker = cls(vllm_config, KVConnectorRole.WORKER, kv_cache_config)
        pairs = [(self.s.connector, worker)]
        if isinstance(worker, MultiConnector):
            pairs = zip(self.s.connector._connectors, worker._connectors)
        for scheduler_side, worker_side in pairs:
            if isinstance(worker_side, OffloadingConnector):
                self.world.offload_scheduler = scheduler_side.connector_scheduler
                worker_side.connector_worker.worker = fc.ChaosOffloadWorker(self.world)
                worker_side.connector_worker._kv_caches = None
                manager = scheduler_side.connector_scheduler.manager
                real = manager.prepare_store
                manager.prepare_store = lambda *a, real=real, **k: (
                    None if self.backpressured else real(*a, **k)
                )
        return worker

    def add(self, spec: fc.ReqSpec) -> None:
        params = None
        if spec.role == "P":
            params = {"do_remote_decode": True, "do_remote_prefill": False}
        elif spec.role == "D":
            params = dict(
                do_remote_prefill=True, do_remote_decode=False, remote_host="peer",
                remote_port=1, remote_engine_id="peer", remote_block_ids=[[1]],
                remote_request_id=f"peer-{spec.rid}", tp_size=1,
            )  # fmt: skip
        call = ("add", spec.rid, spec.prompt, spec.max_tokens, spec.tenant, params)
        self.trace.append(call)
        request = Request(
            request_id=spec.rid,
            prompt_token_ids=list(spec.prompt),
            sampling_params=SamplingParams(max_tokens=spec.max_tokens, ignore_eos=True),
            pooling_params=None,
            arrival_time=float(self.mem.now),
            cache_salt=f"tenant{spec.tenant}",
            block_hasher=self.hasher,
        )
        request.kv_transfer_params = dict(params) if params else None
        self.s.add_request(request)

    def abort(self, late: bool) -> None:
        now = self.mem.now
        rids = [
            r.rid
            for r in self.plan.reqs
            if r.abort is not None and r.t + r.abort == now and r.abort_late == late
        ]
        for rid in rids:
            request = self.s.requests.get(rid)
            if request is not None and not request.is_finished():
                self.trace.append(("abort", rid))
                self.s.finish_requests(rid, RequestStatus.FINISHED_ABORTED)
                if self.cfg.plant == "early-free":  # even if a load is in flight
                    self.s.kv_cache_manager.free(request)
                self.stats["aborts"] += 1

    def reset(self) -> None:
        """Preempt everything. vLLM documents this as unsupported while blocks are
        pinned by a transfer or an unprocessed step, so only do it when legal."""
        pinned = any(r.is_finished() for r in self.s.requests.values())
        if pinned or self.queue or self.s.kv_holding_waiting:
            return
        self.trace.append(("reset",))
        self.s.reset_prefix_cache(reset_running_requests=True)
        self.stats["resets"] += 1

    def execute(self, out) -> tuple:
        """One worker step, in the order worker/gpu/model_runner.py performs it."""
        meta, worker, mem = out.kv_connector_metadata, self.worker, self.mem
        if self.cfg.plant == "no-flush" and hasattr(meta, "jobs_to_flush"):
            meta.jobs_to_flush = set()
        touched: dict[int, str] = {}
        steps = []
        for rid, n in out.num_scheduled_tokens.items():
            request, table = self.s.requests[rid], self.world.table(rid)
            start = request.num_computed_tokens - n
            steps.append((rid, start, n, table, request.is_prefill_chunk))
            for group in range(len(table)):
                first = self.oracle.first_read(group, start) // BLOCK_SIZE
                used = table[group][first : (start + n - 1) // BLOCK_SIZE + 1]
                touched.update((b, rid) for b in used if b)
            self.stats["preemptions"] += request.num_preemptions > 0 and start == 0
        mem.step_blocks.append(touched)

        worker.handle_preemptions(meta)
        for bid in out.new_block_ids_to_zero or ():
            mem.fill(bid, [ZERO] * BLOCK_SIZE, "zeroing")
        for copy in out.kv_cache_block_copies or ():
            cells = list(mem.blocks[copy.src_block_id].cells)
            mem.fill(copy.dst_block_id, cells, "copy-on-write")
        worker.bind_connector_metadata(meta)
        sync_failed = False
        if out.has_sync_kv_loads:
            worker.start_load_kv(None)
            sync_failed = (
                any(
                    t.kind == "load"
                    and t.bad_from is not None
                    and t.key == t.rid
                    and self.world.specs[t.rid].sync
                    for t in mem.landed
                )
                and self.cfg.plant != "silent-fail"
            )
        excused = sync_failed or any(entry[2] for entry in self.queue)
        sampled = {}
        for rid, start, n, table, is_chunk in steps:
            ok = self.oracle.check_read(rid, table, start, excused)
            self._write_kv(rid, start, n, table, ok)
            token = self.streams[rid].token(start + n) if ok else BAD_TOKEN
            sampled[rid] = [] if is_chunk else [token]
        if not out.has_sync_kv_loads:
            worker.start_load_kv(None)
        worker.wait_for_save()
        results = worker.get_transfer_results(out.finished_req_ids)
        kv_out = KVConnectorOutput(
            finished_sending=results.finished_sending,
            finished_recving=results.finished_recving,
            failed_recving=results.failed_recving,
            failed_sync_recving=results.failed_sync_recving,
            invalid_block_ids=worker.get_block_ids_with_load_errors(),
            kv_connector_worker_meta=worker.build_connector_worker_meta(),
        )
        worker.clear_connector_metadata()
        self.stats["loads"] += len(results.finished_recving)
        self.stats["sends"] += len(results.finished_sending)
        failed = results.failed_recving | results.failed_sync_recving
        self.stats["failed loads"] += len(failed) or bool(kv_out.invalid_block_ids)
        output = ModelRunnerOutput(
            req_ids=list(sampled),
            sampled_token_ids=list(sampled.values()),
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=None,
            kv_connector_output=kv_out,
        )
        return out, output, sync_failed

    def _write_kv(self, rid, start, n, table, ok) -> None:
        for group, blocks in enumerate(table):
            for idx in range(start // BLOCK_SIZE, (start + n - 1) // BLOCK_SIZE + 1):
                first = idx * BLOCK_SIZE
                span = range(max(start, first), min(start + n, first + BLOCK_SIZE))
                canary = self.streams[rid].canary
                cells = {p - first: canary(group, p) if ok else DIRTY for p in span}
                if blocks[idx]:
                    self.mem.write(blocks[idx], cells, f"{rid}'s forward")

    def update(self) -> None:
        out, output, _ = self.queue[0]
        self.abort(late=True)
        tokens = dict(zip(output.req_ids, output.sampled_token_ids))
        self.trace.append(("update", tokens, output.kv_connector_output))
        self.s.update_from_output(out, output)
        self.queue.popleft()
        self.mem.step_blocks.popleft()

    def tick(self) -> None:
        now = self.mem.now
        for spec in self.plan.reqs:
            if spec.t == now:
                self.add(spec)
        self.abort(late=False)
        if now in self.plan.resets:
            self.reset()
        pressed = any(a <= now < b for a, b in self.plan.backpressure)
        if pressed != self.backpressured:
            self.trace.append(("backpressure", pressed))
            self.backpressured = pressed
        self.mem.advance()
        if self.s.should_schedule():
            self.trace.append(("schedule",))
            out = self.s.schedule()
            self.queue.append(self.execute(out))
            more = out.total_num_scheduled_tokens > 0 or self.s.should_schedule()
            if len(self.queue) >= self.depth or not more:
                self.update()
        elif self.queue:
            self.update()
        self.abort(late=True)  # those update() did not already deliver
        self.oracle.check()
        self.mem.now += 1

    def run(self) -> None:
        """Run every event, then drain without faults. Raises Violation."""
        reqs = self.plan.reqs
        last = max((r.t + (r.abort or 0) for r in reqs), default=0)
        work = (r.load_delay + r.store_delay + r.max_tokens + 30 for r in reqs)
        drain = 80 + sum(work)
        try:
            while self.mem.now <= last + drain:
                self.tick()
                idle = not (self.s.requests or self.queue or self.mem.inflight)
                if self.mem.now > last and idle and not self.s.should_schedule():
                    break
            while self.queue:
                self.update()
            self.oracle.check()
            self.oracle.check_drained(drain)
        except Exception as e:  # any vLLM assertion or error is a finding
            if isinstance(e, Violation):
                raise
            where = traceback.extract_tb(e.__traceback__)[-1]
            path = os.path.relpath(where.filename, os.path.dirname(HERE))
            path = path.replace(os.sep, "/")
            tag = f"{type(e).__name__} in {path}:{where.name}"
            msg = f"{type(e).__name__}: {e} ({path}:{where.lineno})"
            raise Violation("crash", tag, msg) from e


def run_plan(plan: Plan) -> tuple[Violation | None, Engine]:
    if plan.cfg.target in tier_chaos.TARGETS:
        return tier_chaos.run_plan(plan)
    engine = Engine(plan)
    try:
        return engine.run(), engine
    except Violation as v:
        return v, engine


def report(v: Violation, plan: Plan, engine: Engine) -> str:
    if plan.cfg.target in tier_chaos.TARGETS:
        return tier_chaos.report(v, plan, engine)
    bid, rid = v.where.get("block"), v.where.get("rid")
    lines = [
        f"VIOLATION inv={v.inv} [{v.tag}]\n  {v.msg}",
        f"  seed={plan.seed:#018x} tick={engine.mem.now} req={rid} block={bid}",
        f"  {plan.cfg}",
    ]
    if bid:
        lines.append(f"  history of block {bid}:")
        lines += [f"    {event}" for event in engine.mem.blocks[bid].log]
    lines += ["  last scheduler calls:"]
    lines += [f"    {str(call)[:220]}" for call in engine.trace[-6:]]
    return "\n".join(lines)


def vary(cfg: Config, seed: int, args) -> Config:
    """Unless pinned on the command line, let the seed pick the mode."""
    if cfg.target in tier_chaos.TARGETS:
        return tier_chaos.vary(cfg, seed)
    rng = random.Random(seed ^ 0x5EED)
    modes = {"async_scheduling": rng.random() < 0.5, "swa": rng.random() < 0.5}
    pinned = {name: getattr(args, name) for name in modes}
    modes |= {name: value for name, value in pinned.items() if value is not None}
    return dataclasses.replace(
        cfg,
        **modes,
        zeroing=rng.random() < 0.3,
        policy=args.policy or rng.choice(("recompute", "recompute", "fail")),
        preempt_store=cfg.target == "offloading" and rng.random() < 0.2,
        cpu_chunks=rng.choice((6, 16, 64)),
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=lambda s: int(s, 0), default=0, help="first seed")
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--steps", type=int, default=80, help="ticks of arrivals per run")
    p.add_argument("--num-blocks", type=int, default=24)
    p.add_argument("--target-connector", choices=TARGETS, default="offloading")
    p.add_argument("--async-scheduling", action=argparse.BooleanOptionalAction)
    p.add_argument("--swa", action=argparse.BooleanOptionalAction)
    p.add_argument("--policy", choices=("recompute", "fail"))
    p.add_argument(
        "--plant", default="", help="lost-send, early-free, silent-fail, no-flush"
    )
    p.add_argument("--time-limit", type=float, help="seconds")
    p.add_argument("--keep-going", action="store_true", help="collect every signature")
    p.add_argument("--shrink", metavar="FILE", help="minimize; write a pytest here")
    args = p.parse_args()

    base = Config(args.target_connector, args.num_blocks, plant=args.plant)
    started, ticks, runs = time.perf_counter(), 0, 0
    stats: collections.Counter = collections.Counter()
    found: dict[tuple, list[int]] = {}
    for seed in range(args.seed, args.seed + args.runs):
        if args.time_limit and time.perf_counter() - started > args.time_limit:
            break
        plan = make_plan(seed, vary(base, seed, args), args.steps)
        assert fits(plan)
        v, engine = run_plan(plan)
        runs, ticks = runs + 1, ticks + engine.mem.now
        stats += engine.stats
        if v is None:
            continue
        seeds = found.setdefault(v.signature, [])
        seeds.append(seed)
        if len(seeds) == 1:
            print(report(v, plan, engine), flush=True)
            if args.shrink:
                import shrinker

                shrinker.shrink_to_file(plan, v, args.shrink)
        if not args.keep_going:
            break
    elapsed = time.perf_counter() - started
    print(f"{runs} runs, {ticks} ticks, {ticks / elapsed:.0f} ticks/s; {dict(stats)}")
    for signature, seeds in found.items():
        print(f"  {len(seeds):5d}x {signature}  seeds {seeds[:5]}")
    return int(bool(found))


if __name__ == "__main__":
    sys.exit(main())
