# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Minimize a failing Plan, then emit a standalone pytest of the scheduler calls.

The emitted file replays recorded scheduler inputs (requests, aborts, sampled
tokens, connector completions) with vLLM's own test helpers. It never imports
kv-chaos, and it fails for as long as the bug exists.
"""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
import textwrap
import time

import chaos_driver as cd
from canary_pool import Violation


def reproduces(plan: cd.Plan, signature: tuple) -> bool:
    if not cd.fits(plan):
        return False
    v, _ = cd.run_plan(plan)
    return v is not None and v.signature == signature


# -- minimization -----------------------------------------------------------


def _drop_requests(plan, still_fails):
    """Ddmin over whole requests; each carries its own faults."""
    size = max(1, len(plan.reqs) // 2)
    while size:
        i = 0
        while i < len(plan.reqs):
            kept = plan.reqs[:i] + plan.reqs[i + size :]
            trial = dataclasses.replace(plan, reqs=kept)
            if kept and still_fails(trial):
                plan = trial
            else:
                i += size
        size //= 2
    return plan


def _simpler_requests(r):
    """Variants of one request, most aggressive first."""
    plain = type(r)(r.rid, r.t, 0, r.prompt, 1)
    for name, value in vars(plain).items():
        if getattr(r, name) != value:
            yield dataclasses.replace(r, **{name: value})
    n = len(r.prompt)
    for keep in (n // 2, n - 4, n - 1):
        if 0 < keep < n:
            remote = min(r.remote, keep)
            yield dataclasses.replace(r, prompt=r.prompt[:keep], remote=remote)
    floors = {"load_delay": 1, "store_delay": 1, "send_delay": 1, "max_tokens": 1}
    for name in ("load_delay", "store_delay", "send_delay", "max_tokens", "abort", "t"):
        value, floor = getattr(r, name), floors.get(name, 0)
        if value is not None and value > floor:
            yield dataclasses.replace(r, **{name: (value + floor) // 2})
            yield dataclasses.replace(r, **{name: value - 1})


def _simpler_plans(plan):
    cfg = plan.cfg
    for name in ("zeroing", "async_scheduling", "swa", "preempt_store", "latency"):
        if getattr(cfg, name):
            smaller = dataclasses.replace(cfg, **{name: False})
            yield dataclasses.replace(plan, cfg=smaller)
    for blocks in (cfg.num_blocks // 2, cfg.num_blocks - 4, cfg.num_blocks - 1):
        smaller = dataclasses.replace(cfg, num_blocks=blocks)
        yield dataclasses.replace(plan, cfg=smaller)
    for name in ("resets", "backpressure"):
        events = getattr(plan, name)
        for i in range(len(events)):
            yield dataclasses.replace(plan, **{name: events[:i] + events[i + 1 :]})
    for i, request in enumerate(plan.reqs):
        for variant in _simpler_requests(request):
            reqs = [*plan.reqs[:i], variant, *plan.reqs[i + 1 :]]
            yield dataclasses.replace(plan, reqs=reqs)


def shrink(plan: cd.Plan, signature: tuple, budget: float = 45.0) -> cd.Plan:
    deadline = time.perf_counter() + budget

    def still_fails(trial):
        return time.perf_counter() < deadline and reproduces(trial, signature)

    simpler = plan
    while simpler is not None:
        plan = _drop_requests(simpler, still_fails)
        simpler = next(filter(still_fails, _simpler_plans(plan)), None)
    return plan


# -- emission -----------------------------------------------------------------

HEADER = '''\
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""{summary}

Found by kv-chaos (seed {seed:#x}); CPU only, no model weights.
"""
{imports}{connector}

def test_{name}():
    config = create_vllm_config(
        block_size=4,
        max_num_batched_tokens={max_batch},
        max_num_seqs={max_seqs},
        max_model_len=512,
        disable_hybrid_kv_cache_manager=False,
    )
{async_line}    config.kv_transfer_config = KVTransferConfig(
{transfer}
    )
    kv_config = make_kv_cache_config(4, {swa}num_blocks={num_blocks})
{zeroing}    scheduler = create_scheduler(config, {num_blocks}, kv_config)
{backpressure}    init_none_hash(sha256)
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

{body}
{check}
'''

SCRIPTED = '''

class ScriptedConnector(MockKVConnector, SupportsHMA):
    """Replays one connector's lookup answers and asynchronous sends."""

    lookups = {lookups}
    sends = {sends}

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return self.lookups[request.request_id].pop(0)

    def request_finished_all_groups(self, request, block_ids):
        return request.request_id in self.sends, None
'''


def _worker_meta(meta) -> str:
    if hasattr(meta, "metadata"):  # MultiConnector
        parts = [_worker_meta(m) if m else "None" for m in meta.metadata]
        return f"MultiKVConnectorWorkerMetadata(({', '.join(parts)}))"
    failed = f", failed_jobs={meta.failed_jobs}" if meta.failed_jobs else ""
    return f"OffloadingWorkerMetadata({meta.completed_jobs}{failed})"


def _update_call(tokens, kv) -> str:
    args = [repr(tokens)]
    names = "finished_sending finished_recving failed_recving failed_sync_recving"
    for name in (*names.split(), "invalid_block_ids"):
        if value := getattr(kv, name):
            args.append(f"{name}={{{', '.join(map(repr, sorted(value)))}}}")
    if kv.kv_connector_worker_meta is not None:
        args.append(
            f"kv_connector_worker_meta={_worker_meta(kv.kv_connector_worker_meta)}"
        )
    return f"update({', '.join(args)})"


def _body(trace) -> list[str]:
    """One line per scheduler call, with idle steps folded into a loop."""
    lines = []
    for op, *args in trace:
        if op == "add":
            rid, prompt, max_tokens, tenant, params = args
            extra = f", {params!r}" if params else ""
            line = f'add("{rid}", {prompt}, {max_tokens}, "tenant{tenant}"{extra})'
        elif op == "abort":
            status = "RequestStatus.FINISHED_ABORTED"
            line = f'scheduler.finish_requests("{args[0]}", {status})'
        elif op == "schedule":
            line = "steps.append(scheduler.schedule())"
        elif op == "update":
            line = _update_call(*args)
        elif op == "reset":
            line = "scheduler.reset_prefix_cache(reset_running_requests=True)"
        else:
            line = f"tier_full = {args[0]}"
        lines.append(line)
    idle = ["steps.append(scheduler.schedule())", "update({})"]
    start = len(lines)
    while start >= 2 and lines[start - 2 : start] == idle:
        start -= 2
    count = (len(lines) - start) // 2
    if count > 3:
        lines[start:] = [f"for _ in range({min(count, 50)}):"] + [
            "    " + i for i in idle
        ]
    return lines


def _check(v: Violation, plan, engine) -> str:
    """The assertion that states what should have held."""
    w, rid = v.where, v.where.get("rid")
    if v.inv == "crash":
        return f"# The last call raises {v.msg.split(' (')[0]}"
    if v.tag == "store-source-overwritten":
        index = ".metadata[0]" if plan.cfg.target == "multi" else ""
        return (
            f"# Store job {w['key']} still reads block {w['block']}, rewritten here.\n"
            f"metadata = steps[-1].kv_connector_metadata{index}\n"
            f"assert {w['key']} in metadata.jobs_to_flush"
        )
    if v.inv == 1:
        return (
            f"# A transfer for {rid} is still using block {w['block']}.\n"
            f'held = scheduler.kv_cache_manager.get_block_ids("{rid}")\n'
            f"assert any({w['block']} in group for group in held)"
        )
    if v.tag == "wrong-token-delivered":
        stream = engine.streams[rid]
        got = len(engine.s.requests[rid].output_token_ids)
        want = [stream.token(len(stream.prompt) + i) for i in range(got)]
        return f'assert list(scheduler.requests["{rid}"].output_token_ids) == {want}'
    if v.inv == 2 and not w["block"]:
        return (
            f"# {rid} computes from token {w['start']}, whose attention window starts "
            f"at or before\n# token {w['pos']}: that block must still be allocated.\n"
            f'table = scheduler.kv_cache_manager.get_block_ids("{rid}")[{w["group"]}]\n'
            f"assert table[{w['pos']} // 4] != 0"
        )
    if v.inv == 2:
        return (
            f"# No valid KV was ever written for {rid} at token {w['pos']} "
            f"(block {w['block']}),\n# so this step must not start past it.\n"
            f'scheduled = steps[-1].num_scheduled_tokens["{rid}"]\n'
            f'start = scheduler.requests["{rid}"].num_computed_tokens - scheduled\n'
            f"assert start <= {w['pos']}"
        )
    if v.tag in ("stuck-request", "blocks-never-released"):
        return (
            "stuck = {r: q.status.name for r, q in scheduler.requests.items()}\n"
            "assert not stuck"
        )
    return (
        "pool = scheduler.kv_cache_manager.block_pool\n"
        "managers = scheduler.kv_cache_manager.coordinator.single_type_managers\n"
        "tables = [t for m in managers for t in m.req_to_blocks.values()]\n"
        "tables += [blocks for _, blocks in scheduler.deferred_frees]\n"
        "held = {b.block_id for t in tables for b in t if not b.is_null}\n"
        "assert pool.get_num_free_blocks() + len(held) + 1 == pool.num_gpu_blocks"
    )


KVC = "vllm.distributed.kv_transfer.kv_connector.v1"
IMPORTS = f"""\
vllm.config KVTransferConfig
{KVC}.base SupportsHMA
{KVC}.multi_connector MultiKVConnectorWorkerMetadata
{KVC}.offloading.common OffloadingWorkerMetadata
vllm.sampling_params SamplingParams
vllm.utils.hashing sha256
vllm.v1.core.kv_cache_utils get_request_block_hasher init_none_hash
vllm.v1.outputs KVConnectorOutput ModelRunnerOutput
vllm.v1.request Request RequestStatus"""


def _imports(text: str) -> str:
    """Only the names the test uses."""
    lines = ["from collections import deque", ""]
    lines += ["from tests.v1.kv_connector.unit.utils import ("]
    lines += ["    MockKVConnector,"] * ("MockKVConnector" in text)
    lines += ["    create_scheduler,", "    create_vllm_config,"]
    lines += ["    make_kv_cache_config,", ")"]
    for module, *names in map(str.split, IMPORTS.splitlines()):
        if used := [n for n in names if n in text]:
            line = f"from {module} import {', '.join(used)}"
            wrapped = f"from {module} import (\n    {', '.join(used)},\n)"
            lines.append(line if len(line) <= 88 else wrapped)
    return "\n".join(lines) + "\n"


def emit(plan: cd.Plan, v: Violation, engine, name: str) -> str:
    cfg = plan.cfg
    scripted = cfg.target in ("fault", "multi")
    transfer = repr(cd.connector_config(cfg))
    if scripted:
        transfer = transfer.replace("FaultConnector", "ScriptedConnector").replace(
            "'fault_connector'",
            "__name__, 'kv_connector_extra_config': "
            "{'matched_tokens': 0, 'is_async': False}",
        )
    transfer = f"**{transfer},\nkv_load_failure_policy={cfg.policy!r},"
    tier = ".sub_connectors[0]" if cfg.target == "multi" else ""
    pressure = any(op[0] == "backpressure" for op in engine.trace)
    connector = ""
    if scripted:
        sends = {r for r, held in engine.world.holds.items() if held}
        connector = SCRIPTED.format(lookups=engine.world.lookups, sends=sends)
    fields = dict(
        summary=textwrap.fill(v.msg[0].upper() + v.msg[1:], 84),
        seed=plan.seed,
        connector=connector,
        name=name,
        max_batch=cfg.max_batch,
        max_seqs=cfg.max_seqs,
        num_blocks=cfg.num_blocks,
        transfer=textwrap.indent(transfer, " " * 8),
        swa=f"swa_enabled=True, sw_size={cd.SWA_WINDOW}, " if cfg.swa else "",
        zeroing="    kv_config.needs_kv_cache_zeroing = True\n" * cfg.zeroing,
        async_line="    # The CPU platform disables this while building the config.\n"
        "    config.scheduler_config.async_scheduling = True\n" * cfg.async_scheduling,
        backpressure=(
            f"    manager = scheduler.connector{tier}.connector_scheduler.manager\n"
            "    prepare_store, tier_full = manager.prepare_store, False\n"
            "    manager.prepare_store = lambda *args, **kwargs: (\n"
            "        None if tier_full else prepare_store(*args, **kwargs)\n    )\n"
        )
        * pressure,
        body=textwrap.indent("\n".join(_body(engine.trace)), " " * 4),
        check=textwrap.indent(_check(v, plan, engine), " " * 4),
    )
    draft = HEADER.format(imports="", **fields)
    return HEADER.format(imports=_imports(draft), **fields)


def confirm(path: str) -> tuple[bool, str]:
    """Run the emitted test in a fresh process. It must fail in its own body."""
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", path]
    if sys.platform == "win32":
        cmd += ["-p", "vllm_win_cpu"]
    run = subprocess.run(
        cmd, cwd=os.path.dirname(cd.HERE), capture_output=True, text=True, timeout=300
    )
    errors = [line for line in run.stdout.splitlines() if line.startswith("E  ")]
    failed = run.returncode == 1 and "1 failed" in run.stdout
    return failed, (errors[0] if errors else run.stdout[-600:])


def shrink_to_file(plan: cd.Plan, v: Violation, path: str) -> cd.Plan:
    started, before = time.perf_counter(), len(plan.reqs)
    small = shrink(plan, v.signature)
    final, engine = cd.run_plan(small)
    if plan.cfg.target not in cd.CONNECTORS:
        print(f"shrunk {before} -> {len(small.reqs)} requests; no pytest is written")
        print(cd.report(final, small, engine), flush=True)
        return small
    name = os.path.splitext(os.path.basename(path))[0].removeprefix("test_")
    text = emit(small, final, engine, name)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    elapsed = time.perf_counter() - started
    print(
        f"shrunk {before} -> {len(small.reqs)} requests, {len(engine.trace)} scheduler "
        f"calls, {len(text.splitlines())} lines in {elapsed:.0f}s: {path}"
    )
    failed, detail = confirm(path)
    print(
        f"standalone pytest {'FAILS as expected' if failed else 'DOES NOT REPRODUCE'}"
    )
    print(f"  {detail.strip()}", flush=True)
    return small
