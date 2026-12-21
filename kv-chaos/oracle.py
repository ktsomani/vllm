# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Invariants checked against vLLM's real scheduler state on every tick."""

from __future__ import annotations

import collections

from canary_pool import DIRTY, CanaryPool, TokenStream, Violation


class Oracle:
    def __init__(self, scheduler, mem: CanaryPool, streams: dict[str, TokenStream]):
        self.s, self.mem, self.streams = scheduler, mem, streams
        self.kvm = scheduler.kv_cache_manager
        self.pool = self.kvm.block_pool
        self.managers = self.kvm.coordinator.single_type_managers
        # Attention reach per group: None reads the whole prefix.
        self.windows = [
            getattr(g.manager_config.params, "sliding_window", None)
            for g in self.kvm.kv_cache_config.kv_cache_groups
        ]
        real_alloc = self.pool.get_new_blocks

        def get_new_blocks(num_blocks):
            blocks = real_alloc(num_blocks)
            for block in blocks:
                mem.on_alloc(block.block_id)
            return blocks

        self.pool.get_new_blocks = get_new_blocks

    # -- Inv 2: complete prefix materialization ---------------------------

    def first_read(self, group: int, start: int) -> int:
        """The oldest position attention needs to compute position `start`."""
        window = self.windows[group]
        return max(0, start - window + 1) if window else 0

    def first_invalid(self, rid: str, table, end: int):
        """First position in [0, end) the next forward reads that is not `rid`'s
        KV, as (position, group, block id), or None."""
        stream, bs = self.streams[rid], self.mem.block_size
        for group, blocks in enumerate(table):
            for pos in range(self.first_read(group, end), end):
                bid = blocks[pos // bs] if pos // bs < len(blocks) else 0
                if not bid or self.mem.blocks[bid].cells[pos % bs] != stream.canary(
                    group, pos
                ):
                    return pos, group, bid
        return None

    def check_read(self, rid: str, table, end: int, excused: bool) -> bool:
        """Whether the KV `rid` consumes is valid. An invalid read is a violation,
        except of dirty KV while the report of a failed synchronous load is on its
        way: vLLM must then drop this output, which `check_tokens` enforces."""
        bad = self.first_invalid(rid, table, end)
        if bad is None:
            return True
        pos, group, bid = bad
        cell = self.mem.blocks[bid].cells[pos % self.mem.block_size] if bid else None
        if excused and cell == DIRTY:
            return False
        what = {
            None: "no block",
            -1: "unwritten KV",
            -2: "zeroed KV",
            DIRTY: "failed KV",
        }
        held = what.get(cell, "another sequence's KV")
        msg = f"{rid} computes from token {end}, but position {pos} (group {group}, "
        msg += f"block {bid}) holds {held}"
        tag = "dirty-load-read" if cell == DIRTY else "stale-read"
        where = dict(rid=rid, block=bid, pos=pos, start=end, group=group)
        raise Violation(2, tag, msg, **where)

    def check_tokens(self) -> None:
        """Every delivered token must be the one the true sequence produces."""
        for rid, request in list(self.s.requests.items()):
            stream, prompt_len = self.streams[rid], request.num_prompt_tokens
            for i, tok in enumerate(request.output_token_ids):
                want = stream.token(prompt_len + i)
                if tok != want:
                    msg = f"{rid} output {i} is {tok}, expected {want}: it came from "
                    msg += "invalid KV, or a token was lost or duplicated"
                    raise Violation(2, "wrong-token-delivered", msg, rid=rid)

    # -- Inv 3: conservation ------------------------------------------------

    def check_blocks(self) -> None:
        """Every reference is explained by a holder, and blocks partition exactly
        into null + free (ref_cnt 0) + held (ref_cnt > 0)."""
        holders: dict[int, list[str]] = collections.defaultdict(list)
        for manager in self.managers:
            for rid, blocks in manager.req_to_blocks.items():
                if blocks and rid not in self.s.requests:
                    msg = f"{rid} left the scheduler but still holds blocks"
                    raise Violation(3, "orphaned-table", msg, rid=rid)
                for block in blocks:
                    holders[block.block_id].append(rid)
                    self.mem.blocks[block.block_id].owner = rid
        for _, blocks in self.s.deferred_frees:
            for block in blocks:
                holders[block.block_id].append("deferred free")
        free = [b.block_id for b in self.pool.free_block_queue.iter_blocks_after(None)]
        free_set = set(free)
        if len(free) != len(free_set) or len(free) != self.pool.get_num_free_blocks():
            raise Violation(3, "free-queue-corrupt", f"free queue is {free}")
        for block in self.pool.blocks:
            bid, refs = block.block_id, block.ref_cnt
            if block.is_null:
                continue
            if refs != len(holders[bid]):
                tag = "leak" if refs > len(holders[bid]) else "double-free"
                msg = f"block {bid} has ref_cnt {refs} but holders {holders[bid]}"
                raise Violation(3, tag, msg, block=bid)
            if (refs == 0) != (bid in free_set):
                msg = f"block {bid}: ref_cnt {refs}, free queue {free}"
                raise Violation(3, "partition", msg, block=bid)

    def check(self) -> None:
        self.check_blocks()
        self.check_tokens()

    # -- Inv 4: liveness, and the drained half of Inv 3 -----------------------

    def check_drained(self, drain_ticks: int) -> None:
        stuck = {r: q.status.name for r, q in self.s.requests.items()}
        if stuck:
            held = [r for r, q in self.s.requests.items() if q.is_finished()]
            inv, tag = (3, "blocks-never-released") if held else (4, "stuck-request")
            msg = f"after {drain_ticks} fault-free ticks these requests remain: {stuck}"
            raise Violation(inv, tag, msg, rid=(held or list(stuck))[0])
        free = self.pool.get_num_free_blocks()
        if free != self.pool.num_gpu_blocks - 1:
            raise Violation(3, "leak", f"drained, but only {free} blocks are free")
        if self.mem.inflight:
            raise Violation(4, "transfer-never-finished", str(self.mem.inflight[0]))
