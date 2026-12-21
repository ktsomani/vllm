# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Canary memory: what each physical KV block really holds, plus in-flight DMA.

Every token slot of every block holds a canary that is a pure function of
(tenant, all tokens up to that position, cache group). A block is valid for a
request exactly when its canaries equal the request's own, so stale, unwritten,
cross-tenant and half-loaded KV are all detected by plain comparison.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field

EMPTY, ZERO, DIRTY = -1, -2, -3
BAD_TOKEN = 1  # sampled from a forward pass that consumed invalid KV


class Violation(Exception):
    """An oracle failure. `inv` is 1-4 or "crash"; `tag` names the exact check."""

    def __init__(self, inv, tag, msg, **where):
        super().__init__(msg)
        self.inv, self.tag, self.msg, self.where = inv, tag, msg, where

    @property
    def signature(self):
        return (str(self.inv), self.tag)


class TokenStream:
    """A request's true tokens (prompt, then a deterministic 'model') and canaries."""

    def __init__(self, tenant: int, prompt: list[int]):
        self.tenant, self.prompt = tenant, prompt
        self._tokens: list[int] = []
        self._chain = [hash((7919, tenant))]

    def token(self, pos: int) -> int:
        while len(self._tokens) <= pos:
            i = len(self._tokens)
            tok = (
                self.prompt[i] if i < len(self.prompt) else 100 + self._chain[-1] % 900
            )
            self._tokens.append(tok)
            self._chain.append(hash((self._chain[-1], tok)))
        return self._tokens[pos]

    def canary(self, group: int, pos: int) -> int:
        self.token(pos)
        return hash((self._chain[pos + 1], group)) & ((1 << 60) - 1)


@dataclass
class BlockState:
    cells: list[int]
    epoch: int = 0  # bumped every time the real BlockPool hands the block out
    owner: str | None = None  # last request seen holding it
    seq: int = 0  # monotonic sequence of the last write
    log: collections.deque = field(default_factory=lambda: collections.deque(maxlen=12))


@dataclass(eq=False)
class Transfer:
    """One asynchronous copy. `load` writes GPU blocks; `store`/`send` read them."""

    kind: str
    rid: str
    due: int
    blocks: list[int]  # GPU block ids, 0 = placeholder
    payload: list  # load: cells (or CPU chunk id); store: CPU chunk id
    key: object = None  # connector-side handle: job id or request id
    bad_from: int | None = None  # load: blocks from this index on arrive corrupted
    epochs: list[int] = field(default_factory=list)
    seen: list[tuple[int, ...]] = field(default_factory=list)


class CanaryPool:
    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.blocks = [BlockState([EMPTY] * block_size) for _ in range(num_blocks)]
        self.cpu: dict[int, tuple[int, ...]] = {}  # offload chunk id -> cells
        self.inflight: list[Transfer] = []
        self.landed: collections.deque[Transfer] = collections.deque()
        self.step_blocks: collections.deque[dict[int, str]] = collections.deque()
        self.now = self.seq = 0

    def note(self, bid: int, what: str) -> None:
        self.blocks[bid].log.append(f"t{self.now}: {what}")

    def misuse(self, tr: Transfer, bid: int, tag: str, what: str) -> Violation:
        msg = f"{tr.rid}'s {tr.kind} (key {tr.key}): block {bid} {what}"
        return Violation(1, tag, msg, rid=tr.rid, block=bid, key=tr.key)

    # -- hooks on the real BlockPool ------------------------------------

    def on_alloc(self, bid: int) -> None:
        """The pool handed `bid` to a new holder; nothing may still be pinned to it."""
        for tr in self.inflight:
            if tr.kind != "store" and bid in tr.blocks:
                what = f"was reallocated during a transfer due t{tr.due}"
                raise self.misuse(tr, bid, f"{tr.kind}-block-reallocated", what)
        self.blocks[bid].epoch += 1
        self.note(bid, f"allocated (epoch {self.blocks[bid].epoch})")

    # -- writes ----------------------------------------------------------

    def write(self, bid: int, cells: dict[int, int], who: str) -> None:
        """The single choke point for changes to GPU block contents."""
        block = self.blocks[bid]
        if all(block.cells[slot] == value for slot, value in cells.items()):
            return
        for tr in self.inflight:
            if tr.kind != "load" and bid in tr.blocks:
                what = f"was overwritten by {who} while still being read"
                raise self.misuse(tr, bid, f"{tr.kind}-source-overwritten", what)
        for slot, value in cells.items():
            block.cells[slot] = value
        self.seq += 1
        block.seq = self.seq
        self.note(bid, f"written by {who}, slots {min(cells)}-{max(cells)}")

    def fill(self, bid: int, cells, who: str) -> None:
        self.write(bid, dict(enumerate(cells)), who)

    # -- transfers -------------------------------------------------------

    def submit(self, tr: Transfer, unordered: bool = False) -> None:
        tr.epochs = [self.blocks[b].epoch for b in tr.blocks]
        tr.seen = [tuple(self.blocks[b].cells) for b in tr.blocks]
        for bid in filter(None, tr.blocks):
            if unordered and tr.kind == "load":
                # Nothing orders this write after compute already on the GPU.
                for step in self.step_blocks:
                    if step.get(bid, tr.rid) != tr.rid:
                        what = f"is still used by {step[bid]} in an unprocessed step"
                        raise self.misuse(tr, bid, "load-races-inflight-step", what)
            self.note(bid, f"{tr.kind} submitted for {tr.rid}, due t{tr.due}")
        self.inflight.append(tr)

    def advance(self) -> None:
        for tr in [t for t in self.inflight if t.due <= self.now]:
            self.land(tr)

    def land(self, tr: Transfer) -> None:
        """Complete a transfer: apply its effect, then queue the notification."""
        self.inflight.remove(tr)
        for i, bid in enumerate(tr.blocks):
            if not bid:
                continue
            epoch = self.blocks[bid].epoch
            if tr.kind != "store" and epoch != tr.epochs[i]:
                what = f"is at epoch {epoch}, not {tr.epochs[i]} as when submitted"
                raise self.misuse(tr, bid, f"{tr.kind}-wrong-epoch", what)
            if tr.kind == "load":
                if tr.bad_from is not None and i >= tr.bad_from:
                    cells = [DIRTY] * self.block_size
                else:
                    src = tr.payload[i]
                    cells = self.cpu[src] if isinstance(src, int) else src
                self.fill(bid, cells, f"{tr.rid}'s load")
            elif tr.kind == "store":
                torn = (DIRTY,) * self.block_size
                self.cpu[tr.payload[i]] = torn if tr.bad_from == 0 else tr.seen[i]
        self.landed.append(tr)

    def take_landed(self, key_type: type) -> list[Transfer]:
        """Completions for one connector: offload jobs are keyed by int, others by
        request id, so siblings under MultiConnector do not see each other's."""
        done = [t for t in self.landed if isinstance(t.key, key_type)]
        self.landed = collections.deque(t for t in self.landed if t not in done)
        return done
