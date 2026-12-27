# kv-chaos

A deterministic fuzzer for vLLM's scheduler and KV connectors. It runs on a laptop CPU, with no GPU and no model weights.

It drives vLLM's real `Scheduler`, `KVCacheManager`, `BlockPool` and connectors through seeded workloads on a deliberately tiny KV cache, while transfers are delayed, aborted and failed. When something breaks, it shrinks the run to a few requests and writes a standalone pytest.

## What it has found

Main findings so far. Most of the hunting was about 26,000 seeds against vLLM `main` at `82a2e12f8`. The `SimpleCPUOffloadConnector` bug came from an extended version of the fuzzer that is not in this repository yet.

| Finding | Status |
| --- | --- |
| `MultiConnector` offloads KV from another connector's failed synchronous load, and later requests load it | Reported as [#76249](https://github.com/vllm-project/vllm/issues/76249), also reproduced on Linux at `b9f8d1d50` |
| Lazy `SimpleCPUOffloadConnector` copies blocks forever on an idle engine | Reported as [#76426](https://github.com/vllm-project/vllm/issues/76426), a regression from #74537, reproduced on Linux at `5c87bb10d` |
| Aborting a request that shares a failed synchronous load leaves blocks computed from the bad KV in the prefix cache | Reported as [#77916](https://github.com/vllm-project/vllm/issues/77916), reproduced on Linux at `0e94d321` |
| P2P offload: a late lookup answer is applied to the next round, whose fetch is then never served | Reported as [#78218](https://github.com/vllm-project/vllm/issues/78218), fix proposed in [#78227](https://github.com/vllm-project/vllm/pull/78227), reproduced on Linux at `145e89dc1` |
| P2P offload: stores that arrive after the decoder's fetch ended stay pinned until the store timeout | Reported on [#75755](https://github.com/vllm-project/vllm/pull/75755#issuecomment-8114093350), reproduced on Linux at `145e89dc1` |
| After a full-prompt load, the recomputed last token can read a freed sliding-window block | Already known: [#65550](https://github.com/vllm-project/vllm/issues/65550) |
| A request whose load failed can block finished loads behind it forever | Overlaps [#65938](https://github.com/vllm-project/vllm/issues/65938) |

The last two were found independently, then matched to existing reports. The tests are in [`repros/`](repros). They fail for as long as the bug exists, except `test_a_finished_kv_request_id_can_be_reused`, which guards against a wrong fix.

## How it works

Every token slot of every KV block holds a **canary**: a hash of the tenant, the cache group and all tokens up to that position. A block is valid for a request only if its canaries match the request's own. Stale, unwritten, cross-tenant and half-loaded KV therefore all show up as a plain mismatch.

These invariants are checked on every tick, except the last, which is checked once the run has drained:

1. **No use-after-free.** A block being written by a load is never reallocated, and a block being read by a store is never overwritten.
2. **No stale reads.** Everything a forward pass reads was written for that exact token sequence.
3. **Block conservation.** Every reference has a known holder, and free, held and null blocks add up to the pool.
4. **Liveness.** Once faults stop, every request finishes and every block is released.

| File | Role |
| --- | --- |
| `canary_pool.py` | Block contents and in-flight transfers |
| `fault_connector.py` | Fault injection: a full connector, a fake copy engine under `OffloadingConnector`, and a fake NIXL transport |
| `oracle.py` | The invariants |
| `chaos_driver.py` | Seeded workloads, the engine loop and the command line |
| `shrinker.py` | Minimizes a failing run and writes the pytest |
| `tier_chaos.py` | The multi-tier and P2P offload targets |

## Setup

**Windows** (needs [uv](https://docs.astral.sh/uv/) and Python 3.11), from the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File kv-chaos\windows\setup.ps1
```

vLLM does not support Windows. The script creates a `.venv` with small shims that let the scheduler code import, and changes no vLLM source file. Mooncake and the tiered offloading backend still need Linux. The first run can take a few minutes to start while Python compiles the packages.

**Linux:** install vLLM's [CPU build](https://docs.vllm.ai/en/latest/getting_started/installation/cpu.html) from this checkout, plus `pytest` and `tblib`. The fuzzer runs offline, so download the config files once (no weights):

```sh
python -c "from huggingface_hub import snapshot_download as d; d('facebook/opt-125m', allow_patterns=['*.json', 'merges.txt'])"
```

## Usage

Run these from the repository root. On Windows, use `.venv\Scripts\python.exe` instead of `python`.

```sh
# Collect every distinct failure in 200 seeds
python kv-chaos/chaos_driver.py --target-connector nixl --runs 200 --keep-going

# Shrink one failing seed to a standalone test
python kv-chaos/chaos_driver.py --target-connector multi --no-swa --seed 300046 --runs 1 --shrink test_repro.py
```

Scheduler targets are `offloading`, `multi`, `nixl` and `fault` (the built-in connector on its own). The same seed gives the same run on Windows and Linux.

To run the reproducers, add `-p vllm_win_cpu` on Windows:

```sh
VLLM_TARGET_DEVICE=cpu python -m pytest kv-chaos/repros
```

### Multi-tier and P2P offload

These targets need vLLM `main` at `a2bf3a188` or later, and run natively on Windows.

```sh
python kv-chaos/chaos_driver.py --target-connector vllm-tiering --steps 120 --runs 300 --keep-going
python kv-chaos/chaos_driver.py --target-connector vllm-p2p --runs 300 --keep-going
```

`vllm-tiering` drives the real `TieringOffloadingManager` and CPU primary tier (4 to 12 chunks) over two fault-injecting storage tiers. `vllm-p2p` joins two such engines through the real `P2PSecondaryTierManager`, sessions and ZMQ routing code; only the sockets and NIXL are in-memory.

Every chunk holds a canary of its key. After each manager call the oracle checks that each reference count equals its known readers, that chunks and counters add up, that a ready chunk holds its own key's bytes, and that every key marked as being promoted has a job. Once idle, nothing may be left behind.

- `late-write` ([#61532](https://github.com/vllm-project/vllm/issues/61532)) and `reset-before-handshake` ([#74231](https://github.com/vllm-project/vllm/pull/74231)) are known upstream reports, so expect to see them.
- Exceptions raised by a tier hook end the run without a finding, because the tier contract forbids them. `--plant contract` reports them.
- `--shrink` minimizes these targets' plans, but cannot write their pytest yet. The repros were written by hand from the shrunk plans.
- Five planted bugs are caught within 200 seeds: `--plant keep-pins`, `publish-failed`, `forget-nothing`, `free-early` and `sticky-hit`.

## Does the oracle work?

Five bugs were planted on purpose, and each was hunted from 20 different starting seeds. Rerunning the same seeds without the planted bug found nothing.

| Planted bug | Caught | Slowest |
| --- | --- | --- |
| Transfer completion never reported | 20/20 | 0.53 s |
| Block freed during an in-flight load | 20/20 | 0.26 s |
| Failed load not reported (`fault`) | 20/20 | 0.10 s |
| Failed load or store not reported (`offloading`) | 20/20 | 0.47 s |
| Store flush skipped | 20/20 | 0.10 s |

Try one with `--plant lost-send`, `early-free`, `silent-fail` or `no-flush`.

## Limits

- No model runs, so it shows that a request would read bad KV, not that the output text is wrong.
- The copy engine and the NIXL transport are simulated. Only the scheduler side of NIXL is real.
- NIXL push mode, partial-tail offloads and Mamba groups are not covered.
- Calibration was done with sliding-window attention off. With it on, #65550 ends many runs early and can hide other bugs; pass `--no-swa` to avoid it.
