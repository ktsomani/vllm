# [Bug]: Lazy SimpleCPUOffload copies blocks forever on an idle engine since #74537

### Your current environment

<details>
<summary>The output of <code>python collect_env.py</code></summary>

```text
Collecting environment information...
uv is set
==============================
        System Info
==============================
OS                           : Debian GNU/Linux 13 (trixie) (x86_64)
GCC version                  : Could not collect
Clang version                : Could not collect
CMake version                : Could not collect
Libc version                 : glibc-2.41

==============================
       PyTorch Info
==============================
PyTorch version              : 2.14.0+cpu
Is debug build               : False
CUDA used to build PyTorch   : None
ROCM used to build PyTorch   : N/A
XPU used to build PyTorch    : N/A

==============================
      Python Environment
==============================
Python version               : 3.12.16 (main, Dec 19 2026, 03:02:40) [GCC 14.2.0] (64-bit runtime)
Python platform              : Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.41
    

==============================
          CPU Info
==============================
Architecture:                            x86_64
CPU op-mode(s):                          32-bit, 64-bit
Address sizes:                           39 bits physical, 48 bits virtual
Byte Order:                              Little Endian
CPU(s):                                  12
On-line CPU(s) list:                     0-11
Vendor ID:                               GenuineIntel
Model name:                              13th Gen Intel(R) Core(TM) i7-1355U
CPU family:                              6
Model:                                   186
Thread(s) per core:                      2
Core(s) per socket:                      6
Socket(s):                               1
Stepping:                                3
BogoMIPS:                                5222.40
Flags:                                   fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush mmx fxsr sse sse2 ss ht syscall nx pdpe1gb rdtscp lm constant_tsc rep_good nopl xtopology tsc_reliable nonstop_tsc cpuid tsc_known_freq pni pclmulqdq vmx ssse3 fma cx16 pcid sse4_1 sse4_2 x2apic movbe popcnt tsc_deadline_timer aes xsave avx f16c rdrand hypervisor lahf_lm abm 3dnowprefetch ssbd ibrs ibpb stibp ibrs_enhanced tpr_shadow ept vpid ept_ad fsgsbase tsc_adjust bmi1 avx2 smep bmi2 erms invpcid rdseed adx smap clflushopt clwb sha_ni xsaveopt xsavec xgetbv1 xsaves avx_vnni vnmi umip waitpkg gfni vaes vpclmulqdq rdpid movdiri movdir64b fsrm md_clear serialize ibt flush_l1d arch_capabilities
Virtualization:                          VT-x
Hypervisor vendor:                       Microsoft
Virtualization type:                     full
L1d cache:                               288 KiB (6 instances)
L1i cache:                               192 KiB (6 instances)
L2 cache:                                7.5 MiB (6 instances)
L3 cache:                                12 MiB (1 instance)
NUMA node(s):                            1
NUMA node0 CPU(s):                       0-11
Vulnerability Gather data sampling:      Not affected
Vulnerability Ghostwrite:                Not affected
Vulnerability Indirect target selection: Not affected
Vulnerability Itlb multihit:             Not affected
Vulnerability L1tf:                      Not affected
Vulnerability Mds:                       Not affected
Vulnerability Meltdown:                  Not affected
Vulnerability Mmio stale data:           Not affected
Vulnerability Old microcode:             Not affected
Vulnerability Reg file data sampling:    Mitigation; Clear Register File
Vulnerability Retbleed:                  Mitigation; Enhanced IBRS
Vulnerability Spec rstack overflow:      Not affected
Vulnerability Spec store bypass:         Mitigation; Speculative Store Bypass disabled via prctl
Vulnerability Spectre v1:                Mitigation; usercopy/swapgs barriers and __user pointer sanitization
Vulnerability Spectre v2:                Mitigation; Enhanced / Automatic IBRS; IBPB conditional; PBRSB-eIBRS SW sequence; BHI BHI_DIS_S
Vulnerability Srbds:                     Not affected
Vulnerability Tsa:                       Not affected
Vulnerability Tsx async abort:           Not affected
Vulnerability Vmscape:                   Not affected

==============================
Versions of relevant libraries
==============================
[pip3] No relevant packages
[conda] Could not collect

==============================
         vLLM Info
==============================
ROCM Version                 : Could not collect
vLLM Version                 : N/A (dev)
vLLM Build Flags:
  CUDA Archs: Not Set; ROCm: Disabled; XPU: Disabled
GPU Topology:
  Could not collect

==============================
     Environment Variables
==============================
VLLM_TARGET_DEVICE=cpu
PYTORCH_NVML_BASED_CUDA_CHECK=1
TORCHINDUCTOR_COMPILE_THREADS=1
```

Run from a source tree without the compiled extensions, which this scheduler-only test does not use.

</details>

### 🐛 Describe the bug

With `SimpleCPUOffloadConnector` and `lazy_offload: true`, an engine with no requests can keep copying the same cached GPU blocks to the CPU tier forever. `has_pending_push_work()` stays true, so the engine never goes idle.

It happens when both are true:

- the CPU tier holds fewer blocks than the GPU has cached;
- copies are reported one or more steps after they are issued.

`cpu_bytes_to_use` defaults to 8 GiB, which is smaller than many GPU KV caches.

This is a regression from #74537: the test below passes on its parent commit (`f0e05adc6`) and fails on the merge commit (`7918d7153`) and on `main`.

**Cause**

When a lazy store completes, its GPU blocks should go back to the eviction end of the free queue, where the lazy walk starts. The walk then finds blocks that already have a CPU copy, and stops.

Before #74537, `free_blocks(..., evict_first=True)` put them at the front of the queue. Now `deprioritize_blocks()` inserts them before the first normally freed block, which is *behind* every block deprioritized earlier. On an idle engine:

1. The blocks being copied are pinned, so they are out of the queue, and the walk moves on to the next ones.
2. Completed blocks rejoin behind the blocks copied before them, instead of at the front.
3. The walk keeps reaching blocks further along. When the CPU tier is smaller than the GPU's cached contents, storing those evicts older CPU copies.
4. The blocks that lost their CPU copy reach the front again and are copied again.

As a check, I changed `insert_before_cached()` to insert right after the leading uncached blocks.

I ran the test with 8 CPU tier sizes and completion delays of 0 to 3 steps (32 combinations):

| Version | Combinations that never settle |
| --- | --- |
| Before #74537 | 3 |
| After #74537, and `main` | 10 |
| `main` with that change | 3 (the same ones as before #74537) |

The remaining 3 are the smallest CPU tier, which holds no more blocks than the walk's window (`_target_free`), so they are a separate, older case.

**Reproducer** (CPU only, no model weights)

Save as `tests/v1/simple_kv_offload/test_lazy_idle.py`:

```python
from collections import deque

import pytest

from tests.v1.kv_connector.unit.utils import create_scheduler
from tests.v1.simple_kv_offload.test_scheduler import (
    _make_kv_cache_config,
    _make_vllm_config,
    make_request,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadWorkerMetadata


@pytest.mark.parametrize("num_cpu_blocks", [17, 65], ids=["cpu<gpu", "cpu>gpu"])
def test_lazy_offload_settles_when_idle(num_cpu_blocks, latency=2):
    config = _make_vllm_config()
    config.kv_transfer_config.kv_connector_extra_config = {
        "num_cpu_blocks": num_cpu_blocks,
        "lazy_offload": True,
    }
    scheduler = create_scheduler(config, 33, _make_kv_cache_config(33))

    in_flight = deque()

    def step() -> int:
        """Run one step; its copies are reported `latency` steps later."""
        output = scheduler.schedule()
        meta = output.kv_connector_metadata
        req_ids = list(output.num_scheduled_tokens)
        in_flight.append(meta.store_event if meta.store_gpu_blocks else None)
        event = in_flight.popleft() if len(in_flight) > latency else None
        done = {} if event is None else {event: 1}
        kv_output = KVConnectorOutput(
            kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata(done)
        )
        model_output = ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[[0]] * len(req_ids),
            kv_connector_output=kv_output,
        )
        scheduler.update_from_output(output, model_output)
        return len(meta.store_gpu_blocks)

    # Fill the 32 usable GPU blocks with cached prefixes, then go idle.
    for _ in range(8):
        scheduler.add_request(make_request(num_blocks=4, extra_tokens=0))
        while scheduler.requests:
            step()

    copied = [step() for _ in range(200)]
    assert not any(copied[-10:])  # nothing left to copy
    assert not scheduler.has_requests()  # so the engine may sleep
```

```sh
VLLM_TARGET_DEVICE=cpu pytest tests/v1/simple_kv_offload/test_lazy_idle.py
```

**Result** on `main` at `5c87bb10d` (Linux, CPU):

```text
>       assert not any(copied[-10:])  # nothing left to copy
E       assert not True
E        +  where True = any([4, 4, 4, 4, 4, 4, ...])
FAILED tests/v1/simple_kv_offload/test_lazy_idle.py::test_lazy_offload_settles_when_idle[cpu<gpu]
1 failed, 1 passed, 1 warning in 2.68s
```

In the failing case, 800 blocks are copied over the 200 idle steps, and the last steps still copy 4 blocks each. With the larger CPU tier, copying stops after 12 blocks.

**Expected:** copying stops once the blocks near eviction have a CPU copy, and the engine goes idle.

**Possible fix**

The `insert_before_cached()` change above only confirms the cause. It is not the fix: Mamba, HiSparse and UMBP share `deprioritize_blocks()`, and five existing tests in `test_kv_cache_utils.py` rely on its first-in, first-out order.

A narrower fix would restore the old placement for lazy stores only: copied blocks go ahead of other cached blocks but stay behind uncached ones, which is what #74537 set out to preserve.

I'd be happy to open a PR for this, with the test above as a regression test, if that direction sounds right. If #69427 or #75886 should cover it instead, I can test this case against them.

**What I have not verified**

- This drives the real scheduler and connector scheduler, with copy completions reported by the test. I have not measured it on a GPU, so I can't say how much PCIe traffic or power it costs in practice.
- I saw no incorrect KV from this, only repeated copies and an engine that does not go idle.
- `UMBPStoreConnector` was switched to `deprioritize_blocks()` in the same PR. I have not checked whether it is affected.

**Related open PRs that change the same walk:** #69427 counts in-flight stores in the walk's window, and #75886 skips new lazy stores on zero-token steps while one is in flight. #76318 reworks when lazy stores are issued. None of them describes this symptom, and I have not tested whether any of them fixes it.

Found with a CPU fuzzer for the scheduler and KV connectors that I'm building with AI assistance.

### Before submitting a new issue...

- [ ] Make sure you already searched for relevant issues, and asked the chatbot living at the bottom right corner of the [documentation page](https://docs.vllm.ai/en/latest/), which can answer lots of frequently asked questions.
