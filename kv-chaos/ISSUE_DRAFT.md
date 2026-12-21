# [Bug]: MultiConnector offloads KV from a sibling connector's failed synchronous load, and later requests load it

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

With `MultiConnector` combining `OffloadingConnector` and a connector that loads synchronously, KV from a **failed** synchronous load is still published to the CPU tier. The next request with the same prefix gets a hit on it.

The GPU side is handled correctly: the scheduler evicts the bad blocks from the prefix cache and fails or recomputes the request. The offloading tier keeps them, under the hash of a valid prefix.

**What happens**

1. A sibling connector returns a synchronous hit (`load_kv_async=False`). In the same `schedule()`, `OffloadingConnector` creates a store job covering the blocks that load will fill ([`build_store_jobs`](https://github.com/vllm-project/vllm/blob/b9f8d1d50868326c663dcd5e964f2f932f63b424/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py#L1956)).
2. The load fails and is reported through `failed_sync_recving` or `invalid_block_ids`. The scheduler evicts the affected blocks from the GPU prefix cache ([request-level](https://github.com/vllm-project/vllm/blob/b9f8d1d50868326c663dcd5e964f2f932f63b424/vllm/v1/core/sched/scheduler.py#L4402), [block-level](https://github.com/vllm-project/vllm/blob/b9f8d1d50868326c663dcd5e964f2f932f63b424/vllm/v1/core/sched/scheduler.py#L4499)).
3. The same `KVConnectorOutput` is passed to the offloading scheduler, but [`_update_connector_output`](https://github.com/vllm-project/vllm/blob/b9f8d1d50868326c663dcd5e964f2f932f63b424/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py#L2046) reads neither field. The store then completes with [`success=True`](https://github.com/vllm-project/vllm/blob/b9f8d1d50868326c663dcd5e964f2f932f63b424/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py#L2143) and the chunks become ready.
4. A later request with the same prefix gets an offloading hit and loads the bad KV.

This happens with both `kv_load_failure_policy` values. With `recompute`, the request itself recovers, but the bad chunks stay in the CPU tier.

**Reproducer** (CPU only, no model weights)

Save as `tests/v1/kv_connector/unit/test_failed_sync_load_offload.py`:

```python
import pytest

from tests.v1.kv_connector.unit.utils import (
    MockKVConnector,
    create_request,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_config,
)
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import SupportsHMA
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiKVConnectorWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingWorkerMetadata,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput


class SyncLoadConnector(MockKVConnector, SupportsHMA):
    """Loads 32 tokens synchronously for request 1 only."""

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return (32 if request.request_id == "id-1" else 0), False

    def request_finished_all_groups(self, request, block_ids):
        return False, None


OFFLOADING = {
    "kv_connector": "OffloadingConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {"cpu_bytes_to_use": 1 << 24},
}
SIBLING = {
    "kv_connector": "SyncLoadConnector",
    "kv_connector_module_path": __name__,
    "kv_role": "kv_both",
    "kv_connector_extra_config": {"matched_tokens": 0, "is_async": False},
}


@pytest.mark.parametrize("report", ["failed_sync_recving", "invalid_block_ids"])
def test_failed_sync_load_is_not_offloaded(report):
    config = create_vllm_config(
        max_num_batched_tokens=1000, disable_hybrid_kv_cache_manager=False
    )
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"connectors": [OFFLOADING, SIBLING]},
        kv_load_failure_policy="fail",
    )
    scheduler = create_scheduler(config, 100, make_kv_cache_config(16, num_blocks=100))

    def update(output, **kv_connector_output):
        req_ids = list(output.num_scheduled_tokens)
        model_output = ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[[0]] * len(req_ids),
            kv_connector_output=KVConnectorOutput(**kv_connector_output),
        )
        scheduler.update_from_output(output, model_output)

    # Request 1's synchronous load fails, so the request errors out.
    scheduler.add_request(create_request(1, num_tokens=50, common_prefix_len=50))
    output = scheduler.schedule()
    loaded = scheduler.kv_cache_manager.get_block_ids("id-1")[0][:2]
    failed = {"id-1"} if report == "failed_sync_recving" else set(loaded)
    update(output, **{report: failed})
    assert not scheduler.requests

    # The worker completes the store issued in the step of the failed load.
    stores = dict.fromkeys(output.kv_connector_metadata.metadata[0].store_jobs, 1)
    done = MultiKVConnectorWorkerMetadata((OffloadingWorkerMetadata(stores), None))
    update(scheduler.schedule(), kv_connector_worker_meta=done)

    # No valid KV for this prompt exists, so request 2 has nothing to load.
    scheduler.add_request(create_request(2, num_tokens=50, common_prefix_len=50))
    metadata = scheduler.schedule().kv_connector_metadata.metadata[0]
    assert not metadata.load_jobs
```

```sh
VLLM_TARGET_DEVICE=cpu pytest tests/v1/kv_connector/unit/test_failed_sync_load_offload.py
```

**Result** on `main` at `b9f8d1d50` (Linux, CPU):

```text
>       assert not metadata.load_jobs
E       AssertionError: assert not {1: TransferJob(req_id='id-2', src_spec=array([0, 1, 2], dtype=int32), dst_spec=array([2, 3, 4], dtype=int32), sync=False)}

FAILED tests/v1/kv_connector/unit/test_failed_sync_load_offload.py::test_failed_sync_load_is_not_offloaded[failed_sync_recving]
FAILED tests/v1/kv_connector/unit/test_failed_sync_load_offload.py::test_failed_sync_load_is_not_offloaded[invalid_block_ids]
2 failed, 1 warning in 2.51s
```

**Expected:** request 2 computes its prompt, because no valid KV for it exists anywhere.

**Scope, and what I have not verified**

- The test drives the real scheduler, `MultiConnector` and `OffloadingConnector`, with a small mock as the connector whose load fails. I have not reproduced it end to end with a real model or a real second connector, so wrong output is the expected consequence, not something I observed.
- `MoRIIOConnector` reports `failed_sync_recving`, and `LMCacheConnectorV1` and `FlexKVConnectorV1` implement `get_block_ids_with_load_errors()`. I have not tested any of them together with `OffloadingConnector`.
- `OffloadingConnector` on its own is not affected: a failure of its own synchronous load raises.

**Possible fix**

The offloading scheduler already receives the failure report. It could mark the pending store jobs that read affected blocks as failed, so they complete with `success=False` and their chunks are dropped, as for a store that fails in the worker. Two cases need care:

- Other requests can share the affected blocks, and with async scheduling a later step may already have issued stores for them. The scheduler computes that wider set for its own eviction, so passing it to the connector may be cleaner than recomputing it.
- With `recompute`, the request's chunks must be offered again after the bad ones are dropped.

I'm happy to work on a PR if this direction makes sense.

**Related, but different as far as I can tell:** #65923 and #71740 cover how the scheduler recovers from failed synchronous loads. #74963 changes how `OffloadingConnector` reports failures of its own loads.

Found with a CPU fuzzer for the scheduler and KV connectors that I'm building with AI assistance.

### Before submitting a new issue...

- [ ] Make sure you already searched for relevant issues, and asked the chatbot living at the bottom right corner of the [documentation page](https://docs.vllm.ai/en/latest/), which can answer lots of frequently asked questions.
