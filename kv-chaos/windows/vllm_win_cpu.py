# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Let vLLM's CPU platform build a config on Windows. Also a pytest plugin.

There is no Triton build for Windows, and vLLM refuses to configure x86 CPUs
without it. The scheduler never runs a kernel, so satisfy that one check and
leave HAS_TRITON False for the rest of vLLM.
"""

import os

import vllm.platforms.cpu as cpu
import vllm.triton_utils as triton_utils

_check = cpu.CpuPlatform.check_and_update_config.__func__


def _check_and_update_config(cls, vllm_config):
    saved, triton_utils.HAS_TRITON = triton_utils.HAS_TRITON, True
    try:
        return _check(cls, vllm_config)
    finally:
        triton_utils.HAS_TRITON = saved


cpu.CpuPlatform.check_and_update_config = classmethod(_check_and_update_config)
# os.sched_getaffinity is Linux-only; vLLM uses the CPU count on macOS too.
cpu.get_max_threads = lambda pid=0: os.cpu_count()
