# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Let unmodified vLLM scheduler code import on Windows.

setup.ps1 loads this at interpreter start-up in the project's venv only.
"""

import asyncio

# These probe os.register_at_fork at import, so load them before it exists.
import concurrent.futures.thread  # noqa: F401
import ctypes
import logging  # noqa: F401
import os
import random  # noqa: F401
import sys
import types

# torch needs a newer C++ runtime than many machines have. setup.ps1 installs one
# in the venv, and loading it here makes it win over the system copy.
for name in ("vcruntime140", "vcruntime140_1", "msvcp140", "msvcp140_1", "msvcp140_2"):
    path = os.path.join(sys.prefix, "Scripts", f"{name}.dll")
    if os.path.exists(path):
        ctypes.WinDLL(path)


def _unavailable(*args, **kwargs):
    raise OSError("not available on Windows (kv-chaos import shim)")


def _add_module(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    sys.modules.setdefault(name, module)


_add_module(
    "uvloop",
    run=asyncio.run,
    new_event_loop=asyncio.new_event_loop,
    install=lambda: None,
    EventLoopPolicy=asyncio.DefaultEventLoopPolicy,
    Loop=asyncio.AbstractEventLoop,
)
_add_module(
    "fcntl",
    LOCK_SH=1,
    LOCK_EX=2,
    LOCK_NB=4,
    LOCK_UN=8,
    flock=_unavailable,
    fcntl=_unavailable,
    ioctl=_unavailable,
)
if not hasattr(os, "register_at_fork"):  # Windows never forks
    os.register_at_fork = lambda **kwargs: None
