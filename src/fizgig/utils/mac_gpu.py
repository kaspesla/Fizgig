"""The Mac's graphics chip for the web UI: what list_gpus and the sidebar's meter show. Read from macOS's own tools,
without importing torch (the server never does).

The chip shares the Mac's memory. As in utils/accel.py, "the card" is what Metal recommends one process uses, and what
is free is never more than the memory the Mac has spare right now."""

from __future__ import annotations

import re
import subprocess
import sys
from typing import Optional

_FIXED: dict = {}      # the chip's name and size: they don't change while Fizgig runs


def _out(*cmd) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=4).stdout


def _fixed() -> dict:
    if not _FIXED:
        ram = int(_out("/usr/sbin/sysctl", "-n", "hw.memsize"))
        try:                                                  # a limit set by hand (sysctl iogpu.wired_limit_mb); 0 = none
            limit = int(_out("/usr/sbin/sysctl", "-n", "iogpu.wired_limit_mb") or 0) * 2 ** 20
        except ValueError:
            limit = 0
        # Metal's own recommendation: three quarters of the memory (two thirds up to 36 GB)
        total = limit or int(ram * (0.75 if ram > 36 * 2 ** 30 else 2 / 3))
        _FIXED.update(total=total, name=_out("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string").strip()
                      or "Apple Silicon")
    return _FIXED


def row() -> Optional[dict]:
    """list_gpus' row for the Mac's graphics chip; None off a Mac, or on one without Apple Silicon."""
    if sys.platform != "darwin":
        return None
    try:
        import platform
        import psutil
        if platform.machine() != "arm64":
            return None
        chip = _fixed()
        stats = _out("/usr/sbin/ioreg", "-r", "-d", "1", "-c", "IOAccelerator")
        held = re.search(r'"In use system memory"=(\d+)', stats)
        busy = re.search(r'"Device Utilization %"=(\d+)', stats)
        used = max(int(held.group(1)) if held else 0, chip["total"] - psutil.virtual_memory().available)
        return {"index": 0, "name": chip["name"], "total_gb": chip["total"] / 2 ** 30,
                "used_gb": min(used, chip["total"]) / 2 ** 30, "uuid": "",
                "util": float(busy.group(1)) if busy else None, "temp": None, "power": None, "power_limit": None}
    except Exception:
        return None
