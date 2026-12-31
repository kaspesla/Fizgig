"""The Mac's row in the web UI (utils/mac_gpu.py): its size as Metal gives it, what is free never past the Mac's spare
memory, nothing off a Mac. macOS's tools are stood in for, so it runs anywhere."""
from types import SimpleNamespace

import pytest

from fizgig.utils import mac_gpu

GIB = 2 ** 30


@pytest.fixture
def mac(monkeypatch):
    """A Mac of `ram` GiB with `spare` GiB free, whose graphics hold `held` GiB; limit: iogpu.wired_limit_mb."""
    psutil = pytest.importorskip("psutil")
    import platform

    def make(ram, spare, held, limit=0):
        out = {"hw.memsize": str(ram * GIB), "iogpu.wired_limit_mb": str(limit), "machdep.cpu.brand_string": "Apple M9\n"}
        monkeypatch.setattr(mac_gpu.sys, "platform", "darwin")
        monkeypatch.setattr(platform, "machine", lambda: "arm64")
        monkeypatch.setattr(mac_gpu, "_FIXED", {})
        monkeypatch.setattr(mac_gpu, "_out", lambda *c: out.get(c[-1], f'"In use system memory"={held * GIB},'
                                                                       f'"Device Utilization %"=42'))
        monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=spare * GIB))
        return mac_gpu.row()
    return make


def test_the_row_of_a_mac(mac):
    r = mac(128, 110, 20)
    assert (r["name"], r["total_gb"], r["used_gb"], r["util"], r["uuid"]) == ("Apple M9", 96, 20, 42, "")
    assert mac(128, 30, 20)["used_gb"] == 66              # other apps hold the rest: 30 GB is all a run can have
    assert mac(24, 20, 1)["total_gb"] == 16               # Metal gives two thirds up to 36 GB
    assert mac(128, 110, 20, limit=112 * 1024)["total_gb"] == 112


def test_no_row_off_a_mac(monkeypatch):
    monkeypatch.setattr(mac_gpu.sys, "platform", "linux")
    assert mac_gpu.row() is None
