import os
import sys

# the checks import Fizgig from the repo's src/, without installing it
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _accel_as_on_the_checks_runner(request, monkeypatch):
    """The checks run as on the CPU checks runner on every machine: fizgig.utils.accel sees no Mac graphics chip, so the
    planners don't take the Mac's own branch where a check simulates an NVIDIA card. A check about a real Mac marks
    itself @pytest.mark.real_accel."""
    if request.node.get_closest_marker("real_accel"):
        return
    try:
        import torch
    except Exception:
        return
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        def hidden():
            return False
        hidden.__wrapped__ = getattr(mps.is_available, "__wrapped__", mps.is_available)   # torch._dynamo reads it on import
        monkeypatch.setattr(mps, "is_available", hidden)


def pytest_configure(config):
    config.addinivalue_line("markers", "real_accel: the check sees this machine's real graphics card (accel)")
