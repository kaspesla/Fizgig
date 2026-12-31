"""The graphics card Fizgig trains on, whichever kind it is: NVIDIA (CUDA), AMD (ROCm, which PyTorch presents as CUDA)
or Apple Silicon (MPS). Code that has to ask the card something - which device, how much memory is free, empty the
cache, wait for it - asks here instead of torch.cuda, so it works on a Mac too.

On CUDA and ROCm every helper is the torch.cuda call it stands for, so NVIDIA and AMD behave exactly as before.
On a Mac the processor and the graphics chip share one memory: "the card's memory" is what Metal recommends one
process uses (about three quarters of the RAM), less what the rest of the Mac is using right now."""

from __future__ import annotations

import contextlib
from typing import Optional, Tuple, Union

import torch

DeviceLike = Optional[Union[str, int, torch.device]]


def backend() -> str:
    """"cuda" (NVIDIA or AMD), "mps" (Apple Silicon) or "cpu". Asked afresh each time (both probes are cheap), so a
    check that stands in a card for torch.cuda is seen here too."""
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def is_available() -> bool:
    """A graphics card to train on, of any kind."""
    return backend() != "cpu"


def is_cuda() -> bool:
    return backend() == "cuda"


def is_mps() -> bool:
    return backend() == "mps"


def device(index: Optional[int] = None) -> torch.device:
    """The device to put the model on: the card, or the CPU when there is none. index only means something on CUDA."""
    b = backend()
    if b == "cuda" and index is not None:
        return torch.device("cuda", index)
    return torch.device(b)


def device_type() -> str:
    """The card's device string for code that plans for a card without looking for one ("cuda" also when there is none:
    the load then says so): "mps" on a Mac, else "cuda"."""
    return "mps" if is_mps() else "cuda"


def device_name() -> str:
    """What the card is called, e.g. "NVIDIA GeForce RTX 5090" or "Apple M3 Max"."""
    b = backend()
    if b == "cuda":
        return torch.cuda.get_device_name(torch.cuda.current_device())
    if b == "mps":
        import platform
        import subprocess
        try:
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                 timeout=2).stdout.strip()
            if out:
                return out
        except Exception:
            pass
        return f"Apple Silicon ({platform.machine()})"
    return "CPU"


def _as_device(dev: DeviceLike) -> Optional[torch.device]:
    if dev is None:
        return None
    if isinstance(dev, int):
        return torch.device(backend(), dev) if backend() == "cuda" else torch.device(backend())
    return torch.device(dev)


def _is_type(dev: DeviceLike, kind: str) -> bool:
    d = _as_device(dev)
    return (backend() == kind) if d is None else d.type == kind


def is_gpu(dev: DeviceLike) -> bool:
    """dev is a graphics card (cuda or mps), not the CPU. Use this where code asked `device.type == "cuda"` to mean
    "on the card"."""
    d = _as_device(dev)
    return d is not None and d.type in ("cuda", "mps")


def empty_cache() -> None:
    """Hand the allocator's cached blocks back (torch.cuda.empty_cache / torch.mps.empty_cache)."""
    b = backend()
    if b == "cuda":
        torch.cuda.empty_cache()
    elif b == "mps":
        torch.mps.empty_cache()


def synchronize(dev: DeviceLike = None) -> None:
    """Wait until the card has finished everything queued."""
    if _is_type(dev, "cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif _is_type(dev, "mps") and is_mps():
        torch.mps.synchronize()


def _mac_ram_available() -> Optional[int]:
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        return None


def total_memory(dev: DeviceLike = None) -> int:
    """The card's memory in bytes. On a Mac: what Metal recommends one process uses."""
    b = backend()
    if b == "cuda":
        d = _as_device(dev)
        idx = d.index if d is not None and d.type == "cuda" and d.index is not None else torch.cuda.current_device()
        return int(torch.cuda.get_device_properties(idx).total_memory)
    if b == "mps":
        return int(torch.mps.recommended_max_memory())
    return 0


def mem_get_info(dev: DeviceLike = None) -> Tuple[int, int]:
    """(free, total) in bytes, as torch.cuda.mem_get_info. On a Mac free is the recommended share less what Metal has
    handed this process, and never more than the RAM the Mac has spare right now (other apps share that memory)."""
    b = backend()
    if b == "cuda":
        d = _as_device(dev)
        idx = d.index if d is not None and d.type == "cuda" and d.index is not None else torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(idx)
        return int(free), int(total)
    if b == "mps":
        total = int(torch.mps.recommended_max_memory())
        used = int(torch.mps.driver_allocated_memory())
        free = max(0, total - used)
        spare = _mac_ram_available()
        if spare is not None:
            # memory this process already has from Metal but isn't using (the allocator's cache) is free to it too
            cached = max(0, used - int(torch.mps.current_allocated_memory()))
            free = min(free, spare + cached)
        return free, total
    return 0, 0


def memory_allocated(dev: DeviceLike = None) -> int:
    """Bytes held by live tensors."""
    b = backend()
    if b == "cuda":
        return int(torch.cuda.memory_allocated(_as_device(dev)))
    if b == "mps":
        return int(torch.mps.current_allocated_memory())
    return 0


def memory_reserved(dev: DeviceLike = None) -> int:
    """Bytes the allocator holds, live tensors and cache together."""
    b = backend()
    if b == "cuda":
        return int(torch.cuda.memory_reserved(_as_device(dev)))
    if b == "mps":
        return int(torch.mps.driver_allocated_memory())
    return 0


def max_memory_reserved(dev: DeviceLike = None) -> int:
    """The peak of memory_reserved since the last reset. MPS keeps no peak: there it is the current value."""
    if backend() == "cuda":
        return int(torch.cuda.max_memory_reserved(_as_device(dev)))
    return memory_reserved(dev)


def max_memory_allocated(dev: DeviceLike = None) -> int:
    """The peak of memory_allocated since the last reset. MPS keeps no peak: there it is the current value."""
    if backend() == "cuda":
        return int(torch.cuda.max_memory_allocated(_as_device(dev)))
    return memory_allocated(dev)


def reset_peak_memory_stats(dev: DeviceLike = None) -> None:
    if backend() == "cuda":
        torch.cuda.reset_peak_memory_stats(_as_device(dev))


def get_rng_state_all():
    """The card's random state, to put back with set_rng_state_all; None when there is no card."""
    b = backend()
    if b == "cuda":
        return torch.cuda.get_rng_state_all()
    if b == "mps":
        return torch.mps.get_rng_state()
    return None


def set_rng_state_all(state) -> None:
    if state is None:
        return
    b = backend()
    if b == "cuda":
        torch.cuda.set_rng_state_all(state)
    elif b == "mps":
        torch.mps.set_rng_state(state)


OutOfMemoryError = torch.OutOfMemoryError   # what torch.cuda.OutOfMemoryError is an alias of; MPS raises it too


# --- What the card can do -------------------------------------------------------------------------------------------
# Each is False off NVIDIA/AMD, so a Mac never takes a path built on CUDA kernels.

def supports_streams() -> bool:
    """Side streams for copying weights while the card computes (block swap's prefetch)."""
    return backend() == "cuda"


def supports_bitsandbytes() -> bool:
    """bitsandbytes' 8-bit optimizers: CUDA kernels (their update step has no MPS version)."""
    return backend() == "cuda"


def supports_nf4() -> bool:
    """bitsandbytes' NF4 weights. CUDA; on a Mac, a bitsandbytes with its MPS backend (0.49+: the 4-bit ops in
    plain PyTorch on the Mac's graphics, or Metal kernels on macOS 26+)."""
    if backend() == "cuda":
        return True
    if backend() != "mps":
        return False
    import importlib.util
    try:
        return importlib.util.find_spec("bitsandbytes.backends.mps") is not None
    except ImportError:          # bitsandbytes not installed
        return False


def supports_compile() -> bool:
    """torch.compile's inductor backend (triton): CUDA only."""
    return backend() == "cuda"


def supports_fp8_compute() -> bool:
    """fp8 matrix multiplies (torch._scaled_mm). MPS stores fp8 but cannot multiply in it."""
    return backend() == "cuda"


def needs_block_swap() -> bool:
    """Whether moving blocks between the card and system RAM can help at all. On a Mac they are the same memory."""
    return backend() == "cuda"


def stream(s=None):
    """torch.cuda.stream(s) on CUDA; on anything else nothing (work runs in order on the one queue)."""
    if s is not None and backend() == "cuda":
        return torch.cuda.stream(s)
    return contextlib.nullcontext()
