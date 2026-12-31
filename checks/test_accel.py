"""fizgig.utils.accel: the one place Fizgig asks the graphics card things, NVIDIA, AMD or Apple Silicon."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from fizgig.utils import accel  # noqa: E402


@pytest.fixture
def as_backend(monkeypatch):
    """Pretend the machine has the given backend (the lru_cache'd probe is swapped out, then restored)."""
    def _set(name):
        monkeypatch.setattr(accel, "backend", lambda: name)
    yield _set


@pytest.mark.real_accel
def test_backend_is_one_of_three():
    assert accel.backend() in ("cuda", "mps", "cpu")
    assert accel.is_available() == (accel.backend() != "cpu")


def test_cpu_machine_answers_without_a_card(as_backend):
    as_backend("cpu")
    assert accel.device() == torch.device("cpu")
    assert accel.mem_get_info() == (0, 0)
    assert accel.total_memory() == 0
    assert accel.get_rng_state_all() is None
    accel.set_rng_state_all(None)
    accel.empty_cache()
    accel.synchronize()
    assert not any((accel.supports_streams(), accel.supports_bitsandbytes(), accel.supports_compile(),
                    accel.supports_fp8_compute(), accel.needs_block_swap()))
    with accel.stream(object()):
        pass


def test_mac_turns_off_every_cuda_only_path(as_backend):
    as_backend("mps")
    assert accel.device() == torch.device("mps")
    assert accel.device(3) == torch.device("mps")     # an index means nothing on a Mac
    assert not any((accel.supports_streams(), accel.supports_bitsandbytes(), accel.supports_compile(),
                    accel.supports_fp8_compute(), accel.needs_block_swap()))


def test_nf4_on_a_mac_needs_bitsandbytes_mps_backend(as_backend, monkeypatch):
    import importlib.util
    as_backend("cpu")
    assert not accel.supports_nf4()
    as_backend("cuda")
    assert accel.supports_nf4()
    as_backend("mps")
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda n, *a: object() if n == "bitsandbytes.backends.mps" else real(n, *a))
    assert accel.supports_nf4() and not accel.supports_bitsandbytes()   # NF4 yes, 8-bit optimizers no
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: None)  # an older bitsandbytes
    assert not accel.supports_nf4()


def test_cuda_keeps_every_path(as_backend):
    as_backend("cuda")
    assert accel.device() == torch.device("cuda")
    assert accel.device(1) == torch.device("cuda", 1)
    assert all((accel.supports_streams(), accel.supports_bitsandbytes(), accel.supports_compile(),
                accel.supports_fp8_compute(), accel.needs_block_swap()))


def test_is_gpu():
    assert accel.is_gpu("cuda:0") and accel.is_gpu("mps") and accel.is_gpu(torch.device("cuda"))
    assert not accel.is_gpu("cpu") and not accel.is_gpu(None)


def test_out_of_memory_is_what_cuda_raises():
    assert accel.OutOfMemoryError is torch.cuda.OutOfMemoryError


@pytest.mark.real_accel
@pytest.mark.skipif(not (torch.backends.mps.is_available() and not torch.cuda.is_available()), reason="needs a Mac")
def test_mac_memory_and_rng_are_real():
    free, total = accel.mem_get_info()
    assert 0 < free <= total == accel.total_memory()
    x = torch.ones(1024, 1024, device="mps")
    assert accel.memory_allocated() >= x.numel() * 4
    s = accel.get_rng_state_all()
    a = torch.rand(4, device="mps")
    accel.set_rng_state_all(s)
    assert torch.equal(a, torch.rand(4, device="mps"))
    accel.synchronize()
    accel.empty_cache()


def test_mac_plan_is_bf16_without_swap(as_backend, monkeypatch):
    from fizgig.families import quant
    from fizgig.families.registry import get
    as_backend("mps")
    monkeypatch.setattr(accel, "supports_nf4", lambda: True)
    krea2 = get("krea2")                                  # measured: bf16 28.9 GB, nf4 15.0
    assert quant.plan(krea2, None, free_gb=40.0) == ("bf16", 0, "a Mac: bf16, no block swap (memory is shared), "
                                                               "40.0 GB free")
    assert quant.plan(krea2, None, "int8", 12, free_gb=40.0)[:2] == ("int8", 0)
    assert quant.plan(krea2, None, "nf4", 12, free_gb=40.0)[:2] == ("nf4", 0)
    assert quant.plan(krea2, None, free_gb=24.0)[:2] == ("nf4", 0)    # bf16 won't fit a 24 GB Mac: NF4
    assert quant.plan(krea2, None, free_gb=10.0)[:2] == ("nf4", 0)    # nothing fits: the smallest
    monkeypatch.setattr(accel, "supports_nf4", lambda: False)        # bitsandbytes without its MPS backend
    assert quant.plan(krea2, None, free_gb=24.0)[:2] == ("bf16", 0)
    with pytest.raises(ValueError, match="NF4"):
        quant.plan(krea2, None, "nf4", free_gb=40.0)


def test_mac_plans_for_moss_and_h3_image(as_backend, monkeypatch):
    from fizgig.families import quant
    from fizgig.families.registry import get
    as_backend("mps")
    assert quant.plan(get("moss_image"), None, free_gb=40.0)[:2] == ("bf16", 0)
    assert quant.plan(get("minimax_image"), None, free_gb=40.0)[:2] == ("int8", 0)     # no bf16 offered: int8
    assert quant.plan(get("minimax_image"), None, "hqq", 20, free_gb=40.0)[:2] == ("hqq", 0)
    monkeypatch.setattr(accel, "supports_nf4", lambda: True)
    assert quant.plan(get("minimax_image"), None, free_gb=40.0)[:2] == ("int8", 0)     # int8 fits: kept
    assert quant.plan(get("minimax_image"), None, free_gb=20.0)[:2] == ("nf4", 0)      # int8 (22.7 GB) won't
    assert quant.plan(get("minimax_image"), None, "nf4", free_gb=40.0)[:2] == ("nf4", 0)


def test_a_mac_goes_without_checkpointing_only_where_it_fits(as_backend, monkeypatch):
    """The figures are NVIDIA's; a Mac's peak is higher (an H3 73-frame clip: 62 GB against 51.8), and past small
    pictures PyTorch's own attention keeps far more, so those stay checkpointed."""
    from fizgig.families import quant
    from fizgig.families.registry import get
    as_backend("mps")
    monkeypatch.setattr(quant, "card_gb", lambda: 96.0)
    h3 = lambda free: quant.plan_checkpointing(get("minimax"), "int8", 0, 5.8, free_gb=free, kind="clips")[0]
    assert h3(60.0) and not h3(70.0)                      # 51.8 x 1.2 + the 4 GB margin = 66.2
    klein = lambda mp: quant.plan_checkpointing(get("klein"), "bf16", 0, mp, free_gb=90.0)[0]
    assert not klein(0.25) and klein(1.0)


def test_refmod_never_swaps_on_a_mac(as_backend, monkeypatch):
    from fizgig.minimax import common, loader, refmod
    as_backend("mps")
    seen = {}

    class Dit:
        requires_grad_ = eval = lambda self, *a: self
        enable_gradient_checkpointing = lambda self: seen.update(ckpt=True)

    monkeypatch.setattr(loader, "load_minimax_h3_dit", lambda path, **kw: (seen.update(kw), Dit())[1])
    monkeypatch.setattr(common, "is_pruned_checkpoint", lambda p: True)
    for int8, want in ((True, "int8"), (False, "hqq")):
        monkeypatch.setattr(common, "int8_loadable", lambda p, v=int8: v)
        for swap in ("auto", 20):
            seen.clear()
            assert refmod.plan_and_load_dit("x", device="mps", dtype=torch.bfloat16, base_quant="auto", blocks_to_swap=swap)[1:] == (want, 0)
            assert seen["blocks_to_swap"] == 0 and seen["ckpt"]


def test_float64_tables_match_on_a_mac():
    """The float64 sinusoids / DCT, worked out on the CPU on a Mac, are the CPU's numbers (run here on the CPU path;
    the MPS branch is the same function on .cpu())."""
    from fizgig.moss_image.model import _time_sinusoid
    from fizgig.minimax.speed_boost import _dct
    t = torch.tensor([0.0, 250.5, 999.0])
    assert _time_sinusoid(t, 128).dtype == torch.float32 and _time_sinusoid(t, 128).shape == (3, 256)
    assert _dct(16, "cpu").dtype == torch.float32

