"""Attention's hand-written backward for training on a Mac (fizgig/modules/mps_attention.py): PyTorch's own gradients,
in as many pieces as it takes; on a Mac, without keeping a table per layer."""
import pytest
import torch
import torch.nn.functional as F

from fizgig.modules import mps_attention as M


def grads(fn, device, dtype, s=40, heads=6):
    g = torch.Generator().manual_seed(0)
    xs = [(torch.randn(2, heads, s, 16, generator=g) * 2).to(device, dtype).requires_grad_() for _ in range(3)]
    w = torch.randn(2, heads, s, 16, generator=g).to(device, dtype)
    y = fn(*xs)
    (y * w).sum().backward()
    return [t.detach().cpu().double() for t in (y, *(x.grad for x in xs))]


@pytest.mark.parametrize("table", [1, 2 * 40 * 40 * 4, 10 ** 9])       # one head at a time, 4 then 2, all at once
def test_the_gradients_are_pytorchs(monkeypatch, table):
    monkeypatch.setattr(M, "_TABLE_ELEMENTS", table)
    for a, b in zip(grads(M.attention, "cpu", torch.float64), grads(F.scaled_dot_product_attention, "cpu", torch.float64)):
        assert torch.allclose(a, b, rtol=1e-5, atol=1e-5)              # the softmax is fp32's


mac = [pytest.mark.real_accel, pytest.mark.skipif(not torch.backends.mps.is_available(), reason="a Mac's graphics")]


@pytest.mark.parametrize("dtype, tol", [pytest.param(torch.float32, 1e-4, marks=mac),
                                        pytest.param(torch.bfloat16, 3e-2, marks=mac)])
def test_on_mps(dtype, tol):
    for a, b in zip(grads(M.attention, "mps", dtype), grads(F.scaled_dot_product_attention, "cpu", torch.float64)):
        assert (a - b).norm() / b.norm() < tol


@pytest.mark.real_accel
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="a Mac's graphics")
def test_h3_keeps_no_table_for_the_backward():
    from fizgig.minimax.model import h3_attention
    q = torch.randn(1, 8, 2000, 32, device="mps", dtype=torch.bfloat16, requires_grad=True)
    torch.mps.synchronize()
    before = torch.mps.current_allocated_memory()
    y = h3_attention(q, q, q)
    torch.mps.synchronize()
    assert torch.mps.current_allocated_memory() - before < 8 * 2000 * 2000 // 4      # a table is 64 MB in bf16
    y.sum().backward()
