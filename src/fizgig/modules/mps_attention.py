"""Attention for training on a Mac. MPS has no memory-efficient attention with a backward: autograd takes PyTorch's plain
maths, and each layer keeps its [heads, S, S] tables until the backward (5-6 GB a layer for a 73-frame H3 clip at
512 px), which then holds several more at once. Here the forward is MPS's fast kernel, which keeps q, k and v only, and
the backward is written out, building the table a few heads at a time: at S = 5,300 a 3.8 GB peak instead of 24, in
about half the time."""
import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

_TABLE_ELEMENTS = 128 * 1024 * 1024        # of the [heads, S, S] table built at once in the backward


class _Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        ctx.save_for_backward(q, k, v)
        return F.scaled_dot_product_attention(q, k, v)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        q, k, v = ctx.saved_tensors
        scale = q.shape[-1] ** -0.5
        step = max(1, _TABLE_ELEMENTS // (q.shape[0] * q.shape[2] * k.shape[2]))
        gq, gk, gv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        for a in range(0, q.shape[1], step):
            i = slice(a, a + step)
            qi, ki, vi, gi = q[:, i], k[:, i], v[:, i], grad[:, i]
            p = torch.softmax((qi @ ki.transpose(-1, -2) * scale).float(), dim=-1)
            gv[:, i] = p.to(q.dtype).transpose(-1, -2) @ gi
            d = (gi @ vi.transpose(-1, -2)).float()                  # back through the softmax, in fp32 as it was
            d = d.sub_((p * d).sum(-1, keepdim=True)).mul_(p).to(q.dtype)
            del p
            gq[:, i] = d @ ki * scale
            gk[:, i] = d.transpose(-1, -2) @ qi * scale
            del d
        return gq, gk, gv


def attention(q, k, v):
    """F.scaled_dot_product_attention(q, k, v) of [B, H, S, D] with no mask and no dropout."""
    return _Attention.apply(q, k, v)
