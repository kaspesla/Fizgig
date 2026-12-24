"""MiniMax H3 video on a Mac's graphics gives the CPU's numbers: the video VAE's convolution, and a clip's training step."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

pytestmark = [pytest.mark.real_accel,
              pytest.mark.skipif(not torch.backends.mps.is_available() or torch.cuda.is_available(), reason="needs a Mac")]


def _close(mac, cpu, tol=1e-4):
    mac, cpu = mac.detach().float().cpu(), cpu.detach().float()
    assert mac.shape == cpu.shape
    assert float((mac - cpu).norm() / cpu.norm()) < tol


@pytest.mark.parametrize("kernel, stride, padding", [(3, 1, 1), (3, (2, 2, 2), (1, 0, 0)), (3, (1, 2, 2), (1, 0, 0)),
                                                     (1, 1, 0)])
@pytest.mark.parametrize("frames", [1, 5, 17])
def test_vae_convolution(kernel, stride, padding, frames):
    from fizgig.minimax.vae import CausalConv3d
    torch.manual_seed(0)
    conv = CausalConv3d(4, 6, kernel_size=kernel, stride=stride, padding=padding).requires_grad_(False)
    x = torch.randn(2, 4, frames, 16, 12)
    cpu = conv(x)
    _close(conv.to("mps")(x.to("mps")), cpu)


def test_a_clip_with_sound_trains():
    from fizgig.minimax.model import MiniMaxH3Config, MiniMaxH3DiT, audio_latents_for_frames
    torch.manual_seed(0)
    dit = MiniMaxH3DiT(MiniMaxH3Config(hidden_size=128, num_layers=2, token_refiner_num_layers=1, num_attention_heads=1,
                                       attention_head_dim=128, ffn_hidden_size=128, text_dim=24,
                                       time_embed_hidden_size=64, time_embed_dim=32)).float().requires_grad_(False)
    video, text = torch.randn(1, 24, 7, 8, 6), torch.randn(1, 5, 24)              # 7 latent frames: a 22-frame clip
    sound = torch.randn(audio_latents_for_frames(22) * 2, 32)

    def step(device):
        words = text.to(device).requires_grad_(True)
        v, a = dit.to(device)(video.to(device), torch.tensor([0.4], device=device), words,
                              audio_rows=sound.to(device), return_audio=True)
        (v.pow(2).mean() + a.pow(2).mean()).backward()
        return v, a, words.grad

    for mac, cpu in zip([t.cpu() for t in step("mps")], step("cpu")):
        _close(mac, cpu)
