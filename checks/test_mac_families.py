"""Every family trains on a Mac's graphics chip (MPS) as it does on the processor: a tiny model of the family (the block
swap checks' builders, and the families those leave out), Fizgig's LoRA round it, the family driver's own training loss -
the same loss and the same gradients. Real MPS, so skipped anywhere else: what it catches is an operation, a dtype
(float64) or a hard-coded "cuda" that a Mac can't run."""
import copy

import pytest
import torch

pytest.importorskip("fizgig.families.lora")
import test_simgpu_families as sim  # noqa: E402

from fizgig.families.lora import FamilyLoRA  # noqa: E402
from fizgig.families.registry import get as get_family  # noqa: E402
from fizgig.utils import accel  # noqa: E402

pytestmark = [pytest.mark.real_accel,
              pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a Mac's graphics (MPS)")]


def _anima(monkeypatch):
    from fizgig.anima import driver as D
    from fizgig.anima.model import Anima
    monkeypatch.setattr(D, "DTYPE", torch.float32)
    dit = Anima(**{**D.DIT_CONFIG, "max_img_h": 64, "max_img_w": 64, "max_frames": 4, "model_channels": 64,
                   "crossattn_emb_channels": 24, "adaln_lora_dim": 16, "num_blocks": 2, "num_heads": 4,
                   "use_llm_adapter": False}).float()
    ctx = torch.randn(1, 7, 24)
    monkeypatch.setattr(D.AnimaDriver, "_context", staticmethod(lambda dit, cond, device: ctx.to(device)))
    return dit, lambda g: (torch.randn(1, 16, 8, 8, generator=g), {})


def _vimoo(monkeypatch):
    from fizgig.vimoo.model import VimooLite
    dit = VimooLite(hidden_size=64, heads=2, depth=2, rope_dims=(8, 12, 12), text_dim=32, byt5_dim=16, vision_dim=8,
                    mod_rank=4, in_channels=48)
    return dit, lambda g: (torch.randn(1, 48, 3, 4, 4, generator=g), {"text": torch.randn(1, 6, 32, generator=g)})


def _ideogram(monkeypatch):
    from fizgig.ideogram46.model import Ideogram46Config, Ideogram46DiT
    dit = Ideogram46DiT(Ideogram46Config(emb_dim=96, num_layers=3, num_heads=2, intermediate_size=128, adanln_dim=32,
                                         llm_features_dim=64, mrope_section=(8, 8, 8))).float()
    return dit, lambda g: (torch.randn(1, 128, 4, 4, generator=g), {"llm": torch.randn(1, 5, 64, generator=g)})


def _sdxl(monkeypatch):
    diffusers = pytest.importorskip("diffusers")
    unet = diffusers.UNet2DConditionModel(
        sample_size=8, in_channels=4, out_channels=4, block_out_channels=(32, 64), layers_per_block=1,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"), up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        transformer_layers_per_block=(1, 1), attention_head_dim=(2, 4), use_linear_projection=True,
        cross_attention_dim=2048, addition_embed_type="text_time", addition_time_embed_dim=256,
        projection_class_embeddings_input_dim=2816)
    from fizgig.sdxl import driver as D
    monkeypatch.setattr(D, "DTYPE", torch.float32)
    return unet, lambda g: (torch.randn(1, 4, 8, 8, generator=g),
                            {"hidden_states": torch.randn(1, 77, 2048, generator=g),
                             "pooled": torch.randn(1, 1280, generator=g)})


def _acestep(monkeypatch):
    from fizgig.acestep import driver as D
    from fizgig.acestep.model import AceConfig, AceStep15
    monkeypatch.setattr(D, "DTYPE", torch.float32)
    dit = AceStep15(AceConfig(hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=2,
                              num_key_value_heads=1, encoder_hidden_size=64, encoder_intermediate_size=96,
                              encoder_num_attention_heads=2, encoder_num_key_value_heads=1, head_dim=32,
                              layer_types=["sliding_attention", "full_attention"], text_hidden_dim=24,
                              num_lyric_encoder_hidden_layers=2, num_timbre_encoder_hidden_layers=2)).float()
    for prm in dit.parameters():                    # its null condition and mask tokens wait for a checkpoint
        torch.nn.init.normal_(prm, std=0.05)
    return dit, lambda g: (torch.randn(1, 64, 32, generator=g), {"text": torch.randn(1, 6, 24, generator=g),
                                                                 "lyrics": torch.randn(1, 5, 24, generator=g)})


FAMILIES = {**{k: b for k, b in sim.FAMILIES.items()}, "anima": _anima, "vimoo": _vimoo, "ideogram46": _ideogram,
            "sdxl": _sdxl, "acestep15xl": _acestep}


def _step(drv, dit, lat, cond, device):
    dit = copy.deepcopy(dit).to(device)
    drv.enable_gradient_checkpointing(dit, True)
    torch.manual_seed(2)
    net = FamilyLoRA(dit, drv, device=device)
    net.add_trainable(4, 4)
    g = torch.Generator().manual_seed(3)
    for p in net.parameters():
        p.data = (torch.randn(p.shape, generator=g) * 0.05).to(device, p.dtype)
    dit.train()
    loss, _ = drv.training_loss(dit, lat.to(device), {k: v.to(device) for k, v in cond.items()},
                                torch.Generator().manual_seed(4))
    loss.backward()
    return float(loss.detach()), [None if p.grad is None else p.grad.float().cpu() for p in net.parameters()]


@pytest.mark.parametrize("key", sorted(FAMILIES))
def test_family_trains_on_mps_as_on_the_cpu(key, monkeypatch):
    drv = get_family(key).load_driver()
    torch.manual_seed(0)
    dit, item = FAMILIES[key](monkeypatch)[:2]
    for prm in dit.parameters():                   # a final layer that starts at zero would hide every difference
        if prm.dim() > 1 and float(prm.detach().abs().sum()) == 0:
            torch.nn.init.normal_(prm, std=0.05)
    dit.requires_grad_(False)
    lat, cond = item(torch.Generator().manual_seed(1))
    # noise a model draws on its own device (H3's sound, for a clip without any) comes from the CPU for both
    randn = torch.randn

    def same_noise(*size, device=None, generator=None, **kw):
        if device is None or generator is not None:
            return randn(*size, device=device, generator=generator, **kw)
        return randn(*size, generator=torch.Generator().manual_seed(5), **kw).to(device)
    monkeypatch.setattr(torch, "randn", same_noise)
    with monkeypatch.context() as m:
        if key == "flux3":                         # it runs under the card's autocast: the CPU's stands in for it
            m.setattr(accel, "is_gpu", lambda dev: True)
        want, want_g = _step(drv, dit, lat, cond, "cpu")
    got, got_g = _step(drv, dit, lat, cond, "mps")
    half = key == "flux3" or next(iter(dit.parameters())).dtype == torch.bfloat16
    assert got == pytest.approx(want, rel=2e-2 if half else 1e-3)
    a = torch.cat([g.flatten() for g in want_g if g is not None])
    b = torch.cat([g.flatten() for g in got_g if g is not None])
    assert a.shape == b.shape and torch.isfinite(b).all() and float(a.norm()) > 0
    print(key, "gradients differ by", float((a - b).norm() / a.norm()))
    assert float((a - b).norm() / a.norm()) < (0.15 if half else 1e-2)
