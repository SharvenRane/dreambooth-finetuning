"""Tests for the scheduler, text encoder, and UNet building blocks."""

import pytest
import torch

from src.scheduler import DDPMScheduler
from src.text_encoder import TinyTextEncoder, TokenVocab
from src.unet import TinyUNet, sinusoidal_embedding


def test_scheduler_schedule_is_monotone():
    sched = DDPMScheduler(num_train_timesteps=50)
    # cumulative product of alphas falls as t grows
    acp = sched.alphas_cumprod
    assert torch.all(acp[1:] <= acp[:-1] + 1e-7)
    assert acp[0] <= 1.0 and acp[-1] > 0.0


def test_scheduler_add_noise_identity_at_t0_is_mostly_signal():
    sched = DDPMScheduler(num_train_timesteps=50)
    clean = torch.ones(2, 4, 4, 4)
    noise = torch.zeros_like(clean)
    t = torch.zeros(2, dtype=torch.long)
    noisy = sched.add_noise(clean, noise, t)
    # with zero noise the result is sqrt(alpha_bar) * clean, close to clean at t0
    assert torch.all(noisy > 0.9)


def test_scheduler_add_noise_shapes_and_validation():
    sched = DDPMScheduler(num_train_timesteps=10)
    clean = torch.randn(3, 4, 5, 5)
    noise = torch.randn(3, 4, 5, 5)
    t = sched.sample_timesteps(3)
    out = sched.add_noise(clean, noise, t)
    assert out.shape == clean.shape

    with pytest.raises(ValueError):
        sched.add_noise(clean, noise, torch.tensor([0, 1]))  # wrong batch
    with pytest.raises(ValueError):
        sched.add_noise(clean, noise, torch.tensor([0, 1, 99]))  # out of range


def test_vocab_encode_and_pad():
    vocab = TokenVocab.default()
    ids = vocab.encode("a photo of sks dog", max_len=8)
    assert len(ids) == 8
    assert ids[-1] == vocab.pad_id  # padded
    with pytest.raises(KeyError):
        vocab.encode("a photo of banana")


def test_text_encoder_ignores_padding():
    vocab = TokenVocab.default()
    enc = TinyTextEncoder(vocab_size=vocab.size, embed_dim=16)
    enc.eval()
    short = vocab.encode_batch(["a photo of sks dog"], max_len=6)
    longer = vocab.encode_batch(["a photo of sks dog"], max_len=10)
    with torch.no_grad():
        a = enc(short)
        b = enc(longer)
    # mean pooling masks padding, so extra pad tokens must not change the output
    assert torch.allclose(a, b, atol=1e-6)
    assert a.shape == (1, 16)


def test_sinusoidal_embedding_shape_and_range():
    t = torch.arange(5)
    emb = sinusoidal_embedding(t, 16)
    assert emb.shape == (5, 16)
    assert torch.all(emb <= 1.0) and torch.all(emb >= -1.0)
    with pytest.raises(ValueError):
        sinusoidal_embedding(t, 15)  # odd dim


def test_unet_forward_shape():
    unet = TinyUNet(in_channels=4, base_channels=8, text_embed_dim=16)
    noisy = torch.randn(2, 4, 8, 8)
    t = torch.randint(0, 100, (2,))
    text = torch.randn(2, 16)
    out = unet(noisy, t, text)
    assert out.shape == noisy.shape


def test_unet_conditioning_changes_output():
    torch.manual_seed(0)
    unet = TinyUNet(in_channels=4, base_channels=8, text_embed_dim=16)
    unet.eval()
    noisy = torch.randn(1, 4, 8, 8)
    t = torch.zeros(1, dtype=torch.long)
    text_a = torch.zeros(1, 16)
    text_b = torch.ones(1, 16)
    with torch.no_grad():
        out_a = unet(noisy, t, text_a)
        out_b = unet(noisy, t, text_b)
    # different text conditioning should change the prediction
    assert not torch.allclose(out_a, out_b, atol=1e-5)
