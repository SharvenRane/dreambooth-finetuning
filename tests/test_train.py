"""Tests that a DreamBooth training step actually reduces the combined loss."""

import torch

from src.data import make_synthetic_subject_data
from src.losses import DreamBoothLossOutput
from src.train import build_model, compute_losses, train_step


def test_train_step_returns_breakdown():
    state = build_model(seed=0)
    batch = make_synthetic_subject_data(batch_size=4)
    gen = torch.Generator().manual_seed(123)
    out = train_step(state, batch, prior_weight=1.0, generator=gen)
    assert isinstance(out, DreamBoothLossOutput)
    assert torch.isfinite(out.total)
    # total equals instance plus prior at weight 1
    assert torch.allclose(out.total, out.instance + out.prior, atol=1e-6)


def test_training_reduces_combined_loss():
    state = build_model(seed=0, lr=1e-2)
    batch = make_synthetic_subject_data(batch_size=8)

    # measure the loss on fixed noise before any training
    eval_gen = torch.Generator().manual_seed(999)
    with torch.no_grad():
        before = compute_losses(state, batch, prior_weight=1.0, generator=eval_gen).total.item()

    # train several steps with independent noise draws
    train_gen = torch.Generator().manual_seed(7)
    for _ in range(60):
        train_step(state, batch, prior_weight=1.0, generator=train_gen)

    # re-measure on the same fixed eval noise
    eval_gen = torch.Generator().manual_seed(999)
    with torch.no_grad():
        after = compute_losses(state, batch, prior_weight=1.0, generator=eval_gen).total.item()

    assert after < before, f"expected loss to drop, before={before}, after={after}"


def test_both_components_trend_down():
    state = build_model(seed=1, lr=1e-2)
    batch = make_synthetic_subject_data(batch_size=8, seed=1)

    eval_gen = torch.Generator().manual_seed(42)
    with torch.no_grad():
        start = compute_losses(state, batch, prior_weight=1.0, generator=eval_gen)
    start_inst, start_prior = start.instance.item(), start.prior.item()

    train_gen = torch.Generator().manual_seed(3)
    for _ in range(80):
        train_step(state, batch, prior_weight=1.0, generator=train_gen)

    eval_gen = torch.Generator().manual_seed(42)
    with torch.no_grad():
        end = compute_losses(state, batch, prior_weight=1.0, generator=eval_gen)

    assert end.instance.item() < start_inst
    assert end.prior.item() < start_prior


def test_prior_weight_scales_gradient_contribution():
    # with prior_weight 0 the class branch must not affect the parameter update
    # direction of the instance only objective; here we simply confirm a step at
    # weight 0 still reduces the instance loss while ignoring prior.
    state = build_model(seed=2, lr=1e-2)
    batch = make_synthetic_subject_data(batch_size=8, seed=2)

    eval_gen = torch.Generator().manual_seed(11)
    with torch.no_grad():
        before = compute_losses(state, batch, prior_weight=0.0, generator=eval_gen)

    train_gen = torch.Generator().manual_seed(5)
    for _ in range(60):
        train_step(state, batch, prior_weight=0.0, generator=train_gen)

    eval_gen = torch.Generator().manual_seed(11)
    with torch.no_grad():
        after = compute_losses(state, batch, prior_weight=0.0, generator=eval_gen)

    assert after.instance.item() < before.instance.item()
    # at weight 0 the prior term is excluded from total
    assert after.total.item() == after.instance.item()
