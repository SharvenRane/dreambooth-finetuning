"""Behavior tests for the DreamBooth loss math."""

import math

import pytest
import torch

from src.losses import (
    dreambooth_loss,
    instance_loss,
    prior_preservation_loss,
)


def test_instance_and_prior_match_mse():
    torch.manual_seed(0)
    pred = torch.randn(3, 4, 8, 8)
    target = torch.randn(3, 4, 8, 8)

    expected = torch.mean((pred - target) ** 2)
    assert torch.allclose(instance_loss(pred, target), expected, atol=1e-6)
    assert torch.allclose(prior_preservation_loss(pred, target), expected, atol=1e-6)


def test_loss_is_zero_when_prediction_is_perfect():
    target = torch.randn(2, 4, 8, 8)
    out = dreambooth_loss(target, target, target, target, prior_weight=1.0)
    assert out.instance.item() == pytest.approx(0.0, abs=1e-7)
    assert out.prior.item() == pytest.approx(0.0, abs=1e-7)
    assert out.total.item() == pytest.approx(0.0, abs=1e-7)


def test_total_is_instance_plus_weighted_prior():
    torch.manual_seed(1)
    ip = torch.randn(2, 4, 6, 6)
    it = torch.randn(2, 4, 6, 6)
    pp = torch.randn(2, 4, 6, 6)
    pt = torch.randn(2, 4, 6, 6)

    for weight in (0.0, 0.5, 1.0, 2.0):
        out = dreambooth_loss(ip, it, pp, pt, prior_weight=weight)
        expected_total = out.instance + weight * out.prior
        assert torch.allclose(out.total, expected_total, atol=1e-6)


def test_prior_weight_zero_drops_prior_term():
    torch.manual_seed(2)
    ip = torch.randn(2, 4, 5, 5)
    it = torch.randn(2, 4, 5, 5)
    pp = torch.randn(2, 4, 5, 5)
    pt = torch.randn(2, 4, 5, 5)

    out = dreambooth_loss(ip, it, pp, pt, prior_weight=0.0)
    assert torch.allclose(out.total, out.instance, atol=1e-6)


def test_higher_weight_gives_larger_total_when_prior_positive():
    torch.manual_seed(3)
    ip = torch.randn(2, 4, 5, 5)
    it = torch.randn(2, 4, 5, 5)
    pp = torch.randn(2, 4, 5, 5)
    pt = torch.randn(2, 4, 5, 5)

    low = dreambooth_loss(ip, it, pp, pt, prior_weight=0.5).total
    high = dreambooth_loss(ip, it, pp, pt, prior_weight=2.0).total
    assert high.item() > low.item()


def test_components_are_independent():
    # changing only the prior prediction must not move the instance loss
    torch.manual_seed(4)
    ip = torch.randn(2, 4, 5, 5)
    it = torch.randn(2, 4, 5, 5)
    pp_a = torch.randn(2, 4, 5, 5)
    pp_b = torch.randn(2, 4, 5, 5)
    pt = torch.randn(2, 4, 5, 5)

    a = dreambooth_loss(ip, it, pp_a, pt)
    b = dreambooth_loss(ip, it, pp_b, pt)
    assert torch.allclose(a.instance, b.instance, atol=1e-6)
    assert not torch.allclose(a.prior, b.prior, atol=1e-4)


def test_loss_is_non_negative():
    torch.manual_seed(5)
    ip = torch.randn(2, 4, 5, 5)
    it = torch.randn(2, 4, 5, 5)
    pp = torch.randn(2, 4, 5, 5)
    pt = torch.randn(2, 4, 5, 5)
    out = dreambooth_loss(ip, it, pp, pt, prior_weight=1.0)
    assert out.instance.item() >= 0.0
    assert out.prior.item() >= 0.0
    assert out.total.item() >= 0.0


def test_shape_mismatch_raises():
    a = torch.randn(2, 4, 5, 5)
    b = torch.randn(2, 4, 6, 6)
    with pytest.raises(ValueError):
        instance_loss(a, b)
    with pytest.raises(ValueError):
        prior_preservation_loss(a, b)


def test_negative_prior_weight_raises():
    a = torch.randn(2, 4, 5, 5)
    with pytest.raises(ValueError):
        dreambooth_loss(a, a, a, a, prior_weight=-1.0)


def test_total_is_differentiable():
    ip = torch.randn(2, 4, 5, 5, requires_grad=True)
    it = torch.randn(2, 4, 5, 5)
    pp = torch.randn(2, 4, 5, 5, requires_grad=True)
    pt = torch.randn(2, 4, 5, 5)
    out = dreambooth_loss(ip, it, pp, pt, prior_weight=1.0)
    out.total.backward()
    assert ip.grad is not None and torch.isfinite(ip.grad).all()
    assert pp.grad is not None and torch.isfinite(pp.grad).all()
