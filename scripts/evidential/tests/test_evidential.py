"""
Unit tests for the evidential head and F-EDL losses.
Run with:  pytest scripts/evidential/tests/
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import pytest

from evidential import (
    EvidentialHead,
    FEDLSegLoss,
    dirichlet_from_evidence,
    dirichlet_mean,
    dirichlet_uncertainty,
    dirichlet_dissonance,
    fedl_moments,
    fedl_uncertainty,
    fedl_brier_loss,
    fedl_p_regulariser,
    edl_digamma_loss,
    kl_regulariser,
)
from evidential.fedl_loss import (
    _onehot,
    kl_dirichlet_to_uniform,
    edl_log_loss,
    edl_mse_loss,
    class_weights_from_counts,
    normalise_class_weights,
    focal_modulation,
)


def test_dirichlet_basics():
    e = torch.tensor([[1.0, 3.0, 5.0, 1.0]]).view(1, 4, 1, 1)
    a = dirichlet_from_evidence(e)
    p = dirichlet_mean(a, dim=1)
    u = dirichlet_uncertainty(a, dim=1)
    assert torch.allclose(p.sum(dim=1), torch.ones(1, 1, 1), atol=1e-6)
    assert (u > 0).all() and (u <= 1).all()
    assert p.argmax(dim=1).item() == 2


def test_uncertainty_decreases_with_evidence():
    C = 5
    e_low  = torch.zeros(1, C, 1, 1)
    e_high = torch.full((1, C, 1, 1), 9.0)
    u_low  = dirichlet_uncertainty(dirichlet_from_evidence(e_low),  dim=1)
    u_high = dirichlet_uncertainty(dirichlet_from_evidence(e_high), dim=1)
    assert u_low.item() == pytest.approx(1.0, abs=1e-6)
    assert u_high.item() == pytest.approx(0.1,  abs=1e-6)


def test_dissonance_is_zero_for_dominant_class():
    e = torch.tensor([[100.0, 0.0, 0.0, 0.0]]).view(1, 4, 1, 1)
    a = dirichlet_from_evidence(e)
    diss = dirichlet_dissonance(a, dim=1)
    assert diss.item() == pytest.approx(0.0, abs=1e-3)


def test_dissonance_high_for_balanced_competition():
    e = torch.tensor([[20.0, 20.0, 0.0, 0.0]]).view(1, 4, 1, 1)
    a = dirichlet_from_evidence(e)
    diss = dirichlet_dissonance(a, dim=1)
    assert diss.item() > 0.4


def test_fedl_moments_match_paper():
    """At tau=0, mu = alpha/alpha0; var = mu(1-mu)/(alpha0+1)."""
    alpha = torch.tensor([[2.0, 3.0, 5.0]]).view(1, 3, 1, 1)
    p     = torch.tensor([[0.1, 0.3, 0.6]]).view(1, 3, 1, 1)
    tau   = torch.zeros(1, 1, 1, 1)
    mu, var = fedl_moments(alpha, p, tau)
    a0 = alpha.sum(dim=1, keepdim=True)
    assert torch.allclose(mu, alpha / a0, atol=1e-6)
    assert torch.allclose(var, mu * (1 - mu) / (a0 + 1), atol=1e-6)


def test_fedl_uncertainty_includes_tau():
    """C/(alpha0 + tau) — adding tau shrinks vacuity."""
    alpha = torch.full((1, 4, 1, 1), 1.0)
    tau0  = torch.zeros(1, 1, 1, 1)
    tau1  = torch.full((1, 1, 1, 1), 4.0)
    u0 = fedl_uncertainty(alpha, tau0)
    u1 = fedl_uncertainty(alpha, tau1)
    assert u0.item() == pytest.approx(1.0, abs=1e-6)
    assert u1.item() == pytest.approx(0.5, abs=1e-6)


def test_evidential_head_flexible_shapes():
    head = EvidentialHead(in_channels=64, num_classes=10, flexible=True)
    feats = torch.randn(2, 64, 32, 40)
    out = head(feats)
    assert out["alpha"].shape == (2, 10, 32, 40)
    assert out["p"].shape     == (2, 10, 32, 40)
    assert out["tau"].shape   == (2, 1, 32, 40)
    assert out["mu"].shape    == (2, 10, 32, 40)
    assert out["var"].shape   == (2, 10, 32, 40)
    assert out["uncertainty"].shape == (2, 32, 40)
    # mu, p both lie on the simplex
    assert torch.allclose(out["mu"].sum(dim=1),
                          torch.ones_like(out["mu"].sum(dim=1)), atol=1e-5)
    assert torch.allclose(out["p"].sum(dim=1),
                          torch.ones_like(out["p"].sum(dim=1)), atol=1e-5)
    assert (out["tau"] > 0).all()


def test_evidential_head_vanilla_shapes():
    head = EvidentialHead(in_channels=16, num_classes=4, flexible=False)
    feats = torch.randn(1, 16, 8, 8)
    out = head(feats)
    assert out["alpha"].shape == (1, 4, 8, 8)
    assert torch.allclose(out["mu"], out["p"], atol=1e-6)
    assert (out["tau"] == 0).all()


def test_kl_dirichlet_to_uniform_zero_at_uniform():
    alpha = torch.ones(1, 4, 2, 2)
    kl = kl_dirichlet_to_uniform(alpha)
    assert kl.abs().max().item() < 1e-5


def test_kl_zero_when_perfect_target_evidence():
    C = 4
    label = torch.full((1, 2, 2), 2)
    target_oh, _ = _onehot(label, C, ignore_index=255)
    alpha = target_oh * 100.0 + 1.0
    kl = kl_regulariser(alpha, target_oh)
    assert kl.item() < 0.1


def test_fedl_seg_loss_runs():
    """Full F-EDL flexible pipeline: head -> brier+p -> backward."""
    head = EvidentialHead(in_channels=32, num_classes=5, flexible=True)
    crit = FEDLSegLoss(num_classes=5, ce_warmup_epochs=0,
                       lambda_p=1.0, flexible=True)
    feats = torch.randn(2, 32, 16, 20, requires_grad=True)
    out = head(feats)
    labels = torch.randint(0, 5, (2, 16, 20))
    losses = crit(out, labels, epoch=5)
    assert "loss_brier" in losses
    assert "loss_p" in losses
    assert losses["loss"].requires_grad
    losses["loss"].backward()
    assert feats.grad is not None


def test_fedl_seg_loss_vanilla_path():
    """flexible=False uses EDL+KL terms."""
    head = EvidentialHead(in_channels=16, num_classes=4, flexible=False)
    crit = FEDLSegLoss(num_classes=4, ce_warmup_epochs=0,
                       lambda_kl_max=0.5, anneal_epochs=10, flexible=False)
    feats = torch.randn(1, 16, 8, 8, requires_grad=True)
    out = head(feats)
    labels = torch.randint(0, 4, (1, 8, 8))
    losses = crit(out, labels, epoch=5)
    assert "loss_edl" in losses
    assert "loss_kl" in losses
    losses["loss"].backward()
    assert feats.grad is not None


def test_ce_warmup_uses_ce():
    crit = FEDLSegLoss(num_classes=5, ce_warmup_epochs=10)
    head = EvidentialHead(in_channels=8, num_classes=5)
    feats = torch.randn(1, 8, 4, 4, requires_grad=True)
    out = head(feats)
    labels = torch.randint(0, 5, (1, 4, 4))
    losses = crit(out, labels, epoch=0)
    assert "loss_ce" in losses
    assert "loss_brier" not in losses
    assert "loss_edl" not in losses


def test_brier_zero_at_perfect_prediction():
    target = torch.zeros(1, 4, 2, 2)
    target[:, 1] = 1.0
    mu = target.clone()
    var = torch.zeros_like(mu)
    assert fedl_brier_loss(mu, var, target).item() == pytest.approx(0.0, abs=1e-6)
    assert fedl_p_regulariser(mu, target).item() == pytest.approx(0.0, abs=1e-6)


def test_uncertainty_decreases_with_correct_training():
    """Train on a fixed input/label and verify vacuity shrinks."""
    torch.manual_seed(0)
    head = EvidentialHead(in_channels=16, num_classes=4, flexible=False)
    crit = FEDLSegLoss(num_classes=4, ce_warmup_epochs=0,
                       lambda_kl_max=0.0, flexible=False, edl_form="digamma")
    optim = torch.optim.SGD(head.parameters(), lr=0.5)

    feats = torch.randn(1, 16, 4, 4)
    label = torch.full((1, 4, 4), 2)
    out0 = head(feats)
    u_before = out0["uncertainty"].mean().item()

    for _ in range(50):
        out = head(feats)
        loss = crit(out, label, epoch=0)["loss"]
        optim.zero_grad(); loss.backward(); optim.step()

    out1 = head(feats)
    assert out1["uncertainty"].mean().item() < u_before
    assert (out1["prob"].argmax(1) == 2).float().mean().item() > 0.5


# ==========================================================================
# Frequency-aware reweighting: class weights + focal modulation.
# All CPU-only and deterministic.
# ==========================================================================

def _vanilla_net_output(alpha):
    """Build the forward dict of a vanilla-EDL head from a given alpha."""
    a = alpha.clamp_min(1e-6)
    S = a.sum(dim=1, keepdim=True)
    mu = a / S
    return {
        "alpha": alpha,
        "p": mu,
        "mu": mu,
        "var": mu * (1.0 - mu) / (S + 1.0),
        "tau": torch.zeros_like(alpha[:, :1]),
        "prob": mu,
        "logits": alpha - 1.0,
    }


def _flexible_net_output(alpha, p=None, tau=None):
    from evidential.fedl_loss import _safe_alpha  # noqa
    if p is None:
        p = torch.softmax(alpha, dim=1)
    if tau is None:
        tau = torch.full_like(alpha[:, :1], 0.5)
    from evidential import fedl_moments
    mu, var = fedl_moments(alpha.clamp_min(1e-6), p, tau)
    return {"alpha": alpha, "p": p, "tau": tau, "mu": mu, "var": var,
            "prob": mu, "logits": alpha - 1.0}


def _toy_batch(C=4, B=2, H=6, W=5, seed=0, ignore_frac=0.2):
    g = torch.Generator().manual_seed(seed)
    alpha = torch.rand(B, C, H, W, generator=g) * 8.0 + 1.0
    labels = torch.randint(0, C, (B, H, W), generator=g)
    n_ign = int(ignore_frac * labels.numel())
    flat = labels.view(-1)
    idx = torch.randperm(flat.numel(), generator=g)[:n_ign]
    flat[idx] = 255
    return alpha, labels


# -- weight-vector construction ------------------------------------------- #

def test_class_weights_uniform_scheme_is_ones():
    w = class_weights_from_counts([10, 20, 30], scheme="uniform")
    assert torch.allclose(w, torch.ones(3))


def test_class_weights_inv_freq_ratio_and_mean():
    # ratios 1/n, then mean-1 normalised; cap disabled so ratios are exact.
    w = class_weights_from_counts([100.0, 10.0, 1.0], scheme="inv_freq",
                                  cap=None, normalise="mean")
    assert w.mean().item() == pytest.approx(1.0, abs=1e-6)
    assert (w[2] / w[0]).item() == pytest.approx(100.0, rel=1e-5)
    assert (w[1] / w[0]).item() == pytest.approx(10.0, rel=1e-5)


def test_class_weights_inv_sqrt_freq():
    w = class_weights_from_counts([100.0, 1.0], scheme="inv_sqrt_freq",
                                  cap=None, normalise="mean")
    assert (w[1] / w[0]).item() == pytest.approx(10.0, rel=1e-5)


def test_class_weights_effective_num_matches_cui2019():
    counts = [1000.0, 10.0]
    beta = 0.99
    raw = [(1 - beta) / (1 - beta ** n) for n in counts]
    w = class_weights_from_counts(counts, scheme="effective_num", beta=beta,
                                  cap=None, normalise="mean")
    ratio_ref = raw[1] / raw[0]
    assert (w[1] / w[0]).item() == pytest.approx(ratio_ref, rel=1e-4)
    assert w.mean().item() == pytest.approx(1.0, abs=1e-6)


def test_effective_num_literature_beta_is_degenerate_at_pixel_scale():
    """
    Cui et al. tune beta against sample counts; at 1e6-1e8 pixels per class
    beta^n underflows for every class and the scheme collapses to uniform.
    The builder must say so rather than silently returning ones.
    """
    import warnings
    counts = [1.0e6, 3.0e6, 1.4e8]
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        w = class_weights_from_counts(counts, scheme="effective_num", beta=0.9999)
    assert torch.allclose(w, torch.ones(3), atol=1e-4)
    assert any("degenerate" in str(r.message) for r in rec)


def test_effective_num_auto_beta_is_not_degenerate():
    counts = [1.0e6, 3.0e6, 1.4e8]
    w = class_weights_from_counts(counts, scheme="effective_num", beta="auto",
                                  cap=None)
    assert w[0] > w[1] > w[2]
    # the tail approaches inverse frequency, the head saturates
    assert (w[0] / w[1]).item() == pytest.approx(3.0, rel=0.05)
    with pytest.raises(ValueError):
        class_weights_from_counts(counts, scheme="effective_num", beta="nope")


def test_class_weights_cap_limits_ratio():
    w = class_weights_from_counts([1e6, 1e3, 1.0], scheme="inv_freq", cap=20.0)
    pos = w > 0
    ratio = (w[pos].max() / w[pos].min()).item()
    assert ratio == pytest.approx(20.0, rel=1e-4)
    # the two rarest classes are both pinned at the cap
    assert w[1].item() == pytest.approx(w[2].item(), rel=1e-6)


def test_class_weights_absent_class_gets_zero_and_is_excluded():
    # RELLIS `unpaved` has no source pixels.
    w = class_weights_from_counts([100.0, 0.0, 10.0], scheme="inv_freq")
    assert w[1].item() == 0.0
    assert torch.isfinite(w).all()
    pos = w > 0
    assert w[pos].mean().item() == pytest.approx(1.0, abs=1e-6)


def test_class_weights_rejects_bad_input():
    with pytest.raises(ValueError):
        class_weights_from_counts([-1.0, 2.0])
    with pytest.raises(ValueError):
        class_weights_from_counts([1.0, 2.0], scheme="nope")
    with pytest.raises(ValueError):
        normalise_class_weights([float("inf"), 1.0])
    with pytest.raises(ValueError):
        normalise_class_weights([0.0, 0.0])
    with pytest.raises(ValueError):
        FEDLSegLoss(num_classes=3, class_weights=[1.0, 1.0])
    with pytest.raises(ValueError):
        FEDLSegLoss(num_classes=2, weight_reduction="nope")
    with pytest.raises(ValueError):
        FEDLSegLoss(num_classes=2, focal_gamma=-1.0)


def test_supplied_weights_capped_warns():
    """
    The trainer builds its own vector (datasets/class_stats.py) with an absolute
    cap; this loss applies a max/min ratio cap on top. That must be logged, not
    silent, or the checkpoint's recorded recipe stops matching what trained.
    """
    import warnings
    raw = [1.0, 500.0, 50.0]
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        crit = FEDLSegLoss(num_classes=3, class_weights=raw, weight_cap=20.0)
    msgs = [str(r.message) for r in rec]
    assert any("capped the supplied class_weights" in m for m in msgs), msgs
    w = crit.class_weights
    assert (w.max() / w.min()).item() == pytest.approx(20.0, rel=1e-4)
    with warnings.catch_warnings(record=True) as rec2:
        warnings.simplefilter("always")
        verbatim = FEDLSegLoss(num_classes=3, class_weights=raw, weight_cap=None,
                               weight_normalise="none")
    assert not [r for r in rec2 if "capped" in str(r.message)]
    assert torch.equal(verbatim.class_weights, torch.tensor(raw))


# -- uniform weights are a bit-for-bit no-op -------------------------------- #

@pytest.mark.parametrize("flexible", [False, True])
@pytest.mark.parametrize("edl_form", ["log", "digamma", "mse"])
@pytest.mark.parametrize("reduction", ["weighted_mean", "mean"])
def test_uniform_class_weights_reproduce_unweighted_bitwise(
        flexible, edl_form, reduction):
    C = 4
    alpha, labels = _toy_batch(C=C, seed=1)
    out = _flexible_net_output(alpha) if flexible else _vanilla_net_output(alpha)
    kw = dict(num_classes=C, flexible=flexible, edl_form=edl_form,
              lambda_kl_max=0.5, anneal_epochs=4)
    plain = FEDLSegLoss(**kw)(out, labels, epoch=2)["loss"]
    unit = FEDLSegLoss(class_weights=[1.0] * C, weight_reduction=reduction,
                       **kw)(out, labels, epoch=2)["loss"]
    assert torch.equal(plain, unit), f"{plain.item()!r} != {unit.item()!r}"


def test_uniform_weights_survive_normalisation_and_cap():
    """mean-1 normalisation of an already-uniform vector is exactly 1.0."""
    crit = FEDLSegLoss(num_classes=5, class_weights=[3.0] * 5,
                       weight_cap=20.0, weight_normalise="mean")
    assert torch.equal(crit.class_weights, torch.ones(5))


def test_weight_kl_false_leaves_kl_bitwise_unweighted():
    C = 4
    alpha, labels = _toy_batch(C=C, seed=2)
    out = _vanilla_net_output(alpha)
    ref = FEDLSegLoss(num_classes=C, flexible=False, edl_form="log",
                      lambda_kl_max=0.5, anneal_epochs=2)(out, labels, epoch=5)
    w = [0.2, 1.0, 1.8, 1.0]
    off = FEDLSegLoss(num_classes=C, flexible=False, edl_form="log",
                      lambda_kl_max=0.5, anneal_epochs=2,
                      class_weights=w, weight_kl=False)(out, labels, epoch=5)
    on = FEDLSegLoss(num_classes=C, flexible=False, edl_form="log",
                     lambda_kl_max=0.5, anneal_epochs=2,
                     class_weights=w, weight_kl=True)(out, labels, epoch=5)
    assert torch.equal(ref["loss_kl"], off["loss_kl"])
    assert not torch.equal(ref["loss_kl"], on["loss_kl"])
    # the data term is weighted either way
    assert not torch.equal(ref["loss_edl"], off["loss_edl"])


# -- exact contribution scaling -------------------------------------------- #

def test_weight_doubles_class_contribution_exactly():
    """
    reduction='mean' divides by the valid pixel count, so w_k scales class k's
    contribution to the total by exactly w_k.
    """
    C = 3
    alpha, labels = _toy_batch(C=C, seed=3)
    oh, mask = _onehot(labels, C, 255)
    base = edl_log_loss(alpha, oh, mask)

    w = torch.tensor([2.0, 1.0, 1.0])
    w_pix = (oh * w.view(1, C, 1, 1)).sum(dim=1)
    doubled = edl_log_loss(alpha, oh, mask, weight=w_pix,
                           denom_weight=None, reduction="mean")

    # class-0 contribution to the plain mean
    oh0 = oh.clone()
    oh0[:, 1:] = 0.0
    contrib0 = edl_log_loss(alpha, oh0, mask)
    assert doubled.item() == pytest.approx((base + contrib0).item(), rel=1e-6)


def test_weight_doubles_class_contribution_through_module():
    C = 3
    alpha, labels = _toy_batch(C=C, seed=4)
    out = _vanilla_net_output(alpha)
    kw = dict(num_classes=C, flexible=False, edl_form="digamma",
              lambda_kl_max=0.0, weight_reduction="mean",
              weight_cap=None, weight_normalise="none")
    l1 = FEDLSegLoss(class_weights=[1.0, 1.0, 1.0], **kw)(out, labels, epoch=0)
    l2 = FEDLSegLoss(class_weights=[2.0, 1.0, 1.0], **kw)(out, labels, epoch=0)
    l4 = FEDLSegLoss(class_weights=[3.0, 1.0, 1.0], **kw)(out, labels, epoch=0)
    d1 = (l2["loss"] - l1["loss"]).item()
    d2 = (l4["loss"] - l1["loss"]).item()
    # each unit of extra weight adds the same class-0 contribution
    assert d2 == pytest.approx(2.0 * d1, rel=1e-5)
    assert d1 > 0.0


def test_weighted_mean_preserves_scale():
    """
    If every pixel carries the same per-pixel loss, the weighted mean equals
    that loss for any weight vector - the scale-preservation property that keeps
    the effective learning rate fixed.
    """
    C, H, W = 2, 1, 2
    alpha = torch.zeros(1, C, H, W)
    alpha[0, :, 0, 0] = torch.tensor([3.0, 1.0])   # label 0
    alpha[0, :, 0, 1] = torch.tensor([1.0, 3.0])   # label 1
    labels = torch.tensor([[[0, 1]]])
    oh, mask = _onehot(labels, C, 255)
    per_pixel = edl_log_loss(alpha, oh, mask)      # identical on both pixels
    for w in ([1.0, 1.0], [0.1, 5.0], [20.0, 1.0]):
        wv = torch.tensor(w)
        w_pix = (oh * wv.view(1, C, 1, 1)).sum(dim=1)
        got = edl_log_loss(alpha, oh, mask, weight=w_pix,
                           reduction="weighted_mean")
        assert got.item() == pytest.approx(per_pixel.item(), rel=1e-6)


def test_zero_weight_drops_a_class_entirely():
    C = 3
    alpha, labels = _toy_batch(C=C, seed=5)
    out = _vanilla_net_output(alpha)
    kw = dict(num_classes=C, flexible=False, edl_form="log", lambda_kl_max=0.0,
              weight_cap=None, weight_normalise="none")
    dropped = FEDLSegLoss(class_weights=[1.0, 1.0, 0.0], **kw)(out, labels, epoch=0)
    # relabel class 2 to ignore and use uniform weights -> same loss
    lbl2 = labels.clone()
    lbl2[labels == 2] = 255
    ref = FEDLSegLoss(class_weights=[1.0, 1.0, 1.0], **kw)(out, lbl2, epoch=0)
    assert dropped["loss"].item() == pytest.approx(ref["loss"].item(), rel=1e-6)


# -- focal modulation ------------------------------------------------------ #

@pytest.mark.parametrize("flexible", [False, True])
@pytest.mark.parametrize("weights", [None, [0.3, 1.0, 1.7, 1.0]])
def test_focal_gamma_zero_is_bitwise_noop(flexible, weights):
    C = 4
    alpha, labels = _toy_batch(C=C, seed=6)
    out = _flexible_net_output(alpha) if flexible else _vanilla_net_output(alpha)
    kw = dict(num_classes=C, flexible=flexible, edl_form="log",
              lambda_kl_max=0.5, anneal_epochs=3, class_weights=weights)
    a = FEDLSegLoss(focal_gamma=0.0, **kw)(out, labels, epoch=2)["loss"]
    b = FEDLSegLoss(**kw)(out, labels, epoch=2)["loss"]
    assert torch.equal(a, b)
    assert "focal_mean" not in FEDLSegLoss(focal_gamma=0.0, **kw)(out, labels, epoch=2)


def test_focal_modulation_formula_single_pixel():
    C = 3
    alpha = torch.tensor([[7.0, 2.0, 1.0]]).view(1, C, 1, 1)
    labels = torch.zeros(1, 1, 1, dtype=torch.long)
    oh, mask = _onehot(labels, C, 255)
    p_t = (alpha[0, 0] / alpha.sum()).item()
    gamma = 2.0
    factor = focal_modulation(alpha / alpha.sum(dim=1, keepdim=True), oh, gamma)
    assert factor.item() == pytest.approx((1.0 - p_t) ** gamma, rel=1e-6)

    base = FEDLSegLoss(num_classes=C, flexible=False, edl_form="log",
                       lambda_kl_max=0.0)({"alpha": alpha}, labels, epoch=0)["loss"]
    foc = FEDLSegLoss(num_classes=C, flexible=False, edl_form="log",
                      lambda_kl_max=0.0, focal_gamma=gamma,
                      )({"alpha": alpha}, labels, epoch=0)["loss"]
    # single pixel: the denominator is the pixel count, so the loss scales
    # by exactly the modulating factor
    assert foc.item() == pytest.approx(base.item() * (1.0 - p_t) ** gamma, rel=1e-6)


def test_focal_downweights_the_confident_pixel_more():
    """Two pixels, one confident one not: focal shifts the balance to the hard one."""
    C = 2
    alpha = torch.zeros(1, C, 1, 2)
    alpha[0, :, 0, 0] = torch.tensor([50.0, 1.0])   # confident, correct
    alpha[0, :, 0, 1] = torch.tensor([1.5, 1.0])    # unsure, correct
    labels = torch.zeros(1, 1, 2, dtype=torch.long)
    out = _vanilla_net_output(alpha)
    kw = dict(num_classes=C, flexible=False, edl_form="log", lambda_kl_max=0.0)
    g = torch.zeros(1)
    grads = {}
    for gamma in (0.0, 2.0):
        a = alpha.clone().requires_grad_(True)
        crit = FEDLSegLoss(focal_gamma=gamma, **kw)
        crit(_vanilla_net_output(a), labels, epoch=0)["loss"].backward()
        grads[gamma] = a.grad.abs()[0, 0, 0]
    easy_share_0 = (grads[0.0][0] / grads[0.0].sum()).item()
    easy_share_2 = (grads[2.0][0] / grads[2.0].sum()).item()
    assert easy_share_2 < easy_share_0
    assert out["mu"][0, 0, 0, 0] > out["mu"][0, 0, 0, 1]


def test_focal_prob_source_auto_matches_explicit():
    C = 4
    alpha, labels = _toy_batch(C=C, seed=7)
    kw = dict(num_classes=C, edl_form="log", lambda_kl_max=0.0, focal_gamma=1.5)
    vout = _vanilla_net_output(alpha)
    a = FEDLSegLoss(flexible=False, focal_prob="auto", **kw)(vout, labels, epoch=0)
    b = FEDLSegLoss(flexible=False, focal_prob="alpha", **kw)(vout, labels, epoch=0)
    assert torch.equal(a["loss"], b["loss"])          # vanilla: mu == alpha/S
    fout = _flexible_net_output(alpha)
    c = FEDLSegLoss(flexible=True, focal_prob="auto", **kw)(fout, labels, epoch=0)
    d = FEDLSegLoss(flexible=True, focal_prob="mu", **kw)(fout, labels, epoch=0)
    e = FEDLSegLoss(flexible=True, focal_prob="alpha", **kw)(fout, labels, epoch=0)
    assert torch.equal(c["loss"], d["loss"])
    assert not torch.equal(c["loss"], e["loss"])      # mu != alpha/S when tau > 0


def test_focal_normalise_preserves_data_term_magnitude():
    """
    Textbook focal shrinks the data term by ~mean(focal), which silently raises
    the effective KL weight; focal_normalise puts the factor in the denominator
    and restores the magnitude while keeping the relative reweighting.
    """
    C = 4
    alpha, labels = _toy_batch(C=C, H=16, W=16, seed=16)
    out = _vanilla_net_output(alpha)
    kw = dict(num_classes=C, flexible=False, edl_form="log", lambda_kl_max=0.0)
    plain = FEDLSegLoss(**kw)(out, labels, epoch=0)["loss"].item()
    raw = FEDLSegLoss(focal_gamma=2.0, **kw)(out, labels, epoch=0)
    norm = FEDLSegLoss(focal_gamma=2.0, focal_normalise=True,
                       **kw)(out, labels, epoch=0)["loss"].item()
    f_mean = raw["focal_mean"].item()
    assert raw["loss"].item() < plain           # textbook focal shrinks
    assert norm > raw["loss"].item()
    # normalised focal is a weighted average of per-pixel losses, so it stays
    # the same order of magnitude as the unweighted loss
    assert 0.5 * plain < norm < 2.0 * plain
    assert f_mean < 0.9
    with pytest.raises(ValueError):
        FEDLSegLoss(focal_gamma=2.0, focal_normalise=True,
                    weight_reduction="mean", **kw)


def test_focal_normalise_is_noop_without_focal():
    C = 3
    alpha, labels = _toy_batch(C=C, seed=17)
    out = _vanilla_net_output(alpha)
    kw = dict(num_classes=C, flexible=False, edl_form="log", lambda_kl_max=0.5,
              anneal_epochs=2)
    a = FEDLSegLoss(focal_gamma=0.0, focal_normalise=True, **kw)(out, labels, epoch=3)
    b = FEDLSegLoss(**kw)(out, labels, epoch=3)
    assert torch.equal(a["loss"], b["loss"])


def test_focal_detach_changes_gradient_not_value():
    C = 3
    alpha, labels = _toy_batch(C=C, seed=8)
    kw = dict(num_classes=C, flexible=False, edl_form="log", lambda_kl_max=0.0,
              focal_gamma=2.0)
    vals, grads = [], []
    for detach in (False, True):
        a = alpha.clone().requires_grad_(True)
        loss = FEDLSegLoss(focal_detach=detach, **kw)(
            _vanilla_net_output(a), labels, epoch=0)["loss"]
        loss.backward()
        vals.append(loss.item())
        grads.append(a.grad.clone())
    assert vals[0] == pytest.approx(vals[1], rel=1e-7)
    assert not torch.allclose(grads[0], grads[1])


# -- ignore_index ---------------------------------------------------------- #

@pytest.mark.parametrize("flexible", [False, True])
@pytest.mark.parametrize("cfg", [
    dict(),
    dict(class_weights=[0.2, 1.0, 1.9, 0.9]),
    dict(class_weights=[0.2, 1.0, 1.9, 0.9], weight_reduction="mean"),
    dict(class_weights=[0.2, 1.0, 1.9, 0.9], weight_kl=True),
    dict(focal_gamma=2.0),
    dict(class_weights=[0.2, 1.0, 1.9, 0.9], focal_gamma=2.0, weight_kl=True),
])
def test_ignore_pixels_never_contribute(flexible, cfg):
    C = 4
    alpha, labels = _toy_batch(C=C, seed=9, ignore_frac=0.3)
    ign = labels == 255
    assert ign.any()
    crit = FEDLSegLoss(num_classes=C, flexible=flexible, edl_form="digamma",
                       lambda_kl_max=0.5, anneal_epochs=2, **cfg)
    mk = _flexible_net_output if flexible else _vanilla_net_output
    l0 = crit(mk(alpha), labels, epoch=3)["loss"]
    # arbitrarily corrupt the predictions at ignored pixels only
    pert = alpha.clone()
    pert[:, :, :, :] = torch.where(ign.unsqueeze(1), torch.full_like(pert, 731.0), pert)
    l1 = crit(mk(pert), labels, epoch=3)["loss"]
    assert torch.equal(l0, l1)


@pytest.mark.parametrize("reduction", ["weighted_mean", "mean"])
def test_all_ignored_batch_is_finite(reduction):
    C = 4
    alpha, _ = _toy_batch(C=C, seed=10)
    labels = torch.full((2, 6, 5), 255, dtype=torch.long)
    crit = FEDLSegLoss(num_classes=C, flexible=False, edl_form="digamma",
                       lambda_kl_max=0.5, anneal_epochs=2,
                       class_weights=[0.2, 1.0, 1.9, 0.9],
                       weight_reduction=reduction, weight_kl=True,
                       focal_gamma=2.0)
    loss = crit(_vanilla_net_output(alpha), labels, epoch=3)["loss"]
    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(0.0, abs=1e-12)


# -- numerical robustness -------------------------------------------------- #

@pytest.mark.parametrize("edl_form", ["log", "digamma", "mse"])
@pytest.mark.parametrize("a_val", [0.0, 1.0, 22027.0])
def test_finite_at_alpha_extremes(edl_form, a_val):
    """
    alpha = 1 (zero evidence) and alpha = exp(10)+1 (the exp_evidence clamp) are
    the extremes the shipped heads can reach; alpha = 0 is the no-offset
    parameterisation of improve_edl.md Track B/C and is guarded by _ALPHA_EPS.
    """
    C = 4
    alpha = torch.full((1, C, 3, 3), a_val, requires_grad=True)
    labels = torch.randint(0, C, (1, 3, 3), generator=torch.Generator().manual_seed(11))
    crit = FEDLSegLoss(num_classes=C, flexible=False, edl_form=edl_form,
                       lambda_kl_max=0.5, anneal_epochs=1,
                       class_weights=[0.1, 1.0, 2.0, 0.9], weight_kl=True,
                       focal_gamma=2.0)
    res = crit(_vanilla_net_output(alpha), labels, epoch=5)
    assert torch.isfinite(res["loss"]), res["loss"].item()
    assert torch.isfinite(res["loss_kl"])
    res["loss"].backward()
    assert torch.isfinite(alpha.grad).all()


def test_finite_at_alpha_extremes_flexible():
    C = 3
    for a_val in (0.0, 1.0, 22027.0):
        alpha = torch.full((1, C, 2, 2), a_val, requires_grad=True)
        labels = torch.zeros(1, 2, 2, dtype=torch.long)
        crit = FEDLSegLoss(num_classes=C, flexible=True, lambda_p=1.0,
                           class_weights=[0.1, 1.0, 2.0], focal_gamma=2.0)
        loss = crit(_flexible_net_output(alpha), labels, epoch=0)["loss"]
        assert torch.isfinite(loss), a_val
        loss.backward()
        assert torch.isfinite(alpha.grad).all()


def test_weighted_loss_magnitude_stays_comparable():
    """
    weighted_mean keeps the loss magnitude near the unweighted one; the 'mean'
    convention does not (it tracks the pixel-frequency-weighted mean of w, which
    an inverse-frequency vector drives well below 1).
    """
    C = 4
    counts = [200000.0, 100.0, 500.0, 40000.0]
    g = torch.Generator().manual_seed(12)
    alpha = torch.rand(2, C, 16, 16, generator=g) * 6.0 + 1.0
    probs = torch.tensor(counts) / sum(counts)
    labels = torch.multinomial(probs, 2 * 16 * 16, replacement=True,
                               generator=g).view(2, 16, 16)
    out = _vanilla_net_output(alpha)
    w = class_weights_from_counts(counts, scheme="inv_freq", cap=20.0)
    kw = dict(num_classes=C, flexible=False, edl_form="log", lambda_kl_max=0.0)
    plain = FEDLSegLoss(**kw)(out, labels, epoch=0)["loss"].item()
    wmean = FEDLSegLoss(class_weights=w, weight_reduction="weighted_mean",
                        **kw)(out, labels, epoch=0)["loss"].item()
    pmean = FEDLSegLoss(class_weights=w, weight_reduction="mean",
                        **kw)(out, labels, epoch=0)["loss"].item()
    assert 0.5 * plain < wmean < 2.0 * plain
    assert pmean < 0.5 * plain


def test_fp16_inputs_reduce_in_fp32():
    """
    The trainer runs --amp, so the head emits fp16. The reduction sums ~1e6
    per-pixel losses; in fp16 that overflows at 65504, so the weighted path must
    keep accumulating in fp32 like the unweighted one does.
    """
    C, B, H, W = 4, 4, 256, 256
    g = torch.Generator().manual_seed(18)
    alpha = (torch.rand(B, C, H, W, generator=g) * 6.0 + 1.0).half()
    labels = torch.randint(0, C, (B, H, W), generator=g)
    labels[0, 0, :50] = 255
    S = alpha.float().sum(dim=1, keepdim=True)
    mu = alpha.float() / S
    out = {"alpha": alpha, "p": mu.half(), "mu": mu.half(),
           "var": (mu * (1 - mu) / (S + 1)).half(),
           "tau": torch.zeros_like(alpha[:, :1]), "logits": alpha - 1.0}
    assert B * H * W * 3.0 > 65504.0          # would overflow in fp16
    for kw in (dict(),
               dict(class_weights=[0.1, 1.9, 1.0, 1.0]),
               dict(class_weights=[0.1, 1.9, 1.0, 1.0], focal_gamma=2.0),
               dict(class_weights=[0.1, 1.9, 1.0, 1.0], weight_reduction="mean")):
        crit = FEDLSegLoss(num_classes=C, flexible=False, edl_form="log",
                           lambda_kl_max=0.5, anneal_epochs=1, **kw)
        loss = crit(out, labels, epoch=5)["loss"]
        assert loss.dtype == torch.float32, kw
        assert torch.isfinite(loss), kw


# -- gradients ------------------------------------------------------------- #

@pytest.mark.parametrize("cfg", [
    dict(class_weights=[0.2, 1.0, 1.8, 1.0]),
    dict(focal_gamma=2.0),
    dict(class_weights=[0.2, 1.0, 1.8, 1.0], focal_gamma=2.0, weight_kl=True),
])
def test_gradients_drive_target_alpha_up(cfg):
    """A tiny optimisation loop on raw evidence must grow the target alpha."""
    torch.manual_seed(0)
    C = 4
    raw = torch.zeros(1, C, 3, 3, requires_grad=True)
    labels = torch.full((1, 3, 3), 2, dtype=torch.long)
    labels[0, 0, 0] = 255
    crit = FEDLSegLoss(num_classes=C, flexible=False, edl_form="digamma",
                       lambda_kl_max=0.1, anneal_epochs=1, **cfg)
    optim = torch.optim.SGD([raw], lr=0.5)
    oh, mask = _onehot(labels, C, 255)

    def target_alpha():
        a = torch.nn.functional.softplus(raw) + 1.0
        return (a[:, 2][mask]).mean().item()

    before = target_alpha()
    for _ in range(60):
        alpha = torch.nn.functional.softplus(raw) + 1.0
        loss = crit(_vanilla_net_output(alpha), labels, epoch=1)["loss"]
        optim.zero_grad(); loss.backward(); optim.step()
        assert torch.isfinite(raw.grad).all()
    after = target_alpha()
    assert after > before + 0.5, (before, after)


def test_weight_diagnostics_reported():
    C = 4
    alpha, labels = _toy_batch(C=C, seed=13)
    out = _vanilla_net_output(alpha)
    res = FEDLSegLoss(num_classes=C, flexible=False, edl_form="log",
                      lambda_kl_max=0.0, class_weights=[0.5, 1.0, 1.5, 1.0],
                      focal_gamma=2.0)(out, labels, epoch=0)
    assert 0.0 < res["weight_mean"].item() < 2.0
    assert 0.0 < res["focal_mean"].item() <= 1.0
    assert not res["weight_mean"].requires_grad


# -- CE warmup ------------------------------------------------------------- #

def test_ce_warmup_uses_class_weights():
    C = 4
    alpha, labels = _toy_batch(C=C, seed=14)
    out = _vanilla_net_output(alpha)
    logits = out["logits"]
    w = normalise_class_weights([0.2, 1.0, 1.9, 0.9])
    kw = dict(num_classes=C, ce_warmup_epochs=5, flexible=False, edl_form="log")
    plain = FEDLSegLoss(**kw)(out, labels, epoch=0)["loss_ce"]
    ref_plain = torch.nn.functional.cross_entropy(
        logits, labels.long(), ignore_index=255, reduction="mean")
    assert torch.equal(plain, ref_plain)

    got = FEDLSegLoss(class_weights=w, weight_ce=True, **kw)(out, labels, epoch=0)["loss_ce"]
    ref = torch.nn.functional.cross_entropy(
        logits, labels.long(), weight=w, ignore_index=255, reduction="mean")
    assert torch.equal(got, ref)

    off = FEDLSegLoss(class_weights=w, weight_ce=False, **kw)(out, labels, epoch=0)["loss_ce"]
    assert torch.equal(off, ref_plain)


def test_ce_warmup_mean_reduction_divides_by_pixel_count():
    C = 3
    alpha, labels = _toy_batch(C=C, seed=15)
    out = _vanilla_net_output(alpha)
    w = normalise_class_weights([0.5, 1.0, 1.5])
    crit = FEDLSegLoss(num_classes=C, ce_warmup_epochs=2, flexible=False,
                       class_weights=w, weight_reduction="mean")
    got = crit(out, labels, epoch=0)["loss_ce"]
    per_pix = torch.nn.functional.cross_entropy(
        out["logits"], labels.long(), weight=w, ignore_index=255, reduction="none")
    ref = per_pix.sum() / (labels != 255).float().sum()
    assert got.item() == pytest.approx(ref.item(), rel=1e-6)


def test_class_weights_buffer_moves_with_module():
    crit = FEDLSegLoss(num_classes=3, class_weights=[1.0, 2.0, 3.0])
    assert "class_weights" in dict(crit.named_buffers())
    # not persistent: it must not leak into a checkpoint's state_dict
    assert "class_weights" not in crit.state_dict()
    crit_cpu = crit.to("cpu")
    assert crit_cpu.class_weights.device.type == "cpu"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
