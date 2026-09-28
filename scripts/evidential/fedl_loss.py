"""
F-EDL training loss for semantic segmentation (Yoon & Kim NeurIPS 2025).

Primary loss is the Brier-on-moments form:
    L_brier = sum_c [ (y_c - mu_c)^2 + var_c ]

with an auxiliary regulariser on the anchor categorical p:
    L_p     = sum_c (y_c - p_c)^2

Optional CE warmup on the alpha-logits stabilises fine-tuning of pretrained
ESANet/DFormer backbones. The KL-to-uniform regulariser of Sensoy 2018 /
Kim et al. 2024 is kept for the non-flexible (vanilla EDL) path.

Frequency-aware reweighting
---------------------------
Every term above is a *per-pixel* scalar followed by a masked mean over valid
pixels, so a per-pixel factor `w_{y(i)}` (the weight of pixel i's ground-truth
class) can multiply any of them without touching the evidential algebra. Two
factors are supported:

* `class_weights` — a length-C vector supplied by the caller (build it with
  `class_weights_from_counts`). Applied to the data terms and, optionally
  (`weight_kl=True`), to the KL regulariser.
* `focal_gamma`   — `(1 - p_target)^gamma` with `p_target` the Dirichlet mean of
  the true class. Off by default.

Reduction conventions (`weight_reduction`):

* `"weighted_mean"` (default) — `sum_i w_i m_i L_i / sum_i w_i m_i`, i.e. the
  torch.nn.CrossEntropyLoss convention. A weighted *average*: if every pixel had
  the same per-pixel loss the total would be that loss whatever the weights, so
  the loss scale, and hence the effective learning rate, does not move when
  weights are switched on.
* `"mean"` — `sum_i w_i m_i L_i / sum_i m_i`, i.e. the plain pixel count in the
  denominator. Here a class weight scales that class's contribution to the total
  *exactly*, at the cost of a loss magnitude that tracks the batch's class mix.

Both reductions reduce to the unweighted masked mean, bit for bit, when the
weights are uniform. The focal factor rides on the numerator only: its
denominator uses the class weights alone, so `focal_gamma` keeps its standard
behaviour of shrinking the loss as pixels become easy, instead of being
cancelled by self-normalisation. That shrink is large (measured: mean factor
0.185 at gamma=2 on RELLIS-like statistics), and since the KL regulariser is not
modulated it raises the KL's *effective* weight by the reciprocal — so either
scale `lambda_kl_max` down with it, or set `focal_normalise=True` to put the
factor in the denominator as well.

References:
- Sensoy et al. NeurIPS 2018 (vanilla EDL)
- Lin et al. ICCV 2017 (focal loss)
- Cui et al. CVPR 2019 (class-balanced loss, effective number of samples)
- Yoon & Kim NeurIPS 2025 (Flexible EDL)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings
from typing import Optional, Dict, Sequence, Union

# Guard for digamma/lgamma of the Dirichlet concentration. The shipped heads all
# emit alpha = act(logits) + 1 >= 1, so this clamp is inert (it returns alpha
# unchanged, bit for bit). It only matters for the no-offset parameterisations
# (DAEDL / F-EDL-to-spec), where alpha can approach 0 and digamma(0) = -inf.
_ALPHA_EPS = 1e-6
# Floor on a *weighted* denominator. Never binding in practice: with at least one
# valid pixel the unweighted denominator is >= 1, so this matches the
# clamp_min(1.0) of the unweighted path exactly.
_DENOM_EPS = 1e-6

WEIGHT_REDUCTIONS = ("weighted_mean", "mean")
WEIGHT_SCHEMES = ("uniform", "inv_freq", "inv_sqrt_freq", "effective_num")


def _safe_alpha(alpha: torch.Tensor) -> torch.Tensor:
    """Keep alpha strictly positive for digamma/lgamma. No-op for alpha >= 1."""
    return alpha.clamp_min(_ALPHA_EPS)


def _masked_mean(x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if mask is None:
        return x.mean()
    valid = mask.float()
    denom = valid.sum().clamp_min(1.0)
    return (x * valid).sum() / denom


def _reduce(
    x: torch.Tensor,
    mask: Optional[torch.Tensor],
    weight: Optional[torch.Tensor] = None,
    denom_weight: Optional[torch.Tensor] = None,
    reduction: str = "weighted_mean",
) -> torch.Tensor:
    """
    Reduce a per-pixel loss map [B, H, W] to a scalar.

    Args:
        x:            per-pixel loss.
        mask:         bool [B, H, W]; False pixels never contribute.
        weight:       per-pixel numerator factor (class weight x focal), or None.
        denom_weight: per-pixel factor for the `weighted_mean` denominator.
                      Defaults to `weight`. Pass the class weight alone to keep
                      the focal modulation out of the normaliser.
        reduction:    see WEIGHT_REDUCTIONS.
    """
    if weight is None and denom_weight is None:
        return _masked_mean(x, mask)
    if reduction not in WEIGHT_REDUCTIONS:
        raise ValueError(f"weight_reduction must be one of {WEIGHT_REDUCTIONS}")
    valid = torch.ones_like(x, dtype=torch.float32) if mask is None else mask.float()
    num_w = valid if weight is None else valid * weight.float()
    if reduction == "mean":
        denom = valid.sum().clamp_min(1.0)
    else:
        dw = num_w if denom_weight is None else valid * denom_weight.float()
        denom = dw.sum().clamp_min(_DENOM_EPS)
    return (x * num_w).sum() / denom


def _onehot(labels: torch.Tensor, C: int, ignore_index: int = 255):
    valid = labels != ignore_index
    safe = labels.clone()
    safe[~valid] = 0
    onehot = F.one_hot(safe.long(), num_classes=C).permute(0, 3, 1, 2).float()
    onehot = onehot * valid.unsqueeze(1).float()
    return onehot, valid


# --------------------------------------------------------------------------- #
# class-weight construction                                                    #
# --------------------------------------------------------------------------- #

def normalise_class_weights(
    weights: Union[torch.Tensor, Sequence[float]],
    cap: Optional[float] = 20.0,
    normalise: str = "mean",
) -> torch.Tensor:
    """
    Cap the dynamic range of a class-weight vector and fix its scale.

    Classes with weight 0 are treated as absent: they are excluded from both the
    cap and the normalisation, and stay at 0 (a 0 weight drops a class from the
    loss while keeping it in the output space).

    Args:
        cap:       maximum allowed max/min ratio over the positive weights,
                   anchored at the minimum (w <- min(w, w_min * cap)). RELLIS
                   class frequencies span several orders of magnitude, so an
                   uncapped inverse frequency is a divergence risk. None/<=0
                   disables the cap.
        normalise: "mean" -> the positive weights average to exactly 1, so the
                   loss scale is unchanged relative to the unweighted loss;
                   "none" -> leave the scale alone.
    """
    w = torch.as_tensor(weights, dtype=torch.float32).clone().reshape(-1)
    if not torch.isfinite(w).all():
        raise ValueError("class_weights must be finite")
    if (w < 0).any():
        raise ValueError("class_weights must be non-negative")
    pos = w > 0
    if not bool(pos.any()):
        raise ValueError("class_weights must have at least one positive entry")
    if cap is not None and cap > 0:
        w_min = w[pos].min()
        w = torch.where(pos, torch.minimum(w, w_min * float(cap)), w)
    if normalise == "mean":
        w = torch.where(pos, w / w[pos].mean(), w)
    elif normalise != "none":
        raise ValueError(f"unknown normalise={normalise!r} (use 'mean' or 'none')")
    return w


def class_weights_from_counts(
    counts: Union[torch.Tensor, Sequence[float]],
    scheme: str = "inv_freq",
    beta: Union[float, str] = "auto",
    cap: Optional[float] = 20.0,
    normalise: str = "mean",
) -> torch.Tensor:
    """
    Build a class-weight vector from per-class pixel counts.

    Schemes:
        "uniform"        w_c = 1
        "inv_freq"       w_c ~ 1 / n_c
        "inv_sqrt_freq"  w_c ~ 1 / sqrt(n_c)
        "effective_num"  w_c ~ (1 - beta) / (1 - beta^{n_c})   (Cui et al. 2019)

    Frequencies and counts give the same answer after mean-1 normalisation, so
    raw counts are enough. Classes with n_c == 0 (RELLIS `unpaved`) get weight 0;
    they contribute no pixels, so the value is irrelevant to the loss, and 0
    keeps them out of the normalisation instead of poisoning it with inf.

    beta (effective_num only). Cui et al. tune beta against *sample* counts in
    the hundreds-to-thousands, where 1/(1-beta) is comparable to n_c. A dense
    segmentation class count is 1e6-1e8 pixels, so any literature beta
    (<= 0.9999) satisfies beta^{n_c} ~ 0 for **every** class and the scheme
    collapses to uniform weights - measured on RELLIS: all seven weights 1.000
    at beta=0.9999. "auto" (the default here) sets 1/(1-beta) to the largest
    class count, which is the regime the scheme was designed for: the head
    classes saturate and the tail approaches inverse frequency. A numeric beta
    is honoured as given, with a warning if it degenerates.
    """
    n = torch.as_tensor(counts, dtype=torch.float64).reshape(-1)
    if (n < 0).any():
        raise ValueError("counts must be non-negative")
    if scheme not in WEIGHT_SCHEMES:
        raise ValueError(f"scheme must be one of {WEIGHT_SCHEMES}")
    present = n > 0
    if not bool(present.any()):
        raise ValueError("counts must have at least one positive entry")
    w = torch.zeros_like(n)
    if scheme == "uniform":
        w[present] = 1.0
    elif scheme == "inv_freq":
        w[present] = 1.0 / n[present]
    elif scheme == "inv_sqrt_freq":
        w[present] = 1.0 / n[present].sqrt()
    else:  # effective_num
        if isinstance(beta, str):
            if beta != "auto":
                raise ValueError("beta must be a float in (0, 1) or 'auto'")
            n_max = max(float(n[present].max().item()), 2.0)
            beta = min(float(1.0 - 1.0 / n_max), 1.0 - 1e-15)
        if not (0.0 < beta < 1.0):
            raise ValueError("beta must lie in (0, 1)")
        b = torch.tensor(beta, dtype=torch.float64)
        w[present] = (1.0 - beta) / (1.0 - torch.pow(b, n[present]))
        pos = w[present]
        if pos.numel() > 1 and (pos.max() / pos.min()).item() < 1.01:
            warnings.warn(
                "effective_num with beta=%.10g is degenerate for these counts "
                "(all weights within 1%%): beta^n underflows for every class. "
                "Use beta='auto' or 1 - 1/max(counts)." % beta,
                UserWarning, stacklevel=2)
    return normalise_class_weights(w.float(), cap=cap, normalise=normalise)


def focal_modulation(
    prob: torch.Tensor,
    target_onehot: torch.Tensor,
    gamma: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    `(1 - p_target)^gamma` per pixel, returned as [B, H, W].

    `prob` is a simplex-valued map [B, C, H, W] — the Dirichlet mean alpha/S for
    vanilla EDL, or the predictive mean mu for the flexible head. At ignore
    pixels the one-hot is all-zero, so p_target = 0 and the factor is 1; those
    pixels are removed by the mask, not by this factor. `(1 - p)` is floored at
    `eps` so that gamma < 1 cannot produce an infinite gradient at p = 1.
    """
    if gamma <= 0.0:
        return torch.ones_like(prob[:, 0])
    p_t = (target_onehot * prob).sum(dim=1)
    return (1.0 - p_t).clamp(min=eps, max=1.0).pow(gamma)


# --------------------------------------------------------------------------- #
# loss terms                                                                   #
# --------------------------------------------------------------------------- #
# Each term below is <per-pixel scalar> -> <reduction>, and the per-pixel weight
# enters at the reduction. For the log form, per-pixel scalar is
#     L_i = sum_c y_ic (log S_i - log alpha_ic)
# which is already a sum over classes for pixel i, so w_{y(i)} * L_i is the only
# insertion point that leaves the evidential algebra untouched.

def fedl_brier_loss(
    mu: torch.Tensor,
    var: torch.Tensor,
    target_onehot: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    weight: Optional[torch.Tensor] = None,
    denom_weight: Optional[torch.Tensor] = None,
    reduction: str = "weighted_mean",
) -> torch.Tensor:
    err = (target_onehot - mu).pow(2).sum(dim=1)
    v   = var.sum(dim=1)
    return _reduce(err + v, mask, weight, denom_weight, reduction)


def fedl_p_regulariser(
    p: torch.Tensor,
    target_onehot: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    weight: Optional[torch.Tensor] = None,
    denom_weight: Optional[torch.Tensor] = None,
    reduction: str = "weighted_mean",
) -> torch.Tensor:
    return _reduce((target_onehot - p).pow(2).sum(dim=1),
                   mask, weight, denom_weight, reduction)


def edl_mse_loss(alpha, target_onehot, mask=None, weight=None,
                 denom_weight=None, reduction="weighted_mean"):
    alpha = _safe_alpha(alpha)
    S = alpha.sum(dim=1, keepdim=True)
    p = alpha / S
    err = (target_onehot - p).pow(2).sum(dim=1)
    var = (p * (1 - p) / (S + 1)).sum(dim=1)
    return _reduce(err + var, mask, weight, denom_weight, reduction)


def edl_log_loss(alpha, target_onehot, mask=None, weight=None,
                 denom_weight=None, reduction="weighted_mean"):
    alpha = _safe_alpha(alpha)
    S = alpha.sum(dim=1, keepdim=True)
    per_class = target_onehot * (torch.log(S + 1e-9) - torch.log(alpha + 1e-9))
    return _reduce(per_class.sum(dim=1), mask, weight, denom_weight, reduction)


def edl_digamma_loss(alpha, target_onehot, mask=None, weight=None,
                     denom_weight=None, reduction="weighted_mean"):
    alpha = _safe_alpha(alpha)
    S = alpha.sum(dim=1, keepdim=True)
    per_class = target_onehot * (torch.digamma(S) - torch.digamma(alpha))
    return _reduce(per_class.sum(dim=1), mask, weight, denom_weight, reduction)


def kl_dirichlet_to_uniform(alpha_tilde: torch.Tensor) -> torch.Tensor:
    alpha_tilde = _safe_alpha(alpha_tilde)
    S_alpha = alpha_tilde.sum(dim=1)
    beta = torch.ones_like(alpha_tilde)
    S_beta = beta.sum(dim=1)
    log_B_alpha = torch.lgamma(alpha_tilde).sum(dim=1) - torch.lgamma(S_alpha)
    log_B_beta  = torch.lgamma(beta).sum(dim=1) - torch.lgamma(S_beta)
    digamma_term = (
        (alpha_tilde - beta)
        * (torch.digamma(alpha_tilde) - torch.digamma(S_alpha.unsqueeze(1)))
    ).sum(dim=1)
    return log_B_beta - log_B_alpha + digamma_term


def kl_regulariser(alpha, target_onehot, mask=None, weight=None,
                   denom_weight=None, reduction="weighted_mean"):
    alpha_tilde = target_onehot + (1 - target_onehot) * alpha
    return _reduce(kl_dirichlet_to_uniform(alpha_tilde),
                   mask, weight, denom_weight, reduction)


class FEDLSegLoss(nn.Module):
    """
    Composite F-EDL segmentation loss.

    flexible=True (true F-EDL):
        L = L_brier(mu, var, y) + lambda_p * L_p(p, y)
            [+ aux CE during ce_warmup_epochs]

    flexible=False (vanilla EDL):
        L = L_edl(alpha, y) + lambda_kl(t) * L_kl(alpha, y)
            [+ aux CE during ce_warmup_epochs]

    Frequency-aware reweighting (all off by default, so the default object is
    numerically identical to the pre-reweighting loss):

        class_weights     length-C vector, or None. Built by the caller, e.g.
                          `class_weights_from_counts(counts, "inv_freq")`.
        weight_cap        max/min ratio cap applied to that vector (20.0).
        weight_normalise  "mean" (positive weights average to 1) or "none".
        weight_reduction  "weighted_mean" (scale-preserving; default) or "mean"
                          (exact per-class contribution scaling).
        weight_kl         weight the KL regulariser too. Default False — see
                          the note below.
        weight_ce         weight the CE warmup as well (default True, so the
                          warmup does not teach a different class balance).
        focal_gamma       (1 - p_target)^gamma on the data terms. Default 0.
        focal_prob        which probability p_target comes from: "auto"
                          (mu when flexible, alpha/S otherwise), "mu", "alpha".
        focal_detach      stop gradient through the modulating factor.
        focal_normalise   put the focal factor in the weighted_mean denominator
                          too. Default False is textbook focal loss, which
                          shrinks the data term by the mean modulating factor -
                          measured at 0.185 with gamma=2 on RELLIS-like
                          statistics, i.e. it quietly multiplies the *effective*
                          weight of the KL regulariser by ~5. Either lower
                          lambda_kl_max to match, or set this True.

    Why the KL is *not* weighted by default: the KL pulls the non-target
    concentrations of alpha_tilde toward 1, i.e. it removes evidence. Scaling it
    by a rare class's large weight amplifies exactly the shrinkage that the
    class weight on the data term is trying to overcome, and the two partially
    cancel. Leaving it unweighted shifts the per-pixel data:KL ratio toward the
    data term on rare pixels by the factor w, which is the intended direction.
    It also keeps lambda_kl(t) interpretable as one global schedule rather than
    a class-dependent one. `weight_kl=True` exists for the ablation.
    """

    def __init__(
        self,
        num_classes: int,
        lambda_p: float = 1.0,
        lambda_kl_max: float = 0.5,
        anneal_epochs: int = 30,
        ce_warmup_epochs: int = 0,
        edl_form: str = "digamma",
        ignore_index: int = 255,
        flexible: bool = True,
        class_weights: Optional[Union[torch.Tensor, Sequence[float]]] = None,
        weight_cap: Optional[float] = 20.0,
        weight_normalise: str = "mean",
        weight_reduction: str = "weighted_mean",
        weight_kl: bool = False,
        weight_ce: bool = True,
        focal_gamma: float = 0.0,
        focal_prob: str = "auto",
        focal_detach: bool = False,
        focal_normalise: bool = False,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.lambda_p = lambda_p
        self.lambda_kl_max = lambda_kl_max
        self.anneal_epochs = max(1, anneal_epochs)
        self.ce_warmup_epochs = ce_warmup_epochs
        self.edl_form = edl_form
        self.ignore_index = ignore_index
        self.flexible = flexible

        if weight_reduction not in WEIGHT_REDUCTIONS:
            raise ValueError(f"weight_reduction must be one of {WEIGHT_REDUCTIONS}")
        if focal_prob not in ("auto", "mu", "alpha"):
            raise ValueError("focal_prob must be 'auto', 'mu' or 'alpha'")
        if focal_gamma < 0.0:
            raise ValueError("focal_gamma must be >= 0")
        self.weight_reduction = weight_reduction
        self.weight_kl = weight_kl
        self.weight_ce = weight_ce
        if focal_normalise and weight_reduction == "mean":
            raise ValueError(
                "focal_normalise needs weight_reduction='weighted_mean'; with "
                "'mean' the denominator is the plain pixel count and there is "
                "nothing for the focal factor to normalise")
        self.focal_gamma = float(focal_gamma)
        self.focal_prob = focal_prob
        self.focal_detach = focal_detach
        self.focal_normalise = focal_normalise

        if class_weights is None:
            w = None
        else:
            raw = torch.as_tensor(class_weights, dtype=torch.float32).reshape(-1)
            w = normalise_class_weights(raw, cap=weight_cap,
                                        normalise=weight_normalise)
            if w.numel() != num_classes:
                raise ValueError(
                    f"class_weights has {w.numel()} entries, expected {num_classes}")
            # The caller may already have capped and normalised (the trainer's
            # datasets/class_stats.py does, with an absolute cap rather than a
            # ratio cap). Re-capping here is the intended safety net, but it must
            # not be silent: a checkpoint whose recorded recipe says ratio 500
            # while the loss trained at ratio 20 is an unsourced number.
            pos = raw > 0
            if bool(pos.any()):
                ratio_in = (raw[pos].max() / raw[pos].min().clamp_min(1e-12)).item()
                pos_out = w > 0
                ratio_out = (w[pos_out].max() / w[pos_out].min().clamp_min(1e-12)).item()
                if ratio_in > ratio_out * 1.01:
                    warnings.warn(
                        "FEDLSegLoss capped the supplied class_weights: max/min "
                        "ratio %.3g -> %.3g (weight_cap=%s). Pass weight_cap=None "
                        "to use the vector verbatim. Applied weights: %s"
                        % (ratio_in, ratio_out, weight_cap,
                           [round(v, 4) for v in w.tolist()]),
                        UserWarning, stacklevel=2)
        # Buffer so .to(device) moves it; forward() also aligns it lazily,
        # because the trainer never calls criterion.to(device).
        self.register_buffer("class_weights", w, persistent=False)

    # -- helpers ----------------------------------------------------------- #

    def _aligned_weights(self, ref: torch.Tensor) -> Optional[torch.Tensor]:
        w = self.class_weights
        if w is None:
            return None
        if w.device != ref.device:
            w = w.to(ref.device)
            self.class_weights = w          # cache; one transfer per device
        return w

    def _pixel_weights(self, target_oh: torch.Tensor) -> Optional[torch.Tensor]:
        """w_{y(i)} as [B, H, W]; 0 at ignore pixels (their one-hot is all-zero)."""
        w = self._aligned_weights(target_oh)
        if w is None:
            return None
        shape = [1, self.num_classes] + [1] * (target_oh.dim() - 2)
        return (target_oh * w.view(*shape)).sum(dim=1)

    def _focal_weights(
        self, net_output: Dict[str, torch.Tensor], target_oh: torch.Tensor
    ) -> Optional[torch.Tensor]:
        if self.focal_gamma <= 0.0:
            return None
        src = self.focal_prob
        if src == "auto":
            src = "mu" if self.flexible else "alpha"
        prob = net_output.get("mu") if src == "mu" else None
        if prob is None:
            alpha = _safe_alpha(net_output["alpha"])
            prob = alpha / alpha.sum(dim=1, keepdim=True)
        if self.focal_detach:
            prob = prob.detach()
        return focal_modulation(prob, target_oh, self.focal_gamma)

    def _edl_term(self, alpha, target_oh, mask, weight, denom_weight):
        kw = dict(weight=weight, denom_weight=denom_weight,
                  reduction=self.weight_reduction)
        if   self.edl_form == "mse":     return edl_mse_loss(alpha, target_oh, mask, **kw)
        elif self.edl_form == "log":     return edl_log_loss(alpha, target_oh, mask, **kw)
        elif self.edl_form == "digamma": return edl_digamma_loss(alpha, target_oh, mask, **kw)
        else: raise ValueError(self.edl_form)

    def _ce_warmup(self, logits, labels, mask):
        w = self._aligned_weights(logits) if self.weight_ce else None
        if w is None:
            return F.cross_entropy(logits, labels.long(),
                                   ignore_index=self.ignore_index, reduction="mean")
        if self.weight_reduction == "mean":
            # divide by the valid pixel count, matching _reduce("mean")
            per_pix = F.cross_entropy(logits, labels.long(), weight=w,
                                      ignore_index=self.ignore_index, reduction="none")
            return per_pix.sum() / mask.float().sum().clamp_min(1.0)
        # reduction="mean" in torch divides by the sum of weights == weighted_mean
        return F.cross_entropy(logits, labels.long(), weight=w,
                               ignore_index=self.ignore_index, reduction="mean")

    # -- forward ----------------------------------------------------------- #

    def forward(
        self,
        net_output: Dict[str, torch.Tensor],
        labels: torch.Tensor,
        epoch: int = 0,
    ) -> Dict[str, torch.Tensor]:
        target_oh, mask = _onehot(labels, self.num_classes, self.ignore_index)
        out: Dict[str, torch.Tensor] = {}

        logits = net_output.get("logits")
        if epoch < self.ce_warmup_epochs and logits is not None:
            ce = self._ce_warmup(logits, labels, mask)
            out["loss_ce"] = ce
            out["loss"] = ce
            return out

        w_pix = self._pixel_weights(target_oh)
        focal = self._focal_weights(net_output, target_oh)
        if focal is None:
            w_data = w_pix
        elif w_pix is None:
            w_data = focal
        else:
            w_data = w_pix * focal
        # By default the denominator normalises by the class weights only, so
        # focal keeps its shrink-on-easy-pixels behaviour instead of
        # self-normalising away. With focal on but no class weights the
        # denominator is the plain valid count, expressed as a 0-dim 1.0 that
        # broadcasts (no allocation). focal_normalise=True puts the focal factor
        # in the denominator too, which restores the data term's magnitude - and
        # hence its ratio to the KL regulariser - while keeping the relative
        # focal reweighting ("normalised focal loss").
        if focal is None:
            denom_w = None
        elif self.focal_normalise:
            denom_w = w_data
        elif w_pix is not None:
            denom_w = w_pix
        else:
            denom_w = torch.ones((), device=focal.device, dtype=torch.float32)
        red = self.weight_reduction

        if self.flexible:
            mu  = net_output["mu"]
            var = net_output["var"]
            p   = net_output["p"]
            l_brier = fedl_brier_loss(mu, var, target_oh, mask,
                                      weight=w_data, denom_weight=denom_w, reduction=red)
            l_p     = fedl_p_regulariser(p, target_oh, mask,
                                         weight=w_data, denom_weight=denom_w, reduction=red)
            total = l_brier + self.lambda_p * l_p
            out["loss_brier"] = l_brier.detach()
            out["loss_p"]     = l_p.detach()
        else:
            alpha = net_output["alpha"]
            l_edl = self._edl_term(alpha, target_oh, mask, w_data, denom_w)
            kl_w  = w_pix if self.weight_kl else None
            l_kl  = kl_regulariser(alpha, target_oh, mask,
                                   weight=kl_w, denom_weight=kl_w, reduction=red)
            lam_kl = self.lambda_kl_max * min(1.0, epoch / float(self.anneal_epochs))
            total = l_edl + lam_kl * l_kl
            out["loss_edl"] = l_edl.detach()
            out["loss_kl"]  = l_kl.detach()
            out["lambda_kl"] = torch.tensor(lam_kl)

        if w_pix is not None:
            out["weight_mean"] = _masked_mean(w_pix, mask).detach()
        if focal is not None:
            out["focal_mean"] = _masked_mean(focal, mask).detach()

        out["loss"] = total
        return out
