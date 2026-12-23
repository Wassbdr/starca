"""
Fusion helpers for STA selector/scorer calibration.
"""

import torch


def _safe_std(x: torch.Tensor) -> torch.Tensor:
    return x.std(unbiased=False).clamp(min=1e-6)


def gated_selector_scorer_fusion(
    selector_logits: torch.Tensor,
    scorer_logits: torch.Tensor,
    top_k_indices: torch.Tensor,
    gamma: float = 0.35,
) -> torch.Tensor:
    """
    Fuse selector and scorer only on selected top-k nodes.

    - Non selected nodes keep selector logits unchanged.
    - Selected nodes are fused via convex blending:
        (1-gamma) * selector + gamma * scorer_rescaled
      where scorer is calibrated to selector scale on the top-k subset.
    """
    combined = selector_logits.clone()
    idx = top_k_indices.long().view(-1)
    if idx.numel() == 0:
        return combined

    sel_k = selector_logits[idx]
    scorer_k = scorer_logits[idx]
    finite = torch.isfinite(scorer_k)
    if not finite.any():
        return combined

    scorer_k = scorer_k.clone()
    fallback = sel_k.mean()
    scorer_k[~finite] = fallback

    scorer_norm = (scorer_k - scorer_k.mean()) / _safe_std(scorer_k)
    scorer_rescaled = scorer_norm * _safe_std(sel_k) + sel_k.mean()

    g = max(0.0, min(1.0, float(gamma)))
    combined[idx] = (1.0 - g) * sel_k + g * scorer_rescaled
    return combined
