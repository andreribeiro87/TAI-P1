"""Loss functions for multi-label classification.

This module provides various loss functions for training the LearnedReorderMLP
transform policy model. The primary goal is to handle class imbalance in the
transform selection task where different transforms (BWT, MTF, RLE, etc.) have
different frequencies in the training data.

Based on research from:
- Lin et al. "Focal Loss for Dense Object Detection" (arXiv:1708.02002)
- Ridella et al. "Asymmetric Loss for Multi-label Classification" (arXiv:2110.14060)
- Multi-Label Contrastive Learning study (arXiv:2412.00101)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BCELoss(nn.Module):
    """Standard Binary Cross-Entropy loss.

    This is the baseline loss for multi-label classification. It treats each
    label independently and computes the loss as the sum of binary cross-entropy
    terms for each label.

    Mathematical formulation:
        L = -1/N * sum[ y*log(p) + (1-y)*log(1-p) ]

    Pros:
        - Simple and numerically stable
        - Well-understood behavior
        - Easy to interpret per-label

    Cons:
        - Treats all labels equally (no class imbalance handling)
        - Can be dominated by easy negatives
        - Struggles with rare positive labels
    """

    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(inputs, targets, reduction=self.reduction)


class FocalLoss(nn.Module):
    """Focal Loss for multi-label classification.

    Focal Loss addresses class imbalance by down-weighting easy examples and
    focusing on hard misclassified ones. It adds a modulating factor (1-p)^gamma
    to the standard cross-entropy loss.

    Mathematical formulation:
        FL(p) = -alpha * (1-p)^gamma * log(p)   for positive class
        FL(p) = -alpha * p^gamma * log(1-p)     for negative class

    Args:
        gamma: Focusing parameter. Higher values reduce loss for well-classified
            examples more aggressively. gamma=0 reduces to standard BCE.
        alpha: Balance parameter between positive and negative examples.
            Can be a float (same for all classes) or a tensor (per-class).
        reduction: How to reduce the loss ('mean', 'sum', or 'none').

    Reference:
        Lin et al. "Focal Loss for Dense Object Detection"
        https://arxiv.org/abs/1708.02002
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float | torch.Tensor | None = None,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(inputs)
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")

        p_t = probs * targets + (1 - probs) * (1 - targets)
        focal_weight = (1 - p_t).pow(self.gamma)

        if self.alpha is not None:
            if isinstance(self.alpha, (float, int)):
                alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            else:
                alpha_t = self.alpha.to(inputs.device) * targets + (
                    1 - self.alpha.to(inputs.device)
                ) * (1 - targets)
            focal_weight = alpha_t * focal_weight

        loss = focal_weight * bce_loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class AsymmetricLoss(nn.Module):
    """Asymmetric Loss (ASL) for multi-label classification.

    ASL uses different probability thresholds for positive and negative samples,
    addressing class imbalance more effectively than Focal Loss when the number
    of labels is high (>80 in the original paper).

    Key innovation: Different handling of positives vs negatives
        - Positives: standard cross-entropy with gamma focusing
        - Negatives: additional down-weighting for high-confidence negatives

    Args:
        gamma_pos: Focusing parameter for positive samples.
        gamma_neg: Focusing parameter for negative samples.
            Higher values more aggressively down-weight easy negatives.
        clip: Probability clip threshold to prevent over-focus on very confident.
        reduction: How to reduce the loss ('mean', 'sum', or 'none').

    Reference:
        Ridella et al. "Asymmetric Loss for Multi-label Classification"
        https://arxiv.org/abs/2110.14060
    """

    def __init__(
        self,
        gamma_pos: float = 0.0,
        gamma_neg: float = 4.0,
        clip: float = 0.05,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.clip = clip
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(inputs)

        probs_pos = probs * targets
        probs_neg = probs * (1 - targets)

        targets_pos = targets
        targets_neg = 1 - targets

        if self.clip > 0:
            probs_neg = probs_neg.clamp(max=self.clip)

        loss_pos = -(
            targets_pos * ((1 - probs_pos) ** self.gamma_pos) * torch.log(probs_pos + 1e-8)
        )
        loss_neg = -(
            targets_neg * ((1 - probs_neg) ** self.gamma_neg) * torch.log(1 - probs_neg + 1e-8)
        )

        loss = loss_pos + loss_neg

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class WeightedBCELoss(nn.Module):
    """Weighted Binary Cross-Entropy with class-aware weighting.

    Computes class weights from training data to handle imbalance. Labels that
    appear less frequently get higher weights, making the model focus more on
    rare classes.

    The weight for each class is computed as:
        w_c = n_neg / (n_pos + eps)   or   w_c = n_neg / n_pos

    Args:
        weight_mode: How to compute weights:
            - 'ratio': n_neg / (n_pos + eps)
            - 'effective': n / (2 * n_pos) where n is total samples
        eps: Small constant to prevent division by zero.
        reduction: How to reduce the loss ('mean', 'sum', or 'none').

    Pros:
        - Simple and interpretable
        - Automatically adjusts for class frequencies
        - No extra hyperparameters

    Cons:
        - Requires computing weights from training data
        - Static weights (don't adapt during training)
    """

    def __init__(
        self,
        weight_mode: str = "ratio",
        eps: float = 1e-6,
        reduction: str = "mean",
    ):
        super().__init__()
        if weight_mode not in ("ratio", "effective"):
            raise ValueError(f"Unknown weight_mode: {weight_mode}")
        self.weight_mode = weight_mode
        self.eps = eps
        self.reduction = reduction
        self.register_buffer("pos_weight", None)

    def compute_weights(self, labels: torch.Tensor) -> torch.Tensor:
        n_samples, n_classes = labels.shape

        pos_counts = labels.sum(dim=0)
        neg_counts = n_samples - pos_counts

        if self.weight_mode == "ratio":
            weights = neg_counts / (pos_counts + self.eps)
        else:  # effective
            weights = n_samples / (2 * pos_counts + self.eps)

        return weights.clamp(max=100.0)

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        pos_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if pos_weight is None and self.pos_weight is None:
            self.pos_weight = self.compute_weights(targets)

        weights = pos_weight if pos_weight is not None else self.pos_weight
        weights = weights.to(inputs.device)

        loss = F.binary_cross_entropy_with_logits(
            inputs, targets, reduction="none", pos_weight=weights
        )

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class DistributionallyRobustLoss(nn.Module):
    """Distributionally Robust Loss for multi-label classification.

    Combines BCE with class-wise log-sum-exp pairwise (LSEP) loss and
    negative gradient constraints. Better handles distribution shift between
    training and test sets.

    Args:
        lambda_lsep: Weight for LSEP component.
        lambda_ngc: Weight for negative gradient constraint.
        reduction: How to reduce the loss ('mean', 'sum', or 'none').

    Reference:
        "Distributionally Robust Loss for Long-Tailed Multi-Label Image
        Classification" ECCV 2024
    """

    def __init__(
        self,
        lambda_lsep: float = 0.1,
        lambda_ngc: float = 0.1,
        reduction: str = "mean",
    ):
        super().__init__()
        self.lambda_lsep = lambda_lsep
        self.lambda_ngc = lambda_ngc
        self.reduction = reduction

    def _lsep_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        pos_logits = (logits * targets).sum(dim=-1, keepdim=True)
        diff = logits - pos_logits
        lsep = torch.log1p(torch.exp(diff)).sum(dim=-1)
        return lsep.mean()

    def _neg_gradient_constraint(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        grad_constraint = (1 - targets) * probs * (1 - probs)
        return grad_constraint.mean()

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(inputs, targets, reduction="mean")

        lsep = self._lsep_loss(inputs, targets)
        ngc = self._neg_gradient_constraint(inputs, targets)

        loss = bce + self.lambda_lsep * lsep + self.lambda_ngc * ngc

        if self.reduction == "sum":
            loss = loss * inputs.numel()
        elif self.reduction == "none":
            loss = loss.expand(inputs.shape)

        return loss


class SoftFocalLoss(nn.Module):
    """Soft Focal Loss with label smoothing for multi-label classification.

    Combines Focal Loss with label smoothing, which can improve generalization
    by preventing overconfident predictions.

    Args:
        gamma: Focusing parameter (same as FocalLoss).
        smoothing: Label smoothing factor in [0, 1]. 0 means no smoothing.
        reduction: How to reduce the loss ('mean', 'sum', or 'none').

    Reference:
        "When Does Label Smoothing Help?" (Hinton et al.)
    """

    def __init__(
        self,
        gamma: float = 2.0,
        smoothing: float = 0.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = gamma
        self.smoothing = smoothing
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.smoothing > 0:
            targets = targets * (1 - self.smoothing) + 0.5 * self.smoothing

        probs = torch.sigmoid(inputs)
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")

        p_t = probs * targets + (1 - probs) * (1 - targets)
        focal_weight = (1 - p_t).pow(self.gamma)

        loss = focal_weight * bce_loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


LOSS_REGISTRY = {
    "bce": BCELoss,
    "focal": FocalLoss,
    "asl": AsymmetricLoss,
    "weighted_bce": WeightedBCELoss,
    "dr": DistributionallyRobustLoss,
    "soft_focal": SoftFocalLoss,
}

LOSS_PARAMETERS = {
    "bce": [],
    "focal": ["gamma", "alpha"],
    "asl": ["gamma_pos", "gamma_neg", "clip"],
    "weighted_bce": [],
    "dr": [],
    "soft_focal": ["gamma"],
}


def get_loss(
    name: str,
    gamma: float = 2.0,
    alpha: float = 0.25,
    clip: float = 0.05,
    **kwargs,
) -> nn.Module:
    """Factory function to get a loss function by name.

    Args:
        name: Name of the loss function. One of:
            - 'bce': Standard Binary Cross-Entropy
            - 'focal': Focal Loss with gamma=2
            - 'asl': Asymmetric Loss
            - 'weighted_bce': Weighted BCE with class-aware weights
            - 'dr': Distributionally Robust Loss
            - 'soft_focal': Soft Focal Loss with label smoothing
        gamma: Focusing parameter for Focal/ASL/SoftFocal losses.
        alpha: Balance parameter for Focal loss.
        clip: Clip threshold for ASL negative samples.
        **kwargs: Additional arguments (e.g., reduction).

    Returns:
        An initialized loss function module.

    Raises:
        ValueError: If name is not a known loss function.
    """
    name = name.lower()
    if name not in LOSS_REGISTRY:
        available = ", ".join(LOSS_REGISTRY.keys())
        raise ValueError(f"Unknown loss: {name}. Available losses: {available}")

    params = LOSS_PARAMETERS[name]
    loss_kwargs = {}

    if "gamma" in params:
        loss_kwargs["gamma"] = gamma
    if "gamma_pos" in params:
        loss_kwargs["gamma_pos"] = gamma
    if "gamma_neg" in params:
        loss_kwargs["gamma_neg"] = 4.0
    if "alpha" in params:
        loss_kwargs["alpha"] = alpha
    if "clip" in params:
        loss_kwargs["clip"] = clip

    if "reduction" in kwargs:
        loss_kwargs["reduction"] = kwargs["reduction"]
    elif name == "weighted_bce":
        loss_kwargs["reduction"] = kwargs.get("reduction", "mean")

    return LOSS_REGISTRY[name](**loss_kwargs)
