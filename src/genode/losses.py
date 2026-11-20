"""Critères de perte pour l'apprentissage supervisé de trajectoires de propriétés."""
import torch
import torch.nn as nn

class MaskedMseLoss(nn.Module):
    """Calcule l'erreur quadratique moyenne (MSE) spatio-temporelle masquée sur les fenêtres valides.

    >>> criterion = MaskedMseLoss()
    >>> res = criterion(torch.zeros(2, 150, 6), torch.zeros(2, 150, 6))
    >>> print(res["loss"].item())
    0.0
    """

    def forward(
        self,
        predY: torch.Tensor,
        targetY: torch.Tensor,
        mask: torch.Tensor | None = None,
        **kwargs: object,
    ) -> dict[str, torch.Tensor]:
        """Évalue l'erreur quadratique moyenne masquée entre trajectoire prédite et trajectoire cible.

        >>> criterion = MaskedMseLoss()
        >>> res = criterion(torch.zeros(1, 150, 6), torch.zeros(1, 150, 6))
        """
        assert isinstance(predY, torch.Tensor) and isinstance(targetY, torch.Tensor), "Tenseurs requis pour pred et target" # Validation types
        assert predY.shape == targetY.shape, f"Shapes incompatibles: {predY.shape} vs {targetY.shape}" # Cohérence shapes

        sqDiff: torch.Tensor = (predY - targetY) ** 2
        if mask is not None:
            m: torch.Tensor = mask.unsqueeze(-1).to(dtype=predY.dtype, device=predY.device)
            lossMse: torch.Tensor = (sqDiff * m).sum() / (m.sum() * sqDiff.shape[-1] + 1e-8)
        else:
            lossMse = sqDiff.mean()

        return {
            "loss": lossMse,
            "lossMse": lossMse,
        }

TrajectoryLoss = MaskedMseLoss
