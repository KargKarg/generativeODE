"""Critères de perte pour l'apprentissage supervisé de trajectoires de propriétés."""
import torch
import torch.nn as nn

class MaskedMseLoss(nn.Module):
    """Calcule l'erreur quadratique moyenne (MSE) spatio-temporelle masquée et la supervision de diffusion.

    >>> criterion = MaskedMseLoss(diffWeight=0.1)
    >>> res = criterion(torch.zeros(2, 150, 7), torch.zeros(2, 150, 7))
    >>> print(res["loss"].item())
    0.0
    """

    def __init__(self, diffWeight: float = 0.1) -> None:
        super().__init__()
        assert diffWeight >= 0.0, "diffWeight doit être positif ou nul" # Poids positif
        self.diffWeight: float = diffWeight

    def forward(
        self,
        predY: torch.Tensor,
        targetY: torch.Tensor,
        mask: torch.Tensor | None = None,
        sigmas: torch.Tensor | None = None,
        **kwargs: object,
    ) -> dict[str, torch.Tensor]:
        """Évalue l'erreur quadratique moyenne masquée et apprend la volatilité sur les résidus."""
        assert isinstance(predY, torch.Tensor) and isinstance(targetY, torch.Tensor), "Tenseurs requis pour pred et target" # Validation types
        assert predY.shape == targetY.shape, f"Shapes incompatibles: {predY.shape} vs {targetY.shape}" # Cohérence shapes

        sqDiff: torch.Tensor = (predY - targetY) ** 2
        if mask is not None:
            m: torch.Tensor = mask.unsqueeze(-1).to(dtype=predY.dtype, device=predY.device)
            lossMse: torch.Tensor = (sqDiff * m).sum() / (m.sum() * sqDiff.shape[-1] + 1e-8)
        else:
            lossMse = sqDiff.mean()

        # Supervision de la diffusion pour capturer la volatilité locale réelle (|predY - targetY|)
        lossDiff: torch.Tensor = torch.tensor(0.0, device=predY.device, dtype=predY.dtype)
        if sigmas is not None and self.diffWeight > 0.0:
            with torch.no_grad():
                residuals: torch.Tensor = torch.abs(predY - targetY)
            if mask is not None:
                lossDiff = (((sigmas - residuals) ** 2) * m).sum() / (m.sum() * sqDiff.shape[-1] + 1e-8)
            else:
                lossDiff = ((sigmas - residuals) ** 2).mean()

        lossTotal: torch.Tensor = lossMse + self.diffWeight * lossDiff

        return {
            "loss": lossTotal,
            "lossMse": lossMse,
            "lossDiff": lossDiff,
        }

TrajectoryLoss = MaskedMseLoss
MixedEffectsOdeLoss = MaskedMseLoss
