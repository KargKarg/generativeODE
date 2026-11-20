"""Critères de perte pour l'apprentissage supervisé de trajectoires de propriétés."""
import torch
import torch.nn as nn

class MaskedMseLoss(nn.Module):
    """Calcule l'erreur quadratique moyenne (MSE) spatio-temporelle masquée sur les fenêtres valides.

    >>> criterion = MaskedMseLoss(contextWeight=0.5)
    >>> res = criterion(torch.zeros(2, 150, 6), torch.zeros(2, 150, 6))
    >>> print(res["loss"].item())
    0.0
    """

    def __init__(self, contextWeight: float = 0.5) -> None:
        super().__init__()
        assert contextWeight >= 0.0, "contextWeight doit être positif" # Poids valide
        self.contextWeight: float = contextWeight

    def forward(
        self,
        predY: torch.Tensor,
        targetY: torch.Tensor,
        mask: torch.Tensor | None = None,
        predContext: torch.Tensor | None = None,
        targetContext: torch.Tensor | None = None,
        contextWeight: float | None = None,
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

        # Supervision conjointe de la dynamique du contexte c(t)
        lossContext: torch.Tensor = torch.tensor(0.0, device=predY.device, dtype=predY.dtype)
        cWeight: float = self.contextWeight if contextWeight is None else contextWeight
        if predContext is not None and targetContext is not None and cWeight > 0.0:
            sqDiffC: torch.Tensor = (predContext - targetContext) ** 2
            if mask is not None:
                mC: torch.Tensor = mask.unsqueeze(-1).to(dtype=predContext.dtype, device=predContext.device)
                lossContext = (sqDiffC * mC).sum() / (mC.sum() * sqDiffC.shape[-1] + 1e-8)
            else:
                lossContext = sqDiffC.mean()

        lossTotal: torch.Tensor = lossMse + cWeight * lossContext

        return {
            "loss": lossTotal,
            "lossMse": lossMse,
            "lossContext": lossContext,
        }

TrajectoryLoss = MaskedMseLoss
