"""Tests unitaires du DataLoader et des structures de batches."""
import unittest
import torch
from genode import (
    SEED,
    W,
    PROPERTY_NAMES,
    setSeed,
    createProteinDataLoader,
)

class TestDataLoader(unittest.TestCase):
    """Validation des spécifications des batches du DataLoader."""

    def testBatchCriteria(self) -> None:
        setSeed(SEED)
        # Échantillons de longueurs hétérogènes (88 et 95 résidus)
        seqA: str = "A" * 88
        seqB: str = "C" * 95
        batchSize: int = 2
        numProps: int = len(PROPERTY_NAMES)
        loader = createProteinDataLoader([seqA, seqB], batchSize=batchSize, shuffle=False, windowSize=W, targetLen=150)
        batch: dict[str, object] = next(iter(loader))

        # 1. Vérification batch["seq"] : list[str] de longueur B
        seqList: list[str] = batch["seq"] # type: ignore
        assert isinstance(seqList, list), "batch['seq'] doit être une liste" # Type de seq
        assert len(seqList) == batchSize, f"Longueur attendue {batchSize}, obtenu {len(seqList)}" # Taille batch seq
        assert seqList[0] == seqA and seqList[1] == seqB, "Contenu des séquences altéré" # Intégrité des chaînes

        # 2. Vérification batch["onehot"] : (B, L, 20) avec NaNs au-delà de la longueur
        onehot: torch.Tensor = batch["onehot"] # type: ignore
        assert isinstance(onehot, torch.Tensor), "batch['onehot'] doit être un torch.Tensor" # Type de onehot
        assert onehot.shape == (batchSize, 95, 20), f"Shape attendue ({batchSize}, 95, 20), obtenu {tuple(onehot.shape)}" # Format (B, L, 20)
        # Séquence courte (seqA, longueur 88): positions 0..87 valides, 88..94 sont des NaNs
        assert not bool(torch.isnan(onehot[0, :88]).any().item()), "Présence inattendue de NaN dans la zone valide de seqA" # Zone valide sans NaN
        assert bool(torch.isnan(onehot[0, 88:]).all().item()), "Vecteurs de NaN attendus au-delà de la longueur de seqA" # Padding NaN effectif
        # Séquence longue (seqB, longueur 95): aucune position NaN
        assert not bool(torch.isnan(onehot[1, :95]).any().item()), "Présence inattendue de NaN dans seqB" # Intégrité seqB

        # 3. Vérification batch["y"] : (B, 150, D)
        yTensor: torch.Tensor = batch["y"] # type: ignore
        assert isinstance(yTensor, torch.Tensor), "batch['y'] doit être un torch.Tensor" # Type de y
        assert yTensor.shape == (batchSize, 150, numProps), f"Shape attendue ({batchSize}, 150, {numProps}), obtenu {tuple(yTensor.shape)}" # Format (B, 150, D)
        # Vérification extinction vers 0 au-delà de la séquence (position 100 > 95)
        assert float(yTensor[1, 100, 0].item()) == 0.0, "Les propriétés doivent s'annuler au-delà de la séquence" # Extinction vers zéro

        # 4. Vérification batch["mask"] : (B, 150) booléen
        mask: torch.Tensor = batch["mask"] # type: ignore
        assert isinstance(mask, torch.Tensor), "batch['mask'] doit être un torch.Tensor" # Type de mask
        assert mask.shape == (batchSize, 150), f"Shape attendue ({batchSize}, 150), obtenu {tuple(mask.shape)}" # Format (B, 150)
        assert mask.dtype == torch.bool, "batch['mask'] doit être de type booléen" # Type booléen
        expectedValidA: int = 88 - W + 1
        assert int(mask[0].sum().item()) == expectedValidA, f"Nombre de positions conservées attendu {expectedValidA}, obtenu {int(mask[0].sum().item())}" # Positions valides seqA

    def testNormalization(self) -> None:
        from genode import denormalizeProperties
        seqs: list[str] = ["A" * 88, "C" * 95]
        # Loader avec et sans normalisation
        loaderNorm = createProteinDataLoader(seqs, batchSize=2, shuffle=False, normalize=True)
        loaderRaw = createProteinDataLoader(seqs, batchSize=2, shuffle=False, normalize=False)
        batchNorm: dict[str, object] = next(iter(loaderNorm))
        batchRaw: dict[str, object] = next(iter(loaderRaw))

        yNorm: torch.Tensor = batchNorm["y"] # type: ignore
        yRaw: torch.Tensor = batchRaw["y"] # type: ignore
        mask: torch.Tensor = batchNorm["mask"] # type: ignore

        # Dénormalisation et comparaison sur les positions valides
        yReconstructed: torch.Tensor = denormalizeProperties(yNorm)
        diffValid: torch.Tensor = (yReconstructed - yRaw).abs() * mask.unsqueeze(-1)
        assert bool(torch.max(diffValid).item() < 1e-4), "La dénormalisation doit restituer les valeurs physiques brutes" # Inversibilité Z-score

    def testRescaleTrajectory(self) -> None:
        from genode import rescaleTrajectory
        yNorm: torch.Tensor = torch.zeros(2, 150, 6)
        mask: torch.Tensor = torch.zeros(2, 150, dtype=torch.bool)
        mask[0, :80] = True
        mask[1, :87] = True
        yRescaled: torch.Tensor = rescaleTrajectory(yNorm, mask=mask)
        assert yRescaled.shape == (2, 150, 6), "Shape attendue (2, 150, 6)" # Cohérence dimensionnelle
        assert float(yRescaled[0, 100, 0].item()) == 0.0, "Les positions masquées doivent rester à 0.0" # Extinction zone masquée
        assert float(yRescaled[0, 0, 0].item()) != 0.0, "La position valide normalisée 0.0 doit valoir mean" # Remise à l'échelle physique

    def testSolveSequencePl(self) -> None:
        from genode import solveSequencePl, AA_ORDER
        seqs: list[str] = ["A" * 88, "C" * 95]
        loader = createProteinDataLoader(seqs, batchSize=2, shuffle=False)
        batch: dict[str, object] = next(iter(loader))
        yTraj: torch.Tensor = batch["y"] # type: ignore
        mask: torch.Tensor = batch["mask"] # type: ignore

        # 1. Résolution couplée par PL en variables binaires z_{j, a}
        onehotSolved: torch.Tensor = solveSequencePl(yTraj, mask=mask, isNormalized=True, coupled=True)
        assert onehotSolved.shape == (2, 150, 20), f"Shape attendue (2, 150, 20), obtenu {tuple(onehotSolved.shape)}" # Format (B, 150, 20)

        # Vérification séquence courte (88 résidus de A)
        predA: str = "".join(AA_ORDER[i] for i in onehotSolved[0, :88].argmax(dim=-1))
        assert predA == "A" * 88, "La déconvolution couplée z_{j, a} doit reconstituer fidèlement la chaîne pure A" # Déconvolution exacte
        assert bool(torch.isnan(onehotSolved[0, 88:]).all().item()), "NaN attendus sur la zone AA vide" # Détection AA vide

        # 2. Résolution d'une entrée non-batchée (150, 7)
        outSingle: torch.Tensor = solveSequencePl(yTraj[0], mask=mask[0], isNormalized=True, coupled=True)
        assert outSingle.shape == (1, 150, 20), "Shape attendue (1, 150, 20) pour entrée isolée" # Auto-batching (1, 150, 20)

    def testMaskedMseLoss(self) -> None:
        from genode import MaskedMseLoss
        criterion: MaskedMseLoss = MaskedMseLoss()

        # 1. Validation de la perte masquée
        pred: torch.Tensor = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], requires_grad=True)
        target: torch.Tensor = torch.tensor([[[1.0, 2.0], [0.0, 0.0]]])
        mask: torch.Tensor = torch.tensor([[True, False]])
        resMasked = criterion(pred, target, mask=mask)
        assert float(resMasked["loss"].item()) == 0.0, "La perte doit être nulle sur les positions actives parfaites" # Masque effectif
        assert float(resMasked["lossMse"].item()) == 0.0, "lossMse doit être nulle" # lossMse

        # 2. Perte non masquée
        resUnmasked = criterion(pred, target)
        expectedMse: float = (3.0**2 + 4.0**2) / 4.0
        assert abs(float(resUnmasked["loss"].item()) - expectedMse) < 1e-5, "Calcul MSE incorrect" # MSE exacte

        # 3. Rétropropagation des gradients
        resUnmasked["loss"].backward()
        assert pred.grad is not None, "Gradients requis sur pred" # Flux gradients

    def testEncodeSequencesOneHot(self) -> None:
        from genode import encodeSequencesOneHot
        seqs: list[str] = ["ACDE", "GHIK"]
        targetLen: int = 10
        onehotMat = encodeSequencesOneHot(seqs, targetLen=targetLen)
        assert onehotMat.shape == (2, targetLen * 20), f"Shape attendue (2, {targetLen*20}), obtenu {onehotMat.shape}" # Dimension one-hot
        assert int(onehotMat[0].sum()) == 4, "4 résidus encodés pour seqs[0]" # Somme résidus 0
        assert int(onehotMat[1].sum()) == 4, "4 résidus encodés pour seqs[1]" # Somme résidus 1

if __name__ == "__main__":
    unittest.main()
