"""Chargement de données et génération de batches multi-canaux pour séquences et dynamiques ODE."""
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from genode.config import W, AA_ORDER, AA_PROPERTIES, PROPERTY_NAMES, PROPERTY_STATS

class ProteinDataset(Dataset):
    """Prépare les séquences peptidiques et leurs trajectoires biophysiques pour l'entraînement continu.

    >>> ds = ProteinDataset(["ACDEFGHIKL", "DEFGHIKLMN"], windowSize=5, targetLen=150)
    >>> item = ds[0]
    """

    def __init__(
        self,
        sequences: list[str],
        propNames: list[str] | None = None,
        windowSize: int = W,
        targetLen: int = 150,
        maskMode: str = "valid_window",
        normalize: bool = True,
    ) -> None:
        assert len(sequences) > 0, "Liste de séquences non vide requise" # Données d'entrée
        assert windowSize > 0 and targetLen > 0, "Paramètres temporels strictement positifs requis" # Paramètres
        assert maskMode in ("valid_window", "sequence"), f"maskMode inconnu: {maskMode}" # Mode masque valide
        self.sequences: list[str] = sequences
        self.propNames: list[str] = propNames or PROPERTY_NAMES
        self.windowSize: int = windowSize
        self.targetLen: int = targetLen
        self.maskMode: str = maskMode
        self.normalize: bool = normalize
        self.aaMap: dict[str, int] = {aa: i for i, aa in enumerate(AA_ORDER)}

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict[str, object]:
        seq: str = self.sequences[idx]
        seqLen: int = len(seq)
        numProps: int = len(self.propNames)

        # 1. Encodage one-hot local (L, 20)
        onehot: torch.Tensor = torch.zeros((seqLen, len(AA_ORDER)), dtype=torch.float32)
        for pos, char in enumerate(seq.upper()):
            if char in self.aaMap:
                onehot[pos, self.aaMap[char]] = 1.0

        # 2. Masque booléen des positions conservées (targetLen,)
        mask: torch.Tensor = torch.zeros(self.targetLen, dtype=torch.bool)
        validLen: int = max(0, seqLen - self.windowSize + 1) if self.maskMode == "valid_window" else min(self.targetLen, seqLen)
        mask[:validLen] = True

        # 3. Trajectoire des propriétés sur fenêtre glissante (targetLen, D)
        yTensor: torch.Tensor = torch.zeros((self.targetLen, numProps), dtype=torch.float32)
        kernel: np.ndarray = np.ones(self.windowSize, dtype=np.float32) / self.windowSize
        for pIdx, prop in enumerate(self.propNames):
            pDict: dict[str, float] = {k: v.get(prop, 0.0) for k, v in AA_PROPERTIES.items()}
            vals: np.ndarray = np.array([pDict.get(c, 0.0) for c in seq.upper()], dtype=np.float32)
            padded: np.ndarray = np.pad(vals, (0, self.targetLen + self.windowSize), mode="constant", constant_values=0.0)
            traj: np.ndarray = np.convolve(padded, kernel, mode="valid")[:self.targetLen]

            # Normalisation Z-Score sur les positions valides pour harmoniser les gradients dans la loss
            if self.normalize:
                meanVal: float = PROPERTY_STATS.get(prop, {}).get("mean", 0.0)
                stdVal: float = PROPERTY_STATS.get(prop, {}).get("std", 1.0)
                traj[:validLen] = (traj[:validLen] - meanVal) / max(1e-6, stdVal)
                traj[validLen:] = 0.0 # Préservation de l'extinction à zéro sur la zone hors-masque

            yTensor[:, pIdx] = torch.from_numpy(traj)

        return {"seq": seq, "onehot": onehot, "y": yTensor, "mask": mask}

def collateProteinBatch(batchList: list[dict[str, object]]) -> dict[str, object]:
    """Collate les séquences et trajectoires avec padding NaN sur le one-hot au-delà de la longueur.

    >>> batch = collateProteinBatch([{"seq": "AC", "onehot": torch.eye(20)[:2], "y": torch.zeros(150, 7), "mask": torch.ones(150, dtype=torch.bool)}])
    """
    seqs: list[str] = [str(item["seq"]) for item in batchList]
    maxLen: int = max(len(s) for s in seqs)
    batchSize: int = len(seqs)

    # (B, L_max, 20) avec vecteurs de NaN au-delà de la longueur de séquence
    onehotPadded: torch.Tensor = torch.full((batchSize, maxLen, len(AA_ORDER)), float("nan"), dtype=torch.float32)
    for bIdx, item in enumerate(batchList):
        oh: torch.Tensor = item["onehot"] # type: ignore
        onehotPadded[bIdx, :oh.shape[0]] = oh

    yBatched: torch.Tensor = torch.stack([item["y"] for item in batchList], dim=0) # type: ignore
    maskBatched: torch.Tensor = torch.stack([item["mask"] for item in batchList], dim=0) # type: ignore

    return {
        "seq": seqs,
        "onehot": onehotPadded,
        "y": yBatched,
        "mask": maskBatched,
    }

def denormalizeProperties(yNorm: torch.Tensor, propNames: list[str] | None = None) -> torch.Tensor:
    """Rétablit les unités physico-chimiques d'origine depuis un tenseur normalisé (..., D).

    >>> yReal = denormalizeProperties(torch.zeros(4, 150, 7))
    """
    props: list[str] = propNames or PROPERTY_NAMES
    assert yNorm.shape[-1] == len(props), f"Dernière dimension {yNorm.shape[-1]} != {len(props)}" # Dimension cohérente
    out: torch.Tensor = yNorm.clone()
    for idx, p in enumerate(props):
        meanVal: float = PROPERTY_STATS.get(p, {}).get("mean", 0.0)
        stdVal: float = PROPERTY_STATS.get(p, {}).get("std", 1.0)
        out[..., idx] = out[..., idx] * stdVal + meanVal
    return out

def createProteinDataLoader(
    sequences: list[str],
    batchSize: int = 32,
    shuffle: bool = True,
    windowSize: int = W,
    propNames: list[str] | None = None,
    targetLen: int = 150,
    maskMode: str = "valid_window",
    normalize: bool = True,
) -> DataLoader:
    """Instancie un DataLoader optimisé avec collation personnalisée pour modèles génératifs d'ODE.

    >>> dl = createProteinDataLoader(["ACDEFGHIKL", "DEFGHIKLMN"], batchSize=2)
    >>> batch = next(iter(dl))
    """
    assert len(sequences) > 0 and batchSize > 0, "Séquences et batchSize strictement positifs requis" # Paramètres valides
    dataset: ProteinDataset = ProteinDataset(
        sequences=sequences,
        propNames=propNames,
        windowSize=windowSize,
        targetLen=targetLen,
        maskMode=maskMode,
        normalize=normalize,
    )
    return DataLoader(
        dataset,
        batch_size=batchSize,
        shuffle=shuffle,
        collate_fn=collateProteinBatch,
    )
