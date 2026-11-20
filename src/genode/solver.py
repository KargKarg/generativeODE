"""Résolution inverse par programmation linéaire (PL) : décodage de trajectoires en séquences discrètes."""
import numpy as np
import torch
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix
from genode.config import W, AA_ORDER, AA_PROPERTY_MATRIX, PROPERTY_NAMES, PROPERTY_STATS

def rescaleTrajectory(
    yTrajectory: torch.Tensor,
    mask: torch.Tensor | None = None,
    propNames: list[str] | None = None,
) -> torch.Tensor:
    """Remet à l'échelle physique réelle un tenseur de trajectoires normalisées (B, 150, D).

    >>> yReal = rescaleTrajectory(torch.zeros(2, 150, 6))
    """
    assert isinstance(yTrajectory, torch.Tensor), "yTrajectory doit être un torch.Tensor" # Validation du type
    props: list[str] = propNames or PROPERTY_NAMES
    assert yTrajectory.shape[-1] == len(props), f"Dimension {yTrajectory.shape[-1]} != {len(props)}" # Dimension cohérente

    out: torch.Tensor = yTrajectory.clone()
    for idx, p in enumerate(props):
        meanVal: float = PROPERTY_STATS.get(p, {}).get("mean", 0.0)
        stdVal: float = PROPERTY_STATS.get(p, {}).get("std", 1.0)
        out[..., idx] = out[..., idx] * stdVal + meanVal

    # Extinction à 0.0 sur la zone masquée hors-séquence
    if mask is not None:
        m: torch.Tensor = mask.unsqueeze(-1) if mask.ndim == yTrajectory.ndim - 1 else mask
        out = torch.where(m, out, torch.zeros_like(out))

    return out

def solveSequencePl(
    yTrajectory: torch.Tensor,
    mask: torch.Tensor | None = None,
    isNormalized: bool = True,
    windowSize: int = W,
    propNames: list[str] | None = None,
    coupled: bool = True,
    timeLimit: float = 5.0,
) -> torch.Tensor:
    """Résout le PL en nombres entiers pour trouver la séquence (B, 150, 20) minimisant sum (cand_p - y_i,p)^2.

    >>> yTraj = torch.zeros(2, 150, 6)
    >>> mask = torch.ones(2, 150, dtype=torch.bool)
    >>> onehot = solveSequencePl(yTraj, mask)
    """
    assert isinstance(yTrajectory, torch.Tensor), "yTrajectory doit être un torch.Tensor" # Validation du type
    assert yTrajectory.ndim in (2, 3), f"Tenseur attendu 2D ou 3D, reçu {yTrajectory.ndim}D" # Dimension valide
    props: list[str] = propNames or PROPERTY_NAMES
    assert yTrajectory.shape[-1] == len(props), f"Dimension {yTrajectory.shape[-1]} != {len(props)}" # Dimension cohérente

    # Auto-batching (150, D) -> (1, 150, D)
    yBatch: torch.Tensor = yTrajectory.unsqueeze(0) if yTrajectory.ndim == 2 else yTrajectory
    mBatch: torch.Tensor | None = (mask.unsqueeze(0) if mask.ndim == 1 else mask) if mask is not None else None

    batchSize, targetLen, numProps = yBatch.shape
    numCands: int = len(AA_ORDER) # 20

    # Normalisation des propriétés candidates en Z-score pour une égalité stricte d'échelle entre features
    propMeans: np.ndarray = np.array([PROPERTY_STATS.get(p, {}).get("mean", 0.0) for p in props], dtype=np.float32)
    propStds: np.ndarray = np.array([PROPERTY_STATS.get(p, {}).get("std", 1.0) for p in props], dtype=np.float32)
    candProps: np.ndarray = (AA_PROPERTY_MATRIX - propMeans) / propStds # (20, D) normalisé

    outBatched: list[torch.Tensor] = []
    # Trajectoire cible ramenée en Z-score unitaire
    yNp: np.ndarray = yBatch.detach().cpu().numpy() if isNormalized else (yBatch.detach().cpu().numpy() - propMeans) / propStds

    for b in range(batchSize):
        yTarget: np.ndarray = yNp[b] # (150, D)
        m: np.ndarray = mBatch[b].detach().cpu().numpy().astype(bool) if mBatch is not None else np.ones(targetLen, dtype=bool)

        if coupled:
            # Déconvolution couplée par PL en variables binaires z_{j, a}
            validWindows: int = int(m.sum())
            seqLength: int = min(targetLen, validWindows + windowSize - 1)

            nZ: int = seqLength * numCands
            nU: int = validWindows * numProps
            nVars: int = nZ + nU

            cVec: np.ndarray = np.zeros(nVars)
            cVec[nZ:] = 1.0 # Poids L1 sur les écarts absolus u_{i, p}

            integrality: np.ndarray = np.zeros(nVars)
            integrality[:nZ] = 1 # z_{j, a} sont des variables binaires entières

            lb: np.ndarray = np.zeros(nVars)
            ub: np.ndarray = np.full(nVars, np.inf)
            ub[:nZ] = 1.0
            bounds = Bounds(lb=lb, ub=ub)

            # Contraintes d'unicité et de fenêtres glissantes
            nConstr: int = seqLength + 2 * nU
            aMat = lil_matrix((nConstr, nVars))
            lhs: np.ndarray = np.zeros(nConstr)
            rhs: np.ndarray = np.zeros(nConstr)

            # Contrainte 1: Unicité du résidu sum_a z_{j, a} = 1
            for j in range(seqLength):
                for a in range(numCands):
                    aMat[j, j * numCands + a] = 1.0
                lhs[j] = 1.0
                rhs[j] = 1.0

            # Contraintes 2 & 3: Écarts absolus de convolution u_{i, p} >= | conv(z)_{i, p} - y_{i, p} |
            row: int = seqLength
            for i in range(validWindows):
                for p in range(numProps):
                    uIdx: int = nZ + i * numProps + p
                    # u - conv(z) >= -y => -conv(z) + u >= -y
                    aMat[row, uIdx] = 1.0
                    for k in range(windowSize):
                        jPos: int = i + k
                        if jPos < seqLength:
                            for a in range(numCands):
                                aMat[row, jPos * numCands + a] = -candProps[a, p] / windowSize
                    lhs[row] = -yTarget[i, p]
                    rhs[row] = np.inf
                    row += 1

                    # u + conv(z) >= y => conv(z) + u >= y
                    aMat[row, uIdx] = 1.0
                    for k in range(windowSize):
                        jPos: int = i + k
                        if jPos < seqLength:
                            for a in range(numCands):
                                aMat[row, jPos * numCands + a] = candProps[a, p] / windowSize
                    lhs[row] = yTarget[i, p]
                    rhs[row] = np.inf
                    row += 1

            constraints = LinearConstraint(aMat.tocsc(), lb=lhs, ub=rhs)
            milpOpts: dict[str, object] = {"time_limit": timeLimit} if timeLimit > 0 else {}
            res = milp(c=cVec, integrality=integrality, bounds=bounds, constraints=constraints, options=milpOpts)
            if res.x is not None:
                bestIndices: np.ndarray = res.x[:nZ].reshape((seqLength, numCands)).argmax(axis=-1)
            else:
                diff = candProps[None, :, :] - yTarget[:seqLength, None, :]
                bestIndices = np.argmin(np.sum(diff ** 2, axis=-1), axis=-1)

            # Construction du tenseur one-hot (150, 20) avec NaN au-delà de seqLength
            onehotSeq: torch.Tensor = torch.full((targetLen, numCands), float("nan"), dtype=torch.float32)
            for j in range(seqLength):
                onehotSeq[j] = 0.0
                onehotSeq[j, int(bestIndices[j])] = 1.0
        else:
            # Résolution découplée point à point
            candMatrix: np.ndarray = np.vstack([candProps, np.zeros((1, numProps), dtype=np.float32)])
            emptyIndex: int = numCands
            diff: np.ndarray = candMatrix[None, :, :] - yTarget[:, None, :]
            costMat: np.ndarray = np.sum(diff ** 2, axis=-1)
            costMat[~m, :emptyIndex] = 1e9
            bestIndices = np.argmin(costMat, axis=-1)

            onehotSeq = torch.full((targetLen, numCands), float("nan"), dtype=torch.float32)
            for i in range(targetLen):
                if (cIdx := int(bestIndices[i])) != emptyIndex:
                    onehotSeq[i] = 0.0
                    onehotSeq[i, cIdx] = 1.0

        outBatched.append(onehotSeq)

    return torch.stack(outBatched, dim=0).to(device=yTrajectory.device)
