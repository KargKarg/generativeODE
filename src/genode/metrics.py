"""Métriques de validation alignées sur la littérature générative protéique (nouveauté, diversité, plausibilité)."""
import os
import numpy as np
import matplotlib.pyplot as plt

from genode.config import AA_ORDER
from genode.eda import loadFasta

# Seuil d'identité de regroupement, convention MMseqs2/CD-HIT pour la diversité d'un jeu généré
CLUSTER_IDENTITY: float = 0.5
# ESM-2 35M: compromis CPU. La littérature emploie 650M, inaccessible sans GPU sur 500 séquences.
ESM_MODEL_NAME: str = "facebook/esm2_t12_35M_UR50D"

def encodeSequencesInt(seqs: list[str], targetLen: int) -> np.ndarray:
    """Encode les séquences en matrice d'indices (N, targetLen), -1 marquant les positions absentes.

    >>> mat = encodeSequencesInt(["ACD"], targetLen=5)
    >>> mat.shape == (1, 5)
    True
    """
    assert len(seqs) > 0, "seqs ne peut pas être vide" # Séquences non vides
    aaMap: dict[str, int] = {aa: i for i, aa in enumerate(AA_ORDER)}
    mat: np.ndarray = np.full((len(seqs), targetLen), -1, dtype=np.int8)
    for i, s in enumerate(seqs):
        for j, c in enumerate(s[:targetLen].upper()):
            mat[i, j] = aaMap.get(c, -1)
    return mat

def computeNearestIdentity(
    querySeqs: list[str],
    refSeqs: list[str],
    chunkSize: int = 32,
) -> np.ndarray:
    """Identité maximale (%) de chaque requête au voisin naturel le plus proche, mesure de nouveauté.

    Comparaison positionnelle sans gaps: les séquences proviennent d'un même alignement de famille,
    donc les positions sont déjà en correspondance. Un BLAST local reste préférable s'il est installé.

    >>> ids = computeNearestIdentity(["ACDE"], ["ACDE", "AAAA"])
    >>> float(ids[0])
    100.0
    """
    assert len(querySeqs) > 0 and len(refSeqs) > 0, "Requêtes et références non vides requises" # Entrées valides
    targetLen: int = max(max(len(s) for s in querySeqs), max(len(s) for s in refSeqs))
    qMat: np.ndarray = encodeSequencesInt(querySeqs, targetLen)
    rMat: np.ndarray = encodeSequencesInt(refSeqs, targetLen)

    best: np.ndarray = np.zeros(len(querySeqs), dtype=np.float32)
    for start in range(0, len(querySeqs), chunkSize):
        qChunk: np.ndarray = qMat[start:start + chunkSize]
        # Positions comparables: présentes des deux côtés
        valid: np.ndarray = (qChunk[:, None, :] >= 0) & (rMat[None, :, :] >= 0)
        matches: np.ndarray = ((qChunk[:, None, :] == rMat[None, :, :]) & valid).sum(axis=-1)
        denom: np.ndarray = np.maximum(valid.sum(axis=-1), 1)
        best[start:start + chunkSize] = (matches / denom).max(axis=-1) * 100.0
    return best

def countSequenceClusters(seqs: list[str], threshold: float = CLUSTER_IDENTITY) -> tuple[int, float]:
    """Regroupe gloutonnement les séquences au-dessus du seuil d'identité et renvoie (nClusters, fraction).

    La fraction de clusters est la mesure de diversité usuelle (MMseqs2) : 1.0 = aucune redondance.

    >>> n, frac = countSequenceClusters(["AAAA", "AAAA", "CCCC"], threshold=0.5)
    >>> n
    2
    """
    assert len(seqs) > 0, "seqs ne peut pas être vide" # Séquences non vides
    targetLen: int = max(len(s) for s in seqs)
    mat: np.ndarray = encodeSequencesInt(seqs, targetLen)

    assigned: np.ndarray = np.zeros(len(seqs), dtype=bool)
    nClusters: int = 0
    for i in range(len(seqs)):
        if assigned[i]:
            continue
        nClusters += 1
        assigned[i] = True
        rest: np.ndarray = np.flatnonzero(~assigned)
        if rest.size == 0:
            continue
        valid: np.ndarray = (mat[i][None, :] >= 0) & (mat[rest] >= 0)
        ident: np.ndarray = ((mat[i][None, :] == mat[rest]) & valid).sum(axis=-1) / np.maximum(valid.sum(axis=-1), 1)
        assigned[rest[ident >= threshold]] = True
    return nClusters, nClusters / len(seqs)

def computeSequenceEntropy(seqs: list[str]) -> np.ndarray:
    """Entropie de Shannon (bits) de la composition de chaque séquence, détecteur de dégénérescence.

    Indispensable à côté de la perplexité: une répétition poly-X est triviale à prédire et obtient
    donc une perplexité basse, meilleure que le naturel, tout en n'étant pas une protéine.

    >>> float(computeSequenceEntropy(["AAAA"])[0])
    0.0
    """
    assert len(seqs) > 0, "seqs ne peut pas être vide" # Séquences non vides
    out: list[float] = []
    for s in seqs:
        counts: np.ndarray = np.array([s.upper().count(aa) for aa in AA_ORDER], dtype=np.float64)
        probs: np.ndarray = counts[counts > 0] / max(1.0, counts.sum())
        out.append(float(-(probs * np.log2(probs)).sum()) if probs.size else 0.0)
    return np.array(out, dtype=np.float32)

def computeEsmPseudoPerplexity(
    seqs: list[str],
    modelName: str = ESM_MODEL_NAME,
    batchSize: int = 16,
    numStrides: int = 8,
) -> np.ndarray:
    """Pseudo-perplexité ESM-2 par marginales masquées, proxy de plausibilité selon un pLM.

    Les positions sont partitionnées en numStrides groupes disjoints, un groupe masqué par passe:
    chaque résidu est donc prédit sans se voir lui-même, pour numStrides passes au lieu de L.
    Sans masquage le modèle recopie l'entrée et la métrique cesse de discriminer (1,48 vs 1,66).

    >>> ppl = computeEsmPseudoPerplexity(["ACDEFGHIKL"], numStrides=4)
    """
    assert len(seqs) > 0, "seqs ne peut pas être vide" # Séquences non vides
    assert numStrides >= 1, "Au moins une passe de masquage requise" # Partition valide
    import torch
    from transformers import AutoTokenizer, AutoModelForMaskedLM

    tokenizer = AutoTokenizer.from_pretrained(modelName)
    model = AutoModelForMaskedLM.from_pretrained(modelName).eval()

    out: list[float] = []
    with torch.no_grad():
        for start in range(0, len(seqs), batchSize):
            chunk: list[str] = seqs[start:start + batchSize]
            enc = tokenizer(chunk, return_tensors="pt", padding=True)
            ids: torch.Tensor = enc["input_ids"]
            attn: torch.Tensor = enc["attention_mask"]

            specialMask: torch.Tensor = torch.zeros_like(ids, dtype=torch.bool)
            for sid in tokenizer.all_special_ids:
                specialMask |= ids == sid
            scorable: torch.Tensor = attn.bool() & ~specialMask

            positions: torch.Tensor = torch.arange(ids.shape[1]).unsqueeze(0)
            sumLp: torch.Tensor = torch.zeros(ids.shape[0], dtype=torch.float32)

            for stride in range(numStrides):
                target: torch.Tensor = scorable & (positions % numStrides == stride)
                if not bool(target.any()):
                    continue
                masked: torch.Tensor = ids.masked_fill(target, tokenizer.mask_token_id)
                logits = model(input_ids=masked, attention_mask=attn).logits
                logProbs = torch.log_softmax(logits, dim=-1)
                tokenLp = logProbs.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
                sumLp += (tokenLp * target).sum(dim=-1)

            meanLp: torch.Tensor = sumLp / scorable.sum(dim=-1).clamp(min=1)
            out.extend(torch.exp(-meanLp).tolist())
    return np.array(out, dtype=np.float32)

def plotSotaMetrics(
    stats: dict[str, dict[str, float]],
    naturalStats: dict[str, float],
    outputPath: str,
) -> None:
    """Trace nouveauté, diversité et pseudo-perplexité côte à côte avec la référence naturelle."""
    methods: list[str] = list(stats.keys())
    assert methods, "Aucune méthode à tracer" # Données présentes
    fig, axes = plt.subplots(1, 4, figsize=(24, 5.5), dpi=140)
    labels: list[str] = [m.replace("_", " ").upper() for m in methods]
    xPos: np.ndarray = np.arange(len(methods))

    panels: list[tuple[str, str, str, str]] = [
        ("nearestIdentityMedian", "Identité au plus proche naturel (%)", "Nouveauté (bas = nouveau)", "#2980b9"),
        ("clusterFraction", "Fraction de clusters (seuil 50 %)", "Diversité (haut = diversifié)", "#27ae60"),
        ("esmPseudoPerplexity", "Pseudo-perplexité ESM-2 masquée", "Plausibilité (bas = plausible)", "#c0392b"),
        ("sequenceEntropy", "Entropie de composition (bits)", "Complexité (bas = dégénéré)", "#8e44ad"),
    ]

    for ax, (key, ylabel, title, color) in zip(axes, panels):
        values: list[float] = [stats[m].get(key, float("nan")) for m in methods]
        if all(np.isnan(v) for v in values):
            ax.text(0.5, 0.5, "Métrique indisponible", ha="center", va="center", fontsize=12, color="#7f8c8d")
            ax.set_title(title, fontweight="bold", fontsize=11)
            continue
        ax.bar(xPos, values, color=color, alpha=0.85, edgecolor="black", width=0.6)
        if (ref := naturalStats.get(key)) is not None and not np.isnan(ref):
            ax.axhline(ref, color="#2c3e50", linestyle="--", lw=2.0, label=f"Naturelles ({ref:.1f})")
            ax.legend(loc="upper right", fontsize=9)
        for x, v in zip(xPos, values):
            if not np.isnan(v):
                ax.text(x, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_xticks(xPos)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.grid(axis="y", linestyle=":", alpha=0.6)

    plt.suptitle("Métriques de validation standard : nouveauté, diversité, plausibilité par pLM", fontsize=13, y=1.02, fontweight="bold")
    plt.tight_layout()
    fig.savefig(outputPath, dpi=140, bbox_inches="tight")
    plt.close(fig)

def evaluateSotaMetrics(
    referenceSeqs: list[str],
    genFastaMap: dict[str, str],
    plotsDir: str,
    maxReference: int = 4000,
    maxQueries: int = 300,
    useEsm: bool = True,
) -> dict[str, dict[str, float]]:
    """Calcule nouveauté, diversité et pseudo-perplexité pour chaque groupe généré, plus la référence.

    >>> stats = evaluateSotaMetrics(["ACDE"], {"gmm_100": "runs/test/generated/gmm_100.fasta"}, "runs/test/plots")
    """
    assert len(referenceSeqs) > 0, "referenceSeqs requises" # Référence non vide
    refPool: list[str] = referenceSeqs[:maxReference]
    stats: dict[str, dict[str, float]] = {}

    # Référence naturelle: nouveauté mesurée en excluant la séquence elle-même du pool
    holdout: list[str] = referenceSeqs[maxReference:maxReference + maxQueries] or refPool[:maxQueries]
    natIdent: np.ndarray = computeNearestIdentity(holdout, refPool)
    _, natClusterFrac = countSequenceClusters(refPool[:maxQueries])
    naturalStats: dict[str, float] = {
        "nearestIdentityMedian": float(np.median(natIdent)),
        "clusterFraction": natClusterFrac,
        "sequenceEntropy": float(np.median(computeSequenceEntropy(refPool[:maxQueries]))),
        "esmPseudoPerplexity": float("nan"),
    }

    esmFailed: bool = not useEsm
    if useEsm:
        try:
            naturalStats["esmPseudoPerplexity"] = float(np.median(computeEsmPseudoPerplexity(refPool[:maxQueries])))
        except Exception as exc:
            print(f"  [!] Pseudo-perplexité ESM-2 indisponible ({type(exc).__name__}): étape ignorée.")
            esmFailed = True

    for name, path in genFastaMap.items():
        if not os.path.isfile(path) or not (gSeqs := loadFasta(path)):
            continue
        queries: list[str] = gSeqs[:maxQueries]
        ident: np.ndarray = computeNearestIdentity(queries, refPool)
        _, clusterFrac = countSequenceClusters(queries)

        entry: dict[str, float] = {
            "nearestIdentityMedian": float(np.median(ident)),
            "nearestIdentityMax": float(np.max(ident)),
            "percentAboveNinety": float(np.mean(ident >= 90.0)) * 100.0, # Mémorisation quasi exacte
            "clusterFraction": clusterFrac,
            "uniqueFraction": len(set(queries)) / len(queries),
            "sequenceEntropy": float(np.median(computeSequenceEntropy(queries))),
            "esmPseudoPerplexity": float("nan"),
        }
        if not esmFailed:
            try:
                entry["esmPseudoPerplexity"] = float(np.median(computeEsmPseudoPerplexity(queries)))
            except Exception:
                esmFailed = True
        stats[name] = entry

    plotSotaMetrics(stats, naturalStats, os.path.join(plotsDir, "sota_validation_metrics.png"))
    stats["natural"] = naturalStats
    return stats
