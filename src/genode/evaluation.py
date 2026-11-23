"""Suite d'évaluation post-entraînement, génération de novo et analyses comparatives."""
import json
import os
import shutil
import subprocess
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from genode.config import AA_ORDER, AA_PROPERTIES, PROPERTY_NAMES, W
from genode.eda import loadFasta
from genode.metrics import evaluateSotaMetrics
from genode.solver import rescaleTrajectory, solveSequencePl

# Palette graphique harmonisée
COLOR_NATURAL: str = "#2c3e50"
COLORS_FORWARD: list[str] = ["#1a5276", "#2980b9", "#1abc9c", "#48c9b0"]
COLORS_GMM: list[str] = ["#78281f", "#c0392b", "#e67e22", "#f39c12"]
PERCENTAGES: list[int] = [100, 75, 50, 25]

def encodeSequencesOneHot(seqs: list[str], targetLen: int = 100) -> np.ndarray:
    """Encode une liste de séquences en tenseur one-hot aplati (N, targetLen * 20).

    >>> mat = encodeSequencesOneHot(["ACD"], targetLen=5)
    >>> mat.shape == (1, 100)
    True
    """
    assert len(seqs) > 0, "seqs ne peut pas être vide" # Séquences non vides
    nSeqs: int = len(seqs)
    numAas: int = len(AA_ORDER) # 20
    aaMap: dict[str, int] = {aa: idx for idx, aa in enumerate(AA_ORDER)}
    mat: np.ndarray = np.zeros((nSeqs, targetLen * numAas), dtype=np.float32)

    for i, s in enumerate(seqs):
        effLen: int = min(len(s), targetLen)
        for j in range(effLen):
            if (c := s[j].upper()) in aaMap:
                mat[i, j * numAas + aaMap[c]] = 1.0
    return mat

def plotPartialContextPredVsTrue(
    model: nn.Module,
    loader: DataLoader,
    datasetName: str,
    outputFilePath: str,
    device: torch.device,
    contextPercent: int = 100,
    propNames: list[str] | None = None,
    maxPoints: int = 4000,
) -> None:
    """Trace le graphique Pred vs True avec distinction visuelle des zones observées et extrapolées.

    >>> # Génère runs/{run}/plots/pred_vs_true_{DS}_{pct}.png
    """
    assert contextPercent in PERCENTAGES, f"contextPercent invalide: {contextPercent}" # Pourcentage valide
    model.eval()
    props: list[str] = propNames or PROPERTY_NAMES
    numProps: int = len(props)
    fraction: float = contextPercent / 100.0

    obsTrue: list[list[float]] = [[] for _ in range(numProps)]
    obsPred: list[list[float]] = [[] for _ in range(numProps)]
    unobsTrue: list[list[float]] = [[] for _ in range(numProps)]
    unobsPred: list[list[float]] = [[] for _ in range(numProps)]

    with torch.no_grad():
        for batch in loader:
            onehot: torch.Tensor = batch["onehot"].to(device) # type: ignore
            mask: torch.Tensor = batch["mask"].to(device) # type: ignore
            targetY: torch.Tensor = batch["y"].to(device) # type: ignore
            seqs: list[str] = batch["seq"] # type: ignore
            bSize: int = onehot.shape[0]

            # Masquage partiel de la séquence d'entrée
            xPartial: torch.Tensor = onehot.clone()
            obsMask: torch.Tensor = torch.zeros_like(mask)
            lObsList: list[int] = []

            for b in range(bSize):
                sLen: int = len(seqs[b])
                lObs: int = max(1, int(sLen * fraction))
                lObsList.append(lObs)
                obsMask[b, :lObs] = True
                xPartial[b, lObs:] = 0.0

            predY, _ = model(xPartial, mask=obsMask, y0=targetY[:, 0, :])
            predReal: torch.Tensor = rescaleTrajectory(predY, mask=mask, propNames=props).cpu()
            targetReal: torch.Tensor = rescaleTrajectory(targetY, mask=mask, propNames=props).cpu()
            maskCpu: torch.Tensor = mask.cpu()

            for b in range(bSize):
                sLen = len(seqs[b])
                lObs = lObsList[b]
                validWindows: int = int(maskCpu[b].sum().item())
                obsCutoff: int = max(0, lObs - W + 1)

                for pIdx in range(numProps):
                    tVec: np.ndarray = targetReal[b, :validWindows, pIdx].numpy()
                    pVec: np.ndarray = predReal[b, :validWindows, pIdx].numpy()

                    # Zone observée
                    if obsCutoff > 0:
                        obsTrue[pIdx].extend(tVec[:obsCutoff].tolist())
                        obsPred[pIdx].extend(pVec[:obsCutoff].tolist())
                    # Zone non observée (extrapolée)
                    if obsCutoff < validWindows:
                        unobsTrue[pIdx].extend(tVec[obsCutoff:].tolist())
                        unobsPred[pIdx].extend(pVec[obsCutoff:].tolist())

            # Arrêt précoce dès que le quota de points représentatifs est atteint
            if len(obsTrue[0]) >= maxPoints and (contextPercent == 100 or len(unobsTrue[0]) >= maxPoints):
                break

    fig, axes = plt.subplots(2, 4, figsize=(19, 9.5), dpi=130)
    obsCorrs: list[float] = []
    unobsCorrs: list[float] = []

    for pIdx, prop in enumerate(props):
        ax = axes[pIdx // 4, pIdx % 4]
        otArr: np.ndarray = np.array(obsTrue[pIdx], dtype=np.float32)
        opArr: np.ndarray = np.array(obsPred[pIdx], dtype=np.float32)
        utArr: np.ndarray = np.array(unobsTrue[pIdx], dtype=np.float32)
        upArr: np.ndarray = np.array(unobsPred[pIdx], dtype=np.float32)

        # Calcul corrélations et MSE observées
        rObs: float = float(np.corrcoef(otArr, opArr)[0, 1]) if len(otArr) > 1 and float(np.std(otArr)) > 1e-6 and float(np.std(opArr)) > 1e-6 else 0.0
        mseObs: float = float(np.mean((opArr - otArr) ** 2)) if len(otArr) > 0 else 0.0
        obsCorrs.append(rObs)

        # Calcul corrélations et MSE extrapolées
        rUnobs: float = float(np.corrcoef(utArr, upArr)[0, 1]) if len(utArr) > 1 and float(np.std(utArr)) > 1e-6 and float(np.std(upArr)) > 1e-6 else 0.0
        mseUnobs: float = float(np.mean((upArr - utArr) ** 2)) if len(utArr) > 0 else 0.0
        unobsCorrs.append(rUnobs)

        # Sous-échantillonnage pour la fluidité graphique
        if len(otArr) > maxPoints:
            idxS: np.ndarray = np.random.choice(len(otArr), size=maxPoints, replace=False)
            otArr, opArr = otArr[idxS], opArr[idxS]
        if len(utArr) > maxPoints:
            idxU: np.ndarray = np.random.choice(len(utArr), size=maxPoints, replace=False)
            utArr, upArr = utArr[idxU], upArr[idxU]

        # Tracé zone observée
        if len(otArr) > 0:
            ax.scatter(otArr, opArr, s=9, alpha=0.40, color="#1f77b4", label=f"Observé (r={rObs:.2f}, MSE={mseObs:.2f})")
        # Tracé zone non observée
        if len(utArr) > 0 and contextPercent < 100:
            ax.scatter(utArr, upArr, s=11, alpha=0.45, color="#e67e22", label=f"Extrapolé (r={rUnobs:.2f}, MSE={mseUnobs:.2f})")

        allValsT = np.concatenate([otArr, utArr]) if len(utArr) > 0 else otArr
        allValsP = np.concatenate([opArr, upArr]) if len(upArr) > 0 else opArr
        if len(allValsT) > 0:
            minV: float = float(min(allValsT.min(), allValsP.min()))
            maxV: float = float(max(allValsT.max(), allValsP.max()))
            ax.plot([minV, maxV], [minV, maxV], "r--", lw=1.3, label="y = x")

        ax.set_title(f"{prop.capitalize()} ({contextPercent}% Contexte)", fontweight="bold", fontsize=11)
        ax.set_xlabel("Vrai (True)")
        ax.set_ylabel("Prédit (Pred)")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper left", fontsize=7.5)

    # 8e panel : Synthèse comparative des corrélations de Pearson
    axSummary = axes[1, 3]
    yPos: np.ndarray = np.arange(numProps)
    barHeight: float = 0.35 if contextPercent < 100 else 0.55

    axSummary.barh(yPos - (barHeight / 2 if contextPercent < 100 else 0), obsCorrs, height=barHeight, color="#1f77b4", alpha=0.85, label="Observé")
    if contextPercent < 100:
        axSummary.barh(yPos + barHeight / 2, unobsCorrs, height=barHeight, color="#e67e22", alpha=0.85, label="Extrapolé")

    axSummary.set_yticks(yPos)
    axSummary.set_yticklabels([p.capitalize() for p in props])
    axSummary.set_title(f"Corrélations (r) - Contexte {contextPercent}%", fontweight="bold", fontsize=11)
    axSummary.set_xlabel("Pearson r")
    axSummary.set_xlim(-0.25, 1.05)
    axSummary.grid(True, linestyle=":", alpha=0.5)
    axSummary.legend(loc="lower right", fontsize=8)

    plt.suptitle(f"Pred vs True ({datasetName}) | Contexte: {contextPercent}% ({100 - contextPercent}% extrapolés en roue libre)", fontsize=13, y=0.995, fontweight="bold")
    plt.tight_layout()
    fig.savefig(outputFilePath, dpi=130, bbox_inches="tight")
    plt.close(fig)

def generateFastaSequences(
    model: nn.Module,
    loader: DataLoader,
    outputDir: str,
    device: torch.device,
    numSequences: int = 500,
    timeLimit: float = 2.0,
    windowSize: int = W,
) -> dict[str, str]:
    """Génère les 8 fichiers FASTA (forward_X et gmm_X pour 100, 75, 50, 25%) dans runs/{run}/generated/.

    >>> # Génère runs/{run}/generated/forward_*.fasta et gmm_*.fasta
    """
    os.makedirs(outputDir, exist_ok=True)
    model.eval()
    fastaPaths: dict[str, str] = {}

    # Extraction des séquences de référence pour les longueurs
    refLengths: list[int] = []
    batches: list[dict[str, torch.Tensor | list[str]]] = []
    for b in loader:
        batches.append(b)
        refLengths.extend([len(s) for s in b["seq"]]) # type: ignore
        if len(refLengths) >= numSequences * 2:
            break
    avgLen: int = int(np.median(refLengths)) if refLengths else 90

    for pct in PERCENTAGES:
        fraction: float = pct / 100.0

        # --- 1. Mode Forward (Reconstruction conditionnée par contexte partiel) ---
        forwardFile: str = os.path.join(outputDir, f"forward_{pct}.fasta")
        fastaPaths[f"forward_{pct}"] = forwardFile
        generatedCount: int = 0
        seedsY0: list[np.ndarray] = []
        seedsC0: list[np.ndarray] = []

        with open(forwardFile, "w", encoding="utf-8") as fFwd, torch.no_grad():
            for batch in batches:
                if generatedCount >= numSequences:
                    break
                onehot: torch.Tensor = batch["onehot"].to(device) # type: ignore
                mask: torch.Tensor = batch["mask"].to(device) # type: ignore
                targetY: torch.Tensor = batch["y"].to(device) # type: ignore
                seqs: list[str] = batch["seq"] # type: ignore
                bSize: int = onehot.shape[0]

                xPartial: torch.Tensor = onehot.clone()
                obsMask: torch.Tensor = torch.zeros_like(mask)
                for b in range(bSize):
                    lObs: int = max(1, int(len(seqs[b]) * fraction))
                    obsMask[b, :lObs] = True
                    xPartial[b, lObs:] = 0.0

                h, seqStates = model.encoder(xPartial, mask=obsMask, returnStates=True)
                cTarget: torch.Tensor = model.buildDynamicContext(seqStates, mask=obsMask)
                c0: torch.Tensor = cTarget[:, 0, :]
                y0: torch.Tensor = targetY[:, 0, :]

                # Sauvegarde des germes pour le GMM
                seedsY0.append(y0.cpu().numpy())
                seedsC0.append(c0.cpu().numpy())

                # Intégration autonome depuis le germe extrait
                predY, _ = model.ode(c0, y0)
                needed: int = min(bSize, numSequences - generatedCount)
                onehotSolved: torch.Tensor = solveSequencePl(
                    predY[:needed], mask=mask[:needed], isNormalized=True, coupled=True, windowSize=windowSize, timeLimit=timeLimit
                )

                for i in range(needed):
                    generatedCount += 1
                    targetL: int = len(seqs[i])
                    predIdx: np.ndarray = onehotSolved[i, :targetL].argmax(dim=-1).cpu().numpy()
                    predSeq: str = "".join(AA_ORDER[k] for k in predIdx)
                    fFwd.write(f">forward_{pct}_{generatedCount}\n{predSeq}\n")

        # --- 2. Mode GMM (Génération de novo par échantillonage sur le mélange gaussien) ---
        gmmFile: str = os.path.join(outputDir, f"gmm_{pct}.fasta")
        fastaPaths[f"gmm_{pct}"] = gmmFile

        allY0: np.ndarray = np.vstack(seedsY0)
        allC0: np.ndarray = np.vstack(seedsC0)
        allZ0: np.ndarray = np.concatenate([allY0, allC0], axis=-1)

        nComponents: int = min(8, len(allZ0))
        gmm: GaussianMixture = GaussianMixture(n_components=nComponents, covariance_type="diag", random_state=42)
        gmm.fit(allZ0)
        sampledZ, _ = gmm.sample(numSequences)

        y0Gmm: torch.Tensor = torch.tensor(sampledZ[:, :6], dtype=torch.float32, device=device)
        c0Gmm: torch.Tensor = torch.tensor(sampledZ[:, 6:], dtype=torch.float32, device=device)

        with open(gmmFile, "w", encoding="utf-8") as fGmm, torch.no_grad():
            batchChunk: int = 32
            gmmCount: int = 0
            for startIdx in range(0, numSequences, batchChunk):
                endIdx: int = min(numSequences, startIdx + batchChunk)
                predYGmm, _ = model.ode(c0Gmm[startIdx:endIdx], y0Gmm[startIdx:endIdx])
                chunkSize: int = endIdx - startIdx
                chunkMask: torch.Tensor = torch.ones((chunkSize, 150), dtype=torch.bool, device=device)

                onehotGmm: torch.Tensor = solveSequencePl(
                    predYGmm, mask=chunkMask, isNormalized=True, coupled=True, windowSize=windowSize, timeLimit=timeLimit
                )

                for i in range(chunkSize):
                    gmmCount += 1
                    # Longueur tirée de la distribution de référence
                    targetL: int = int(np.random.choice(refLengths)) if refLengths else avgLen
                    predIdx = onehotGmm[i, :targetL].argmax(dim=-1).cpu().numpy()
                    predSeq = "".join(AA_ORDER[k] for k in predIdx)
                    fGmm.write(f">gmm_{pct}_{gmmCount}\n{predSeq}\n")

    return fastaPaths

def plotPcaSequenceComparison(
    naturalSeqs: list[str],
    genFastaMap: dict[str, str],
    outputPath: str,
    targetLen: int = 100,
) -> None:
    """Superpose les séquences naturelles et générées dans l'espace PCA 2D avec contours de dispersion."""
    assert len(naturalSeqs) > 0, "naturalSeqs requises" # Séquences naturelles
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.5), dpi=140)

    # 1. Encodage et calcul de la PCA sur les séquences naturelles
    xNat: np.ndarray = encodeSequencesOneHot(naturalSeqs[:2000], targetLen=targetLen)
    pca: PCA = PCA(n_components=2, random_state=42)
    pca.fit(xNat)
    natPca: np.ndarray = pca.transform(xNat)
    varExp = pca.explained_variance_ratio_ * 100.0

    # Dictionnaires pour stocker les projections
    fwdCoords: dict[int, np.ndarray] = {}
    gmmCoords: dict[int, np.ndarray] = {}

    for idx, pct in enumerate(PERCENTAGES):
        fwdKey: str = f"forward_{pct}"
        if fwdKey in genFastaMap and os.path.isfile(genFastaMap[fwdKey]):
            seqsFwd = loadFasta(genFastaMap[fwdKey])
            if seqsFwd:
                fwdCoords[pct] = pca.transform(encodeSequencesOneHot(seqsFwd, targetLen=targetLen))

        gmmKey: str = f"gmm_{pct}"
        if gmmKey in genFastaMap and os.path.isfile(genFastaMap[gmmKey]):
            seqsGmm = loadFasta(genFastaMap[gmmKey])
            if seqsGmm:
                gmmCoords[pct] = pca.transform(encodeSequencesOneHot(seqsGmm, targetLen=targetLen))

    # Panel 1: Séquences Forward vs Naturelles
    ax1 = axes[0]
    ax1.scatter(natPca[:, 0], natPca[:, 1], color=COLOR_NATURAL, alpha=0.15, s=12, label=f"Naturelles (N={len(natPca)})")
    for idx, pct in enumerate(PERCENTAGES):
        if pct in fwdCoords:
            c = fwdCoords[pct]
            ax1.scatter(c[:, 0], c[:, 1], color=COLORS_FORWARD[idx], alpha=0.55, s=18, label=f"Forward {pct}% (N={len(c)})")
    ax1.set_title("Reconstruction Forward vs Naturelles", fontweight="bold", fontsize=12)
    ax1.set_xlabel(f"PC1 ({varExp[0]:.1f}%)")
    ax1.set_ylabel(f"PC2 ({varExp[1]:.1f}%)")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=8.5)

    # Panel 2: Séquences GMM (De Novo) vs Naturelles
    ax2 = axes[1]
    ax2.scatter(natPca[:, 0], natPca[:, 1], color=COLOR_NATURAL, alpha=0.15, s=12, label=f"Naturelles (N={len(natPca)})")
    for idx, pct in enumerate(PERCENTAGES):
        if pct in gmmCoords:
            c = gmmCoords[pct]
            ax2.scatter(c[:, 0], c[:, 1], color=COLORS_GMM[idx], alpha=0.55, s=18, label=f"GMM {pct}% (N={len(c)})")
    ax2.set_title("Génération De Novo (GMM) vs Naturelles", fontweight="bold", fontsize=12)
    ax2.set_xlabel(f"PC1 ({varExp[0]:.1f}%)")
    ax2.set_ylabel(f"PC2 ({varExp[1]:.1f}%)")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=8.5)

    # Panel 3: Synthèse des centroïdes et ellipses de dispersion 1-sigma
    ax3 = axes[2]
    ax3.scatter(natPca[:, 0], natPca[:, 1], color=COLOR_NATURAL, alpha=0.10, s=8)
    # Barycentre naturel
    natMean = np.mean(natPca, axis=0)
    ax3.scatter(natMean[0], natMean[1], color=COLOR_NATURAL, s=140, marker="X", edgecolor="black", lw=1.5, label="Barycentre Naturel", zorder=10)

    for idx, pct in enumerate(PERCENTAGES):
        if pct in fwdCoords:
            pts = fwdCoords[pct]
            m = np.mean(pts, axis=0)
            std = np.std(pts, axis=0)
            ax3.scatter(m[0], m[1], color=COLORS_FORWARD[idx], s=90, marker="o", edgecolor="black", label=f"Fwd {pct}%", zorder=9)
            # Ellipse 1-sigma
            theta = np.linspace(0, 2 * np.pi, 100)
            ax3.plot(m[0] + std[0] * np.cos(theta), m[1] + std[1] * np.sin(theta), color=COLORS_FORWARD[idx], lw=1.5, linestyle="--")

        if pct in gmmCoords:
            pts = gmmCoords[pct]
            m = np.mean(pts, axis=0)
            std = np.std(pts, axis=0)
            ax3.scatter(m[0], m[1], color=COLORS_GMM[idx], s=90, marker="^", edgecolor="black", label=f"GMM {pct}%", zorder=9)
            theta = np.linspace(0, 2 * np.pi, 100)
            ax3.plot(m[0] + std[0] * np.cos(theta), m[1] + std[1] * np.sin(theta), color=COLORS_GMM[idx], lw=1.5, linestyle="-.")

    ax3.set_title("Barycentres et Enveloppes de Dispersion (1-\\sigma)", fontweight="bold", fontsize=12)
    ax3.set_xlabel(f"PC1 ({varExp[0]:.1f}%)")
    ax3.set_ylabel(f"PC2 ({varExp[1]:.1f}%)")
    ax3.grid(True, linestyle=":", alpha=0.5)
    ax3.legend(loc="upper right", fontsize=8, ncol=2)

    plt.suptitle("Projection en Espace PCA des Séquences Naturelles et Générées", fontsize=14, y=1.01, fontweight="bold")
    plt.tight_layout()
    fig.savefig(outputPath, dpi=140, bbox_inches="tight")
    plt.close(fig)

def plotPropertyAndSequenceDistributions(
    naturalSeqs: list[str],
    genFastaMap: dict[str, str],
    plotsDir: str,
) -> None:
    """Analyse comparative des propriétés physico-chimiques (KS test), de l'autocorrélation temporelle et des profils AA."""
    props: list[str] = PROPERTY_NAMES
    allGenGroups: dict[str, list[str]] = {k: loadFasta(p) for k, p in genFastaMap.items() if os.path.isfile(p)}

    # --- 1. Distribution des 6 propriétés physico-chimiques et test de Kolmogorov-Smirnov ---
    def computeSeqPropMeans(sList: list[str], pName: str) -> np.ndarray:
        return np.array([np.mean([AA_PROPERTIES.get(c, {}).get(pName, 0.0) for c in s]) for s in sList if len(s) > 0])

    figProp, axesProp = plt.subplots(2, 3, figsize=(18, 10), dpi=130)
    for pIdx, prop in enumerate(props):
        ax = axesProp[pIdx // 3, pIdx % 3]
        natProp = computeSeqPropMeans(naturalSeqs[:1500], prop)

        groupData: list[np.ndarray] = [natProp]
        groupLabels: list[str] = ["Naturelles"]
        ksStats: list[str] = ["Réf"]

        for grpName, grpSeqs in allGenGroups.items():
            if grpSeqs:
                gProp = computeSeqPropMeans(grpSeqs, prop)
                groupData.append(gProp)
                groupLabels.append(grpName.replace("_", " ").capitalize())
                resKs = ks_2samp(natProp, gProp)
                ksStats.append(f"D={resKs.statistic:.2f}\np={resKs.pvalue:.1e}")

        # Boîtes à moustaches avec statistiques KS
        bplot = ax.boxplot(groupData, tick_labels=groupLabels, patch_artist=True, showfliers=False)
        colors = [COLOR_NATURAL] + COLORS_FORWARD + COLORS_GMM
        for patch, c in zip(bplot["boxes"], colors[:len(groupData)]):
            patch.set_facecolor(c)
            patch.set_alpha(0.7)

        # Affichage du test KS en haut de chaque colonne
        for idxPos, ksTxt in enumerate(ksStats):
            yMax: float = float(np.max(groupData[idxPos])) if len(groupData[idxPos]) > 0 else 0.0
            ax.text(idxPos + 1, yMax, ksTxt, ha="center", va="bottom", fontsize=6.5, color="#2c3e50")

        ax.set_title(f"{prop.capitalize()} - Test KS vs Naturelles", fontweight="bold", fontsize=11)
        ax.set_xticklabels(groupLabels, rotation=35, ha="right", fontsize=8)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    plt.suptitle("Distributions des Propriétés Physico-Chimiques et Tests de Kolmogorov-Smirnov", fontsize=13, y=1.01, fontweight="bold")
    plt.tight_layout()
    figProp.savefig(os.path.join(plotsDir, "property_distributions_comparison.png"), dpi=130, bbox_inches="tight")
    plt.close(figProp)

    # --- 2. Autocorrélation temporelle des propriétés le long de la séquence ---
    figAuto, axesAuto = plt.subplots(2, 3, figsize=(18, 9), dpi=130)
    maxLag: int = 15

    def computeMeanAutocorr(sList: list[str], pName: str) -> np.ndarray:
        corrLags: list[list[float]] = [[] for _ in range(maxLag)]
        for s in sList[:300]:
            vals = np.array([AA_PROPERTIES.get(c, {}).get(pName, 0.0) for c in s], dtype=np.float32)
            if len(vals) > maxLag + 2 and (stdV := float(np.std(vals))) > 1e-6:
                centered = vals - float(np.mean(vals))
                for lag in range(1, maxLag + 1):
                    r = np.mean(centered[:-lag] * centered[lag:]) / (stdV ** 2)
                    corrLags[lag - 1].append(float(r))
        return np.array([np.mean(cl) if cl else 0.0 for cl in corrLags])

    for pIdx, prop in enumerate(props):
        ax = axesAuto[pIdx // 3, pIdx % 3]
        lags = np.arange(1, maxLag + 1)
        natAc = computeMeanAutocorr(naturalSeqs, prop)
        ax.plot(lags, natAc, color=COLOR_NATURAL, lw=2.5, label="Naturelles")

        for idx, pct in enumerate(PERCENTAGES):
            fKey = f"forward_{pct}"
            if fKey in allGenGroups:
                ax.plot(lags, computeMeanAutocorr(allGenGroups[fKey], prop), color=COLORS_FORWARD[idx], lw=1.5, linestyle="--", label=f"Fwd {pct}%")
            gKey = f"gmm_{pct}"
            if gKey in allGenGroups:
                ax.plot(lags, computeMeanAutocorr(allGenGroups[gKey], prop), color=COLORS_GMM[idx], lw=1.5, linestyle="-.", label=f"GMM {pct}%")

        ax.set_title(f"Autocorrélation: {prop.capitalize()}", fontweight="bold", fontsize=11)
        ax.set_xlabel("Lag (distance entre résidus)")
        ax.set_ylabel("Autocorrélation R(lag)")
        ax.grid(True, linestyle=":", alpha=0.5)
        if pIdx == 0:
            ax.legend(loc="upper right", fontsize=7.5)

    plt.suptitle("Autocorrélation Temporelle des Propriétés le Long de la Chaîne", fontsize=13, y=1.01, fontweight="bold")
    plt.tight_layout()
    figAuto.savefig(os.path.join(plotsDir, "temporal_autocorrelation_comparison.png"), dpi=130, bbox_inches="tight")
    plt.close(figAuto)

    # --- 3. Profils de fréquences relatives des acides aminés par position ---
    figAa, axesAa = plt.subplots(3, 1, figsize=(16, 11), dpi=130)
    targetL: int = 90

    def computeAaFreqMatrix(sList: list[str]) -> np.ndarray:
        fMat = np.zeros((len(AA_ORDER), targetL), dtype=np.float32)
        for s in sList:
            for j in range(min(len(s), targetL)):
                if (c := s[j].upper()) in AA_ORDER:
                    fMat[AA_ORDER.index(c), j] += 1.0
        return fMat / np.maximum(fMat.sum(axis=0, keepdims=True), 1.0)

    natMat = computeAaFreqMatrix(naturalSeqs[:2000])
    gmmMat = computeAaFreqMatrix(allGenGroups.get("gmm_100", naturalSeqs[:500]))

    im0 = axesAa[0].imshow(natMat, aspect="auto", cmap="viridis", interpolation="nearest")
    axesAa[0].set_title("Fréquences relatives des Acides Aminés par Position (Séquences Naturelles)", fontweight="bold", fontsize=11)
    axesAa[0].set_yticks(np.arange(len(AA_ORDER)))
    axesAa[0].set_yticklabels(AA_ORDER, fontsize=8)
    axesAa[0].set_ylabel("Acide Aminé")
    plt.colorbar(im0, ax=axesAa[0], pad=0.01)

    im1 = axesAa[1].imshow(gmmMat, aspect="auto", cmap="viridis", interpolation="nearest")
    axesAa[1].set_title("Fréquences relatives des Acides Aminés par Position (Générées GMM 100%)", fontweight="bold", fontsize=11)
    axesAa[1].set_yticks(np.arange(len(AA_ORDER)))
    axesAa[1].set_yticklabels(AA_ORDER, fontsize=8)
    axesAa[1].set_ylabel("Acide Aminé")
    plt.colorbar(im1, ax=axesAa[1], pad=0.01)

    # Divergence de Jensen-Shannon position par position
    def jensenShannon(p: np.ndarray, q: np.ndarray) -> np.ndarray:
        m = 0.5 * (p + q) + 1e-12
        pSafe = p + 1e-12
        qSafe = q + 1e-12
        klP = np.sum(pSafe * np.log(pSafe / m), axis=0)
        klQ = np.sum(qSafe * np.log(qSafe / m), axis=0)
        return np.sqrt(0.5 * (klP + klQ))

    jsDiv = jensenShannon(natMat, gmmMat)
    axesAa[2].plot(np.arange(targetL), jsDiv, color="#c0392b", lw=2.0)
    axesAa[2].set_title(f"Divergence de Jensen-Shannon par Position (Moyenne = {float(np.mean(jsDiv)):.3f})", fontweight="bold", fontsize=11)
    axesAa[2].set_xlabel("Position le long du résidu (1 à 90)")
    axesAa[2].set_ylabel("Divergence JS")
    axesAa[2].grid(True, linestyle=":", alpha=0.5)

    plt.suptitle("Analyse des Profils de Conservation des Acides Aminés", fontsize=13, y=1.01, fontweight="bold")
    plt.tight_layout()
    figAa.savefig(os.path.join(plotsDir, "amino_acid_frequencies_comparison.png"), dpi=130, bbox_inches="tight")
    plt.close(figAa)

def getMethodColor(name: str) -> str:
    """Attribue une couleur harmonisée selon le type de méthode et le pourcentage de contexte."""
    for idx, pct in enumerate(PERCENTAGES):
        if f"forward_{pct}" in name:
            return COLORS_FORWARD[idx]
        if f"gmm_{pct}" in name:
            return COLORS_GMM[idx]
    return "#34495e"

def evaluateLogisticDiscrimination(
    naturalSeqs: list[str],
    genFastaMap: dict[str, str],
    outputPlotPath: str,
    targetLen: int = 100,
) -> dict[str, dict[str, float]]:
    """Entraîne un classifieur logistique équilibré pour mesurer l'indiscernabilité (Accuracy et ROC-AUC)."""
    assert len(naturalSeqs) > 0, "naturalSeqs requises" # Séquences naturelles
    scores: dict[str, dict[str, float]] = {}

    for name, path in genFastaMap.items():
        if not os.path.isfile(path):
            continue
        gSeqs = loadFasta(path)
        if not gSeqs:
            continue

        nSample: int = min(len(gSeqs), len(naturalSeqs), 500)
        xGen = encodeSequencesOneHot(gSeqs[:nSample], targetLen=targetLen)
        xNat = encodeSequencesOneHot(naturalSeqs[:nSample], targetLen=targetLen)

        X = np.vstack([xNat, xGen])
        y = np.array([0] * nSample + [1] * nSample, dtype=np.int32)

        skf = StratifiedKFold(n_splits=min(5, max(2, nSample)), shuffle=True, random_state=42)
        accList: list[float] = []
        aucList: list[float] = []

        for trIdx, teIdx in skf.split(X, y):
            clf = LogisticRegression(max_iter=400, solver="lbfgs", C=1.0, random_state=42)
            clf.fit(X[trIdx], y[trIdx])
            preds = clf.predict(X[teIdx])
            probs = clf.predict_proba(X[teIdx])[:, 1]
            accList.append(accuracy_score(y[teIdx], preds) * 100.0)
            aucList.append(roc_auc_score(y[teIdx], probs))

        scores[name] = {
            "accuracy": float(np.mean(accList)),
            "accuracyStd": float(np.std(accList)),
            "auc": float(np.mean(aucList)),
        }

    # Tracé du graphique à barres ordonné
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=140)
    methods = [f"forward_{p}" for p in PERCENTAGES if f"forward_{p}" in scores] + [f"gmm_{p}" for p in PERCENTAGES if f"gmm_{p}" in scores]
    accs = [scores[m]["accuracy"] for m in methods]
    errs = [scores[m]["accuracyStd"] for m in methods]
    colors = [getMethodColor(m) for m in methods]

    bars = ax.bar(methods, accs, yerr=errs, capsize=5, color=colors, alpha=0.85, edgecolor="black", width=0.55)
    ax.axhline(50.0, color="#c0392b", linestyle="--", lw=2.0, label="Idéal (50% = Indiscernable du Vrai)")

    for bar, acc, m in zip(bars, accs, methods):
        aucVal = scores[m]["auc"]
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.0, f"{acc:.1f}%\nAUC={aucVal:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_ylabel("Précision de Discrimination (%)", fontsize=11)
    ax.set_ylim(35.0, 105.0)
    ax.set_title("Discrimination Vrai vs Généré par Régression Logistique Linéaire\n(Plus l'accuracy est proche de 50%, plus la génération est réaliste)", fontweight="bold", fontsize=12)
    ax.set_xticklabels([m.replace("_", " ").upper() for m in methods], rotation=30, ha="right", fontsize=9.5)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=10)

    plt.tight_layout()
    fig.savefig(outputPlotPath, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return scores

def writeFasta(seqs: list[str], outPath: str, prefix: str = "ref") -> str:
    """Sérialise une liste de séquences en FASTA, pour isoler une base de référence sans fuite de test.

    >>> path = writeFasta(["ACDE"], "runs/test/ref.fasta")
    """
    assert len(seqs) > 0, "seqs ne peut pas être vide" # Séquences non vides
    with open(outPath, "w", encoding="utf-8") as handle:
        for idx, s in enumerate(seqs):
            handle.write(f">{prefix}_{idx}\n{s}\n")
    return outPath

def evaluateBlastHomology(
    referenceSeqs: list[str],
    genFastaMap: dict[str, str],
    plotsDir: str,
) -> dict[str, dict[str, float]]:
    """Aligne le généré contre une base bâtie sur les seules séquences de référence (train).

    La base exclut les séquences de test servant de germes: sans cela, une reconstruction
    s'auto-apparie à son original et la significativité mesurée est circulaire.
    """
    assert len(referenceSeqs) > 0, "referenceSeqs requises pour bâtir la base" # Base non vide
    if shutil.which("blastp") is None or shutil.which("makeblastdb") is None:
        print("  [!] BLAST+ absent du PATH: étape d'homologie ignorée (installer ncbi-blast+).")
        return {}
    blastDbDir: str = os.path.join(plotsDir, "blastdb")
    os.makedirs(blastDbDir, exist_ok=True)
    dbPrefix: str = os.path.join(blastDbDir, "reference_db")
    refFasta: str = writeFasta(referenceSeqs, os.path.join(blastDbDir, "reference.fasta"), prefix="train")

    # 1. Construction de la base BLAST restreinte à la partition de référence
    if not os.path.isfile(f"{dbPrefix}.phr"):
        cmdDb = ["makeblastdb", "-in", refFasta, "-dbtype", "prot", "-out", dbPrefix]
        subprocess.run(cmdDb, capture_output=True, check=True)

    evalueResults: dict[str, list[float]] = {}
    blastStats: dict[str, dict[str, float]] = {}

    for name, path in genFastaMap.items():
        if not os.path.isfile(path):
            continue

        numThreads: str = str(os.cpu_count() or 4)
        cmdBlast = [
            "blastp", "-query", path, "-db", dbPrefix,
            "-outfmt", "6 qseqid sseqid evalue bitscore pident length",
            "-max_target_seqs", "1",
            "-max_hsps", "1", # Une ligne par requête: sans quoi les HSP multiples biaisent les moyennes
            "-num_threads", numThreads,
        ]
        res = subprocess.run(cmdBlast, capture_output=True, text=True)
        evalues: list[float] = []
        pidents: list[float] = []

        for line in res.stdout.strip().split("\n"):
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) >= 5:
                try:
                    evalues.append(float(parts[2]))
                    pidents.append(float(parts[4])) # Identité au plus proche voisin naturel
                except ValueError:
                    continue

        evalueResults[name] = evalues
        logEvals = [-np.log10(max(ev, 1e-180)) for ev in evalues] if evalues else [0.0]
        sigHits: float = float(np.mean([ev < 1e-3 for ev in evalues])) * 100.0 if evalues else 0.0

        blastStats[name] = {
            "medianEvalue": float(np.median(evalues)) if evalues else 1.0,
            "meanMinusLog10": float(np.mean(logEvals)),
            "percentSignificant": sigHits,
            "medianNearestIdentity": float(np.median(pidents)) if pidents else 0.0,
            "maxNearestIdentity": float(np.max(pidents)) if pidents else 0.0,
            "percentQueriesWithHit": float(len(evalues)) / max(1, len(loadFasta(path))) * 100.0,
        }

    # Tracé des distributions des e-values (-log10)
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=140)
    methods = [f"forward_{p}" for p in PERCENTAGES if f"forward_{p}" in evalueResults] + [f"gmm_{p}" for p in PERCENTAGES if f"gmm_{p}" in evalueResults]
    logData = [[-np.log10(max(ev, 1e-180)) for ev in evalueResults[m]] if evalueResults[m] else [0.0] for m in methods]
    colors = [getMethodColor(m) for m in methods]

    bplot = ax.boxplot(logData, tick_labels=[m.replace("_", " ").upper() for m in methods], patch_artist=True, showfliers=False)
    for patch, c in zip(bplot["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)

    # Superposition des pourcentages de hits significatifs
    for idx, m in enumerate(methods):
        sigPct = blastStats[m]["percentSignificant"]
        yPos = float(np.median(logData[idx])) if logData[idx] else 0.0
        ax.text(idx + 1, yPos + 3.0, f"{sigPct:.1f}% hits\n(e < 1e-3)", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_ylabel("-log10(e-value) BLASTp [Plus haut = Homologie forte]", fontsize=11)
    ax.set_title("Distribution des e-values BLASTp par Type de Génération\n(Alignement contre la base de données naturelle)", fontweight="bold", fontsize=12)
    ax.set_xticklabels([m.replace("_", " ").upper() for m in methods], rotation=30, ha="right", fontsize=9.5)
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    fig.savefig(os.path.join(plotsDir, "blast_evalue_distribution.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)

    # Nettoyage de la base temporaire
    shutil.rmtree(blastDbDir, ignore_errors=True)
    return blastStats

def runFullPostTrainingAnalysis(
    model: nn.Module,
    trainLoader: DataLoader,
    valLoader: DataLoader,
    testLoader: DataLoader,
    runDir: str,
    device: torch.device,
    referenceSeqs: list[str],
    numGenerated: int = 500,
    timeLimit: float = 20.0,
) -> dict[str, object]:
    """Exécute l'intégralité de la suite post-entraînement et enregistre les figures et FASTA.

    referenceSeqs est la partition d'entraînement: toute comparaison au « naturel » l'utilise,
    afin qu'aucune séquence de test ayant servi de germe ne figure dans la référence.
    """
    assert len(referenceSeqs) > 0, "referenceSeqs (partition train) requises" # Référence non vide
    plotsDir: str = os.path.join(runDir, "plots")
    genDir: str = os.path.join(runDir, "generated")
    os.makedirs(plotsDir, exist_ok=True)
    os.makedirs(genDir, exist_ok=True)

    naturalSeqs: list[str] = referenceSeqs

    # 1. Graphiques Pred vs True avec contexte partiel (100, 75, 50, 25%)
    print("[1/7] Génération des graphiques Pred vs True multi-contextes (100, 75, 50, 25%)...")
    loaders = [("train", trainLoader), ("val", valLoader), ("test", testLoader)]
    for dName, dLoader in loaders:
        for pct in PERCENTAGES:
            outPath: str = os.path.join(plotsDir, f"pred_vs_true_{dName}_{pct}.png")
            plotPartialContextPredVsTrue(model, dLoader, dName.capitalize(), outPath, device, contextPercent=pct)

    # 2. Génération des séquences FASTA (forward_X et gmm_X)
    print(f"[2/7] Génération des séquences FASTA ({numGenerated} par classe dans {genDir}/)...")
    genFastaMap: dict[str, str] = generateFastaSequences(
        model, testLoader, genDir, device, numSequences=numGenerated, timeLimit=timeLimit
    )

    # 3. Superposition en espace PCA des séquences
    print("[3/7] Projection et superposition en espace PCA...")
    pcaPath: str = os.path.join(plotsDir, "pca_sequences_comparison.png")
    plotPcaSequenceComparison(naturalSeqs, genFastaMap, pcaPath)

    # 4. Distributions des propriétés, autocorrélation et fréquences AA
    print("[4/7] Analyse des propriétés physico-chimiques (KS test), autocorrélation et logos AA...")
    plotPropertyAndSequenceDistributions(naturalSeqs, genFastaMap, plotsDir)

    # 5. Discrimination par Régression Logistique
    print("[5/7] Évaluation de l'indiscernabilité par classifieur logistique...")
    clfPath: str = os.path.join(plotsDir, "classifier_discrimination_accuracy.png")
    clfScores = evaluateLogisticDiscrimination(naturalSeqs, genFastaMap, clfPath)

    # 6. Évaluation de l'homologie biologique par BLASTp
    print("[6/7] Analyse de l'homologie biologique par requêtes BLASTp (base = train seul)...")
    blastStats = evaluateBlastHomology(referenceSeqs, genFastaMap, plotsDir)

    # 7. Métriques de validation standard: nouveauté, diversité, plausibilité pLM
    print("[7/7] Métriques de validation standard (nouveauté, diversité, pseudo-perplexité ESM-2)...")
    sotaStats = evaluateSotaMetrics(referenceSeqs, genFastaMap, plotsDir)

    # Mise à jour du summary.json
    summaryPath: str = os.path.join(runDir, "summary.json")
    summaryData: dict[str, object] = {}
    if os.path.isfile(summaryPath):
        with open(summaryPath, "r", encoding="utf-8") as f:
            summaryData = json.load(f)

    summaryData["classificationAccuracy"] = {k: v["accuracy"] for k, v in clfScores.items()}
    summaryData["blastSignificancePercent"] = {k: v["percentSignificant"] for k, v in blastStats.items()}
    summaryData["blastNearestIdentityMedian"] = {k: v["medianNearestIdentity"] for k, v in blastStats.items()}
    summaryData["sotaMetrics"] = sotaStats
    summaryData["milpTimeLimit"] = timeLimit

    with open(summaryPath, "w", encoding="utf-8") as f:
        json.dump(summaryData, f, indent=2)

    print(f"=== Suite d'évaluation terminée avec succès dans {runDir} ===")
    return summaryData
