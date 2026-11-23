"""Pipeline d'entraînement du modèle génératif ODE pour séquences protéiques."""
import os
import json
import random
import datetime
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from genode.config import SEED, DEVICE, W, PROPERTY_NAMES, PROPERTY_STATS, AA_ORDER
from genode.eda import loadFasta
from genode.loader import createProteinDataLoader
from genode.models import GenerativeOdeModel
from genode.losses import MaskedMseLoss
from genode.solver import solveSequencePl, rescaleTrajectory

# --- HYPERPARAMÈTRES GLOBAUX ---
DATA_PATH: str = "data/sequences.fasta"
RUN_DIR: str = "runs"
SEED_VAL: int = 42

# Optimisation & Entraînement (Échelle Complète 24 788 séquences)
BATCH_SIZE: int = 128          # Taille de lot adaptée aux 24 788 séquences sur GPU
NUM_EPOCHS: int = 80           # 80 époques x 155 batches = 12 400 pas d'optimisation
LR: float = 5e-4              # Taux initial optimisé pour convergence stable
WEIGHT_DECAY: float = 1e-4
CLIP_GRAD_NORM: float = 1.0

# Évaluation et Early Stopping
PACE: int = 5                  # Évaluation périodique toutes les 5 époques
PATIENCE: int = 8             # Early stopping après 8 paliers sans amélioration (40 époques)
EVAL_PL_SAMPLES: int = 30     # Échantillons résolus par PL (MILP HiGHS)

# Budget du solveur MILP par séquence [methodo/rapport.pdf, sect. Résolution Inverse]
# Mesuré sur trajectoires bruitées à MSE 0,0577 : 2 s -> 66,0 % d'identité, 20 s -> 73,2 %.
# L'enrichissement parasite en isoleucine (24,7 % -> 13,9 %) est un artefact de suboptimalité.
MILP_TIME_LIMIT_PACE: float = 5.0   # Évaluations périodiques: budget réduit pour la vitesse
MILP_TIME_LIMIT_FINAL: float = 20.0 # Évaluations finales et génération: budget de convergence

# Dimensions & Architecture (Augmented Neural ODE)
INPUT_DIM: int = 20
EMBED_DIM: int = 64           # Projection d'embedding des acides aminés (résolution du goulot d'étranglement)
HIDDEN_DIM: int = 512         # GRU hidden dim bidirectionnel (2 x 512 = 1024)
NUM_GRU_LAYERS: int = 2       # 2 couches GRU hiérarchiques rapides et stables
NUM_PROPS: int = 6
PROP_DIM: int = 6
CONTEXT_DIM: int = 512        # Dimension du contexte latent continu
CONTEXT_LAYERS: int = 2       # Couches du MLP d'embedding de contexte
ODE_HIDDEN_DIM: int = 512     # Largeur du champ de vecteurs joint MlpOde
ODE_LAYERS: int = 3           # Couches profondes du champ de vecteurs joint
NUM_ODE_STEPS: int = 150
ODE_METHOD: str = "rk4"
BIDIRECTIONAL: bool = True

# Conditionnement et adimensionnalisation du champ de vecteurs
USE_DYNAMIC_CONTEXT: bool = True   # Contexte c(t) par position, aligné sur les fenêtres
AUTONOMOUS_CONTEXT: bool = True    # Intégration autonome conjointe de z(t) = [y(t), c(t)]
CONTEXT_WEIGHT: float = 0.5        # Poids de supervision de la trajectoire latente c(t)
FIELD_SCALE: float = float(NUM_ODE_STEPS - 1)  # dy/dt vaut (T-1) fois l'écart entre pas consécutifs

# Ratios de découpage
DEDUPLICATE: bool = True      # Dédoublonnage exact avant split: 24 788 -> 18 188 séquences
DATASET_FRACTION: float = 1.0 # 100% du jeu de données (24 788 séquences)
TRAIN_RATIO: float = 0.8
VAL_RATIO: float = 0.1
TEST_RATIO: float = 0.1

def setGlobalSeed(seed: int = SEED_VAL) -> None:
    """Garantit la reproductibilité globale des tirages aléatoires du pipeline d'entraînement.

    >>> setGlobalSeed(42)
    """
    assert isinstance(seed, int) and seed >= 0, "seed doit être un entier positif" # Graine valide
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def saveRunConfig(runPath: str, configDict: dict[str, object]) -> None:
    """Consigne les hyperparamètres de l'exécution dans config.json pour traçabilité.

    >>> saveRunConfig("runs/test", {"lr": 0.001})
    """
    assert os.path.isdir(runPath), f"Dossier introuvable: {runPath}" # Validation dossier
    configFilePath: str = os.path.join(runPath, "config.json")
    with open(configFilePath, "w", encoding="utf-8") as handle:
        json.dump(configDict, handle, indent=2)

def updateRunConfig(runPath: str, updates: dict[str, object]) -> dict[str, object]:
    """Fusionne des clés dans config.json pour qu'un run prolongé reste descriptible par ses métadonnées.

    >>> cfg = updateRunConfig("runs/test", {"numEpochs": 255})
    """
    configFilePath: str = os.path.join(runPath, "config.json")
    assert os.path.isfile(configFilePath), f"config.json introuvable: {configFilePath}" # Validation config
    with open(configFilePath, "r", encoding="utf-8") as handle:
        cfg: dict[str, object] = json.load(handle)
    cfg.update(updates)
    with open(configFilePath, "w", encoding="utf-8") as handle:
        json.dump(cfg, handle, indent=2)
    return cfg

def saveHistory(runPath: str, history: dict[str, list[float]]) -> None:
    """Persiste l'historique d'entraînement pour qu'une reprise ne perde pas les époques antérieures.

    >>> saveHistory("runs/test", {"trainEpochs": [1], "trainLoss": [0.5]})
    """
    assert os.path.isdir(runPath), f"Dossier introuvable: {runPath}" # Validation dossier
    with open(os.path.join(runPath, "history.json"), "w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)

def loadHistory(runPath: str) -> dict[str, list[float]]:
    """Recharge l'historique archivé, ou renvoie un historique vide si le run n'en a pas encore.

    >>> hist = loadHistory("runs/test")
    """
    historyPath: str = os.path.join(runPath, "history.json")
    empty: dict[str, list[float]] = {k: [] for k in ("trainEpochs", "trainLoss", "trainMse", "paceEpochs", "valLoss", "valMse", "valAccuracy")}
    if not os.path.isfile(historyPath):
        return empty
    with open(historyPath, "r", encoding="utf-8") as handle:
        stored: dict[str, list[float]] = json.load(handle)
    return {k: list(stored.get(k, [])) for k in empty}

def plotTrainingHistory(history: dict[str, list[float]], plotsDir: str) -> None:
    """Génère les courbes d'évolution des pertes et de l'accuracy au fil des époques.

    >>> plotTrainingHistory({"trainLoss": [1.0], "valLoss": [0.8], "epochs": [1]}, "runs/test/plots")
    """
    assert os.path.isdir(plotsDir), f"Dossier introuvable: {plotsDir}" # Validation dossier
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # 1. Courbes des pertes
    epochs: list[float] = history.get("trainEpochs", [])
    axes[0].plot(epochs, history.get("trainLoss", []), label="Train Loss Total", color="#2980b9", lw=2.0)
    axes[0].plot(epochs, history.get("trainMse", []), label="Train MSE", color="#3498db", linestyle="--")

    paceEpochs: list[float] = history.get("paceEpochs", [])
    if paceEpochs:
        axes[0].plot(paceEpochs, history.get("valLoss", []), label="Val Loss Total", color="#e74c3c", lw=2.0, marker="o")
        axes[0].plot(paceEpochs, history.get("valMse", []), label="Val MSE", color="#e67e22", linestyle="--", marker="s")

    axes[0].set_title("Évolution des pertes (Total & MSE)")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Perte")
    axes[0].grid(True, linestyle=":", alpha=0.5)
    axes[0].legend()

    # 2. Accuracy de reconstruction via PL
    if paceEpochs and history.get("valAccuracy", []):
        axes[1].plot(paceEpochs, history.get("valAccuracy", []), color="#27ae60", lw=2.2, marker="o", label="Val Accuracy (PL)")
        axes[1].set_title("Évolution de l'accuracy de reconstruction PL (%)")
        axes[1].set_xlabel("Époque")
        axes[1].set_ylabel("Précision (%)")
        axes[1].set_ylim(-5, 105)
        axes[1].grid(True, linestyle=":", alpha=0.5)
        axes[1].legend()

    plt.tight_layout()
    fig.savefig(os.path.join(plotsDir, "training_metrics.png"), dpi=120)
    plt.close(fig)

def plotPredVsTrueDataset(
    model: nn.Module,
    loader: DataLoader,
    datasetName: str,
    outputFilePath: str,
    device: torch.device,
    propNames: list[str] | None = None,
    maxPoints: int = 4000,
) -> None:
    """Génère la figure Pred vs True multi-propriétés pour un jeu de données (train, val ou test).

    >>> plotPredVsTrueDataset(model, testLoader, "Test", "runs/test/plots/pred_vs_true_test.png", torch.device("cpu"))
    """
    assert isinstance(datasetName, str) and len(datasetName) > 0, "Nom de dataset valide requis" # Validation nom
    model.eval()
    props: list[str] = propNames or PROPERTY_NAMES
    numProps: int = len(props)

    allTrue: list[list[float]] = [[] for _ in range(numProps)]
    allPred: list[list[float]] = [[] for _ in range(numProps)]

    with torch.no_grad():
        for batch in loader:
            onehot: torch.Tensor = batch["onehot"].to(device) # type: ignore
            mask: torch.Tensor = batch["mask"].to(device) # type: ignore
            targetY: torch.Tensor = batch["y"].to(device) # type: ignore

            predY, _ = model(onehot, mask=mask, y0=targetY[:, 0, :])

            # Remise à l'échelle physique
            predReal: torch.Tensor = rescaleTrajectory(predY, mask=mask, propNames=props).cpu()
            targetReal: torch.Tensor = rescaleTrajectory(targetY, mask=mask, propNames=props).cpu()
            maskCpu: torch.Tensor = mask.cpu()

            for pIdx in range(numProps):
                # Sélection de la propriété puis du masque: l'indexation mixte [mask, pIdx] est invalide
                tVals: np.ndarray = targetReal[..., pIdx][maskCpu].numpy()
                pVals: np.ndarray = predReal[..., pIdx][maskCpu].numpy()
                allTrue[pIdx].extend(tVals.tolist())
                allPred[pIdx].extend(pVals.tolist())

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    colors: list[str] = ["#2980b9", "#8e44ad", "#16a085", "#d35400", "#2c3e50", "#27ae60", "#c0392b"]
    correlations: list[float] = []

    for pIdx, prop in enumerate(props):
        ax = axes[pIdx // 4, pIdx % 4]
        tArr: np.ndarray = np.array(allTrue[pIdx], dtype=np.float32)
        pArr: np.ndarray = np.array(allPred[pIdx], dtype=np.float32)

        # Sous-échantillonnage si grand volume pour fluidité du tracé
        if len(tArr) > maxPoints:
            idxSample: np.ndarray = np.random.choice(len(tArr), size=maxPoints, replace=False)
            tArr, pArr = tArr[idxSample], pArr[idxSample]

        if len(tArr) > 1 and float(np.std(tArr)) > 1e-6 and float(np.std(pArr)) > 1e-6:
            rVal: float = float(np.corrcoef(tArr, pArr)[0, 1])
            mseVal: float = float(np.mean((pArr - tArr) ** 2))
        else:
            rVal, mseVal = 0.0, float(np.mean((pArr - tArr) ** 2)) if len(tArr) > 0 else 0.0
        correlations.append(rVal)

        ax.scatter(tArr, pArr, s=8, alpha=0.35, color=colors[pIdx % len(colors)])
        if len(tArr) > 0:
            minVal: float = float(min(tArr.min(), pArr.min()))
            maxVal: float = float(max(tArr.max(), pArr.max()))
            ax.plot([minVal, maxVal], [minVal, maxVal], "r--", lw=1.5, label="y = x")

        ax.set_title(f"{prop.capitalize()} (r={rVal:.2f}, MSE={mseVal:.2f})")
        ax.set_xlabel("Vrai (True)")
        ax.set_ylabel("Prédit (Pred)")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper left", fontsize=8)

    # 8e panel: Synthèse des corrélations de Pearson
    axSummary = axes[1, 3]
    yPositions: np.ndarray = np.arange(numProps)
    axSummary.barh(yPositions, correlations, color="#27ae60", alpha=0.85)
    axSummary.set_yticks(yPositions)
    axSummary.set_yticklabels([p.capitalize() for p in props])
    axSummary.set_title(f"{datasetName} - Synthèse des corrélations (r)")
    axSummary.set_xlabel("Pearson r")
    axSummary.set_xlim(-0.2, 1.05)
    axSummary.grid(True, linestyle=":", alpha=0.5)

    plt.suptitle(f"Évaluation Pred vs True ({datasetName}) - Échelle physique", fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(outputFilePath, dpi=120, bbox_inches="tight")
    plt.close(fig)

def plotTrajectorySamplesDataset(
    model: nn.Module,
    loader: DataLoader,
    datasetName: str,
    outputFilePath: str,
    device: torch.device,
    sampleIndex: int = 0,
    propNames: list[str] | None = None,
) -> None:
    """Affiche les propriétés biophysiques prédites et réelles pour une unique protéine.

    >>> plotTrajectorySamplesDataset(model, testLoader, "Test", "traj.png", torch.device("cpu"), sampleIndex=0)
    """
    assert isinstance(datasetName, str) and len(datasetName) > 0, "Nom de dataset valide requis" # Validation nom
    model.eval()
    props: list[str] = propNames or PROPERTY_NAMES

    # Sélection de la protéine à l'index sampleIndex
    allBatches: list[dict[str, object]] = []
    collectedSeqs: list[str] = []
    for b in loader:
        collectedSeqs.extend(b["seq"]) # type: ignore
        allBatches.append(b)
        if len(collectedSeqs) > sampleIndex:
            break

    targetIdx: int = sampleIndex % len(collectedSeqs) if collectedSeqs else 0
    currCount: int = 0
    selectedBatch: dict[str, object] = allBatches[0]
    localIdx: int = 0
    for b in allBatches:
        bLen: int = len(b["seq"]) # type: ignore
        if currCount + bLen > targetIdx:
            selectedBatch = b
            localIdx = targetIdx - currCount
            break
        currCount += bLen

    onehot: torch.Tensor = selectedBatch["onehot"][localIdx:localIdx+1].to(device) # type: ignore
    mask: torch.Tensor = selectedBatch["mask"][localIdx:localIdx+1].to(device) # type: ignore
    targetY: torch.Tensor = selectedBatch["y"][localIdx:localIdx+1].to(device) # type: ignore
    seq: str = str(selectedBatch["seq"][localIdx]) # type: ignore
    seqLen: int = len(seq)

    with torch.no_grad():
        predY, _ = model(onehot, mask=mask, y0=targetY[:, 0, :])
        predReal: torch.Tensor = rescaleTrajectory(predY, mask=mask, propNames=props).cpu()
        targetReal: torch.Tensor = rescaleTrajectory(targetY, mask=mask, propNames=props).cpu()

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    xSteps: np.ndarray = np.arange(targetReal.shape[1]) # 0 à 149
    colorReal: str = "#1b9e77"
    colorPred: str = "#d95f02"

    for pIdx, prop in enumerate(props):
        ax = axes[pIdx // 4, pIdx % 4]
        realCurve: np.ndarray = targetReal[0, :, pIdx].numpy()
        predCurve: np.ndarray = predReal[0, :, pIdx].numpy()

        ax.plot(xSteps, realCurve, color=colorReal, lw=2.2, label="Vrai (Cible)")
        ax.plot(xSteps, predCurve, color=colorPred, linestyle="--", lw=1.8, label="Prédit (ODE)")

        ax.axvline(seqLen, color="gray", linestyle=":", alpha=0.6, label=f"Fin séquence L={seqLen}")
        ax.axhline(0.0, color="black", linestyle="--", alpha=0.2)
        ax.set_title(f"Trajectoire - {prop.capitalize()}", fontweight="bold", fontsize=11)
        ax.set_xlabel("Pas temporel (0 à 150)")
        ax.set_ylabel("Valeur physique")
        ax.grid(True, linestyle=":", alpha=0.5)

    # 8e panel : Légende globale
    axLegend = axes[1, 3]
    axLegend.axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    legendTitle: str = f"Protéine #{targetIdx+1} ({datasetName})\nLongueur: {seqLen} résidus"
    axLegend.legend(handles, labels, loc="center", fontsize=10.5, frameon=True, title=legendTitle, title_fontsize=11)

    plt.suptitle(f"Trajectoire Prédite vs Réelle -- Échantillon {datasetName} (#{targetIdx+1}, L={seqLen})", fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(outputFilePath, dpi=130, bbox_inches="tight")
    plt.close(fig)

def computeReconstructionAccuracies(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    maxSamples: int = 20,
    timeLimit: float = MILP_TIME_LIMIT_FINAL,
) -> list[float]:
    """Calcule l'accuracy de reconstruction PL (%) à partir de la trajectoire intégrée par l'ODE.

    >>> accs = computeReconstructionAccuracies(model, testLoader, torch.device("cpu"), maxSamples=5)
    """
    model.eval()
    accuracies: list[float] = []

    with torch.no_grad():
        for batch in loader:
            onehot: torch.Tensor = batch["onehot"].to(device) # type: ignore
            mask: torch.Tensor = batch["mask"].to(device) # type: ignore
            targetY: torch.Tensor = batch["y"].to(device) # type: ignore
            seqs: list[str] = batch["seq"] # type: ignore

            needed: int = min(len(seqs), maxSamples - len(accuracies))
            predY, _ = model(onehot[:needed], mask=mask[:needed], y0=targetY[:needed, 0, :])
            onehotSolved: torch.Tensor = solveSequencePl(
                predY,
                mask=mask[:needed],
                isNormalized=True,
                coupled=True,
                timeLimit=timeLimit,
            )
            for i in range(needed):
                realSeq: str = seqs[i]
                realLen: int = len(realSeq)
                predIndices: np.ndarray = onehotSolved[i, :realLen].argmax(dim=-1).cpu().numpy()
                predSeq: str = "".join(AA_ORDER[idx] for idx in predIndices)
                matches: int = sum(a == b for a, b in zip(realSeq, predSeq))
                accuracies.append(matches / realLen * 100.0)

            if len(accuracies) >= maxSamples:
                break

    return accuracies

def plotReconstructionAccuracy(
    accTrain: list[float],
    accVal: list[float],
    accTest: list[float],
    outputFilePath: str,
) -> None:
    """Trace le graphique de précision de reconstruction PL (en %) sur les trois partitions.

    >>> plotReconstructionAccuracy([80.0], [75.0], [78.0], "reconstruction_accuracy.png")
    """
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=140)
    splits: list[str] = ["Train", "Validation", "Test"]
    dataList: list[list[float]] = [accTrain, accVal, accTest]
    means: list[float] = [float(np.mean(d)) if d else 0.0 for d in dataList]
    stds: list[float] = [float(np.std(d)) if len(d) > 1 else 0.0 for d in dataList]
    colors: list[str] = ["#3498db", "#2ecc71", "#e74c3c"]

    bars = ax.bar(splits, means, yerr=stds, capsize=6, color=colors, alpha=0.85, edgecolor="black", width=0.55)

    # Superposition des points individuels pour transparence statistique
    for idx, (split, data) in enumerate(zip(splits, dataList)):
        if data:
            xJitter: np.ndarray = np.random.normal(idx, 0.035, size=len(data))
            ax.scatter(xJitter, data, color="black", alpha=0.55, s=28, zorder=5)

    # Étiquettes numériques
    for bar, m, s in zip(bars, means, stds):
        yPos: float = bar.get_height() + (s if s > 0 else 1.0) + 1.5
        ax.text(bar.get_x() + bar.get_width() / 2.0, yPos, f"{m:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=11.5)

    maxVal: float = max(means + [10.0])
    ax.set_ylim(0.0, min(100.0, maxVal * 1.25) if maxVal < 80.0 else 105.0)
    ax.set_ylabel("Précision de reconstruction PL (%)", fontsize=11)
    ax.set_title("Reconstruction de Séquences par Programmation Linéaire\n(Trajectoire intégrée par Neural ODE)", fontweight="bold", fontsize=12)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    fig.savefig(outputFilePath, dpi=140, bbox_inches="tight")
    plt.close(fig)

def evaluateModel(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    numPlSamples: int = EVAL_PL_SAMPLES,
    timeLimit: float = MILP_TIME_LIMIT_PACE,
) -> tuple[float, float, float]:
    """Évalue les pertes de validation (MSE) et calcule l'accuracy de déconvolution PL sur les séquences.

    >>> vLoss, vMse, acc = evaluateModel(model, valLoader, criterion, torch.device("cpu"))
    """
    model.eval()
    totalLoss: float = 0.0
    totalMse: float = 0.0
    batchCount: int = 0
    accuracies: list[float] = []

    with torch.no_grad():
        for bIdx, batch in enumerate(loader):
            onehot: torch.Tensor = batch["onehot"].to(device) # type: ignore
            mask: torch.Tensor = batch["mask"].to(device) # type: ignore
            targetY: torch.Tensor = batch["y"].to(device) # type: ignore
            seqs: list[str] = batch["seq"] # type: ignore

            predY, _ = model(onehot, mask=mask, y0=targetY[:, 0, :])
            lossDict: dict[str, torch.Tensor] = criterion(predY, targetY, mask=mask)

            totalLoss += float(lossDict["loss"].item())
            totalMse += float(lossDict["lossMse"].item())
            batchCount += 1

            # Évaluation de l'accuracy via PL sur un sous-échantillon
            if len(accuracies) < numPlSamples:
                needed: int = min(len(seqs), numPlSamples - len(accuracies))
                onehotSolved: torch.Tensor = solveSequencePl(
                    predY[:needed],
                    mask=mask[:needed],
                    isNormalized=True,
                    coupled=True,
                    timeLimit=timeLimit,
                )
                for i in range(needed):
                    realSeq: str = seqs[i]
                    realLen: int = len(realSeq)
                    predIndices: np.ndarray = onehotSolved[i, :realLen].argmax(dim=-1).cpu().numpy()
                    predSeq: str = "".join(AA_ORDER[idx] for idx in predIndices)
                    matches: int = sum(a == b for a, b in zip(realSeq, predSeq))
                    accuracies.append(matches / realLen * 100.0)

    meanLoss: float = totalLoss / max(1, batchCount)
    meanMse: float = totalMse / max(1, batchCount)
    meanAcc: float = float(np.mean(accuracies)) if accuracies else 0.0
    return meanLoss, meanMse, meanAcc

def splitSequences(
    allSeqs: list[str],
    trainRatio: float = TRAIN_RATIO,
    valRatio: float = VAL_RATIO,
    testRatio: float = TEST_RATIO,
    fraction: float = 1.0,
    maxSeqs: int | None = None,
    deduplicate: bool = DEDUPLICATE,
) -> tuple[list[str], list[str], list[str]]:
    """Découpe la liste de séquences en train, val et test de manière reproductible.

    La déduplication précède le tirage: le FASTA brut contient 26,6 % de doublons exacts
    (un réplicat à 377 copies), qui placeraient 34,9 % des instances de test à l'identique
    dans le train et gonfleraient mécaniquement l'accuracy de reconstruction.

    >>> trainS, valS, testS = splitSequences(["A", "C", "D", "E"], trainRatio=0.5, valRatio=0.25, testRatio=0.25)
    """
    assert len(allSeqs) > 0, "allSeqs ne peut pas être vide" # Validation non vide
    # Dédoublonnage déterministe: dict.fromkeys conserve l'ordre d'apparition avant mélange
    seqs: list[str] = list(dict.fromkeys(allSeqs)) if deduplicate else list(allSeqs)
    random.shuffle(seqs)
    if fraction < 1.0:
        seqs = seqs[:max(1, int(len(seqs) * fraction))]
    if maxSeqs is not None:
        seqs = seqs[:maxSeqs]

    nTotal: int = len(seqs)
    nTrain: int = max(1, int(nTotal * trainRatio))
    nVal: int = max(1, int(nTotal * valRatio))

    trainSeqs: list[str] = seqs[:nTrain]
    valSeqs: list[str] = seqs[nTrain:nTrain + nVal]
    testSeqs: list[str] = seqs[nTrain + nVal:]
    assert len(trainSeqs) > 0 and len(valSeqs) > 0 and len(testSeqs) > 0, "Partitions vides" # Cohérence splits
    return trainSeqs, valSeqs, testSeqs

def runTraining(
    dataPath: str = DATA_PATH,
    datasetFraction: float = DATASET_FRACTION,
    numEpochs: int = NUM_EPOCHS,
    batchSize: int = BATCH_SIZE,
    pace: int = PACE,
    patience: int = PATIENCE,
    evalPlSamples: int = EVAL_PL_SAMPLES,
    seedVal: int = SEED_VAL,
    maxSeqs: int | None = None,
) -> str:
    """Orchestre la boucle complète d'entraînement, validation, PL et sauvegarde.

    >>> runDir = runTraining(numEpochs=2, pace=1, evalPlSamples=2, maxSeqs=50)
    """
    setGlobalSeed(seedVal)
    timestamp: str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    currentRunDir: str = os.path.join(RUN_DIR, f"run_{timestamp}")
    plotsDir: str = os.path.join(currentRunDir, "plots")
    os.makedirs(plotsDir, exist_ok=True)

    # 1. Chargement et partitionnement des séquences
    allSeqs: list[str] = loadFasta(dataPath)
    trainSeqs, valSeqs, testSeqs = splitSequences(
        allSeqs, trainRatio=TRAIN_RATIO, valRatio=VAL_RATIO, testRatio=TEST_RATIO, fraction=datasetFraction, maxSeqs=maxSeqs
    )

    # 2. Sauvegarde des hyperparamètres dans config.json
    runConfig: dict[str, object] = {
        "timestamp": timestamp,
        "seed": seedVal,
        "datasetFraction": datasetFraction,
        "batchSize": batchSize,
        "numEpochs": numEpochs,
        "lr": LR,
        "weightDecay": WEIGHT_DECAY,
        "pace": pace,
        "patience": patience,
        "evalPlSamples": evalPlSamples,
        "windowSize": W,
        "hiddenDim": HIDDEN_DIM,
        "numGruLayers": NUM_GRU_LAYERS,
        "numProps": NUM_PROPS,
        "contextDim": CONTEXT_DIM,
        "contextLayers": CONTEXT_LAYERS,
        "odeHiddenDim": ODE_HIDDEN_DIM,
        "odeLayers": ODE_LAYERS,
        "useDynamicContext": USE_DYNAMIC_CONTEXT,
        "autonomousContext": AUTONOMOUS_CONTEXT,
        "contextWeight": CONTEXT_WEIGHT,
        "fieldScale": FIELD_SCALE,
        "splits": {"train": len(trainSeqs), "val": len(valSeqs), "test": len(testSeqs)},
    }
    saveRunConfig(currentRunDir, runConfig)

    # 3. DataLoaders
    trainLoader = createProteinDataLoader(trainSeqs, batchSize=batchSize, shuffle=True, windowSize=W)
    valLoader = createProteinDataLoader(valSeqs, batchSize=batchSize, shuffle=False, windowSize=W)
    testLoader = createProteinDataLoader(testSeqs, batchSize=batchSize, shuffle=False, windowSize=W)

    # 4. Modèle, optimisation et perte
    model: GenerativeOdeModel = GenerativeOdeModel(
        inputDim=INPUT_DIM,
        embedDim=EMBED_DIM,
        hiddenDim=HIDDEN_DIM,
        numGruLayers=NUM_GRU_LAYERS,
        numProps=NUM_PROPS,
        propDim=PROP_DIM,
        numOdeSteps=NUM_ODE_STEPS,
        bidirectional=BIDIRECTIONAL,
        contextDim=CONTEXT_DIM,
        contextLayers=CONTEXT_LAYERS,
        odeHiddenDim=ODE_HIDDEN_DIM,
        odeLayers=ODE_LAYERS,
        odeMethod=ODE_METHOD,
        useDynamicContext=USE_DYNAMIC_CONTEXT,
        autonomousContext=AUTONOMOUS_CONTEXT,
        fieldScale=FIELD_SCALE,
    ).to(DEVICE)

    criterion: MaskedMseLoss = MaskedMseLoss(contextWeight=CONTEXT_WEIGHT)
    optimizer: torch.optim.AdamW = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=numEpochs, eta_min=1e-5
    )

    # 5. Boucle d'entraînement
    totalSteps: int = numEpochs * len(trainLoader)
    globalStep: int = 0
    bestValMse: float = float("inf")
    bestValLoss: float = float("inf")
    patienceCounter: int = 0

    history: dict[str, list[float]] = {
        "trainEpochs": [],
        "trainLoss": [],
        "trainMse": [],
        "paceEpochs": [],
        "valLoss": [],
        "valMse": [],
        "valAccuracy": [],
    }

    print(f"--- Démarrage de l'entraînement dans {currentRunDir} ---")
    print(f"Dispositif: {DEVICE} | Train: {len(trainSeqs)} | Val: {len(valSeqs)} | Test: {len(testSeqs)}")

    for epoch in range(1, numEpochs + 1):
        model.train()
        epochLoss: float = 0.0
        epochMse: float = 0.0
        nBatches: int = 0

        for batch in trainLoader:
            onehot = batch["onehot"].to(DEVICE) # type: ignore
            mask = batch["mask"].to(DEVICE) # type: ignore
            targetY = batch["y"].to(DEVICE) # type: ignore

            predY, predContext, cTarget = model(
                onehot, mask=mask, y0=targetY[:, 0, :], returnTeacher=True
            ) # type: ignore
            lossDict: dict[str, torch.Tensor] = criterion(
                predY,
                targetY,
                mask=mask,
                predContext=predContext,
                targetContext=cTarget,
                contextWeight=CONTEXT_WEIGHT,
            )
            loss: torch.Tensor = lossDict["loss"]

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=CLIP_GRAD_NORM)
            optimizer.step()

            epochLoss += float(loss.item())
            epochMse += float(lossDict["lossMse"].item())
            nBatches += 1
            globalStep += 1

        scheduler.step()
        currentLr: float = float(optimizer.param_groups[0]["lr"])

        avgTrainLoss: float = epochLoss / max(1, nBatches)
        avgTrainMse: float = epochMse / max(1, nBatches)
        history["trainEpochs"].append(epoch)
        history["trainLoss"].append(avgTrainLoss)
        history["trainMse"].append(avgTrainMse)

        print(f"Époque [{epoch:03d}/{numEpochs:03d}] - LR: {currentLr:.6f} - Train Loss: {avgTrainLoss:.4f} | MSE: {avgTrainMse:.4f}")

        # 6. Évaluation à chaque multiple de 'PACE'
        if epoch % pace == 0 or epoch == numEpochs:
            vLoss, vMse, vAcc = evaluateModel(model, valLoader, criterion, DEVICE, numPlSamples=evalPlSamples)
            history["paceEpochs"].append(epoch)
            history["valLoss"].append(vLoss)
            history["valMse"].append(vMse)
            history["valAccuracy"].append(vAcc)

            print(f"  >>> PACE [{epoch}]: Val Loss/MSE: {vMse:.4f} | PL Acc: {vAcc:.1f}%")

            # Sauvegarde checkpoint_last.pt
            lastPath: str = os.path.join(currentRunDir, "checkpoint_last.pt")
            torch.save({"epoch": epoch, "modelState": model.state_dict(), "valLoss": vLoss, "valAcc": vAcc}, lastPath)

            # Évaluation du meilleur modèle basée sur la fidélité de reconstruction MSE
            if vMse < bestValMse:
                bestValMse = vMse
                bestValLoss = vLoss
                patienceCounter = 0
                bestPath: str = os.path.join(currentRunDir, "checkpoint_best.pt")
                torch.save({"epoch": epoch, "modelState": model.state_dict(), "valLoss": vLoss, "valMse": vMse, "valAcc": vAcc}, bestPath)
                print(f"  [+] Nouveau meilleur modèle sauvegardé (MSE: {vMse:.4f}): {bestPath}")
            else:
                patienceCounter += 1
                print(f"  [-] Patience: {patienceCounter}/{patience}")
                if patienceCounter >= patience:
                    print("  [!] Early stopping déclenché !")
                    break

            # Actualisation des graphiques et persistance de l'historique
            plotTrainingHistory(history, plotsDir)
            saveHistory(currentRunDir, history)

    # 7. Évaluation finale sur l'ensemble de Test
    bestModelPath: str = os.path.join(currentRunDir, "checkpoint_best.pt")
    if os.path.isfile(bestModelPath):
        checkpoint: dict[str, object] = torch.load(bestModelPath, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint["modelState"]) # type: ignore
        print(f"Meilleur modèle rechargé pour évaluation sur Test (Époque {checkpoint['epoch']})")

    tLoss, tMse, tAcc = evaluateModel(model, testLoader, criterion, DEVICE, numPlSamples=evalPlSamples, timeLimit=MILP_TIME_LIMIT_FINAL)
    print(f"=== TEST SET FINAL === Loss/MSE: {tMse:.4f} | PL Accuracy: {tAcc:.1f}%")

    # Rapport final écrit dans le run
    summaryPath: str = os.path.join(currentRunDir, "summary.json")
    with open(summaryPath, "w", encoding="utf-8") as f:
        json.dump({
            "testLoss": tLoss,
            "testMse": tMse,
            "testAcc": tAcc,
            "bestValMse": bestValMse,
            "bestValLoss": bestValLoss,
        }, f, indent=2)

    plotTrainingHistory(history, plotsDir)
    saveHistory(currentRunDir, history)

    # 8. Génération des exemples de trajectoires prédites (1 seule protéine distincte par plot)
    print("Génération des exemples de trajectoires prédites (1 protéine par plot)...")
    plotTrajectorySamplesDataset(model, trainLoader, "Train", os.path.join(plotsDir, "trajectory_samples_train.png"), DEVICE, sampleIndex=0)
    plotTrajectorySamplesDataset(model, valLoader, "Val", os.path.join(plotsDir, "trajectory_samples_val.png"), DEVICE, sampleIndex=1)
    plotTrajectorySamplesDataset(model, testLoader, "Test", os.path.join(plotsDir, "trajectory_samples_test.png"), DEVICE, sampleIndex=2)

    # 9. Évaluation et graphique de reconstruction PL sur les trois partitions
    print("Évaluation de la reconstruction PL sur Train, Val et Test...")
    accTrain: list[float] = computeReconstructionAccuracies(model, trainLoader, DEVICE, maxSamples=evalPlSamples)
    accVal: list[float] = computeReconstructionAccuracies(model, valLoader, DEVICE, maxSamples=evalPlSamples)
    accTest: list[float] = computeReconstructionAccuracies(model, testLoader, DEVICE, maxSamples=evalPlSamples)

    reconAccPath: str = os.path.join(plotsDir, "reconstruction_accuracy.png")
    plotReconstructionAccuracy(accTrain, accVal, accTest, reconAccPath)
    print(f"Graphique d'accuracy sauvegardé: {reconAccPath}")
    print(f"  Reconstruction -> Train: {np.mean(accTrain):.1f}% | Val: {np.mean(accVal):.1f}% | Test: {np.mean(accTest):.1f}%")

    # 10. Suite complète d'évaluation post-entraînement et génération (100, 75, 50, 25%, PCA, KS, Classifieur, BLASTp)
    print("Exécution de la suite complète d'évaluation post-entraînement et de génération...")
    runFullPostTrainingAnalysis(
        model=model,
        trainLoader=trainLoader,
        valLoader=valLoader,
        testLoader=testLoader,
        runDir=currentRunDir,
        device=DEVICE,
        referenceSeqs=trainSeqs,
        numGenerated=evalPlSamples,
        timeLimit=MILP_TIME_LIMIT_FINAL,
    )
    print(f"  Reconstruction -> Train: {np.mean(accTrain):.1f}% | Val: {np.mean(accVal):.1f}% | Test: {np.mean(accTest):.1f}%")

    # Mise à jour du summary.json avec les accuracies de reconstruction
    with open(summaryPath, "r", encoding="utf-8") as f:
        summaryData: dict[str, object] = json.load(f)
    summaryData["reconstructionAccuracy"] = {
        "train": float(np.mean(accTrain)) if accTrain else 0.0,
        "val": float(np.mean(accVal)) if accVal else 0.0,
        "test": float(np.mean(accTest)) if accTest else 0.0,
    }
    with open(summaryPath, "w", encoding="utf-8") as f:
        json.dump(summaryData, f, indent=2)

    print(f"--- Fin du run. Résultats archivés dans {currentRunDir} ---")
    return currentRunDir

if __name__ == "__main__":
    runTraining()
