"""Outils d'exploration et de visualisation des distributions de séquences peptidiques."""
import os
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from genode.config import (
    SEED,
    W,
    AA_ORDER,
    AA_CLASSES,
    CLASS_COLORS,
    AA_PROPERTIES,
    AA_HYDROPATHY,
    AA_WEIGHTS,
    AA_CHARGES,
    setSeed,
)

def loadFasta(fastaPath: str) -> list[str]:
    """Charge les séquences brutes du fichier FASTA pour alimenter le pipeline.

    >>> seqs = loadFasta("data/sequences.fasta")
    """
    assert os.path.isfile(fastaPath), f"Fichier introuvable: {fastaPath}" # Présence du fichier
    with open(fastaPath, "r") as fileHandle:
        seqsList: list[str] = [line.strip() for line in fileHandle if not line.startswith(">") and line.strip()]
    assert len(seqsList) > 0, "Le fichier FASTA ne contient aucune séquence valide" # Données non vides
    return seqsList

def plotLengthDistribution(sequences: list[str]) -> plt.Figure:
    """Visualise l'hétérogénéité des tailles et la fréquence des insertions pour calibrer l'ODE.

    >>> fig = plotLengthDistribution(["ACDEF", "GHIKL"])
    """
    assert len(sequences) > 0, "Liste de séquences vide" # Entrée non vide
    lengths: list[int] = [len(s) for s in sequences]
    hasLower: list[bool] = [any(c.islower() for c in s) for s in sequences]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    # Distribution des longueurs
    sns.histplot(lengths, discrete=True, kde=False, color="#2c3e50", ax=axes[0])
    axes[0].set_title("Distribution des longueurs de séquence")
    axes[0].set_xlabel("Longueur (résidus)")
    axes[0].set_ylabel("Effectif")
    axes[0].axvline(np.median(lengths), color="#e74c3c", linestyle="--", label=f"Médiane = {int(np.median(lengths))}")
    axes[0].legend()

    # Proportion d'insertions
    lowerCount: int = sum(hasLower)
    upperOnly: int = len(sequences) - lowerCount
    axes[1].bar(["Match pur (Majuscules)", "Avec insertions (Minuscules)"], [upperOnly, lowerCount], color=["#27ae60", "#e67e22"])
    axes[1].set_title("Proportion d'insertions HMMer")
    axes[1].set_ylabel("Effectif")
    for idx, val in enumerate([upperOnly, lowerCount]):
        axes[1].text(idx, val + len(sequences) * 0.01, f"{val} ({val/len(sequences)*100:.1f}%)", ha="center")

    plt.tight_layout()
    plt.show()
    return fig

def plotAminoAcidFrequencies(sequences: list[str]) -> plt.Figure:
    """Caractérise la composition globale en acides aminés pour orienter les priors génératifs.

    >>> fig = plotAminoAcidFrequencies(["ACDEF", "GHIKL"])
    """
    assert len(sequences) > 0, "Liste de séquences vide" # Entrée non vide
    allChars: list[str] = [c.upper() for s in sequences for c in s]
    counts: Counter[str] = Counter(allChars)
    total: int = len(allChars)

    categories: list[str] = AA_ORDER + (["X"] if "X" in counts else [])
    freqs: list[float] = [counts[aa] / total * 100 for aa in categories]
    colors: list[str] = [CLASS_COLORS.get(AA_CLASSES.get(aa, "Inconnu"), "#95a5a6") for aa in categories]

    # Sommes par classe
    classTotals: dict[str, float] = {}
    for aa, freq in zip(categories, freqs):
        clsName: str = AA_CLASSES.get(aa, "Inconnu")
        classTotals[clsName] = classTotals.get(clsName, 0.0) + freq

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    # Fréquences individuelles
    axes[0].bar(categories, freqs, color=colors)
    axes[0].set_title("Fréquence globale des acides aminés (%)")
    axes[0].set_xlabel("Acide aminé")
    axes[0].set_ylabel("Pourcentage (%)")
    axes[0].grid(axis="y", linestyle=":", alpha=0.6)

    # Répartition par classe biochimique
    clsLabels: list[str] = list(classTotals.keys())
    clsVals: list[float] = [classTotals[k] for k in clsLabels]
    clsCols: list[str] = [CLASS_COLORS.get(k, "#95a5a6") for k in clsLabels]
    axes[1].barh(clsLabels, clsVals, color=clsCols)
    axes[1].set_title("Répartition par classe biochimique (%)")
    axes[1].set_xlabel("Pourcentage (%)")
    axes[1].grid(axis="x", linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.show()
    return fig

def plotPhysicochemicalProperties(sequences: list[str]) -> plt.Figure:
    """Évalue l'espace des contraintes biophysiques imposées au processus génératif.

    >>> fig = plotPhysicochemicalProperties(["ACDEF", "GHIKL"])
    """
    assert len(sequences) > 0, "Liste de séquences vide" # Entrée non vide
    gravyScores: list[float] = [
        sum(AA_HYDROPATHY.get(c.upper(), 0.0) for c in s) / len(s) for s in sequences
    ]
    charges: list[float] = [
        sum(AA_CHARGES.get(c.upper(), 0.0) for c in s) for s in sequences
    ]
    weightsKDa: list[float] = [
        (sum(AA_WEIGHTS.get(c.upper(), 110.0) for c in s) - (len(s) - 1) * 18.015) / 1000.0 for s in sequences
    ]
    piScores: list[float] = [
        sum(AA_PI.get(c.upper(), 6.0) for c in s) / len(s) for s in sequences
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    # Hydropathie GRAVY
    sns.histplot(gravyScores, kde=True, color="#3498db", ax=axes[0, 0])
    axes[0, 0].set_title("Indice GRAVY (Hydropathie Kyte-Doolittle)")
    axes[0, 0].set_xlabel("Score GRAVY")
    axes[0, 0].set_ylabel("Densité")

    # Charge nette
    sns.histplot(charges, kde=True, color="#9b59b6", ax=axes[0, 1])
    axes[0, 1].set_title("Charge nette globale estimée (pH 7.4)")
    axes[0, 1].set_xlabel("Charge formelle")
    axes[0, 1].set_ylabel("Densité")

    # Poids moléculaire
    sns.histplot(weightsKDa, kde=True, color="#e67e22", ax=axes[1, 0])
    axes[1, 0].set_title("Masse moléculaire (kDa)")
    axes[1, 0].set_xlabel("Poids (kDa)")
    axes[1, 0].set_ylabel("Densité")

    # Point isoélectrique
    sns.histplot(piScores, kde=True, color="#2ecc71", ax=axes[1, 1])
    axes[1, 1].set_title("Point isoélectrique moyen (pI)")
    axes[1, 1].set_xlabel("Point isoélectrique (pI)")
    axes[1, 1].set_ylabel("Densité")

    plt.tight_layout()
    plt.show()
    return fig

def plotPositionalConservation(sequences: list[str], maxPos: int = 90) -> plt.Figure:
    """Identifie les positions invariantes et variables guidant le champ de vecteurs ODE.

    >>> fig = plotPositionalConservation(["ACDEF", "GHIKL"], maxPos=5)
    """
    assert len(sequences) > 0 and maxPos > 0, "Paramètres invalides" # Données et longueur requises
    aaMap: dict[str, int] = {aa: i for i, aa in enumerate(AA_ORDER)}
    counts: np.ndarray = np.zeros((len(AA_ORDER), maxPos), dtype=np.float32)

    for seq in sequences:
        upperSeq: str = seq.upper()
        for pos in range(min(len(upperSeq), maxPos)):
            if (char := upperSeq[pos]) in aaMap:
                counts[aaMap[char], pos] += 1

    probs: np.ndarray = counts / (counts.sum(axis=0, keepdims=True) + 1e-12)
    entropy: np.ndarray = -np.sum(probs * np.log2(probs + 1e-12), axis=0)
    maxEntropy: float = np.log2(len(AA_ORDER))
    conservation: np.ndarray = 1.0 - (entropy / maxEntropy)

    fig, axes = plt.subplots(2, 1, figsize=(15, 7), sharex=True)
    # Entropie de Shannon
    axes[0].plot(range(1, maxPos + 1), entropy, color="#c0392b", lw=2)
    axes[0].set_title("Entropie de Shannon par position (bits)")
    axes[0].set_ylabel("Entropie (bits)")
    axes[0].grid(True, linestyle=":", alpha=0.5)

    # Score de conservation
    axes[1].bar(range(1, maxPos + 1), conservation, color="#2980b9", width=0.8)
    axes[1].axhline(0.5, color="#e67e22", linestyle="--", label="Seuil de conservation modérée (0.5)")
    axes[1].set_title("Indice de conservation normalisé")
    axes[1].set_xlabel("Position dans la séquence")
    axes[1].set_ylabel("Conservation [0-1]")
    axes[1].grid(True, linestyle=":", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    plt.show()
    return fig

def plotPositionalHeatmap(sequences: list[str], maxPos: int = 90) -> plt.Figure:
    """Révèle les motifs consensuels locaux sous forme de carte matricielle continue.

    >>> fig = plotPositionalHeatmap(["ACDEF", "GHIKL"], maxPos=5)
    """
    assert len(sequences) > 0 and maxPos > 0, "Paramètres invalides" # Données et longueur requises
    aaMap: dict[str, int] = {aa: i for i, aa in enumerate(AA_ORDER)}
    matrix: np.ndarray = np.zeros((len(AA_ORDER), maxPos), dtype=np.float32)

    for seq in sequences:
        upperSeq: str = seq.upper()
        for pos in range(min(len(upperSeq), maxPos)):
            if (char := upperSeq[pos]) in aaMap:
                matrix[aaMap[char], pos] += 1

    matrix = matrix / (matrix.sum(axis=0, keepdims=True) + 1e-12)

    fig, ax = plt.subplots(figsize=(16, 7))
    sns.heatmap(matrix, yticklabels=AA_ORDER, cmap="mako", cbar_kws={"label": "Fréquence relative"}, ax=ax)
    ax.set_title("Fréquence relative des acides aminés par position (1 à 90)")
    ax.set_xlabel("Position")
    ax.set_ylabel("Acide aminé")

    plt.tight_layout()
    plt.show()
    return fig

def plotDipeptideTransitions(sequences: list[str]) -> plt.Figure:
    """Modélise les dépendances séquentielles d'ordre 1 au sein de la famille protéique.

    >>> fig = plotDipeptideTransitions(["ACDEF", "GHIKL"])
    """
    assert len(sequences) > 0, "Liste de séquences vide" # Données requises
    aaMap: dict[str, int] = {aa: i for i, aa in enumerate(AA_ORDER)}
    transMat: np.ndarray = np.zeros((len(AA_ORDER), len(AA_ORDER)), dtype=np.float32)

    for seq in sequences:
        upperSeq: str = seq.upper()
        for idx in range(len(upperSeq) - 1):
            if (a1 := upperSeq[idx]) in aaMap and (a2 := upperSeq[idx + 1]) in aaMap:
                transMat[aaMap[a1], aaMap[a2]] += 1

    logTrans: np.ndarray = np.log1p(transMat)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(logTrans, xticklabels=AA_ORDER, yticklabels=AA_ORDER, cmap="viridis", cbar_kws={"label": "log(1 + effectif)"}, ax=ax)
    ax.set_title("Matrice de transition des dipeptides (k=2)")
    ax.set_xlabel("Acide aminé suivant (i+1)")
    ax.set_ylabel("Acide aminé courant (i)")

    plt.tight_layout()
    plt.show()
    return fig

def plotSequenceSpace2D(sequences: list[str], sampleSize: int = 10000) -> plt.Figure:
    """Projette la variété 2D et cartographie les gradients biophysiques guidant le latent de l'ODE.

    >>> fig = plotSequenceSpace2D(["ACDEF", "GHIKL"], sampleSize=2)
    """
    assert len(sequences) > 0, "Liste de séquences vide" # Données requises
    setSeed(SEED)
    sample: list[str] = random.sample(sequences, min(sampleSize, len(sequences)))
    aaMap: dict[str, int] = {aa: i for i, aa in enumerate(AA_ORDER)}

    # Matrice de composition en acides aminés (AAC)
    compMat: np.ndarray = np.zeros((len(sample), len(AA_ORDER)), dtype=np.float32)
    for rowIdx, seq in enumerate(sample):
        upperSeq: str = seq.upper()
        for char in upperSeq:
            if char in aaMap:
                compMat[rowIdx, aaMap[char]] += 1
        compMat[rowIdx] /= max(1, len(upperSeq))

    pca: PCA = PCA(n_components=2, random_state=SEED)
    coords: np.ndarray = pca.fit_transform(compMat)
    varRatio: np.ndarray = pca.explained_variance_ratio_

    # Propriétés physico-chimiques calculées sur l'échantillon
    gravyVals: np.ndarray = np.array([sum(AA_HYDROPATHY.get(c, 0.0) for c in s.upper()) / len(s) for s in sample])
    aliphVals: np.ndarray = np.array([sum(c in "AVILM" for c in s.upper()) / len(s) * 100 for s in sample])
    chargeVals: np.ndarray = np.array([sum(AA_CHARGES.get(c, 0.0) for c in s.upper()) for s in sample])
    weightVals: np.ndarray = np.array([(sum(AA_WEIGHTS.get(c, 110.0) for c in s.upper()) - (len(s)-1)*18.015) / 1000.0 for s in sample])
    piVals: np.ndarray = np.array([sum(AA_PI.get(c, 6.0) for c in s.upper()) / len(s) for s in sample])

    propPlots: list[tuple[str, np.ndarray, str]] = [
        ("Hydropathie GRAVY", gravyVals, "coolwarm"),
        ("Fraction Aliphatique (%)", aliphVals, "viridis"),
        ("Charge nette (pH 7.4)", chargeVals, "coolwarm"),
        ("Masse moléculaire (kDa)", weightVals, "plasma"),
        ("Point isoélectrique (pI)", piVals, "magma"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    # Densité globale
    sns.kdeplot(x=coords[:, 0], y=coords[:, 1], fill=True, cmap="crest", ax=axes[0, 0], levels=12)
    axes[0, 0].scatter(coords[:, 0], coords[:, 1], s=2, alpha=0.15, color="#1a252f")
    axes[0, 0].set_title(f"Densité (Variance expliquée: {varRatio.sum()*100:.1f}%)")
    axes[0, 0].set_xlabel(f"PC1 ({varRatio[0]*100:.1f}%)")
    axes[0, 0].set_ylabel(f"PC2 ({varRatio[1]*100:.1f}%)")

    # Gradients de propriétés
    for idx, (title, vals, cmap) in enumerate(propPlots, start=1):
        ax = axes[idx // 3, idx % 3]
        sc = ax.scatter(coords[:, 0], coords[:, 1], c=vals, cmap=cmap, s=4, alpha=0.6)
        fig.colorbar(sc, ax=ax, label=title)
        ax.set_title(f"Espace PCA - {title}")
        ax.set_xlabel(f"PC1 ({varRatio[0]*100:.1f}%)")
        ax.set_ylabel(f"PC2 ({varRatio[1]*100:.1f}%)")

    plt.tight_layout()
    plt.show()
    return fig

def plotPairwiseIdentities(sequences: list[str], numPairs: int = 5000) -> plt.Figure:
    """Mesure la dispersion et le rayon de diversité de la famille protéique.

    >>> fig = plotPairwiseIdentities(["ACDEF", "GHIKL"], numPairs=2)
    """
    assert len(sequences) > 0 and numPairs > 0, "Paramètres invalides" # Données requises
    setSeed(SEED)
    pairs: list[tuple[str, str]] = [
        (random.choice(sequences).upper(), random.choice(sequences).upper())
        for _ in range(numPairs)
    ]
    identities: list[float] = [
        sum(a == b for a, b in zip(s1, s2)) / max(len(s1), len(s2)) * 100
        for s1, s2 in pairs
    ]

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(identities, kde=True, color="#8e44ad", bins=40, ax=ax)
    ax.axvline(np.mean(identities), color="#e74c3c", linestyle="--", label=f"Moyenne = {np.mean(identities):.1f}%")
    ax.set_title("Distribution de l'identité de séquence par paires (%)")
    ax.set_xlabel("Identité de séquence (%)")
    ax.set_ylabel("Densité")
    ax.legend()

    plt.tight_layout()
    plt.show()
    return fig

def computePropertyTrajectory(
    sequence: str,
    propName: str = "hydropathy",
    windowSize: int = W,
) -> np.ndarray:
    """Calcule la trajectoire continue le long du peptide par convolution de fenêtre glissante [i:i+W].

    >>> traj = computePropertyTrajectory("ACDEFGHIKL", propName="hydropathy", windowSize=5)
    """
    assert len(sequence) >= windowSize, f"Séquence de taille {len(sequence)} < W={windowSize}" # Longueur suffisante
    assert windowSize > 0, "Taille de fenêtre strictement positive requise" # Fenêtre valide
    propDict: dict[str, float] = {k: v.get(propName, 0.0) for k, v in AA_PROPERTIES.items()}
    vals: np.ndarray = np.array([propDict.get(c, 0.0) for c in sequence.upper()], dtype=np.float32)
    return np.convolve(vals, np.ones(windowSize, dtype=np.float32) / windowSize, mode="valid")

def computeTrajectoryMatrix(
    sequences: list[str],
    propName: str = "hydropathy",
    windowSize: int = W,
    maxSteps: int | None = None,
) -> np.ndarray:
    """Agrège les trajectoires de séquences sous forme de tenseur 2D pour les modèles dynamiques.

    >>> mat = computeTrajectoryMatrix(["ACDEFGHIKL", "DEFGHIKLMN"], propName="hydropathy", windowSize=5)
    """
    assert len(sequences) > 0 and windowSize > 0, "Données d'entrée invalides" # Entrées requises
    steps: int = maxSteps or (min(len(s) for s in sequences) - windowSize + 1)
    assert steps > 0, f"Fenêtre W={windowSize} trop large pour la taille minimale observée" # Horizon temporel positif
    propDict: dict[str, float] = {k: v.get(propName, 0.0) for k, v in AA_PROPERTIES.items()}
    kernel: np.ndarray = np.ones(windowSize, dtype=np.float32) / windowSize
    matrix: np.ndarray = np.zeros((len(sequences), steps), dtype=np.float32)
    for idx, seq in enumerate(sequences):
        vals: np.ndarray = np.array([propDict.get(c, 0.0) for c in seq.upper()], dtype=np.float32)
        matrix[idx] = np.convolve(vals, kernel, mode="valid")[:steps]
    return matrix

def plotSpaghettiTrajectories(
    sequences: list[str],
    propNames: list[str] | None = None,
    windowSize: int = W,
    numSample: int = 150,
) -> plt.Figure:
    """Superpose les trajectoires individuelles et l'enveloppe de dispersion de la famille.

    >>> fig = plotSpaghettiTrajectories(["ACDEFGHIKL", "DEFGHIKLMN"], windowSize=5, numSample=2)
    """
    assert len(sequences) > 0 and windowSize > 0, "Données d'entrée invalides" # Entrées requises
    props: list[str] = propNames or ["hydropathy", "charge", "volume", "polarity", "weight", "pi"]
    setSeed(SEED)
    sample: list[str] = random.sample(sequences, min(numSample, len(sequences)))
    steps: int = min(len(s) for s in sample) - windowSize + 1
    kernel: np.ndarray = np.ones(windowSize, dtype=np.float32) / windowSize
    xCoords: np.ndarray = np.arange(steps)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    colors: list[str] = ["#2980b9", "#8e44ad", "#16a085", "#d35400", "#2c3e50", "#27ae60"]

    for idx, prop in enumerate(props):
        ax = axes[idx // 3, idx % 3]
        propDict: dict[str, float] = {k: v.get(prop, 0.0) for k, v in AA_PROPERTIES.items()}
        mat: np.ndarray = np.zeros((len(sample), steps), dtype=np.float32)
        for i, s in enumerate(sample):
            vals: np.ndarray = np.array([propDict.get(c, 0.0) for c in s.upper()], dtype=np.float32)
            traj: np.ndarray = np.convolve(vals, kernel, mode="valid")[:steps]
            mat[i] = traj
            ax.plot(xCoords, traj, color="gray", alpha=0.15, lw=0.7)

        meanTraj: np.ndarray = mat.mean(axis=0)
        stdTraj: np.ndarray = mat.std(axis=0)
        col: str = colors[idx % len(colors)]
        ax.plot(xCoords, meanTraj, color=col, lw=2.5, label=r"Moyenne $\mu$")
        ax.fill_between(xCoords, meanTraj - stdTraj, meanTraj + stdTraj, color=col, alpha=0.25, label=r"$\pm 1\sigma$")
        ax.set_title(f"Trajectoire - {prop.capitalize()} (W={windowSize})")
        ax.set_xlabel("Position i de la fenêtre [i:i+W]")
        ax.set_ylabel("Moyenne sur fenêtre")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper right")

    plt.tight_layout()
    plt.show()
    return fig

def plotTrajectoryClustering(
    sequences: list[str],
    propName: str = "hydropathy",
    nClusters: int = 3,
    windowSize: int = W,
    sampleSize: int = 5000,
) -> plt.Figure:
    """Découvre les modes structuraux sous-jacents par partitionnement des dynamiques séquentielles.

    >>> fig = plotTrajectoryClustering(["ACDEFGHIKL", "DEFGHIKLMN"], propName="hydropathy", nClusters=2, windowSize=5, sampleSize=2)
    """
    assert len(sequences) > 0 and nClusters > 1, "Entrées ou nombre de clusters invalides" # Paramètres corrects
    setSeed(SEED)
    sample: list[str] = random.sample(sequences, min(sampleSize, len(sequences)))
    steps: int = min(len(s) for s in sample) - windowSize + 1
    kernel: np.ndarray = np.ones(windowSize, dtype=np.float32) / windowSize
    propDict: dict[str, float] = {k: v.get(propName, 0.0) for k, v in AA_PROPERTIES.items()}

    mat: np.ndarray = np.zeros((len(sample), steps), dtype=np.float32)
    for i, s in enumerate(sample):
        vals: np.ndarray = np.array([propDict.get(c, 0.0) for c in s.upper()], dtype=np.float32)
        mat[i] = np.convolve(vals, kernel, mode="valid")[:steps]

    km: KMeans = KMeans(n_clusters=nClusters, random_state=SEED, n_init=10)
    labels: np.ndarray = km.fit_predict(mat)

    pca: PCA = PCA(n_components=2, random_state=SEED)
    coords: np.ndarray = pca.fit_transform(mat)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    xCoords: np.ndarray = np.arange(steps)
    palette = sns.color_palette("tab10", nClusters)

    # Profils temporels par cluster
    for k in range(nClusters):
        mask: np.ndarray = (labels == k)
        cMat: np.ndarray = mat[mask]
        cMean: np.ndarray = cMat.mean(axis=0)
        cStd: np.ndarray = cMat.std(axis=0)
        count: int = int(mask.sum())
        pct: float = count / len(sample) * 100.0
        axes[0].plot(xCoords, cMean, color=palette[k], lw=2.2, label=f"Cluster {k+1} (n={count}, {pct:.1f}%)")
        axes[0].fill_between(xCoords, cMean - cStd, cMean + cStd, color=palette[k], alpha=0.18)

    axes[0].set_title(f"Profils moyens par cluster ({propName.capitalize()}, W={windowSize})")
    axes[0].set_xlabel("Position i [i:i+W]")
    axes[0].set_ylabel("Moyenne glissante")
    axes[0].grid(True, linestyle=":", alpha=0.5)
    axes[0].legend()

    # Projection PCA des trajectoires
    for k in range(nClusters):
        mask = (labels == k)
        axes[1].scatter(coords[mask, 0], coords[mask, 1], s=12, alpha=0.6, color=palette[k], label=f"Cluster {k+1}")

    axes[1].set_title(f"Projection 2D des trajectoires (Var expliquée: {pca.explained_variance_ratio_.sum()*100:.1f}%)")
    axes[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    axes[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    axes[1].grid(True, linestyle=":", alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.show()
    return fig

def plotTrajectoryTimeSeriesAnalysis(
    sequences: list[str],
    windowSize: int = W,
    maxLag: int = 35,
) -> plt.Figure:
    """Analyse les corrélations spatiales, mémoires périodiques et volatilités locales.

    >>> fig = plotTrajectoryTimeSeriesAnalysis(["ACDEFGHIKL", "DEFGHIKLMN"], windowSize=5, maxLag=4)
    """
    assert len(sequences) > 0 and maxLag > 0, "Paramètres d'analyse invalides" # Paramètres corrects
    props: list[str] = ["hydropathy", "charge", "volume", "polarity", "weight", "pi"]
    steps: int = min(len(s) for s in sequences) - windowSize + 1
    kernel: np.ndarray = np.ones(windowSize, dtype=np.float32) / windowSize

    meanTrajs: dict[str, np.ndarray] = {}
    stdTrajs: dict[str, np.ndarray] = {}
    for p in props:
        pDict: dict[str, float] = {k: v.get(p, 0.0) for k, v in AA_PROPERTIES.items()}
        mat: np.ndarray = np.zeros((len(sequences), steps), dtype=np.float32)
        for i, s in enumerate(sequences):
            vals: np.ndarray = np.array([pDict.get(c, 0.0) for c in s.upper()], dtype=np.float32)
            mat[i] = np.convolve(vals, kernel, mode="valid")[:steps]
        meanTrajs[p] = mat.mean(axis=0)
        stdTrajs[p] = mat.std(axis=0)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1. Autocorrélation séquentielle (ACF)
    effectiveLag: int = min(maxLag, max(1, steps - 5))
    lags: np.ndarray = np.arange(effectiveLag + 1)
    for p in ["hydropathy", "charge", "volume", "polarity", "pi"]:
        series: np.ndarray = meanTrajs[p] - meanTrajs[p].mean()
        acfVals: list[float] = [1.0 if k == 0 else float(np.corrcoef(series[:-k], series[k:])[0, 1]) for k in lags]
        axes[0].plot(lags, acfVals, marker="o", markersize=2.5, lw=1.5, label=p.capitalize())

    axes[0].axhline(0, color="gray", linestyle="--", alpha=0.7)
    axes[0].set_title(f"Autocorrélation séquentielle (ACF, W={windowSize}, Lag max={effectiveLag})")
    axes[0].set_xlabel("Décalage positionnel (Lag)")
    axes[0].set_ylabel("Autocorrélation")
    axes[0].grid(True, linestyle=":", alpha=0.5)
    axes[0].legend()

    # 2. Corrélation croisée entre propriétés le long de la chaîne
    corrMat: np.ndarray = np.corrcoef([meanTrajs[p] for p in props])
    sns.heatmap(corrMat, xticklabels=props, yticklabels=props, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1, ax=axes[1])
    axes[1].set_title("Corrélation croisée spatiale inter-propriétés")

    # 3. Volatilité (écart-type normalisé par position)
    xCoords: np.ndarray = np.arange(steps)
    for p in ["hydropathy", "charge", "volume", "polarity"]:
        normStd: np.ndarray = stdTrajs[p] / (stdTrajs[p].max() + 1e-12)
        axes[2].plot(xCoords, normStd, lw=1.8, label=p.capitalize())

    axes[2].set_title(f"Volatilité / Hétérogénéité par position (W={windowSize})")
    axes[2].set_xlabel("Position i [i:i+W]")
    axes[2].set_ylabel("Écart-type normalisé [0-1]")
    axes[2].grid(True, linestyle=":", alpha=0.5)
    axes[2].legend()

    plt.tight_layout()
    plt.show()
    return fig

def plotIndividualTrajectories(
    sequences: list[str],
    numSequences: int = 4,
    propNames: list[str] | None = None,
    windowSize: int = W,
    padSteps: int = 25,
) -> plt.Figure:
    """Affiche les profils individuels avec fenêtre W fixe et dépassement de i au-delà de L vers zéro.

    >>> fig = plotIndividualTrajectories(["ACDEFGHIKL", "DEFGHIKLMN"], numSequences=2, windowSize=5, padSteps=5)
    """
    assert len(sequences) > 0 and numSequences > 0, "Paramètres de séquences invalides" # Données requises
    assert windowSize > 0 and padSteps >= 0, "Paramètres de fenêtre invalides" # Fenêtre et padding valides
    setSeed(SEED)
    props: list[str] = propNames or ["hydropathy", "charge", "volume", "polarity"]
    sampleSeqs: list[str] = sequences[:min(numSequences, len(sequences))]
    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    colors: list[str] = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6", "#e67e22"]

    for pIdx, prop in enumerate(props):
        ax = axes[pIdx // 2, pIdx % 2]
        pDict: dict[str, float] = {k: v.get(prop, 0.0) for k, v in AA_PROPERTIES.items()}

        for sIdx, seq in enumerate(sampleSeqs):
            seqLen: int = len(seq)
            vals: np.ndarray = np.array([pDict.get(c, 0.0) for c in seq.upper()], dtype=np.float32)
            padded: np.ndarray = np.pad(vals, (0, windowSize + padSteps), mode="constant", constant_values=0.0)
            kernel: np.ndarray = np.ones(windowSize, dtype=np.float32) / windowSize
            traj: np.ndarray = np.convolve(padded, kernel, mode="valid")[:seqLen + padSteps]
            xCoords: np.ndarray = np.arange(len(traj))
            col: str = colors[sIdx % len(colors)]

            ax.plot(xCoords, traj, color=col, lw=2.0, label=f"Séquence {sIdx+1} (L={seqLen})")
            ax.axvline(seqLen, color=col, linestyle=":", alpha=0.4)

        ax.axhline(0.0, color="black", linestyle="--", alpha=0.6, label="Niveau zéro")
        ax.set_title(f"Trajectoires individuelles - {prop.capitalize()} (W={windowSize})")
        ax.set_xlabel("Position i [i:i+W]")
        ax.set_ylabel("Moyenne glissante")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    plt.show()
    return fig

def plotWindowPropertyDistributions(
    sequences: list[str],
    propNames: list[str] | None = None,
    windowSize: int = W,
    sampleSize: int = 2500,
) -> plt.Figure:
    """Caractérise la distribution des propriétés par fenêtre locale pour calibrer l'output de l'ODE.

    >>> fig = plotWindowPropertyDistributions(["ACDEFGHIKL", "DEFGHIKLMN"], windowSize=5, sampleSize=2)
    """
    assert len(sequences) > 0 and windowSize > 0 and sampleSize > 0, "Paramètres invalides" # Données requises
    setSeed(SEED)
    props: list[str] = propNames or ["hydropathy", "charge", "volume", "polarity", "weight", "pi"]
    sample: list[str] = random.sample(sequences, min(sampleSize, len(sequences)))
    kernel: np.ndarray = np.ones(windowSize, dtype=np.float32) / windowSize

    windowData: dict[str, list[float]] = {p: [] for p in props}
    for seq in sample:
        upperSeq: str = seq.upper()
        for p in props:
            pDict: dict[str, float] = {k: v.get(p, 0.0) for k, v in AA_PROPERTIES.items()}
            vals: np.ndarray = np.array([pDict.get(c, 0.0) for c in upperSeq], dtype=np.float32)
            if len(vals) >= windowSize:
                windowData[p].extend(np.convolve(vals, kernel, mode="valid").tolist())

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    colors: list[str] = ["#3498db", "#9b59b6", "#16a085", "#e67e22", "#2c3e50", "#27ae60"]

    for idx, prop in enumerate(props):
        ax = axes[idx // 3, idx % 3]
        arr: np.ndarray = np.array(windowData[prop], dtype=np.float32)
        meanVal: float = float(arr.mean())
        stdVal: float = float(arr.std())
        col: str = colors[idx % len(colors)]

        sns.histplot(arr, kde=True, color=col, bins=40, ax=ax)
        ax.axvline(meanVal, color="#e74c3c", linestyle="--", lw=2, label=f"Moyenne = {meanVal:.2f}")
        ax.axvline(meanVal - 2 * stdVal, color="#7f8c8d", linestyle=":", label=rf"$\pm 2\sigma$ = [{meanVal-2*stdVal:.2f}, {meanVal+2*stdVal:.2f}]")
        ax.axvline(meanVal + 2 * stdVal, color="#7f8c8d", linestyle=":")

        ax.set_title(f"Distribution par fenêtre - {prop.capitalize()} (W={windowSize})")
        ax.set_xlabel(f"Valeur moyenne sur fenêtre W={windowSize}")
        ax.set_ylabel("Effectif")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    plt.show()
    return fig
