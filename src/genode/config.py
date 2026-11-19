"""Configuration globale, reproductibilité et descripteurs physico-chimiques."""
import os
import random
import numpy as np
import torch

SEED: int = 42
DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
W: int = 4

AA_ORDER: list[str] = list("ACDEFGHIKLMNPQRSTVWY")

PROPERTY_NAMES: list[str] = [
    "hydropathy",
    "weight",
    "pi",
    "charge",
    "volume",
    "polarity",
]

# Moyennes et écarts-types globaux calculés sur les fenêtres glissantes
PROPERTY_STATS: dict[str, dict[str, float]] = {
    "hydropathy": {"mean": -0.3872, "std": 0.9012},
    "weight": {"mean": 132.8405, "std": 8.5221},
    "pi": {"mean": 6.1518, "std": 0.6117},
    "charge": {"mean": -0.0036, "std": 0.1627},
    "volume": {"mean": 139.3376, "std": 11.1406},
    "polarity": {"mean": 8.7250, "std": 0.7286},
}

AA_CLASSES: dict[str, str] = {
    "A": "Aliphatique", "V": "Aliphatique", "I": "Aliphatique", "L": "Aliphatique", "M": "Aliphatique",
    "F": "Aromatique", "W": "Aromatique", "Y": "Aromatique",
    "S": "Polaire", "T": "Polaire", "N": "Polaire", "Q": "Polaire",
    "K": "Basique (+)", "R": "Basique (+)", "H": "Basique (+)",
    "D": "Acide (-)", "E": "Acide (-)",
    "G": "Spécial", "P": "Spécial", "C": "Spécial", "X": "Inconnu",
}

CLASS_COLORS: dict[str, str] = {
    "Aliphatique": "#3498db",
    "Aromatique": "#2ecc71",
    "Polaire": "#9b59b6",
    "Basique (+)": "#e67e22",
    "Acide (-)": "#e74c3c",
    "Spécial": "#1abc9c",
    "Inconnu": "#95a5a6",
}

AA_PROPERTIES: dict[str, dict[str, float]] = {
    "A": {"hydropathy": 1.8, "weight": 89.09, "pi": 6.00, "charge": 0.0, "volume": 88.6, "polarity": 8.1},
    "C": {"hydropathy": 2.5, "weight": 121.16, "pi": 5.07, "charge": 0.0, "volume": 108.5, "polarity": 5.5},
    "D": {"hydropathy": -3.5, "weight": 133.10, "pi": 2.77, "charge": -1.0, "volume": 111.1, "polarity": 13.0},
    "E": {"hydropathy": -3.5, "weight": 147.13, "pi": 3.22, "charge": -1.0, "volume": 138.4, "polarity": 12.3},
    "F": {"hydropathy": 2.8, "weight": 165.19, "pi": 5.48, "charge": 0.0, "volume": 189.9, "polarity": 5.2},
    "G": {"hydropathy": -0.4, "weight": 75.07, "pi": 5.97, "charge": 0.0, "volume": 60.1, "polarity": 9.0},
    "H": {"hydropathy": -3.2, "weight": 155.16, "pi": 7.59, "charge": 0.1, "volume": 153.2, "polarity": 10.4},
    "I": {"hydropathy": 4.5, "weight": 131.17, "pi": 6.02, "charge": 0.0, "volume": 166.7, "polarity": 5.2},
    "K": {"hydropathy": -3.9, "weight": 146.19, "pi": 9.74, "charge": 1.0, "volume": 168.6, "polarity": 11.3},
    "L": {"hydropathy": 3.8, "weight": 131.17, "pi": 5.98, "charge": 0.0, "volume": 166.7, "polarity": 4.9},
    "M": {"hydropathy": 1.9, "weight": 149.21, "pi": 5.74, "charge": 0.0, "volume": 162.9, "polarity": 5.7},
    "N": {"hydropathy": -3.5, "weight": 132.12, "pi": 5.41, "charge": 0.0, "volume": 114.1, "polarity": 11.6},
    "P": {"hydropathy": -1.6, "weight": 115.13, "pi": 6.30, "charge": 0.0, "volume": 112.7, "polarity": 8.0},
    "Q": {"hydropathy": -3.5, "weight": 146.15, "pi": 5.65, "charge": 0.0, "volume": 143.8, "polarity": 10.5},
    "R": {"hydropathy": -4.5, "weight": 174.20, "pi": 10.76, "charge": 1.0, "volume": 173.4, "polarity": 10.5},
    "S": {"hydropathy": -0.8, "weight": 105.09, "pi": 5.68, "charge": 0.0, "volume": 89.0, "polarity": 9.2},
    "T": {"hydropathy": -0.7, "weight": 119.12, "pi": 5.60, "charge": 0.0, "volume": 116.1, "polarity": 8.6},
    "V": {"hydropathy": 4.2, "weight": 117.15, "pi": 5.96, "charge": 0.0, "volume": 140.0, "polarity": 5.9},
    "W": {"hydropathy": -0.9, "weight": 204.23, "pi": 5.89, "charge": 0.0, "volume": 227.8, "polarity": 5.4},
    "Y": {"hydropathy": -1.3, "weight": 181.19, "pi": 5.66, "charge": 0.0, "volume": 193.6, "polarity": 6.2},
    "X": {"hydropathy": 0.0, "weight": 110.00, "pi": 6.00, "charge": 0.0, "volume": 140.0, "polarity": 8.0},
}

# Dictionnaires par propriété
AA_HYDROPATHY: dict[str, float] = {k: v["hydropathy"] for k, v in AA_PROPERTIES.items()}
AA_WEIGHTS: dict[str, float] = {k: v["weight"] for k, v in AA_PROPERTIES.items()}
AA_PI: dict[str, float] = {k: v["pi"] for k, v in AA_PROPERTIES.items()}
AA_CHARGES: dict[str, float] = {k: v["charge"] for k, v in AA_PROPERTIES.items()}
AA_VOLUMES: dict[str, float] = {k: v["volume"] for k, v in AA_PROPERTIES.items()}
AA_POLARITY: dict[str, float] = {k: v["polarity"] for k, v in AA_PROPERTIES.items()}

# Matrice de descripteurs ordonnée (20x6)
AA_PROPERTY_MATRIX: np.ndarray = np.array(
    [[AA_PROPERTIES[aa][p] for p in PROPERTY_NAMES] for aa in AA_ORDER],
    dtype=np.float32,
)

def setSeed(seedVal: int = SEED) -> None:
    """Garantit la stricte reproductibilité des tirages sur tous les sous-systèmes.

    >>> setSeed(42)
    """
    assert isinstance(seedVal, int) and seedVal >= 0, "seedVal doit être un entier positif pour garantir un hachage stable" # Validation de la graine
    random.seed(seedVal)
    np.random.seed(seedVal)
    torch.manual_seed(seedVal)
    os.environ["PYTHONHASHSEED"] = str(seedVal)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seedVal)

def getAaProperties(aaChar: str) -> dict[str, float]:
    """Fournit les descripteurs biophysiques d'un résidu pour l'espace d'état continu.

    >>> props = getAaProperties("A")
    """
    assert isinstance(aaChar, str) and len(aaChar) == 1, "aaChar doit être un unique résidu" # Validation du format
    assert (key := aaChar.upper()) in AA_PROPERTIES, f"Résidu inconnu: {aaChar}" # Validation de la présence
    return AA_PROPERTIES[key]
