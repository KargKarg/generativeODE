"""Tests fonctionnels du projet."""
import unittest
import torch
from genode import SEED, setSeed

class TestConfig(unittest.TestCase):
    """Vérification de la configuration initiale."""

    def testSetSeed(self) -> None:
        setSeed(SEED)
        randA: torch.Tensor = torch.rand(2)
        setSeed(SEED)
        randB: torch.Tensor = torch.rand(2)
        assert torch.equal(randA, randB), "Les tirages doivent être identiques après setSeed" # Reproductibilité stricte

    def testAaProperties(self) -> None:
        from genode import AA_ORDER, PROPERTY_NAMES, AA_PROPERTY_MATRIX, getAaProperties
        assert AA_PROPERTY_MATRIX.shape == (20, 6), "La matrice doit être de dimension 20x6" # Shape de la matrice
        propAla: dict[str, float] = getAaProperties("A")
        assert propAla["hydropathy"] == 1.8, "Score hydropathie de Ala attendu à 1.8" # Propriété attendue
        assert len(PROPERTY_NAMES) == 6, "6 descripteurs physico-chimiques attendus" # Nombre de descripteurs

class TestTrajectories(unittest.TestCase):
    """Vérification des calculs de trajectoires par fenêtre glissante W."""

    def testComputeTrajectory(self) -> None:
        import numpy as np
        from genode import W, computePropertyTrajectory, computeTrajectoryMatrix
        seq: str = "A" * (W + 10)
        traj: np.ndarray = computePropertyTrajectory(seq, propName="hydropathy", windowSize=W)
        expectedLen: int = len(seq) - W + 1
        assert len(traj) == expectedLen, f"Longueur attendue {expectedLen}, obtenu {len(traj)}" # Longueur de trajectoire
        assert np.allclose(traj, 1.8), "La trajectoire d'une chaîne pure A doit valoir 1.8" # Invariance de moyenne

    def testTrajectoryMatrix(self) -> None:
        import numpy as np
        from genode import W, computeTrajectoryMatrix
        seqs: list[str] = ["A" * (W + 5), "C" * (W + 5)]
        mat: np.ndarray = computeTrajectoryMatrix(seqs, propName="hydropathy", windowSize=W)
        expectedSteps: int = min(len(s) for s in seqs) - W + 1
        assert mat.shape == (2, expectedSteps), f"Shape attendue (2, {expectedSteps}), obtenu {mat.shape}" # Dimensions matrice

if __name__ == "__main__":
    unittest.main()
