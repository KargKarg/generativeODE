"""Tests unitaires de dimensionnalité des modèles."""
import unittest
import torch
import torch.nn as nn
from genode import SEED, setSeed

def checkModelOutput(model: nn.Module, batchSize: int = 4, seqLen: int = 90, hiddenDim: int = 64) -> torch.Tensor:
    """Valide que le modèle projette une séquence batchée (B, L, 20) vers un état latent (B, H).

    >>> encoder = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(20, 64))
    >>> out = checkModelOutput(lambda x: encoder(x.transpose(1, 2)))
    """
    setSeed(SEED)
    inputTensor: torch.Tensor = torch.randn(batchSize, seqLen, 20) # Tenseur d'entrée (B, L, 20)
    outputTensor: torch.Tensor = model(inputTensor) # Forward pass
    assert isinstance(outputTensor, torch.Tensor), "La sortie doit être un torch.Tensor" # Validation du type
    assert outputTensor.ndim == 2, f"Shape attendue 2D (B, H), obtenu {outputTensor.ndim}D" # Dimension 2D
    assert outputTensor.shape[0] == batchSize, f"Batch size incohérent: attendu {batchSize}, obtenu {outputTensor.shape[0]}" # Taille de batch B
    assert outputTensor.shape[1] == hiddenDim, f"Dimension cachée incohérente: attendu {hiddenDim}, obtenu {outputTensor.shape[1]}" # Dimension latente H
    return outputTensor

def checkSingleSequenceOutput(model: nn.Module, seqLen: int = 90) -> torch.Tensor:
    """Valide qu'une séquence individuelle (L, 20) sans dimension batch renvoie un tenseur (1, L, 20).

    >>> dummyModel = lambda x: (x.unsqueeze(0) if x.ndim == 2 else x)
    >>> out = checkSingleSequenceOutput(dummyModel)
    """
    setSeed(SEED)
    inputTensor: torch.Tensor = torch.randn(seqLen, 20) # Tenseur 2D non-batché (L, 20)
    outputTensor: torch.Tensor = model(inputTensor) # Forward pass
    assert isinstance(outputTensor, torch.Tensor), "La sortie doit être un torch.Tensor" # Validation du type
    assert outputTensor.ndim == 3, f"Shape attendue 3D (1, L, 20), obtenu {outputTensor.ndim}D" # Dimension 3D
    assert outputTensor.shape == (1, seqLen, 20), f"Shape attendue (1, {seqLen}, 20), obtenu {tuple(outputTensor.shape)}" # Format (1, L, 20)
    return outputTensor

def checkPropertyHeadOutput(
    head: nn.Module,
    batchSize: int = 4,
    hiddenDim: int = 64,
    numProps: int = 6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Valide les projections d'état latent batché (B, H) -> (B, P) et isolé (H,) -> (1, P).

    >>> dummyLinear = nn.Linear(64, 6)
    >>> outB, outS = checkPropertyHeadOutput(lambda x: dummyLinear(x.unsqueeze(0) if x.ndim == 1 else x))
    """
    setSeed(SEED)
    # Test batché: (B, H) -> (B, P)
    inputBatched: torch.Tensor = torch.randn(batchSize, hiddenDim)
    outBatched: torch.Tensor = head(inputBatched)
    assert isinstance(outBatched, torch.Tensor), "La sortie batchée doit être un torch.Tensor" # Validation type
    assert outBatched.shape == (batchSize, numProps), f"Shape attendue ({batchSize}, {numProps}), obtenu {tuple(outBatched.shape)}" # Format (B, P)

    # Test non-batché: (H,) -> (1, P)
    inputSingle: torch.Tensor = torch.randn(hiddenDim)
    outSingle: torch.Tensor = head(inputSingle)
    assert isinstance(outSingle, torch.Tensor), "La sortie non-batchée doit être un torch.Tensor" # Validation type
    assert outSingle.shape == (1, numProps), f"Shape attendue (1, {numProps}), obtenu {tuple(outSingle.shape)}" # Format (1, P)

    return outBatched, outSingle

def checkMlpOdeOutput(
    ode: nn.Module,
    batchSize: int = 4,
    numProps: int = 6,
    propDim: int = 6,
    numSteps: int = 150,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Valide l'intégration temporelle continue de propriétés (B, D) vers (B, 150, D) conditionnée par (B, P).

    >>> dummyOde = lambda eff, y: torch.zeros(eff.shape[0] if eff.ndim==2 else 1, 150, y.shape[-1])
    >>> outB, outS = checkMlpOdeOutput(dummyOde)
    """
    setSeed(SEED)
    # Test batché: (B, P) et (B, D) -> (B, 150, D)
    effBatched: torch.Tensor = torch.randn(batchSize, numProps)
    y0Batched: torch.Tensor = torch.randn(batchSize, propDim)
    resBatched = ode(effBatched, y0Batched)
    outBatched: torch.Tensor = resBatched[0] if isinstance(resBatched, tuple) else resBatched
    assert isinstance(outBatched, torch.Tensor), "La sortie batchée doit être un torch.Tensor" # Validation type
    assert outBatched.shape == (batchSize, numSteps, propDim), f"Shape attendue ({batchSize}, {numSteps}, {propDim}), obtenu {tuple(outBatched.shape)}" # Format (B, 150, D)

    # Test non-batché: (P,) et (D,) -> (1, 150, D)
    effSingle: torch.Tensor = torch.randn(numProps)
    y0Single: torch.Tensor = torch.randn(propDim)
    resSingle = ode(effSingle, y0Single)
    outSingle: torch.Tensor = resSingle[0] if isinstance(resSingle, tuple) else resSingle
    assert isinstance(outSingle, torch.Tensor), "La sortie non-batchée doit être un torch.Tensor" # Validation type
    assert outSingle.shape == (1, numSteps, propDim), f"Shape attendue (1, {numSteps}, {propDim}), obtenu {tuple(outSingle.shape)}" # Format (1, 150, D)

    return outBatched, outSingle

class TestModels(unittest.TestCase):
    """Validation des architectures de modèles."""

    def testBatchedEncoderShape(self) -> None:
        # Modèle encodeur de référence (B, L, 20) -> (B, H)
        dummyEncoder: nn.Module = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(20, 64),
        )
        out: torch.Tensor = checkModelOutput(lambda x: dummyEncoder(x.transpose(1, 2)), batchSize=4, seqLen=90, hiddenDim=64)
        assert out.shape == (4, 64), "Sortie attendue de forme (4, 64)" # Vérification de la shape finale

    def testSingleSequenceShape(self) -> None:
        # Modèle séquentiel de référence gérant (L, 20) -> (1, L, 20)
        class DummySequenceModel(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.unsqueeze(0) if x.ndim == 2 else x # Auto-batching (L, 20) -> (1, L, 20)

        seqModel: DummySequenceModel = DummySequenceModel()
        out: torch.Tensor = checkSingleSequenceOutput(seqModel, seqLen=90)
        assert out.shape == (1, 90, 20), "Sortie attendue de forme (1, 90, 20)" # Vérification shape (1, L, 20)

    def testGruUnidirectional(self) -> None:
        from genode import GruEncoder
        encoder: GruEncoder = GruEncoder(inputDim=20, embedDim=32, hiddenDim=64, bidirectional=False)
        outBatched: torch.Tensor = checkModelOutput(encoder, batchSize=4, seqLen=90, hiddenDim=64)
        assert outBatched.shape == (4, 64), "Sortie attendue (4, 64)" # Vérification shape (B, H)
        outSingle: torch.Tensor = encoder(torch.randn(90, 20))
        assert outSingle.shape == (1, 64), "Sortie non-batchée attendue (1, 64)" # Vérification shape (1, H)

    def testGruBidirectional(self) -> None:
        from genode import GruEncoder
        encoder: GruEncoder = GruEncoder(inputDim=20, embedDim=32, hiddenDim=64, bidirectional=True)
        outBatched: torch.Tensor = checkModelOutput(encoder, batchSize=4, seqLen=90, hiddenDim=128)
        assert outBatched.shape == (4, 128), "Sortie attendue (4, 128) soit 2*H" # Vérification shape (B, 2*H)
        outSingle: torch.Tensor = encoder(torch.randn(90, 20))
        assert outSingle.shape == (1, 128), "Sortie non-batchée attendue (1, 128)" # Vérification shape (1, 2*H)

    def testGruWithMaskAndNan(self) -> None:
        from genode import GruEncoder, createProteinDataLoader
        # Test avec DataLoader contenant des séquences de longueurs différentes et des NaNs de padding
        loader = createProteinDataLoader(["A" * 88, "C" * 95], batchSize=2, shuffle=False)
        batch = next(iter(loader))
        onehot: torch.Tensor = batch["onehot"] # type: ignore # Contient des NaNs sur positions 88..94
        mask: torch.Tensor = batch["mask"] # type: ignore

        encoderBidir: GruEncoder = GruEncoder(inputDim=20, embedDim=32, hiddenDim=64, bidirectional=True)
        outBidir: torch.Tensor = encoderBidir(onehot, mask)
        assert outBidir.shape == (2, 128), "Shape attendue (2, 128) pour sortie bidir" # Shape (B, 2*H)
        assert not bool(torch.isnan(outBidir).any().item()), "La sortie bidir ne doit contenir aucun NaN" # Absence de NaN

        encoderUnidir: GruEncoder = GruEncoder(inputDim=20, embedDim=32, hiddenDim=64, bidirectional=False)
        outUnidir: torch.Tensor = encoderUnidir(onehot, mask)
        assert outUnidir.shape == (2, 64), "Shape attendue (2, 64) pour sortie unidir" # Shape (B, H)
        assert not bool(torch.isnan(outUnidir).any().item()), "La sortie unidir ne doit contenir aucun NaN" # Absence de NaN

    def testPropertyHead(self) -> None:
        from genode import PropertyHead
        head: PropertyHead = PropertyHead(hiddenDim=64, numProps=6)
        outBatched, outSingle = checkPropertyHeadOutput(head, batchSize=4, hiddenDim=64, numProps=6)
        assert outBatched.shape == (4, 6), "Sortie attendue (4, 6) pour (B, H) -> (B, P)" # Validation (B, P)
        assert outSingle.shape == (1, 6), "Sortie attendue (1, 6) pour (H,) -> (1, P)" # Validation (1, P)

    def testFourierTimeEmbedding(self) -> None:
        from genode import FourierTimeEmbedding
        embed: FourierTimeEmbedding = FourierTimeEmbedding(numFreqs=8)
        assert embed.outputDim == 17, f"Dimension attendue 17, obtenu {embed.outputDim}" # Dimension features
        t: torch.Tensor = torch.linspace(0.0, 1.0, 10).unsqueeze(-1)
        out: torch.Tensor = embed(t)
        assert out.shape == (10, 17), f"Shape attendue (10, 17), obtenu {out.shape}" # Shape Fourier features
        assert torch.allclose(out[:, 0], t.squeeze(-1)), "La première composante doit être t" # Composante linéaire

    def testParameterDecoder(self) -> None:
        from genode import ContextEncoder
        encoder: ContextEncoder = ContextEncoder(inputDim=64, contextDim=128, numLayers=2)
        outBatched, outSingle = checkPropertyHeadOutput(encoder, batchSize=4, hiddenDim=64, numProps=128)
        assert outBatched.shape == (4, 128), "Sortie attendue (4, 128) via ContextEncoder" # Validation (B, C)
        assert outSingle.shape == (1, 128), "Sortie non-batchée attendue (1, 128)" # Validation (1, C)
        outBatched.sum().backward() # Vérification rétro-propagation des gradients
        assert encoder.net[0].weight.grad is not None, "Gradients requis sur l'entrée" # Flux de gradients

    def testMlpOde(self) -> None:
        from genode import MlpOde
        ode: MlpOde = MlpOde(contextDim=6, propDim=6, hiddenDim=64, numSteps=150)
        outBatched, outSingle = checkMlpOdeOutput(ode, batchSize=4, numProps=6, propDim=6, numSteps=150)
        assert outBatched.shape == (4, 150, 6), "Sortie attendue (4, 150, 6) pour MlpOde" # Validation (B, 150, D)
        assert outSingle.shape == (1, 150, 6), "Sortie non-batchée attendue (1, 150, 6)" # Validation (1, 150, D)
        outBatched.sum().backward() # Rétro-propagation à travers RK4
        assert ode.net[0].weight.grad is not None, "Gradients requis sur le champ de vecteurs" # Flux sur MLP

    def testMlpOdeDynamicContext(self) -> None:
        from genode import MlpOde, interpolateContext
        ode: MlpOde = MlpOde(contextDim=6, propDim=6, hiddenDim=64, numSteps=150, fieldScale=149.0, autonomousContext=False)
        contextTrack: torch.Tensor = torch.randn(4, 150, 6, requires_grad=True)
        y0Batched: torch.Tensor = torch.randn(4, 6)

        # 1. Intégration conditionnée par un contexte dynamique c(t) externe
        traj, _ = ode(contextTrack, y0Batched)
        assert traj.shape == (4, 150, 6), "Shape attendue (4, 150, 6) pour contexte dynamique" # Format (B, 150, D)

        # 2. L'interpolation renvoie exactement les nœuds de la grille
        assert torch.allclose(interpolateContext(contextTrack, 0.0), contextTrack[:, 0]), "t=0 doit rendre la première tranche" # Borne basse
        assert torch.allclose(interpolateContext(contextTrack, 1.0), contextTrack[:, -1]), "t=1 doit rendre la dernière tranche" # Borne haute

        # 3. Rétro-propagation jusqu'aux tranches de contexte
        traj.sum().backward()
        assert contextTrack.grad is not None, "Gradients requis sur les tranches de contexte" # Flux vers c(t)
        assert ode.propNet[0].weight.grad is not None, "Gradients requis sur le champ de vecteurs" # Flux sur MLP

    def testAutonomousAugmentedOde(self) -> None:
        from genode import MlpOde
        ode: MlpOde = MlpOde(contextDim=16, propDim=6, hiddenDim=32, numSteps=150, autonomousContext=True)
        c0: torch.Tensor = torch.randn(2, 16, requires_grad=True)
        y0: torch.Tensor = torch.randn(2, 6, requires_grad=True)

        predY, predC = ode(c0, y0)
        assert predY.shape == (2, 150, 6), "Format (2, 150, 6) attendu pour predY" # Format propriétés
        assert predC.shape == (2, 150, 16), "Format (2, 150, 16) attendu pour predC" # Format contexte autonome
        assert not bool(torch.isnan(predY).any().item()) and not bool(torch.isnan(predC).any().item()), "Aucun NaN" # Absence NaN

        loss = predY.sum() + predC.sum()
        loss.backward()
        assert c0.grad is not None and y0.grad is not None, "Gradients requis sur c0 et y0" # Flux joint
        assert ode.contextNet[0].weight.grad is not None, "Gradients requis sur contextNet" # Flux contextNet
        assert ode.propNet[0].weight.grad is not None, "Gradients requis sur propNet" # Flux propNet

    def testGenerativeOdeModelDynamicContext(self) -> None:
        from genode import GenerativeOdeModel
        model: GenerativeOdeModel = GenerativeOdeModel(
            inputDim=20, embedDim=16, hiddenDim=32, numGruLayers=1,
            numProps=6, propDim=6, contextDim=32, odeHiddenDim=32,
            odeLayers=2, numOdeSteps=150, useDynamicContext=True, autonomousContext=True,
        )
        x: torch.Tensor = torch.randn(2, 85, 20)
        mask: torch.Tensor = torch.ones(2, 150, dtype=torch.bool)
        predY, ctx, cTeacher = model(x, mask=mask, returnTeacher=True)
        assert predY.shape == (2, 150, 6), "Format (B, 150, 6) attendu pour predY" # Format trajectoire
        assert ctx.shape == (2, 150, 32), "Format (B, 150, 32) attendu pour contexte dynamique" # Format contexte
        assert cTeacher.shape == (2, 150, 32), "Format (B, 150, 32) attendu pour enseignant" # Format teacher
        assert not bool(torch.isnan(predY).any().item()), "Aucun NaN toléré dans predY" # Absence NaN

if __name__ == "__main__":
    unittest.main()
