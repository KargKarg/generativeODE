"""Architectures neuronales pour l'encodage et la modélisation de séquences protéiques."""
import numpy as np
import torch
import torch.nn as nn
from torchdiffeq import odeint, odeint_adjoint

class GruEncoder(nn.Module):
    """Encode une séquence one-hot en représentation latente continue via récurrence GRU.

    >>> encoder = GruEncoder(inputDim=20, embedDim=32, hiddenDim=64, bidirectional=True)
    >>> x = torch.randn(2, 80, 20)
    >>> h = encoder(x)
    """

    def __init__(
        self,
        inputDim: int = 20,
        embedDim: int = 32,
        hiddenDim: int = 64,
        numLayers: int = 1,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        assert inputDim > 0 and embedDim > 0 and hiddenDim > 0, "Dimensions strictement positives requises" # Dimensions positives
        assert numLayers > 0, "Au moins une couche récurrente requise" # Couches valides
        self.inputDim: int = inputDim
        self.embedDim: int = embedDim
        self.hiddenDim: int = hiddenDim
        self.bidirectional: bool = bidirectional
        self.outputDim: int = hiddenDim * (2 if bidirectional else 1)

        # Projection continue pour les représentations one-hot
        self.embedding: nn.Linear = nn.Linear(inputDim, embedDim)
        # Unité récurrente GRU
        self.gru: nn.GRU = nn.GRU(
            embedDim,
            hiddenDim,
            num_layers=numLayers,
            batch_first=True,
            bidirectional=bidirectional,
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        returnStates: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Projette la séquence vers le dernier état caché (B, H) ou (B, 2*H) sans contamination NaN.

        Avec returnStates, renvoie également les états par position (B, L, 2*H) alimentant le contexte dynamique c(t).

        >>> encoder = GruEncoder(bidirectional=False)
        >>> h = encoder(torch.randn(4, 90, 20), mask=torch.ones(4, 90, dtype=torch.bool))
        >>> h, states = encoder(torch.randn(4, 90, 20), returnStates=True)
        """
        assert isinstance(x, torch.Tensor), "x doit être un torch.Tensor" # Validation type
        assert x.ndim in (2, 3), f"Tenseur attendu 2D ou 3D, reçu {x.ndim}D" # Dimension valide
        assert x.shape[-1] == self.inputDim, f"Dernière dimension attendue {self.inputDim}, obtenu {x.shape[-1]}" # Caractéristiques

        # Gestion format non-batché (L, 20) -> (1, L, 20)
        t: torch.Tensor = x.unsqueeze(0) if x.ndim == 2 else x
        m: torch.Tensor | None = (mask.unsqueeze(0) if mask.ndim == 1 else mask) if mask is not None else None

        # Nettoyage des NaN de padding pour projection d'embedding
        isNan: torch.Tensor = torch.isnan(t).any(dim=-1)
        tClean: torch.Tensor = torch.nan_to_num(t, nan=0.0)
        embedded: torch.Tensor = self.embedding(tClean)

        # Résolution des longueurs effectives sans padding
        if m is not None:
            lengths: torch.Tensor = (
                m.sum(dim=-1).long()
                if m.shape[1] == t.shape[1]
                else ((~isNan).sum(dim=-1).long() if isNan.any() else m.sum(dim=-1).clamp(max=t.shape[1]).long())
            )
        else:
            lengths: torch.Tensor = (~isNan).sum(dim=-1).long() if isNan.any() else torch.full((t.shape[0],), t.shape[1], dtype=torch.long)

        lengthsCpu: torch.Tensor = lengths.clamp(min=1).cpu()

        # Recurrence packée ignorant le padding et évitant la propagation de NaN
        packed = nn.utils.rnn.pack_padded_sequence(embedded, lengthsCpu, batch_first=True, enforce_sorted=False)
        packedOutput, hN = self.gru(packed)

        # Concaténation des deux sens si bidirectionnel
        finalState: torch.Tensor = torch.cat([hN[-2], hN[-1]], dim=-1) if self.bidirectional else hN[-1]
        if not returnStates:
            return finalState

        # Dépaquetage des états par position, à zéro sur le padding
        seqStates, _ = nn.utils.rnn.pad_packed_sequence(packedOutput, batch_first=True, total_length=t.shape[1])
        return finalState, seqStates

class PropertyHead(nn.Module):
    """Mappe un vecteur latent (B, H) ou (H,) vers un profil de propriétés cibles (B, P) ou (1, P).

    >>> head = PropertyHead(hiddenDim=64, numProps=6)
    >>> p = head(torch.randn(4, 64))
    """

    def __init__(self, hiddenDim: int = 64, numProps: int = 6) -> None:
        super().__init__()
        assert hiddenDim > 0 and numProps > 0, "Dimensions strictement positives requises" # Dimensions positives
        self.hiddenDim: int = hiddenDim
        self.numProps: int = numProps
        self.proj: nn.Linear = nn.Linear(hiddenDim, numProps)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Projette l'état latent vers l'espace des propriétés continues.

        >>> head = PropertyHead(hiddenDim=64, numProps=6)
        >>> out = head(torch.randn(64))
        """
        assert isinstance(h, torch.Tensor), "h doit être un torch.Tensor" # Validation type
        assert h.ndim in (1, 2), f"Tenseur attendu 1D ou 2D, reçu {h.ndim}D" # Dimension valide
        assert h.shape[-1] == self.hiddenDim, f"Dimension cachée attendue {self.hiddenDim}, obtenu {h.shape[-1]}" # Caractéristiques
        return self.proj(h.unsqueeze(0) if h.ndim == 1 else h) # Auto-batching (H,) -> (1, H) -> (1, P)

class ContextEncoder(nn.Module):
    """Projette l'état latent récurrent (B, H) vers un embedding de contexte continu (B, C).

    >>> encoder = ContextEncoder(inputDim=256, contextDim=128)
    >>> ctx = encoder(torch.randn(4, 256))
    """

    def __init__(
        self,
        inputDim: int = 256,
        contextDim: int = 128,
        numLayers: int = 2,
    ) -> None:
        super().__init__()
        assert inputDim > 0 and contextDim > 0, "Dimensions strictement positives requises" # Validation dimensions
        assert numLayers >= 1, "Structure MLP valide requise" # Structure MLP
        self.inputDim: int = inputDim
        self.contextDim: int = contextDim

        layers: list[nn.Module] = [nn.Linear(inputDim, contextDim), nn.SiLU()]
        for _ in range(numLayers - 1):
            layers.extend([nn.Linear(contextDim, contextDim), nn.SiLU()])
        self.net: nn.Sequential = nn.Sequential(*layers)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Projette l'état latent (B, H), (H,) ou (B, L, H) vers l'embedding de contexte.

        >>> encoder = ContextEncoder(inputDim=256, contextDim=128)
        >>> out = encoder(torch.randn(256))
        >>> outSeq = encoder(torch.randn(2, 80, 256))
        """
        assert isinstance(h, torch.Tensor), "h doit être un torch.Tensor" # Validation type
        assert h.ndim in (1, 2, 3), f"Tenseur attendu 1D, 2D ou 3D, reçu {h.ndim}D" # Dimension valide
        assert h.shape[-1] == self.inputDim, f"Dimension cachée attendue {self.inputDim}, obtenu {h.shape[-1]}" # Caractéristiques

        if h.ndim == 1:
            return self.net(h.unsqueeze(0))
        if h.ndim == 3:
            bSize, seqLen, hiddenDim = h.shape
            return self.net(h.reshape(bSize * seqLen, hiddenDim)).reshape(bSize, seqLen, self.contextDim)
        return self.net(h)

ParameterDecoder = ContextEncoder

class FourierTimeEmbedding(nn.Module):
    """Projette une coordonnée temporelle scalaire t en features de Fourier pour surmonter le biais spectral.

    >>> embed = FourierTimeEmbedding(numFreqs=8)
    >>> tFeat = embed(torch.linspace(0, 1, 10).unsqueeze(-1))
    """

    def __init__(self, numFreqs: int = 8) -> None:
        super().__init__()
        assert numFreqs >= 1, "Au moins une fréquence requise" # Fréquences positives
        self.numFreqs: int = numFreqs
        self.outputDim: int = 1 + 2 * numFreqs
        self.register_buffer("freqs", (2.0 ** torch.arange(numFreqs, dtype=torch.float32)) * float(np.pi))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Projette t de shape (..., 1) vers (..., 1 + 2*numFreqs)."""
        assert isinstance(t, torch.Tensor), "t doit être un torch.Tensor" # Validation type
        assert t.shape[-1] == 1, f"Dernière dimension attendue 1, reçu {t.shape[-1]}" # Dimension scalaire
        args: torch.Tensor = t * self.freqs # Modulation dyadique
        return torch.cat([t, torch.sin(args), torch.cos(args)], dim=-1)

def interpolateContext(context: torch.Tensor, t: float | torch.Tensor) -> torch.Tensor:
    """Interpole linéairement le contexte dynamique (B, T, C) à l'instant continu t de [0, 1].

    Garantit la continuité du champ de vecteurs entre les nœuds de la grille, condition
    nécessaire à l'intégration RK4 (évaluations aux points milieux) et à l'échantillonnage hors-grille.

    >>> ctx = torch.randn(2, 150, 8)
    >>> cT = interpolateContext(ctx, 0.5)
    """
    assert isinstance(context, torch.Tensor), "context doit être un torch.Tensor" # Validation type
    assert context.ndim == 3, f"Tenseur 3D attendu (B, T, C), reçu {context.ndim}D" # Dimension valide
    numSteps: int = context.shape[1]
    assert numSteps > 1, "Au moins deux tranches de contexte requises pour interpoler" # Grille interpolable

    position: float = float(t) * (numSteps - 1) # Position continue sur la grille des fenêtres
    lowIdx: int = min(max(int(position), 0), numSteps - 2) # Encadrement strict dans la grille
    weight: float = position - lowIdx
    return torch.lerp(context[:, lowIdx], context[:, lowIdx + 1], weight)

class MlpOde(nn.Module):
    """Intègre les propriétés biophysiques et le contexte par système différentiel autonome augmenté.

    >>> ode = MlpOde(contextDim=128, propDim=6, hiddenDim=64, numSteps=150, numLayers=3, method="rk4")
    >>> ctx0 = torch.randn(4, 128)
    >>> y0 = torch.randn(4, 6)
    >>> predY, predC = ode(ctx0, y0)
    """

    def __init__(
        self,
        contextDim: int = 128,
        propDim: int = 6,
        hiddenDim: int = 64,
        numSteps: int = 150,
        numLayers: int = 3,
        numFreqs: int = 8,
        method: str = "rk4",
        adjoint: bool = False,
        rtol: float = 1e-5,
        atol: float = 1e-5,
        fieldScale: float = 1.0,
        autonomousContext: bool = True,
        **kwargs: object,
    ) -> None:
        super().__init__()
        cDim: int = int(kwargs.get("numProps", contextDim)) if "numProps" in kwargs and "contextDim" not in kwargs else contextDim
        assert cDim > 0 and propDim > 0 and hiddenDim > 0, "Dimensions strictement positives requises" # Dimensions positives
        assert numSteps > 1 and numLayers >= 1 and numFreqs >= 1, "Paramètres réseau valides requis" # Paramètres réseau
        self.contextDim: int = cDim
        self.propDim: int = propDim
        self.hiddenDim: int = hiddenDim
        self.numSteps: int = numSteps
        self.numLayers: int = numLayers
        self.numFreqs: int = numFreqs
        self.method: str = method
        self.adjoint: bool = adjoint
        self.rtol: float = rtol
        self.atol: float = atol
        self.autonomousContext: bool = autonomousContext
        # Adimensionnalisation: sur t de [0, 1] et T pas, dy/dt vaut (T-1) fois l'écart entre pas
        self.fieldScale: float = float(numSteps - 1) if fieldScale <= 0.0 else fieldScale

        self.timeEmbedding: FourierTimeEmbedding = FourierTimeEmbedding(numFreqs=numFreqs)

        # 1. Champ de dynamique autonome du contexte latent: dc/dt = fc(c, gamma(t))
        cInDim: int = self.contextDim + self.timeEmbedding.outputDim
        layersC: list[nn.Module] = [nn.Linear(cInDim, hiddenDim), nn.SiLU()]
        for _ in range(numLayers - 1):
            layersC.extend([nn.Linear(hiddenDim, hiddenDim), nn.SiLU()])
        layersC.append(nn.Linear(hiddenDim, self.contextDim))
        self.contextNet: nn.Sequential = nn.Sequential(*layersC)
        nn.init.zeros_(self.contextNet[-1].weight)
        nn.init.zeros_(self.contextNet[-1].bias)

        # 2. Champ d'émission des propriétés biophysiques: dy/dt = fy(y, c, gamma(t))
        pInDim: int = propDim + self.contextDim + self.timeEmbedding.outputDim
        layersP: list[nn.Module] = [nn.Linear(pInDim, hiddenDim), nn.SiLU()]
        for _ in range(numLayers - 1):
            layersP.extend([nn.Linear(hiddenDim, hiddenDim), nn.SiLU()])
        layersP.append(nn.Linear(hiddenDim, propDim))
        self.propNet: nn.Sequential = nn.Sequential(*layersP)
        nn.init.zeros_(self.propNet[-1].weight)
        nn.init.zeros_(self.propNet[-1].bias)
        self.net: nn.Sequential = self.propNet # Rétro-compatibilité

    def forward(self, context: torch.Tensor, y0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        """Intègre les trajectoires de 0 à 1 via torchdiffeq et renvoie (predY, predContext).

        >>> ode = MlpOde(contextDim=6)
        >>> predY, predC = ode(torch.randn(6), torch.randn(6))
        >>> predY, predC = ode(torch.randn(2, 150, 6), torch.randn(2, 6))
        """
        assert isinstance(context, torch.Tensor) and isinstance(y0, torch.Tensor), "Tenseurs requis" # Validation types
        assert context.ndim in (1, 2, 3) and y0.ndim in (1, 2), "Tenseurs 1D, 2D ou 3D requis" # Dimensions attendues
        assert context.shape[-1] == self.contextDim, f"Dimension contexte {context.shape[-1]} != {self.contextDim}" # Contexte
        assert y0.shape[-1] == self.propDim, f"Dimension propriétés {y0.shape[-1]} != {self.propDim}" # Dimension y0

        ctx: torch.Tensor = context.unsqueeze(0) if context.ndim == 1 else context
        yCurr: torch.Tensor = y0.unsqueeze(0) if y0.ndim == 1 else y0
        assert ctx.shape[0] == yCurr.shape[0], f"Taille de batch incohérente: {ctx.shape[0]} vs {yCurr.shape[0]}" # Cohérence batch

        batchSize: int = yCurr.shape[0]
        tSpan: torch.Tensor = torch.linspace(0.0, 1.0, self.numSteps, device=yCurr.device, dtype=yCurr.dtype)
        solverFunc = odeint_adjoint if self.adjoint else odeint

        if self.autonomousContext:
            # État joint augmenté z(t) = [y(t), c(t)] intégré en roue libre depuis z(0)
            c0: torch.Tensor = ctx[:, 0, :] if ctx.ndim == 3 else ctx
            z0: torch.Tensor = torch.cat([yCurr, c0], dim=-1) # (B, P + C)

            def odeJointFunc(t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
                yStep: torch.Tensor = z[:, :self.propDim]
                cStep: torch.Tensor = z[:, self.propDim:]
                tTensor: torch.Tensor = torch.full((batchSize, 1), fill_value=float(t), device=z.device, dtype=z.dtype)
                tFeat: torch.Tensor = self.timeEmbedding(tTensor)
                dc: torch.Tensor = self.contextNet(torch.cat([cStep, tFeat], dim=-1)) * self.fieldScale
                dy: torch.Tensor = self.propNet(torch.cat([yStep, cStep, tFeat], dim=-1)) * self.fieldScale
                return torch.cat([dy, dc], dim=-1)

            zTrajectory: torch.Tensor = solverFunc(odeJointFunc, z0, tSpan, method=self.method, rtol=self.rtol, atol=self.atol)
            zTrajBatched: torch.Tensor = zTrajectory.transpose(0, 1) # (B, T, P + C)
            return zTrajBatched[:, :, :self.propDim], zTrajBatched[:, :, self.propDim:]

        # Mode non-autonome guidé par contexte externe
        isDynamic: bool = ctx.ndim == 3
        def odeFunc(t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            tTensor: torch.Tensor = torch.full((batchSize, 1), fill_value=float(t), device=y.device, dtype=y.dtype)
            tFeat: torch.Tensor = self.timeEmbedding(tTensor)
            ctxStep: torch.Tensor = interpolateContext(ctx, t) if isDynamic else ctx
            return self.propNet(torch.cat([y, ctxStep, tFeat], dim=-1)) * self.fieldScale

        trajectory: torch.Tensor = solverFunc(odeFunc, yCurr, tSpan, method=self.method, rtol=self.rtol, atol=self.atol)
        return trajectory.transpose(0, 1), ctx

class GenerativeOdeModel(nn.Module):
    """Modèle génératif de novo par intégration conjointe des propriétés et du contexte latent.

    >>> model = GenerativeOdeModel(useDynamicContext=True)
    >>> predY, predC = model(torch.randn(2, 90, 20))
    """

    def __init__(
        self,
        inputDim: int = 20,
        embedDim: int = 128,
        hiddenDim: int = 256,
        numGruLayers: int = 3,
        numProps: int = 6,
        propDim: int = 6,
        numOdeSteps: int = 150,
        bidirectional: bool = True,
        contextDim: int = 256,
        contextLayers: int = 2,
        odeHiddenDim: int = 256,
        odeLayers: int = 4,
        numFreqs: int = 8,
        odeMethod: str = "rk4",
        useDynamicContext: bool = True,
        autonomousContext: bool = True,
        fieldScale: float = 1.0,
        **kwargs: object,
    ) -> None:
        super().__init__()
        self.contextDim: int = contextDim
        self.propDim: int = propDim
        self.numOdeSteps: int = numOdeSteps
        self.useDynamicContext: bool = useDynamicContext
        self.autonomousContext: bool = autonomousContext
        self.encoder: GruEncoder = GruEncoder(
            inputDim=inputDim,
            embedDim=embedDim,
            hiddenDim=hiddenDim,
            numLayers=numGruLayers,
            bidirectional=bidirectional,
        )
        self.contextHead: ContextEncoder = ContextEncoder(
            inputDim=self.encoder.outputDim,
            contextDim=contextDim,
            numLayers=contextLayers,
        )
        self.decoder: ContextEncoder = self.contextHead # Alias
        self.initHead: nn.Sequential = nn.Sequential(
            nn.Linear(self.encoder.outputDim, odeHiddenDim),
            nn.SiLU(),
            nn.Linear(odeHiddenDim, propDim),
        )
        self.ode: MlpOde = MlpOde(
            contextDim=contextDim,
            propDim=propDim,
            hiddenDim=odeHiddenDim,
            numSteps=numOdeSteps,
            numLayers=odeLayers,
            numFreqs=numFreqs,
            method=odeMethod,
            autonomousContext=autonomousContext,
            fieldScale=fieldScale,
        )

    def buildDynamicContext(self, seqStates: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Projette les états par position (B, L, 2*H) vers le contexte dynamique (B, T, C) aligné sur les fenêtres.

        La fenêtre i débutant au résidu i, la tranche i du contexte reçoit l'état du résidu i.

        >>> model = GenerativeOdeModel(contextDim=16, numOdeSteps=150)
        >>> ctx = model.buildDynamicContext(torch.randn(2, 90, model.encoder.outputDim))
        """
        assert isinstance(seqStates, torch.Tensor), "seqStates doit être un torch.Tensor" # Validation type
        assert seqStates.ndim == 3, f"Tenseur 3D attendu (B, L, 2*H), reçu {seqStates.ndim}D" # Dimension valide
        batchSize, seqLen, _ = seqStates.shape

        # Projection position par position via ContextEncoder
        ctxSeq: torch.Tensor = self.contextHead(seqStates)

        # Alignement sur l'horizon fixe T des pas d'intégration
        context: torch.Tensor = torch.zeros(
            batchSize, self.numOdeSteps, self.contextDim,
            device=ctxSeq.device, dtype=ctxSeq.dtype,
        )
        numCopied: int = min(seqLen, self.numOdeSteps)
        context[:, :numCopied] = ctxSeq[:, :numCopied]

        # Extinction hors zone valide, en miroir de l'extinction de la cible
        if mask is not None:
            m: torch.Tensor = mask if mask.shape[1] == self.numOdeSteps else torch.zeros(batchSize, self.numOdeSteps, dtype=torch.bool, device=mask.device)
            if mask.shape[1] != self.numOdeSteps:
                m[:, :min(mask.shape[1], self.numOdeSteps)] = mask[:, :min(mask.shape[1], self.numOdeSteps)]
            context = context * m.unsqueeze(-1).to(dtype=context.dtype)
        return context

    def forward(
        self,
        x: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        y0: torch.Tensor | None = None,
        c0: torch.Tensor | None = None,
        returnTeacher: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exécute l'intégration autonome de z(t) = [y(t), c(t)] et renvoie (predY, predC) ou (predY, predC, cTarget).

        >>> model = GenerativeOdeModel()
        >>> predY, ctx = model(torch.randn(1, 90, 20))
        """
        assert x is not None or c0 is not None, "Au moins la séquence x ou le germe c0 requis" # Entrée requise
        cTarget: torch.Tensor | None = None

        if x is not None:
            h, seqStates = self.encoder(x, mask=mask, returnStates=True)
            if self.useDynamicContext:
                cTarget = self.buildDynamicContext(seqStates, mask=mask)
                initC: torch.Tensor = c0 if c0 is not None else cTarget[:, 0, :]
            else:
                initC = c0 if c0 is not None else self.contextHead(h)
            initY: torch.Tensor = y0 if y0 is not None else self.initHead(seqStates[:, 0, :])
        else:
            assert c0 is not None, "c0 requis si x est absent pour génération autonome" # Germe latent
            initC = c0
            initY = y0 if y0 is not None else torch.zeros(c0.shape[0], self.propDim, device=c0.device, dtype=c0.dtype)

        res = self.ode(initC if self.autonomousContext else (cTarget if cTarget is not None else initC), initY)
        predY, predC = res if isinstance(res, tuple) else (res, initC)

        if returnTeacher and cTarget is not None:
            return predY, predC, cTarget
        return predY, predC
