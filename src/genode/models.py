"""Architectures neuronales pour l'encodage et la modélisation de séquences protéiques."""
import numpy as np
import torch
import torch.nn as nn
from torchdiffeq import odeint, odeint_adjoint
from genode.config import PROPERTY_NAMES, PROPERTY_STATS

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

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Projette la séquence vers le dernier état caché (B, H) ou (B, 2*H) sans contamination NaN.

        >>> encoder = GruEncoder(bidirectional=False)
        >>> h = encoder(torch.randn(4, 90, 20), mask=torch.ones(4, 90, dtype=torch.bool))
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
        _, hN = self.gru(packed)

        # Concaténation des deux sens si bidirectionnel
        return torch.cat([hN[-2], hN[-1]], dim=-1) if self.bidirectional else hN[-1]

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
        """Projette l'état latent (B, H) ou (H,) vers l'embedding de contexte (B, C) ou (1, C).

        >>> encoder = ContextEncoder(inputDim=256, contextDim=128)
        >>> out = encoder(torch.randn(256))
        """
        assert isinstance(h, torch.Tensor), "h doit être un torch.Tensor" # Validation type
        assert h.ndim in (1, 2), f"Tenseur attendu 1D ou 2D, reçu {h.ndim}D" # Dimension valide
        assert h.shape[-1] == self.inputDim, f"Dimension cachée attendue {self.inputDim}, obtenu {h.shape[-1]}" # Caractéristiques

        t: torch.Tensor = h.unsqueeze(0) if h.ndim == 1 else h # Auto-batching (H,) -> (1, H)
        return self.net(t)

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

class MlpOde(nn.Module):
    """Intègre les propriétés biophysiques continues par champ de vecteurs neural conditionné par contexte.

    >>> ode = MlpOde(contextDim=128, propDim=6, hiddenDim=64, numSteps=150, numLayers=3, method="rk4")
    >>> ctx = torch.randn(4, 128)
    >>> y0 = torch.randn(4, 6)
    >>> traj = ode(ctx, y0)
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

        self.timeEmbedding: FourierTimeEmbedding = FourierTimeEmbedding(numFreqs=numFreqs)
        inDim: int = propDim + self.contextDim + self.timeEmbedding.outputDim

        # Champ de vecteurs neural profond: dy/dt = f(y, context, gamma(t))
        layers: list[nn.Module] = [nn.Linear(inDim, hiddenDim), nn.SiLU()]
        for _ in range(numLayers - 1):
            layers.extend([nn.Linear(hiddenDim, hiddenDim), nn.SiLU()])
        layers.append(nn.Linear(hiddenDim, propDim))
        self.net: nn.Sequential = nn.Sequential(*layers)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, context: torch.Tensor, y0: torch.Tensor) -> torch.Tensor:
        """Intègre les trajectoires de 0 à 1 via torchdiffeq et renvoie (B, 150, D).

        >>> ode = MlpOde(contextDim=7)
        >>> traj = ode(torch.randn(7), torch.randn(7))
        """
        assert isinstance(context, torch.Tensor) and isinstance(y0, torch.Tensor), "Tenseurs requis" # Validation types
        assert context.ndim in (1, 2) and y0.ndim in (1, 2), "Tenseurs 1D ou 2D requis" # Dimensions attendues
        assert context.shape[-1] == self.contextDim, f"Dimension contexte {context.shape[-1]} != {self.contextDim}" # Contexte
        assert y0.shape[-1] == self.propDim, f"Dimension propriétés {y0.shape[-1]} != {self.propDim}" # Dimension y0

        ctx: torch.Tensor = context.unsqueeze(0) if context.ndim == 1 else context
        yCurr: torch.Tensor = y0.unsqueeze(0) if y0.ndim == 1 else y0
        assert ctx.shape[0] == yCurr.shape[0], f"Taille de batch incohérente: {ctx.shape[0]} vs {yCurr.shape[0]}" # Cohérence batch

        batchSize: int = yCurr.shape[0]
        tSpan: torch.Tensor = torch.linspace(0.0, 1.0, self.numSteps, device=yCurr.device, dtype=yCurr.dtype)

        def odeFunc(t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            tTensor: torch.Tensor = torch.full((batchSize, 1), fill_value=float(t), device=y.device, dtype=y.dtype)
            tFeat: torch.Tensor = self.timeEmbedding(tTensor)
            return self.net(torch.cat([y, ctx, tFeat], dim=-1))

        solverFunc = odeint_adjoint if self.adjoint else odeint
        trajectory: torch.Tensor = solverFunc(
            odeFunc,
            yCurr,
            tSpan,
            method=self.method,
            rtol=self.rtol,
            atol=self.atol,
        )

        return trajectory.transpose(0, 1)

class MlpSde(nn.Module):
    """Intègre une équation différentielle stochastique (SDE) d'Itô conditionnée par contexte.

    >>> sde = MlpSde(contextDim=128, propDim=6, hiddenDim=64, numSteps=150)
    >>> traj = sde(torch.randn(4, 128), torch.randn(4, 6))
    """

    def __init__(
        self,
        contextDim: int = 128,
        propDim: int = 6,
        hiddenDim: int = 128,
        numSteps: int = 150,
        numDriftLayers: int = 3,
        numDiffusionLayers: int = 2,
        numFreqs: int = 8,
        temperature: float = 1.0,
        **kwargs: object,
    ) -> None:
        super().__init__()
        cDim: int = int(kwargs.get("numProps", contextDim)) if "numProps" in kwargs and "contextDim" not in kwargs else contextDim
        assert cDim > 0 and propDim > 0 and hiddenDim > 0, "Dimensions strictement positives requises" # Validation dimensions
        assert numSteps > 1 and numFreqs >= 1, "Pas temporels et fréquences valides requis" # Pas temporels
        assert temperature >= 0.0, "La température stochastique doit être positive ou nulle" # Température valide
        self.contextDim: int = cDim
        self.propDim: int = propDim
        self.hiddenDim: int = hiddenDim
        self.numSteps: int = numSteps
        self.numFreqs: int = numFreqs
        self.temperature: float = temperature

        self.timeEmbedding: FourierTimeEmbedding = FourierTimeEmbedding(numFreqs=numFreqs)
        inDim: int = propDim + self.contextDim + self.timeEmbedding.outputDim

        # 1. Réseau de dérive (Drift f): entrée [y, context, gamma(t)]
        driftLayers: list[nn.Module] = [nn.Linear(inDim, hiddenDim), nn.SiLU()]
        for _ in range(numDriftLayers - 1):
            driftLayers.extend([nn.Linear(hiddenDim, hiddenDim), nn.SiLU()])
        driftLayers.append(nn.Linear(hiddenDim, propDim))
        self.driftNet: nn.Sequential = nn.Sequential(*driftLayers)
        nn.init.zeros_(self.driftNet[-1].weight)
        nn.init.zeros_(self.driftNet[-1].bias)

        # 2. Réseau de diffusion: amplitude des fluctuations stochastiques dW_t
        diffLayers: list[nn.Module] = [nn.Linear(inDim, hiddenDim // 2), nn.SiLU()]
        for _ in range(numDiffusionLayers - 1):
            diffLayers.extend([nn.Linear(hiddenDim // 2, hiddenDim // 2), nn.SiLU()])
        diffLayers.extend([nn.Linear(hiddenDim // 2, propDim), nn.Softplus()])
        self.diffusionNet: nn.Sequential = nn.Sequential(*diffLayers)

        self.mus: torch.Tensor | None = None
        self.sigmas: torch.Tensor | None = None

        self.register_buffer("propMeans", torch.tensor([PROPERTY_STATS[p]["mean"] for p in PROPERTY_NAMES], dtype=torch.float32))
        self.register_buffer("propStds", torch.tensor([PROPERTY_STATS[p]["std"] for p in PROPERTY_NAMES], dtype=torch.float32))

    def drift(self, t: float, y: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        tTensor: torch.Tensor = torch.full((y.shape[0], 1), fill_value=float(t), device=y.device, dtype=y.dtype)
        tFeat: torch.Tensor = self.timeEmbedding(tTensor)
        return self.driftNet(torch.cat([y, context, tFeat], dim=-1))

    def diffusion(self, t: float, y: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        tTensor: torch.Tensor = torch.full((y.shape[0], 1), fill_value=float(t), device=y.device, dtype=y.dtype)
        tFeat: torch.Tensor = self.timeEmbedding(tTensor)
        return self.diffusionNet(torch.cat([y, context, tFeat], dim=-1))

    def forward(
        self,
        context: torch.Tensor,
        y0: torch.Tensor,
        temperature: float | None = None,
    ) -> torch.Tensor:
        """Intègre le processus de diffusion stochastique d'Itô par Euler-Maruyama natif."""
        assert isinstance(context, torch.Tensor) and isinstance(y0, torch.Tensor), "Tenseurs requis" # Validation types
        assert context.ndim in (1, 2) and y0.ndim in (1, 2), "Tenseurs 1D ou 2D requis" # Dimensions attendues
        assert context.shape[-1] == self.contextDim and y0.shape[-1] == self.propDim, "Dimensions incompatibles" # Dimensions

        temp: float = self.temperature if temperature is None else temperature
        ctx: torch.Tensor = context.unsqueeze(0) if context.ndim == 1 else context
        yCurr: torch.Tensor = y0.unsqueeze(0) if y0.ndim == 1 else y0
        assert ctx.shape[0] == yCurr.shape[0], f"Taille de batch incohérente: {ctx.shape[0]} vs {yCurr.shape[0]}" # Cohérence batch

        tSpan: torch.Tensor = torch.linspace(0.0, 1.0, self.numSteps, device=yCurr.device, dtype=yCurr.dtype)

        trajectory: list[torch.Tensor] = [yCurr]
        driftList: list[torch.Tensor] = []
        diffusionList: list[torch.Tensor] = []

        for idx in range(self.numSteps - 1):
            t0: float = float(tSpan[idx].item())
            dt: float = float((tSpan[idx + 1] - tSpan[idx]).item())
            sqrtDt: float = float(np.sqrt(dt))

            muStep: torch.Tensor = self.drift(t0, yCurr, ctx)
            sigmaStep: torch.Tensor = self.diffusion(t0, yCurr, ctx)
            driftList.append(muStep)
            diffusionList.append(sigmaStep)

            dW: torch.Tensor = torch.randn_like(yCurr) * sqrtDt if temp > 0.0 else torch.zeros_like(yCurr)
            yCurr = yCurr + muStep * dt + temp * sigmaStep * dW
            trajectory.append(yCurr)

        lastT: float = float(tSpan[-1].item())
        driftList.append(self.drift(lastT, yCurr, ctx))
        diffusionList.append(self.diffusion(lastT, yCurr, ctx))

        self.mus = torch.stack(driftList, dim=1)
        self.sigmas = torch.stack(diffusionList, dim=1)

        return torch.stack(trajectory, dim=1)

class GenerativeOdeModel(nn.Module):
    """Modèle de bout en bout pour l'encodage et la génération de trajectoires par ODE ou SDE conditionnée par contexte.

    >>> model = GenerativeOdeModel(useSde=True)
    >>> predY, ctx = model(torch.randn(2, 90, 20))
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
        useSde: bool = False,
        temperature: float = 1.0,
        **kwargs: object,
    ) -> None:
        super().__init__()
        self.useSde: bool = useSde
        self.temperature: float = temperature
        self.contextDim: int = contextDim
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
        if useSde:
            self.dynamics: nn.Module = MlpSde(
                contextDim=contextDim,
                propDim=propDim,
                hiddenDim=odeHiddenDim,
                numSteps=numOdeSteps,
                numDriftLayers=odeLayers,
                numFreqs=numFreqs,
                temperature=temperature,
            )
        else:
            self.dynamics = MlpOde(
                contextDim=contextDim,
                propDim=propDim,
                hiddenDim=odeHiddenDim,
                numSteps=numOdeSteps,
                numLayers=odeLayers,
                numFreqs=numFreqs,
                method=odeMethod,
            )
        self.ode: nn.Module = self.dynamics

    @property
    def mus(self) -> torch.Tensor | None:
        return getattr(self.dynamics, "mus", None)

    @property
    def sigmas(self) -> torch.Tensor | None:
        return getattr(self.dynamics, "sigmas", None)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        y0: torch.Tensor | None = None,
        temperature: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exécute la chaîne complète et renvoie (predY, context).

        >>> model = GenerativeOdeModel()
        >>> predY, ctx = model(torch.randn(1, 90, 20))
        """
        h: torch.Tensor = self.encoder(x, mask=mask)
        context: torch.Tensor = self.contextHead(h)
        initY: torch.Tensor = y0 if y0 is not None else self.initHead(h)
        predY: torch.Tensor = (
            self.dynamics(context, initY, temperature=temperature)
            if self.useSde
            else self.dynamics(context, initY)
        )
        return predY, context
