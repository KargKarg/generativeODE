"""Script autonome pour exécuter l'analyse post-entraînement et la génération protéique."""
import json
import os
import torch
from genode import (
    DEVICE,
    W,
    GenerativeOdeModel,
    createProteinDataLoader,
    loadFasta,
    runFullPostTrainingAnalysis,
)
from train import DATA_PATH, setGlobalSeed, splitSequences

# --- CONFIGURATION DE L'ANALYSE ---
TARGET_RUN_DIR: str = "runs/run_20261120_153323"
CHECKPOINT_NAME: str = "checkpoint_best.pt" # ou checkpoint_last.pt
NUM_GENERATED: int = 500                    # Nombre de séquences générées par type (500 demandé)
TIME_LIMIT_MILP: float = 2.0                # Temps limite en secondes pour chaque déconvolution HiGHS
DRY_RUN: bool = False                       # Passer à True pour un test rapide (ex: 5 séquences par type)

def executeAnalysis(
    runDir: str = TARGET_RUN_DIR,
    checkpointName: str = CHECKPOINT_NAME,
    numGenerated: int = NUM_GENERATED,
    timeLimit: float = TIME_LIMIT_MILP,
    dryRun: bool = DRY_RUN,
) -> str:
    """Charge le modèle d'un run existant et exécute la suite complète d'analyses et de génération.

    >>> # Lancement direct: python run_analysis.py
    """
    assert os.path.isdir(runDir), f"Dossier introuvable: {runDir}" # Validation dossier
    configPath: str = os.path.join(runDir, "config.json")
    assert os.path.isfile(configPath), f"config.json introuvable: {configPath}" # Validation config
    ckptPath: str = os.path.join(runDir, checkpointName)
    assert os.path.isfile(ckptPath), f"Checkpoint introuvable: {ckptPath}" # Validation checkpoint

    with open(configPath, "r", encoding="utf-8") as f:
        cfg: dict[str, object] = json.load(f)

    seed: int = int(cfg.get("seed", 42)) # type: ignore
    datasetFraction: float = float(cfg.get("datasetFraction", 1.0)) # type: ignore
    batchSize: int = int(cfg.get("batchSize", 128)) # type: ignore
    windowSize: int = int(cfg.get("windowSize", W)) # type: ignore
    hiddenDim: int = int(cfg.get("hiddenDim", 512)) # type: ignore
    numGruLayers: int = int(cfg.get("numGruLayers", 2)) # type: ignore
    numProps: int = int(cfg.get("numProps", 6)) # type: ignore
    contextDim: int = int(cfg.get("contextDim", 512)) # type: ignore
    contextLayers: int = int(cfg.get("contextLayers", 2)) # type: ignore
    odeHiddenDim: int = int(cfg.get("odeHiddenDim", 512)) # type: ignore
    odeLayers: int = int(cfg.get("odeLayers", 3)) # type: ignore
    useDynamicContext: bool = bool(cfg.get("useDynamicContext", True)) # type: ignore
    autonomousContext: bool = bool(cfg.get("autonomousContext", True)) # type: ignore
    fieldScale: float = float(cfg.get("fieldScale", 149.0)) # type: ignore
    embedDim: int = int(cfg.get("embedDim", 64)) # type: ignore

    setGlobalSeed(seed)

    # 1. Chargement et partitionnement des séquences
    allSeqs: list[str] = loadFasta(DATA_PATH)
    trainSeqs, valSeqs, testSeqs = splitSequences(
        allSeqs, trainRatio=0.8, valRatio=0.1, testRatio=0.1, fraction=datasetFraction
    )

    trainLoader = createProteinDataLoader(trainSeqs, batchSize=batchSize, shuffle=False, windowSize=windowSize)
    valLoader = createProteinDataLoader(valSeqs, batchSize=batchSize, shuffle=False, windowSize=windowSize)
    testLoader = createProteinDataLoader(testSeqs, batchSize=batchSize, shuffle=False, windowSize=windowSize)

    # 2. Reconstruction du modèle
    model: GenerativeOdeModel = GenerativeOdeModel(
        inputDim=20,
        embedDim=embedDim,
        hiddenDim=hiddenDim,
        numGruLayers=numGruLayers,
        numProps=numProps,
        propDim=numProps,
        numOdeSteps=150,
        bidirectional=True,
        contextDim=contextDim,
        contextLayers=contextLayers,
        odeHiddenDim=odeHiddenDim,
        odeLayers=odeLayers,
        odeMethod="rk4",
        useDynamicContext=useDynamicContext,
        autonomousContext=autonomousContext,
        fieldScale=fieldScale,
    ).to(DEVICE)

    print(f"Chargement des poids depuis {ckptPath}...")
    ckpt: dict[str, object] = torch.load(ckptPath, map_location=DEVICE)
    model.load_state_dict(ckpt["modelState"]) # type: ignore
    model.eval()

    nGen: int = 5 if dryRun else numGenerated
    print(f"Lancement de la suite complète d'analyses sur {runDir} (Génération de {nGen} séquences par méthode)...")

    runFullPostTrainingAnalysis(
        model=model,
        trainLoader=trainLoader,
        valLoader=valLoader,
        testLoader=testLoader,
        runDir=runDir,
        device=DEVICE,
        naturalFastaPath=DATA_PATH,
        numGenerated=nGen,
        timeLimit=timeLimit,
    )

    print(f"--- Analyses terminées. Tous les graphiques et FASTA sont prêts dans {runDir}/ ---")
    return runDir

if __name__ == "__main__":
    executeAnalysis()
