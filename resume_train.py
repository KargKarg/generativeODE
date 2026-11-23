"""Reprise d'entraînement pour GenerativeODE à partir d'un checkpoint existant."""
import json
import os
import numpy as np
import torch
import torch.nn as nn
from genode import (
    DEVICE,
    W,
    GenerativeOdeModel,
    MaskedMseLoss,
    createProteinDataLoader,
    loadFasta,
)
from train import (
    CLIP_GRAD_NORM,
    DATA_PATH,
    MILP_TIME_LIMIT_FINAL,
    MILP_TIME_LIMIT_PACE,
    computeReconstructionAccuracies,
    evaluateModel,
    loadHistory,
    plotPredVsTrueDataset,
    plotReconstructionAccuracy,
    plotTrainingHistory,
    plotTrajectorySamplesDataset,
    saveHistory,
    setGlobalSeed,
    splitSequences,
    updateRunConfig,
)

# --- CONFIGURATION DU RUN À REPRENDRE ---
TARGET_RUN_DIR: str = "runs/run_20261120_153323"
CHECKPOINT_NAME: str = "checkpoint_last.pt" # ou checkpoint_best.pt
ADDITIONAL_EPOCHS: int = 100                  # Nombre d'époques à rajouter (ex: 100 pour aller de 80 à 180)
OVERRIDE_NUM_EPOCHS: int | None = None      # Ou total d'époques cible direct (ex: 180)

def resumeTraining(
    runDir: str = TARGET_RUN_DIR,
    checkpointName: str = CHECKPOINT_NAME,
    additionalEpochs: int = ADDITIONAL_EPOCHS,
    overrideEpochs: int | None = OVERRIDE_NUM_EPOCHS,
) -> str:
    """Reprend l'entraînement interrompu ou le prolonge de N époques supplémentaires.

    >>> # Usage direct: python resume_train.py
    """
    assert os.path.isdir(runDir), f"Dossier de run introuvable: {runDir}" # Validation dossier
    configPath: str = os.path.join(runDir, "config.json")
    assert os.path.isfile(configPath), f"Fichier config.json introuvable dans {runDir}" # Validation config
    ckptPath: str = os.path.join(runDir, checkpointName)
    assert os.path.isfile(ckptPath), f"Checkpoint introuvable: {ckptPath}" # Validation checkpoint

    with open(configPath, "r", encoding="utf-8") as f:
        cfg: dict[str, object] = json.load(f)

    # 1. Extraction des hyperparamètres depuis config.json
    seed: int = int(cfg.get("seed", 42)) # type: ignore
    datasetFraction: float = float(cfg.get("datasetFraction", 1.0)) # type: ignore
    batchSize: int = int(cfg.get("batchSize", 128)) # type: ignore
    baseNumEpochs: int = int(cfg.get("numEpochs", 80)) # type: ignore
    lr: float = float(cfg.get("lr", 5e-4)) # type: ignore
    weightDecay: float = float(cfg.get("weightDecay", 1e-4)) # type: ignore
    pace: int = int(cfg.get("pace", 5)) # type: ignore
    patience: int = int(cfg.get("patience", 8)) # type: ignore
    evalPlSamples: int = int(cfg.get("evalPlSamples", 30)) # type: ignore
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
    contextWeight: float = float(cfg.get("contextWeight", 0.5)) # type: ignore
    fieldScale: float = float(cfg.get("fieldScale", 149.0)) # type: ignore
    embedDim: int = int(cfg.get("embedDim", 64)) # type: ignore

    setGlobalSeed(seed)
    plotsDir: str = os.path.join(runDir, "plots")
    os.makedirs(plotsDir, exist_ok=True)

    # 2. Partitionnement des séquences (identique à l'entraînement initial)
    allSeqs: list[str] = loadFasta(DATA_PATH)
    trainSeqs, valSeqs, testSeqs = splitSequences(
        allSeqs, trainRatio=0.8, valRatio=0.1, testRatio=0.1, fraction=datasetFraction
    )

    trainLoader = createProteinDataLoader(trainSeqs, batchSize=batchSize, shuffle=True, windowSize=windowSize)
    valLoader = createProteinDataLoader(valSeqs, batchSize=batchSize, shuffle=False, windowSize=windowSize)
    testLoader = createProteinDataLoader(testSeqs, batchSize=batchSize, shuffle=False, windowSize=windowSize)

    # 3. Reconstruction du modèle et chargement des poids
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

    print(f"Chargement du checkpoint: {ckptPath}")
    ckpt: dict[str, object] = torch.load(ckptPath, map_location=DEVICE)
    model.load_state_dict(ckpt["modelState"]) # type: ignore
    savedEpoch: int = int(ckpt.get("epoch", 0)) # type: ignore
    startEpoch: int = savedEpoch + 1

    # Calcul de l'horizon total d'époques
    if additionalEpochs > 0:
        totalEpochs: int = savedEpoch + additionalEpochs
    elif overrideEpochs is not None:
        totalEpochs = overrideEpochs
    else:
        totalEpochs = baseNumEpochs

    # Récupération du meilleur score de validation précédent
    bestCkptPath: str = os.path.join(runDir, "checkpoint_best.pt")
    bestValMse: float = float("inf")
    bestValLoss: float = float("inf")
    if os.path.isfile(bestCkptPath):
        bestCkpt: dict[str, object] = torch.load(bestCkptPath, map_location=DEVICE)
        bestValMse = float(bestCkpt.get("valMse", float("inf"))) # type: ignore
        bestValLoss = float(bestCkpt.get("valLoss", float("inf"))) # type: ignore

    print(f"Reprise à partir de l'époque {startEpoch} jusqu'à {totalEpochs} (Meilleure Val MSE précédente: {bestValMse:.4f})")
    assert startEpoch <= totalEpochs, (
        f"Entraînement déjà achevé à l'époque {savedEpoch}/{totalEpochs}. "
        f"Pour prolonger l'entraînement, définissez ADDITIONAL_EPOCHS = 100 en haut de resume_train.py !"
    )

    # 4. Optimiseur et planificateur de taux d'apprentissage
    criterion: MaskedMseLoss = MaskedMseLoss(contextWeight=contextWeight)
    optimizer: torch.optim.AdamW = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weightDecay)
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=totalEpochs, eta_min=1e-5
    )
    # Avance rapide de la courbe de taux d'apprentissage jusqu'à l'époque sauvegardée
    for _ in range(savedEpoch):
        optimizer.step()
        scheduler.step()
    optimizer.zero_grad()

    patienceCounter: int = 0
    # Historique archivé: la reprise prolonge les courbes au lieu de les tronquer à l'époque de reprise
    history: dict[str, list[float]] = loadHistory(runDir)
    if not history["paceEpochs"] and savedEpoch > 0:
        history["paceEpochs"] = [savedEpoch]
        history["valLoss"] = [float(ckpt.get("valLoss", 0.0))] # type: ignore
        history["valMse"] = [bestValMse] if bestValMse < float("inf") else [0.0]
        history["valAccuracy"] = [float(ckpt.get("valAcc", 0.0))] # type: ignore

    # Métadonnées du run alignées sur l'horizon réellement atteint
    updateRunConfig(runDir, {"numEpochs": totalEpochs, "resumedFromEpoch": savedEpoch, "milpTimeLimitFinal": MILP_TIME_LIMIT_FINAL})

    # 5. Boucle d'entraînement résiduelle
    for epoch in range(startEpoch, totalEpochs + 1):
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
                contextWeight=contextWeight,
            )
            loss: torch.Tensor = lossDict["loss"]

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=CLIP_GRAD_NORM)
            optimizer.step()

            epochLoss += float(loss.item())
            epochMse += float(lossDict["lossMse"].item())
            nBatches += 1

        scheduler.step()
        currentLr: float = float(optimizer.param_groups[0]["lr"])

        avgTrainLoss: float = epochLoss / max(1, nBatches)
        avgTrainMse: float = epochMse / max(1, nBatches)
        history["trainEpochs"].append(epoch)
        history["trainLoss"].append(avgTrainLoss)
        history["trainMse"].append(avgTrainMse)

        print(f"Époque [{epoch:03d}/{totalEpochs:03d}] - LR: {currentLr:.6f} - Train Loss: {avgTrainLoss:.4f} | MSE: {avgTrainMse:.4f}")

        # 6. Évaluation à chaque multiple de 'PACE'
        if epoch % pace == 0 or epoch == totalEpochs:
            vLoss, vMse, vAcc = evaluateModel(model, valLoader, criterion, DEVICE, numPlSamples=evalPlSamples, timeLimit=MILP_TIME_LIMIT_PACE)
            history["paceEpochs"].append(epoch)
            history["valLoss"].append(vLoss)
            history["valMse"].append(vMse)
            history["valAccuracy"].append(vAcc)

            print(f"  >>> PACE [{epoch}]: Val Loss/MSE: {vMse:.4f} | PL Acc: {vAcc:.1f}%")

            # Sauvegarde checkpoint_last.pt
            lastPath: str = os.path.join(runDir, "checkpoint_last.pt")
            torch.save({"epoch": epoch, "modelState": model.state_dict(), "valLoss": vLoss, "valAcc": vAcc}, lastPath)

            # Évaluation du meilleur modèle basée sur la fidélité de reconstruction MSE
            if vMse < bestValMse:
                bestValMse = vMse
                bestValLoss = vLoss
                patienceCounter = 0
                bestPath: str = os.path.join(runDir, "checkpoint_best.pt")
                torch.save({"epoch": epoch, "modelState": model.state_dict(), "valLoss": vLoss, "valMse": vMse, "valAcc": vAcc}, bestPath)
                print(f"  [+] Nouveau meilleur modèle sauvegardé (MSE: {vMse:.4f}): {bestPath}")
            else:
                patienceCounter += 1
                print(f"  [-] Patience: {patienceCounter}/{patience}")
                if patienceCounter >= patience:
                    print("  [!] Early stopping déclenché !")
                    break

            plotTrainingHistory(history, plotsDir)
            saveHistory(runDir, history)

    # 7. Évaluation finale sur l'ensemble de Test
    print("--- Évaluation finale du meilleur modèle sur le Test Set ---")
    bestPath = os.path.join(runDir, "checkpoint_best.pt")
    if os.path.isfile(bestPath):
        ckptBest: dict[str, object] = torch.load(bestPath, map_location=DEVICE)
        model.load_state_dict(ckptBest["modelState"]) # type: ignore
        print(f"Poids optimaux chargés depuis {bestPath} (Époque {ckptBest.get('epoch')})")

    saveHistory(runDir, history)
    tLoss, tMse, tAcc = evaluateModel(model, testLoader, criterion, DEVICE, numPlSamples=evalPlSamples, timeLimit=MILP_TIME_LIMIT_FINAL)
    print(f"Test Set -> Loss: {tLoss:.4f} | MSE: {tMse:.4f} | PL Accuracy: {tAcc:.1f}%")

    # Enregistrement du rapport récapitulatif JSON
    summaryPath: str = os.path.join(runDir, "summary.json")
    summaryData: dict[str, object] = {
        "testLoss": float(tLoss),
        "testMse": float(tMse),
        "testAcc": float(tAcc),
        "bestValMse": float(bestValMse),
        "bestValLoss": float(bestValLoss),
    }
    with open(summaryPath, "w", encoding="utf-8") as f:
        json.dump(summaryData, f, indent=2)

    # 8. Génération des exemples de trajectoires prédites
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

    with open(summaryPath, "r", encoding="utf-8") as f:
        summaryData = json.load(f)
    summaryData["reconstructionAccuracy"] = {
        "train": float(np.mean(accTrain)) if accTrain else 0.0,
        "val": float(np.mean(accVal)) if accVal else 0.0,
        "test": float(np.mean(accTest)) if accTest else 0.0,
    }
    with open(summaryPath, "w", encoding="utf-8") as f:
        json.dump(summaryData, f, indent=2)

    # 10. Suite complète d'évaluation post-entraînement et génération (100, 75, 50, 25%, PCA, KS, Classifieur, BLASTp)
    print("Exécution de la suite complète d'évaluation post-entraînement et de génération...")
    from genode import runFullPostTrainingAnalysis
    runFullPostTrainingAnalysis(
        model=model,
        trainLoader=trainLoader,
        valLoader=valLoader,
        testLoader=testLoader,
        runDir=runDir,
        device=DEVICE,
        referenceSeqs=trainSeqs,
        numGenerated=evalPlSamples,
        timeLimit=MILP_TIME_LIMIT_FINAL,
    )

    print(f"--- Fin de la reprise. Résultats archivés dans {runDir} ---")
    return runDir

if __name__ == "__main__":
    resumeTraining()
