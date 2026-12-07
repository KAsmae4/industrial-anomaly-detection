# Module MATLAB moderne — Projet 15

Ce dossier est indépendant de l’application Python qui fonctionne déjà. Il ne
modifie aucun fichier Python ni les résultats existants.

## Pré-requis MATLAB Online

Utiliser **MATLAB R2026b ou plus récent** avec :

- Visual Inspection Toolbox
- Deep Learning Toolbox
- Image Processing Toolbox
- le module complémentaire *Deep Learning Toolbox Model for ResNet-18 Network*

Dans R2026b, ces outils sont fournis par Visual Inspection Toolbox. Dans les
versions antérieures compatibles, installer aussi *Automated Visual Inspection
Library for Computer Vision Toolbox* depuis Add-On Explorer.

MATLAB Online ne peut pas lire `C:\...` directement. Téléverser le dossier
`project15` dans MATLAB Drive, avec au minimum `data/bottle`, puis définir
`projectRoot` dans les commandes ci-dessous.

## Flux conseillé

```matlab
projectRoot = "<dossier MATLAB Drive>/project15";
modern_check_environment
modelFile = modern_train_patchcore(projectRoot,"bottle");
modern_inspect_patchcore(modelFile, fullfile(projectRoot,"data","bottle","test","broken_large","000.png"));
```

`modern_train_patchcore` utilise exclusivement `train/good`. Il réserve 20 %
des images normales pour la calibration. Le seuil de décision est le percentile
99 des scores de calibration normaux, sans étiquette de test.

`modern_inspect_patchcore` affiche l’image, une carte de chaleur, un masque,
un contour rouge, le score, le seuil et la décision.

Pour la comparaison interactive des détecteurs modernes fournis par MATLAB,
lancer :

```matlab
modern_open_visual_app(projectRoot,"bottle")
```

Cette application MathWorks permet de choisir PatchCore, Student-Teacher,
FastFlow ou FCDD, d’évaluer avec une matrice de confusion, ROC et F1. Les
méthodes CAE et PaDiM de votre projet restent les implémentations Python déjà
mesurées. Elles ne sont pas remplacées par ce module MATLAB.

## Important pour la présentation

Présentez le projet principal comme **Python/PyTorch + Anomalib** avec une
interface MATLAB R2018a cliente. Ce dossier est une extension native MATLAB
Online moderne avec PatchCore. Ne dites pas que MATLAB R2018a entraîne
PatchCore nativement.
