# Détection et localisation d'anomalies industrielles

<h3 align="center">
Industrial Visual Anomaly Detection & Localization
</h3>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.6-EE4C2C" alt="PyTorch">
</p>

<p align="center">
  <strong>Deep Learning · Computer Vision · MATLAB · FastAPI · Industrie 4.0</strong>
</p>

<p align="center">
  Projet académique N°15 — SUP MTI<br>
  Année universitaire 2026–2027
</p>

---

## Sommaire

- [Présentation du projet](#présentation-du-projet)
- [Aperçu des résultats](#aperçu-des-résultats)
- [Objectifs](#objectifs)
- [Architecture du système](#architecture-du-système)
- [Méthodes de détection](#méthodes-de-détection)
- [Jeux de données](#jeux-de-données)
- [Évaluation des performances](#évaluation-des-performances)
- [Technologies utilisées](#technologies-utilisées)
- [Structure du projet](#structure-du-projet)
- [Installation et exécution](#installation-et-exécution)
- [Implémentation MATLAB](#implémentation-matlab)
- [Références](#références)
- [Auteurs](#auteurs)

---

## Présentation du projet

Ce projet s'inscrit dans le domaine de la vision artificielle
appliquée au contrôle qualité industriel.

Il propose un système intelligent permettant de détecter
et de localiser automatiquement les anomalies présentes
sur des objets et des surfaces industrielles.

L'approche repose sur un apprentissage à partir d'images
normales, sans nécessiter d'images défectueuses pendant
la phase principale d'apprentissage.

Trois méthodes de détection d'anomalies sont étudiées
et comparées :

- Convolutional Autoencoder (CAE)
- PaDiM
- PatchCore

Le projet comprend également une application web interactive,
une API d'inspection et une implémentation complémentaire
sous MATLAB.

---

## Aperçu des résultats

### Détection et localisation sur Bottle

<p align="center">
  <img src="./output/bottle_demo_preview.png" width="90%" alt="Détection et localisation des anomalies sur Bottle">
</p>

### Visualisation des anomalies

<p align="center">
  <img src="./output/demo.png" width="90%" alt="Visualisation des résultats de détection">
</p>

Les visualisations permettent d'analyser les régions
suspectes et de comprendre les décisions du système.

---

## Objectifs

- Automatiser le contrôle qualité industriel.
- Détecter les anomalies sur des images industrielles.
- Localiser les régions défectueuses.
- Comparer différentes méthodes de détection.
- Générer des cartes thermiques d'anomalies.
- Évaluer les performances des modèles.
- Mesurer le temps d'inférence.
- Développer une interface interactive d'inspection.

---

## Architecture du système

```mermaid
flowchart TD
    A["Image industrielle"] --> B["Prétraitement"]
    B --> C["Sélection de la méthode"]
    C --> D["CAE"]
    C --> E["PaDiM"]
    C --> F["PatchCore"]
    D --> G["Carte et score d'anomalie"]
    E --> G
    F --> G
    G --> H{"Comparaison au seuil"}
    H -->|Normal| I["Produit conforme"]
    H -->|Anormal| J["Produit défectueux"]
    J --> K["Localisation du défaut"]
    I --> L["Interface utilisateur"]
    K --> L
```

### Étapes principales

| Étape | Description |
|---|---|
| Acquisition | Sélection ou importation d'une image |
| Prétraitement | Préparation de l'image pour le modèle |
| Analyse | Calcul des caractéristiques ou reconstruction |
| Détection | Calcul du score d'anomalie |
| Décision | Comparaison du score avec un seuil |
| Localisation | Identification des régions suspectes |
| Visualisation | Affichage des résultats dans l'application |

---

## Méthodes de détection

### Comparaison des méthodes

| Méthode | Approche | Principe |
|---|---|---|
| CAE | Reconstruction | Erreur entre l'image originale et reconstruite |
| PaDiM | Statistique | Distance de Mahalanobis |
| PatchCore | Banque mémoire | Distance aux caractéristiques normales |

### 1. Convolutional Autoencoder (CAE)

L'autoencodeur convolutionnel apprend à reconstruire
les images normales.

Lorsqu'une image présente une anomalie, sa reconstruction
peut produire une erreur plus importante dans les régions
défectueuses.

L'erreur quadratique moyenne est définie par :

$$
E(x)=\frac{1}{N}\sum_{i=1}^{N}(x_i-\hat{x}_i)^2
$$

Avec :

- $x_i$ : pixel de l'image originale.
- $\hat{x}_i$ : pixel de l'image reconstruite.
- $N$ : nombre total de valeurs considérées.

Une erreur élevée peut indiquer la présence d'une anomalie.

### 2. PaDiM

PaDiM repose sur la modélisation statistique des
caractéristiques extraites des images normales.

La distance de Mahalanobis permet de mesurer l'écart
entre les caractéristiques d'une image et la distribution
des caractéristiques normales.

$$
D_M(x)=\sqrt{(x-\mu)^T\Sigma^{-1}(x-\mu)}
$$

Avec :

- $x$ : vecteur de caractéristiques.
- $\mu$ : vecteur moyen.
- $\Sigma$ : matrice de covariance.

Une distance élevée indique un écart important par rapport
aux caractéristiques normales.

### 3. PatchCore

PatchCore utilise un réseau neuronal préentraîné
pour extraire les caractéristiques locales des images.

Les caractéristiques normales sont stockées dans une
banque mémoire.

Pendant l'inspection, chaque caractéristique locale
est comparée aux caractéristiques normales mémorisées.

Le score local peut être représenté par :

$$
s(p)=\min_{m\in M}\|p-m\|_2
$$

Avec :

- $p$ : caractéristique locale de l'image testée.
- $M$ : banque mémoire des caractéristiques normales.
- $m$ : caractéristique appartenant à la banque mémoire.

La distance euclidienne est définie par :

$$
d(p,m)=\sqrt{\sum_{i=1}^{n}(p_i-m_i)^2}
$$

Plus la distance est élevée, plus la région analysée
est susceptible de présenter une anomalie.

### Seuillage du score d'anomalie

La décision repose sur la comparaison du score
d'anomalie avec un seuil de décision.

$$
Decision(x)=
\begin{cases}
Normal & S(x)\leq\tau \\
Anormal & S(x)>\tau
\end{cases}
$$

Avec :

- $S(x)$ : score d'anomalie.
- $\tau$ : seuil de décision.

---

## Jeux de données

Le projet exploite deux jeux de données de référence
pour la détection d'anomalies industrielles.

### MVTec AD

| Catégorie | Type | Exemples de défauts |
|---|---|---|
| Bottle | Objet | Cassure, contamination |
| Metal Nut | Objet | Rayure, déformation |
| Carpet | Texture | Coupure, trou |
| Grid | Texture | Défaut de motif |
| Leather | Texture | Coupure, défaut de surface |
| Tile | Texture | Fissure, contamination |

### VisA

| Catégorie | Type |
|---|---|
| Candle | Objet |
| Capsules | Objet |

Les données comprennent des images normales,
des images défectueuses et des masques de référence
pour l'évaluation de la localisation.

### Organisation des données MVTec AD

```text
data/
├── bottle/
│   ├── train/
│   │   └── good/
│   ├── test/
│   │   ├── good/
│   │   └── catégories_de_défauts/
│   └── ground_truth/
├── carpet/
├── grid/
├── leather/
├── metal_nut/
├── tile/
├── visa_candle/
└── visa_capsules/
```

Les jeux de données complets ne sont pas inclus
dans le dépôt afin de limiter sa taille.

Les scripts de téléchargement sont fournis.

---

## Évaluation des performances

### Métriques de classification

| Métrique | Description |
|---|---|
| Accuracy | Proportion de prédictions correctes |
| Precision | Proportion d'anomalies prédites réellement anormales |
| Recall | Proportion d'anomalies correctement détectées |
| F1-score | Moyenne harmonique de la précision et du rappel |
| AUROC | Capacité à distinguer les images normales et anormales |

### Accuracy

$$
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
$$

### Precision

$$
Precision=\frac{TP}{TP+FP}
$$

### Recall

$$
Recall=\frac{TP}{TP+FN}
$$

### F1-score

$$
F1=2\times\frac{Precision\times Recall}{Precision+Recall}
$$

### Métriques de localisation

#### Intersection over Union (IoU)

L'IoU mesure le recouvrement entre le masque prédit
et le masque de référence.

$$
IoU=\frac{|P\cap G|}{|P\cup G|}
$$

#### Couverture du défaut

La couverture mesure la proportion du défaut réel
correctement localisée.

$$
Couverture=\frac{|P\cap G|}{|G|}
$$

Avec :

- $P$ : masque prédit.
- $G$ : masque de référence.

Ces métriques sont interprétées lorsque les masques
et leurs dénominateurs permettent leur calcul.

### Résultats expérimentaux

Les fichiers CSV permettent de consulter les résultats
des expériences et de comparer les méthodes.

| Fichier | Contenu |
|---|---|
| `output/results.csv` | Résultats des méthodes |
| `output/predictions.csv` | Prédictions individuelles |
| `output/thresholds.csv` | Seuils de décision |
| `output/confusion_matrices.csv` | Matrices de confusion |
| `output/results_by_defect.csv` | Résultats par type de défaut |
| `output_128/results.csv` | Résultats à résolution réduite |

Les expériences permettent notamment d'étudier
les performances de détection, la localisation,
les seuils et les compromis liés au temps de calcul.

---

## Fonctionnalités de l'application

| Fonctionnalité | Description |
|---|---|
| Sélection de catégorie | Choix du produit industriel |
| Sélection du modèle | CAE, PaDiM ou PatchCore |
| Importation d'image | Inspection d'une image personnalisée |
| Détection automatique | Identification des anomalies |
| Carte thermique | Visualisation des régions suspectes |
| Localisation | Identification des zones défectueuses |
| Score d'anomalie | Indicateur numérique de décision |
| Temps d'inférence | Mesure du temps de traitement du modèle |
| Résultats | Consultation des performances expérimentales |

---

## Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python 3.12 | Développement principal |
| PyTorch 2.6 | Deep Learning |
| Torchvision | Modèles et traitement d'images |
| ResNet18 | Extraction de caractéristiques |
| FastAPI | API d'inspection |
| Uvicorn | Serveur web local |
| HTML | Structure de l'interface |
| CSS | Présentation graphique |
| JavaScript | Interactivité |
| MATLAB | Implémentation complémentaire |
| ONNX Runtime | Évaluation du déploiement |
| Git / GitHub | Gestion des versions |

---

## Structure du projet

```text
industrial-anomaly-detection/
│
├── data/
│   ├── license.txt
│   ├── readme.txt
│   └── SOURCE.txt
│
├── matlab_modern/
│   ├── README.md
│   ├── modern_check_environment.m
│   ├── modern_train_patchcore.m
│   ├── modern_inspect_patchcore.m
│   └── modern_open_visual_app.m
│
├── output/
│   ├── figures/
│   ├── results.csv
│   ├── predictions.csv
│   ├── confusion_matrices.csv
│   ├── thresholds.csv
│   ├── bottle_demo_preview.png
│   └── demo.png
│
├── output_128/
│   ├── predictions.csv
│   ├── results.csv
│   └── thresholds.csv
│
├── benchmark.py
├── benchmark_deployment.py
├── check_part_detector.py
├── defect_type.py
├── defect_type.js
├── demo.py
├── fetch_data.py
├── fetch_visa.py
├── inspection_api.py
├── inspection.html
├── visa_detector.py
├── verify_inspection.py
├── report.py
│
├── requirements.txt
├── requirements-deployment.txt
├── resnet18.a1_in1k.safetensors
├── START.txt
├── .gitignore
└── README.md
```

Les datasets, checkpoints et autres fichiers nécessaires
à l'exécution sont téléchargés ou générés pendant
la préparation du projet.

---

## Installation et exécution

### Prérequis

- Python 3.12
- Git
- Windows PowerShell
- Connexion Internet
- Espace disque suffisant pour les datasets et les modèles

Le projet Python peut fonctionner sur CPU.
Une carte graphique dédiée n'est pas obligatoire.

### Étape 1 — Cloner le dépôt

```powershell
git clone https://github.com/KAsmae4/industrial-anomaly-detection.git
cd industrial-anomaly-detection
```

### Étape 2 — Créer l'environnement virtuel

```powershell
py -3.12 -m venv .venv
```

### Étape 3 — Installer PyTorch

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
```

### Étape 4 — Installer les dépendances

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-deployment.txt
```

### Étape 5 — Télécharger les jeux de données

Téléchargement de MVTec AD :

```powershell
.\.venv\Scripts\python.exe fetch_data.py
```

Téléchargement des catégories VisA :

```powershell
.\.venv\Scripts\python.exe fetch_visa.py
```

### Étape 6 — Générer les modèles

```powershell
.\.venv\Scripts\python.exe benchmark.py
```

Cette étape permet de générer les modèles et les résultats
des expériences prises en charge par le benchmark.

La durée dépend des ressources matérielles et de la
quantité de données traitées.

### Étape 7 — Lancer l'application web

Après la préparation des checkpoints nécessaires :

```powershell
.\.venv\Scripts\python.exe -m uvicorn inspection_api:app --host 127.0.0.1 --port 8502
```

Ouvrir dans un navigateur :

**http://127.0.0.1:8502/**

### Documentation de l'API

La documentation interactive est accessible à l'adresse :

**http://127.0.0.1:8502/docs**

> [!IMPORTANT]
> Les jeux de données complets et les checkpoints générés
> ne sont pas inclus dans le dépôt GitHub afin de limiter
> sa taille.
>
> Il est nécessaire de préparer les données et les modèles
> avant de lancer l'application.
>
> Consulter également le fichier START.txt ou
> README BEFORE START.txt fourni avec le projet
> pour les instructions complémentaires.

---

## Commandes complémentaires

### Exécuter la démonstration

```powershell
.\.venv\Scripts\python.exe demo.py
```

### Vérifier l'API

```powershell
.\.venv\Scripts\python.exe verify_inspection.py
```

### Générer le rapport expérimental

```powershell
.\.venv\Scripts\python.exe report.py
```

### Évaluer les performances de déploiement

```powershell
.\.venv\Scripts\python.exe benchmark_deployment.py
```

Le benchmark de déploiement permet de comparer
les performances d'inférence des configurations
prises en charge, notamment avec ONNX Runtime.

---

## Implémentation MATLAB

Une implémentation complémentaire de PatchCore est
disponible dans le dossier :

[`matlab_modern/`](./matlab_modern/)

Cette version permet d'explorer la détection et
la localisation d'anomalies industrielles dans
l'environnement MATLAB.

### Fichiers principaux

| Fichier | Rôle |
|---|---|
| `modern_check_environment.m` | Vérification de l'environnement |
| `modern_train_patchcore.m` | Apprentissage du modèle |
| `modern_inspect_patchcore.m` | Inspection des images |
| `modern_open_visual_app.m` | Ouverture de l'application |

Les prérequis et les instructions spécifiques sont
disponibles dans la documentation MATLAB :

[Documentation MATLAB](./matlab_modern/README.md)

---

## Applications industrielles

Le système étudié peut contribuer à différentes
applications industrielles :

- Contrôle qualité automatisé.
- Inspection visuelle des produits.
- Détection des défauts de fabrication.
- Analyse des textures et des surfaces.
- Assistance aux opérateurs industriels.
- Automatisation des processus d'inspection.
- Industrie 4.0.

---

## Perspectives d'amélioration

- Intégration de caméras industrielles en temps réel.
- Optimisation des performances sur GPU.
- Extension à de nouvelles catégories de produits.
- Amélioration de la localisation des défauts.
- Déploiement sur des systèmes embarqués.
- Intégration dans une chaîne de production.
- Optimisation de la consommation mémoire.

---

## Références

### Articles scientifiques

- [PatchCore — Towards Total Recall in Industrial Anomaly Detection](https://arxiv.org/abs/2106.08265)

- [PaDiM — A Patch Distribution Modeling Framework for Anomaly Detection and Localization](https://arxiv.org/abs/2011.08785)

### Jeux de données

- [MVTec Anomaly Detection Dataset](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)

- [VisA — Visual Anomaly Dataset](https://github.com/amazon-science/spot-diff)

### Documentation technique

- [PyTorch](https://pytorch.org/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [MATLAB](https://www.mathworks.com/)
- [ONNX Runtime](https://onnxruntime.ai/)

---

## Données et licences

Ce projet est réalisé dans un cadre académique.

Les jeux de données et les modèles préentraînés restent
soumis aux conditions de leurs licences respectives.

MVTec AD © 2019 MVTec Software GmbH.

Licence MVTec AD : CC BY-NC-SA 4.0.

Les données complètes peuvent être récupérées depuis
leurs sources officielles.


---

<p align="center">
  <strong>SUP MTI — Projet académique 2026–2027</strong>
</p>

<p align="center">
  Computer Vision | Deep Learning | Industrial Artificial Intelligence
</p>
