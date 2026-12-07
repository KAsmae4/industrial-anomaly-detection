# 🔍 Détection et localisation d'anomalies industrielles

### Industrial Visual Anomaly Detection & Localization

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white)
![MATLAB](https://img.shields.io/badge/MATLAB-Implementation-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Computer Vision](https://img.shields.io/badge/Computer_Vision-Anomaly_Detection-blue)
![Status](https://img.shields.io/badge/Status-Completed-success)

> Projet académique 15 — Computer Vision  
> SUP MTI | Année universitaire 2026–2027

---

## 📌 Présentation du projet

Ce projet propose une solution de vision artificielle
pour la détection et la localisation automatique des
anomalies sur des produits industriels.

L'objectif est d'identifier les défauts de fabrication
sans nécessiter un apprentissage supervisé sur un
grand nombre d'images défectueuses.

Le système repose sur un apprentissage à partir
d'images normales et compare trois méthodes de
détection d'anomalies :

- Convolutional Autoencoder (CAE)
- PaDiM
- PatchCore

Une application interactive permet d'exploiter les
modèles, de visualiser les anomalies et d'analyser
les performances de détection.

## 🖥️ Interface de l'application

![Interface principale](assets/interface.png)

## 🎯 Objectifs

- Automatiser le contrôle qualité industriel.
- Détecter les produits présentant des anomalies.
- Localiser précisément les régions défectueuses.
- Comparer plusieurs méthodes de Deep Learning.
- Visualiser les cartes d'anomalies.
- Évaluer les performances des modèles.
- Proposer une interface interactive d'inspection.

## 🧠 Méthodes utilisées

| Méthode | Principe |
|---|---|
| CAE | Reconstruction de l'image et calcul de l'erreur |
| PaDiM | Modélisation statistique des caractéristiques normales |
| PatchCore | Comparaison des caractéristiques locales avec une banque mémoire |

### 1. Convolutional Autoencoder

L'autoencodeur apprend à reconstruire les images
normales. Une erreur de reconstruction élevée peut
indiquer la présence d'une anomalie.

$$
E(x)=\frac{1}{N}\sum_{i=1}^{N}(x_i-\hat{x}_i)^2
$$

### 2. PaDiM

PaDiM modélise la distribution des caractéristiques
normales et utilise la distance de Mahalanobis
pour mesurer les écarts.

$$
D_M(x)=\sqrt{(x-\mu)^T\Sigma^{-1}(x-\mu)}
$$

### 3. PatchCore

PatchCore extrait les caractéristiques locales
à l'aide d'un réseau préentraîné et les compare
à une banque mémoire de caractéristiques normales.

$$
s(p)=\min_{m\in M}\|p-m\|_2
$$

Une distance élevée indique une anomalie potentielle.

## ⚙️ Architecture du système

```mermaid
flowchart TD
    A[Image industrielle] --> B[Prétraitement]
    B --> C[Sélection du modèle]
    C --> D[CAE]
    C --> E[PaDiM]
    C --> F[PatchCore]
    D --> G[Carte d'anomalies]
    E --> G
    F --> G
    G --> H[Score et seuillage]
    H --> I{Anomalie détectée ?}
    I -->|Non| J[Produit normal]
    I -->|Oui| K[Produit défectueux]
    K --> L[Localisation du défaut]
    J --> M[Interface utilisateur]
    L --> M
```

## 📂 Jeux de données

### MVTec Anomaly Detection

| Catégorie | Type |
|---|---|
| Bottle | Objet |
| Metal Nut | Objet |
| Carpet | Texture |
| Grid | Texture |
| Leather | Texture |
| Tile | Texture |

### VisA — Visual Anomaly Dataset

| Catégorie | Type |
|---|---|
| Candle | Objet |
| Capsules | Objet |

Les jeux de données comprennent des images normales,
des images défectueuses et des masques de référence
pour l'évaluation de la localisation.

## 📸 Exemples de détection

### Détection sur Bottle

![Bottle](assets/bottle_detection.png)

### Détection sur Carpet

![Carpet](assets/carpet_detection.png)

### Détection haute résolution — VisA

![VisA](assets/visa_detection.png)

## 📊 Évaluation des performances

Les modèles sont évalués à l'aide de métriques
de classification et de localisation :

- Accuracy
- Precision
- Recall
- F1-score
- AUROC
- Intersection over Union (IoU)
- Couverture du défaut
- Temps d'inférence

### Intersection over Union

$$
IoU=\frac{|P\cap G|}{|P\cup G|}
$$

### Couverture du défaut

$$
Couverture=\frac{|P\cap G|}{|G|}
$$

Avec :

- P : masque prédit.
- G : masque de référence.

![Comparaison des performances](assets/benchmark.png)

Les résultats expérimentaux sont disponibles
dans les fichiers CSV du dossier `output/`.

## 🚀 Fonctionnalités de l'application

- Sélection de la catégorie industrielle.
- Sélection de la méthode de détection.
- Importation d'images personnalisées.
- Détection automatique des anomalies.
- Visualisation des cartes thermiques.
- Localisation des régions défectueuses.
- Affichage du score d'anomalie.
- Analyse des résultats expérimentaux.
- Mesure du temps d'inférence.

## 🛠️ Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python 3.12 | Développement principal |
| PyTorch | Deep Learning |
| ResNet18 | Extraction de caractéristiques |
| FastAPI | API d'inspection |
| Uvicorn | Serveur local |
| HTML / CSS / JavaScript | Interface utilisateur |
| MATLAB | Implémentation complémentaire |
| ONNX Runtime | Évaluation du déploiement |

## 📁 Structure du projet

```text
industrial-anomaly-detection/
│
├── assets/
├── data/
├── matlab_modern/
├── output/
├── output_128/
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
└── README.md
```

## 💻 Installation et exécution

### Prérequis

- Python 3.12
- Git
- Connexion Internet pour télécharger les datasets
- Windows PowerShell

### 1. Cloner le projet

```powershell
git clone https://github.com/KAsmae4/industrial-anomaly-detection.git
cd industrial-anomaly-detection
```

### 2. Créer l'environnement virtuel

```powershell
py -3.12 -m venv .venv
```

### 3. Installer PyTorch (CPU)

```powershell
./.venv/Scripts/python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
```

### 4. Installer les dépendances

```powershell
./.venv/Scripts/python.exe -m pip install -r requirements.txt

./.venv/Scripts/python.exe -m pip install -r requirements-deployment.txt
```

### 5. Télécharger les datasets

```powershell
./.venv/Scripts/python.exe fetch_data.py

./.venv/Scripts/python.exe fetch_visa.py
```

### 6. Générer les modèles et les résultats

```powershell
./.venv/Scripts/python.exe benchmark.py
```

### 7. Lancer l'application

Après la génération des checkpoints nécessaires :

```powershell
./.venv/Scripts/python.exe -m uvicorn inspection_api:app --host 127.0.0.1 --port 8502
```

Accéder à l'application :

**http://127.0.0.1:8502/**

Documentation interactive de l'API :

**http://127.0.0.1:8502/docs**

> [!IMPORTANT]
> Les datasets complets et les checkpoints générés
> ne sont pas inclus dans le dépôt afin de limiter
> sa taille. Ils doivent être téléchargés ou
> régénérés avant l'utilisation de l'application.
>
> Consulter également le fichier START.txt pour
> les instructions complémentaires.

## 📐 Implémentation MATLAB

Une implémentation complémentaire est disponible
dans le dossier `matlab_modern/`.

Elle permet d'explorer la détection d'anomalies
industrielles dans l'environnement MATLAB.

![Interface MATLAB](assets/matlab_interface.png)

Consulter le README du dossier `matlab_modern/`
pour les prérequis et les instructions d'exécution.

## 🏭 Applications industrielles

- Contrôle qualité automatisé.
- Inspection visuelle des produits.
- Détection des défauts de fabrication.
- Analyse des surfaces industrielles.
- Assistance aux opérateurs de production.
- Industrie 4.0 et systèmes intelligents.

## 🔮 Perspectives d'amélioration

- Intégration d'une caméra industrielle en temps réel.
- Optimisation des performances sur GPU.
- Extension à de nouvelles catégories industrielles.
- Déploiement sur des systèmes embarqués.
- Intégration dans une chaîne de production.

## 📚 Références

- [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)
- [VisA Dataset](https://github.com/amazon-science/spot-diff)
- [PatchCore — Towards Total Recall in Industrial Anomaly Detection](https://arxiv.org/abs/2106.08265)
- [PaDiM — A Patch Distribution Modeling Framework](https://arxiv.org/abs/2011.08785)
- [PyTorch](https://pytorch.org/)
- [FastAPI](https://fastapi.tiangolo.com/)

## 📄 Données et licences

Les jeux de données restent soumis aux licences
de leurs propriétaires respectifs.

MVTec AD © 2019 MVTec Software GmbH —
CC BY-NC-SA 4.0.

Ce projet est réalisé dans un cadre académique.

---

<p align="center">
  Computer Vision • Deep Learning • Industrial AI
</p>

<p align="center">
  Projet académique — SUP MTI
</p>
