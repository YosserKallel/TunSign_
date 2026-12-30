# TunSign : Reconnaissance de la Langue des Signes Tunisienne (TSL / TunSL)

Projet académique de **Machine Learning classique supervisé** pour la reconnaissance automatique des **57 signes** de la Langue des Signes Tunisienne (*TunSL / TSL*) en temps réel.

Ce projet respecte fidèlement la démarche, les algorithmes, le vocabulaire et les 7 étapes du cycle de vie enseignés dans le cours, les TD et les TP de **Mme Ahlem Arfaoui** (sans Deep Learning / CNN).

---

## Objectif du projet

Faciliter la communication entre personnes sourdes/malentendantes et entendantes en Tunisie en traduisant les gestes de la Langue des Signes Tunisienne en texte écrit en temps réel via webcam (avec constructeur de phrase en direct) ou sur image statique.

---

## Cycle de vie du projet (7 Étapes du cours)

L'ensemble de la démarche est implémenté, exécuté et illustré dans [`notebooks/tunsign.ipynb`](notebooks/tunsign.ipynb) :

1. **Compréhension du problème métier** (*Séance 1, slide 31*) : Formalisation en tâche d'apprentissage supervisé (**classification multiclasse à 57 classes**) et définition des 4 KPI (Accuracy, Macro-F1, Matrice de confusion, Temps d'inférence `< 50 ms`).
2. **Collecte des données** (*Séance 1, slide 32* ; *Préparation, slides 5–6*) : Recensement des **4 423 images** RGB (224 × 224) réparties en **5 catégories** (`Demandes`, `Destinations`, `Famille`, `Jours`, `Transport`) et **57 signes**.
3. **Exploration et nettoyage (EDA)** (*TP1 & TP3* ; *Préparation, slides 17–22 & 40–53*) : `shape`, `info()`, `describe(include='all')`, `isnull().sum()`, `duplicated().sum()`, distribution des classes (`value_counts()`), détection d'outliers (**IQR + Boxplot** et **Z-Score**).
4. **Feature Engineering & Exploration tabulaire** (*Séance 1, slide 34* ; *Préparation, slides 31–34 & 52–56* ; *TP3*) :
   - Extraction de **130 variables géométriques** via MediaPipe Hands et le module partagé [`features.py`](features.py) : 120 coordonnées de forme normalisées par main (centrées sur le poignet et mises à l'échelle par taille de main, 0 colonne constante) + 6 variables géométriques inter-mains + 4 coordonnées de position des poignets.
   - Récupération des **57 classes** (y compris `métro` grâce à la lecture Unicode via `PIL`), donnant **4 056 observations** propres (367 images sans main détectable écartées via `dropna()`).
   - **Heatmap de corrélation** (`seaborn.heatmap`, *TP3*), **PCA 2D** et courbe de variance expliquée (*Préparation, slides 54–56*), encodage cible via `LabelEncoder` (*Séance 3, slides 35 & 39*).
5. **Modélisation & Validation croisée sans Data Leakage** (*Séance 5* & *TP3*) :
   - Découpage stratifié 80/20 (`train_test_split`, `random_state=42`, `stratify=y`) **avant** toute standardisation.
   - Étude des hyperparamètres sur `X_train` uniquement (validation croisée) : profondeur `max_depth` + visualisation de l'arbre (`plot_tree`, *TP3*), nombre de voisins `K` (k-NN), régularisation `C` (SVM RBF).
   - Validation croisée 5-Fold encapsulée dans `Pipeline` (`StandardScaler` + modèle / `ImbPipeline` avec `SMOTE`) des **5 familles du cours** : Régression Logistique (Softmax), Arbre de décision, Forêt Aléatoire, SVM (RBF) et k-NN, comparant `class_weight='balanced'` et **`SMOTE`** (*Préparation, slides 38–39*).
6. **Évaluation approfondie** (*Séance 1, slide 36* & *TP3*) :
   - Évaluation sur le jeu Test indépendant (**812 images**) : Accuracy, Precision Macro, Recall Macro, Macro-F1, contrôle du surapprentissage.
   - Matrice de confusion 57 × 57, Top 10 des confusions, rapport de classification par signe, importance des variables (`feature_importances_` de la Forêt Aléatoire) et **courbe d'apprentissage (`learning_curve`, *TP3 p. 5*)**.
7. **Déploiement & Monitoring** (*Séance 1, slide 36*) :
   - Sauvegarde via `joblib` (`models/tunsign_model.joblib`, `standard_scaler.joblib`, `label_encoder.joblib`, `feature_columns.joblib`).
   - Application temps réel [`demo.py`](demo.py) : MediaPipe mode `VIDEO`, dessin du squelette des mains, seuil de confiance, lissage temporel sur 5 images, constructeur de phrase en direct, et mode test `--image`.

---

## Structure du projet

```text
TunSign_v2/
├── course/                  # Cours (4 séances) + TD et TP (course/tds_tps/) de Mme Ahlem Arfaoui
├── data/
│   ├── raw/                 # Dataset SUP'COM brut (4 423 images, 57 classes)
│   ├── landmarks.csv        # Matrice extraite (4 056 x 130 features + 3 métadonnées)
│   └── processed/           # Copie synchronisée de landmarks.csv
├── models/
│   ├── hand_landmarker.task # Modèle de détection MediaPipe Hands
│   ├── tunsign_model.joblib # Meilleur classifieur entraîné
│   ├── standard_scaler.joblib
│   ├── label_encoder.joblib
│   └── feature_columns.joblib
├── notebooks/
│   └── tunsign.ipynb        # Notebook complet (7 étapes, 27 cellules exécutées)
├── features.py              # Module partagé d'extraction des 130 caractéristiques
├── extract_landmarks.py     # Script d'extraction MediaPipe -> data/landmarks.csv
├── demo.py                  # Démo webcam temps réel + test sur image (--image)
├── requirements.txt         # Dépendances Python
├── NOTES.md                 # Carnet de bord & préparation à la soutenance orale
└── README.md
```

---

## Comment exécuter et tester le projet

### 1. Installer les dépendances (si nécessaire)
```powershell
pip install -r requirements.txt
```

### 2. Lancer la démo webcam en temps réel
```powershell
python demo.py
```
Raccourcis clavier dans la fenêtre webcam :
- `ESPACE` : ajouter le signe reconnu à la phrase
- `RETOUR ARRIÈRE` : effacer le dernier mot
- `C` : vider la phrase
- `Q` ou `ÉCHAP` : quitter

### 3. Tester sur une image statique (sans webcam)
```powershell
python demo.py --image "data\raw\First-ever-Tunisian-Sign-Language-Dataset-master\First-ever-Tunisian-Sign-Language-Dataset-master\Data\Transport\métro\métro(19).jpg"
```

### 4. Ouvrir ou ré-exécuter le notebook Jupyter
```powershell
jupyter notebook notebooks/tunsign.ipynb
```

### 5. (Optionnel) Ré-extraire les landmarks depuis les images brutes
```powershell
python extract_landmarks.py
```

---

## Source des données & Crédits

- **Dataset :** *First-ever Tunisian Sign Language Dataset* — Wassim Chakroun & Rihab Jerbi (SUP'COM) avec l'Association Tunisienne des Sourds (*DOI: 10.13140/RG.2.2.31806.36162*).
- **Préparation orale :** Voir [`NOTES.md`](NOTES.md) pour le détail des choix méthodologiques et les réponses aux questions types de soutenance.
