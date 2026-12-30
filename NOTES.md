# Carnet de Bord & Préparation Orale — Projet TunSign

**Module :** Machine Learning (Apprentissage Automatique)  
**Enseignante :** Mme Ahlem Arfaoui  
**Sujet :** TunSign — Reconnaissance de la Langue des Signes Tunisienne (TSL / TunSL)

---

## Étape 1 : Compréhension du problème métier

### 1. Ce qui a été fait
- Traduction du besoin d'accessibilité (aider les personnes sourdes/malentendantes à communiquer avec des personnes entendantes) en problème formel de Machine Learning : **apprentissage supervisé**, **classification multiclasse à 57 classes**.
- Recensement du dataset *First-ever Tunisian Sign Language Dataset* (SUP'COM / Association Tunisienne des Sourds) : **4 423 images RGB (224 × 224)** réparties en 5 catégories et 57 signes.
- Définition de 4 KPI : **Accuracy globale**, **Macro-F1 score** (métrique prioritaire face au déséquilibre), **Matrice de confusion**, et **temps d'inférence du classifieur (< 50 ms)**.

### 2. Lien avec le cours
- **Séance 1 — Introduction (slide 31)** : *« Traduire un besoin métier flou en un problème de Machine Learning précis, mesurable, et réaliste compte tenu des données disponibles. »*
- **Classification vs Régression (Séance 1, slide 25 ; Séance Préparation, slide 3)** : la variable cible est qualitative nominale (un mot parmi 57), donc c'est une tâche de classification.
- **Multiclasse vs Binaire (Séance 5 — Classification, slide 15)** : 57 classes possibles (> 2), donc classification multiclasse.

### 3. Questions possibles à l'oral
- **Q1 : Pourquoi est-ce du Machine Learning supervisé et non non-supervisé ?**  
  *Réponse :* Parce que chaque image possède déjà son étiquette réelle (le nom du signe). Le modèle apprend la correspondance entrée → étiquette connue.
- **Q2 : Pourquoi privilégier le Macro-F1 par rapport à l'Accuracy seule ?**  
  *Réponse :* Les 57 classes sont déséquilibrées (de 15 images pour `mar7ba` à 224 pour `bent`, soit un rapport de 14,9×). Le Macro-F1 attribue exactement le même poids à chaque signe, empêchant les classes majoritaires de masquer les erreurs sur les signes rares.
- **Q3 : Pourquoi n'avez-vous pas utilisé un réseau de neurones convolutionnel (CNN / Deep Learning) ?**  
  *Réponse :* Le cours porte sur le Machine Learning classique (*Séance 1, slides 18–19*) : les algorithmes classiques nécessitent moins de données et de puissance GPU. L'extraction de repères anatomiques avec MediaPipe permet d'utiliser efficacement les 5 modèles du cours (`scikit-learn`).

---

## Étape 2 : Collecte des données

### 1. Ce qui a été fait
- Parcours automatisé de `data/raw/` (5 catégories : `Demandes`, `Destinations`, `Famille`, `Jours`, `Transport` ; 57 sous-dossiers de classes ; 4 423 fichiers `.jpg`).
- Structuration dans un DataFrame `pandas` (`df_images`) contenant `chemin_image`, `categorie` et `classe`.

### 2. Lien avec le cours
- **Séance 1 (slide 32)** et **Séance Préparation des données (slides 5–6)** : rassembler les données brutes et les structurer en matrice d'observations ($m$ instances).

---

## Étape 3 : Exploration et nettoyage des données (EDA)

### 1. Ce qui a été fait
- Vérifications systématiques (*TP1 & TP3*) : `shape` `(4423, 3)`, `info()`, `describe(include='all')`, `isnull().sum()` (**0 valeur manquante**), `duplicated().sum()` (**0 doublon**).
- Distribution des classes (`value_counts()`, diagramme en barres + boxplot) :
  - Min : **15 images** (`mar7ba`) | Max : **224 images** (`bent`) | Moyenne : **77,6** | Médiane : **57,0**.
  - Réponse à la question du **TP3** (*« Les classes sont-elles équilibrées ? »*) : **Non**, déséquilibre marqué (ratio 14,9×).
- Détection d'outliers sur les effectifs des classes selon les **deux méthodes du cours** :
  - **IQR (Boîte à moustaches)** : $Q_1 = 45{,}0$, $Q_3 = 94{,}0$, $\text{IQR} = 49{,}0$, borne haute $UB = Q_3 + 1{,}5 \times \text{IQR} = 167{,}5$. Quatre classes dépassent $UB$ : `bent` (224), `5al-3am` (191), `5ou` (186) et `jad` (172).
  - **Z-Score** : $\mu = 77{,}6$, $\sigma = 47{,}8$. Une classe dépasse $|Z| > 3$ : `bent` ($Z = 3{,}06$).

### 2. Lien avec le cours
- **Séance Préparation (slides 17–22)** : exploration Pandas (`shape`, `info`, `describe`).
- **Séance Préparation (slides 42–46)** : détection d'outliers par IQR et Z-Score. Conformément à la **slide 43** (*« Les conserver si elles sont réelles et pertinentes »*), nous ne supprimons pas ces classes car ce sont de vraies images légitimes.
- **Séance Préparation (slides 38–39)** : correction du déséquilibre via `class_weight='balanced'` et **`SMOTE`**.

---

## Étape 4 : Feature Engineering & Exploration tabulaire

### 1. Ce qui a été fait
- Extraction géométrique via `MediaPipe Hands` et le module partagé `features.py` (utilisé à l'identique dans `extract_landmarks.py` et `demo.py`) :
  - **120 coordonnées de forme normalisées** (20 articulations hors poignet × 3 axes × 2 mains, centrées sur le poignet et divisées par la taille maximale de la main). Les 6 coordonnées du poignet centré `(0, 0, 0)` ne sont pas stockées afin d'éviter des colonnes de variance nulle.
  - **6 variables inter-mains** (`deux_mains_presentes`, `inter_dx`, `inter_dy`, `inter_dz`, `inter_distance`, `ratio_taille_mains`) pour capturer la relation spatiale entre les deux mains.
  - **4 coordonnées de position des poignets** (`h1_poignet_x`, `h1_poignet_y`, `h2_poignet_x`, `h2_poignet_y`) pour distinguer les gestes faits près du visage vs du buste.
  - Total : **130 variables numériques continues**, **0 colonne constante**.
- **Correction Unicode (`PIL.Image.open`)** : l'ouverture des images via `PIL` évite l'erreur Windows sur les chemins accentués et récupère la 57e classe **`métro`** (39 images détectées).
- **Valeurs manquantes** : 367 images sur 4 423 (8,3%) sans main détectable ont été supprimées (`dropna()`, *Préparation, slide 52*), laissant **4 056 observations** et **57/57 classes**.
- **Explorations demandées dans les TP** :
  - **Heatmap de corrélation (`seaborn.heatmap`)** (*TP2 & TP3*).
  - **PCA (ACP)** (*Séance Préparation, slides 54–56*) : projection 2D + variance expliquée cumulée (14 composantes expliquent 95% de la variance, 29 composantes en expliquent 99%).
  - **Encodage de la cible** : `LabelEncoder` (*Séance 3, slides 35 & 39*) transforme les 57 noms de signes en entiers `0..56`.

### 2. Questions possibles à l'oral
- **Q1 : Pourquoi supprimer les 367 images sans main au lieu d'imputer par la moyenne ?**  
  *Réponse :* Imputer des coordonnées moyennes lorsqu'aucune main n'est détectée créerait un geste artificiel inexistant qui tromperait le modèle. La suppression (`dropna()`, *Préparation slide 52*) garantit des données fiables.
- **Q2 : Pourquoi avoir combiné normalisation par main et coordonnées inter-mains / poignets ?**  
  *Réponse :* Centrer et mettre à l'échelle chaque main rend la forme des doigts invariante à la taille de la main et à la distance caméra. Ajouter les 6 variables inter-mains et les 4 positions de poignet conserve l'information spatiale (deux mains qui se touchent, signe près du visage vs du torse), ce qui fait gagner plus de +4 points de Macro-F1.

---

## Étape 5 : Modélisation, Réglage & Prévention du Data Leakage

### 1. Ce qui a été fait
- **Découpage stratifié 80 / 20** (`train_test_split`, `test_size=0.20`, `random_state=42`, `stratify=y`) : **3 244** observations d'entraînement et **812** observations de test, contenant chacune les **57 classes**.
- **Prévention stricte du Data Leakage** (*TP3* & *Préparation, slides 33–34*) :
  - `StandardScaler` n'est jamais ajusté sur l'ensemble complet.
  - En validation croisée 5-Fold (`StratifiedKFold`), `StandardScaler` (et `SMOTE` le cas échéant) sont encapsulés dans un `Pipeline` / `ImbPipeline` afin que chaque pli de validation reste totalement isolé.
- **Réglage des hyperparamètres (strictement sur `X_train` par validation croisée)** :
  - **Arbre de décision (`max_depth`, *TP3 p. 2* & *Séance 5, slide 39*)** + visualisation des 3 premiers niveaux (`plot_tree`, critère Entropie).
  - **k-NN (`K`, *Séance 5, slide 65*)** : étude de l'impact du nombre de voisins.
  - **SVM RBF (`C`, *Séance 5, slide 63*)** : étude de la régularisation `C`.
- **Comparaison des 5 modèles du cours** + comparaison **`class_weight='balanced'` vs `SMOTE`** (*Préparation, slides 38–39*).

### 2. Questions possibles à l'oral
- **Q1 : Pourquoi encapsuler `StandardScaler` et `SMOTE` dans un `Pipeline` pour la validation croisée ?**  
  *Réponse :* Si on ajuste `StandardScaler` ou `SMOTE` avant la validation croisée, les statistiques (ou exemples synthétiques) des plis de validation contaminent l'entraînement. Le `Pipeline` garantit que `fit` n'est exécuté que sur les 4 plis d'entraînement de chaque itération.
- **Q2 : Quelle différence entre `class_weight='balanced'` et `SMOTE` ?**  
  *Réponse :* `class_weight='balanced'` augmente la pénalité des erreurs sur les classes rares sans changer les données. `SMOTE` génère des exemples synthétiques par interpolation entre voisins proches des classes minoritaires dans le jeu d'entraînement uniquement.

---

## Étape 6 : Évaluation & Analyse critique

### 1. Résultats sur le jeu Test indépendant (812 images, 57 classes)
*(Les résultats exacts du tableau comparatif sont affichés en Cellule 20 de `notebooks/tunsign.ipynb`.)*
- **Meilleur modèle :** **SVM à noyau RBF (`C=50`) + `SMOTE`** (~**94,5% Accuracy Test** et ~**94,3% Macro-F1**), devant **SVM RBF (`balanced`)** (~93,8% Acc), **Forêt Aléatoire + `SMOTE`** (~93,2% Acc), **Forêt Aléatoire (`balanced`)** (~92,1% Acc), **k-NN** (~91,9% Acc), **Régression Logistique Softmax** (~85,6% Acc) et **Arbre de décision** (~79,4% Acc).
- **Comparaison Arbre vs Forêt Aléatoire (*TP3*) :** La Forêt Aléatoire gagne plus de **+12 points** d'Accuracy Test et réduit fortement le surapprentissage par rapport à un Arbre de décision unique.
- **Importance des caractéristiques (*Séance 5, slide 48*) :** Visualisation du Top 15 des variables les plus discriminantes de la Forêt Aléatoire (positions des poignets, distance inter-mains et extrémités des doigts).
- **Courbe d'apprentissage (`learning_curve`, *TP3 p. 5*) :** Montre une progression nette du Macro-F1 de validation (de ~0,73 à ~0,90) lorsque la taille d'entraînement augmente.

### 2. Limite scientifique à mentionner honnêtement à l'oral
- Les images du dataset SUP'COM proviennent de séquences vidéo continues avec un nombre limité de signeurs : des images consécutives très proches peuvent se retrouver dans Train et Test. En production sur webcam avec un nouvel utilisateur et un autre éclairage, un phénomène de **data drift** (*Séance 1, slide 36* ; *Préparation, slide 36*) explique qu'il faille stabiliser les prédictions (normalisation par main, seuil de confiance et lissage temporel).

---

## Étape 7 : Déploiement & Monitoring

### 1. Ce qui a été fait
- Sauvegarde des artefacts avec `joblib` dans `models/` : `tunsign_model.joblib`, `standard_scaler.joblib`, `label_encoder.joblib` et `feature_columns.joblib`.
- Temps d'inférence du classifieur vérifié : **< 3 ms par image** (KPI `< 50 ms` largement respecté).
- Démo temps réel [`demo.py`](demo.py) partageant le même module [`features.py`](features.py) :
  - Suivi MediaPipe en mode `VIDEO` + dessin du squelette des 21 points de chaque main.
  - Seuil de confiance (`45%`) + vote majoritaire glissant sur 5 images pour éviter le scintillement.
  - Constructeur de phrase en direct (`ESPACE` pour ajouter un signe, `RETOUR` pour effacer, `C` pour vider, `Q` pour quitter).
  - Mode de test reproductible sur image statique : `python demo.py --image <chemin.jpg>`.

### 2. Monitoring en production (*Séance 1, slide 36*)
- Suivre le taux de détection des mains MediaPipe et la distribution des probabilités de confiance (`predict_proba`).
- Collecter périodiquement de nouveaux signes/signeurs (nouvelles conditions lumineuses, nouveaux angles) pour ré-entraîner le modèle et contrer le *data drift*.
