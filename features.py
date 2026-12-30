"""
Module partagé d'ingénierie des caractéristiques (Étape 4 — Feature Engineering).

Utilisé à la fois par `extract_landmarks.py` (création du jeu de données tabulaire)
et par `demo.py` (inférence en temps réel sur webcam) afin de garantir que les
130 variables numériques sont calculées de manière strictement identique entre
l'entraînement et le déploiement.
"""

import numpy as np


def construire_noms_colonnes() -> list[str]:
    """Retourne les noms ordonnés des 130 variables géométriques."""
    colonnes: list[str] = []

    # 1) 120 coordonnées de forme normalisées (20 points hors poignet x 3 axes x 2 mains)
    # Le point 0 (poignet) devenant toujours (0, 0, 0) après centrage, on ne le stocke pas
    # pour éviter 6 colonnes constantes de variance nulle.
    for main_id in (1, 2):
        for pt_idx in range(1, 21):
            for axe in ("x", "y", "z"):
                colonnes.append(f"h{main_id}_{axe}{pt_idx}")

    # 2) 6 caractéristiques géométriques inter-mains (invariantes à la position/taille)
    colonnes.extend([
        "deux_mains_presentes",
        "inter_dx",
        "inter_dy",
        "inter_dz",
        "inter_distance",
        "ratio_taille_mains",
    ])

    # 3) 4 coordonnées de position des poignets dans le cadre (visage vs buste)
    colonnes.extend([
        "h1_poignet_x",
        "h1_poignet_y",
        "h2_poignet_x",
        "h2_poignet_y",
    ])

    return colonnes


COLONNES_FEATURES = construire_noms_colonnes()


def extraire_vecteur_depuis_array(
    raw_hands: np.ndarray, nb_mains: int
) -> np.ndarray:
    """
    Construit le vecteur de 130 caractéristiques à partir d'un tableau (2, 21, 3)
    où les mains présentes sont déjà triées de gauche à droite.
    """
    forme_normalisee = np.zeros((2, 20, 3), dtype=np.float32)
    tailles_mains = [0.0, 0.0]
    poignets = np.zeros((2, 3), dtype=np.float32)

    n = min(int(nb_mains), 2)
    for hi in range(n):
        poignet = raw_hands[hi, 0]
        poignets[hi] = poignet
        relatif = raw_hands[hi] - poignet  # (21, 3)
        distances = np.linalg.norm(relatif, axis=1)
        taille = float(distances.max())
        if taille < 1e-6:
            taille = 1.0
        tailles_mains[hi] = taille
        forme_normalisee[hi] = relatif[1:] / taille

    if n >= 2:
        taille_moyenne = 0.5 * (tailles_mains[0] + tailles_mains[1])
        diff = (poignets[1] - poignets[0]) / max(taille_moyenne, 1e-6)
        inter_mains = np.array(
            [
                1.0,
                float(diff[0]),
                float(diff[1]),
                float(diff[2]),
                float(np.linalg.norm(diff)),
                float(tailles_mains[1] / max(tailles_mains[0], 1e-6)),
            ],
            dtype=np.float32,
        )
        pos_poignets = np.array(
            [poignets[0, 0], poignets[0, 1], poignets[1, 0], poignets[1, 1]],
            dtype=np.float32,
        )
    else:
        inter_mains = np.zeros(6, dtype=np.float32)
        pos_poignets = np.array(
            [poignets[0, 0], poignets[0, 1], 0.0, 0.0],
            dtype=np.float32,
        )

    return np.concatenate(
        [forme_normalisee.reshape(-1), inter_mains, pos_poignets]
    )


def extraire_vecteur_caracteristiques(hand_landmarks_list) -> np.ndarray:
    """
    Transforme directement `resultat.hand_landmarks` de MediaPipe en vecteur
    numérique de 130 caractéristiques.
    """
    if not hand_landmarks_list:
        return np.zeros(len(COLONNES_FEATURES), dtype=np.float32)

    # Tri stable des mains de gauche à droite selon leur coordonnée x moyenne
    mains_triees = sorted(
        hand_landmarks_list,
        key=lambda main: sum(pt.x for pt in main) / len(main),
    )[:2]

    raw_hands = np.zeros((2, 21, 3), dtype=np.float32)
    for hi, main in enumerate(mains_triees):
        for li, pt in enumerate(main):
            raw_hands[hi, li, 0] = float(pt.x)
            raw_hands[hi, li, 1] = float(pt.y)
            raw_hands[hi, li, 2] = float(pt.z)

    return extraire_vecteur_depuis_array(raw_hands, len(mains_triees))
